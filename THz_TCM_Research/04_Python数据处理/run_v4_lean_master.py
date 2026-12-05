import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import functools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import ttest_rel, wilcoxon
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances, manhattan_distances
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
print = functools.partial(print, flush=True)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUT_V4_DIR = PROJECT_DIR / "05_实验结果" / "V4_Master"
OUT_V4_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
from run_chemolab_v2_master import (
    compute_pellet_vote,
    compute_unsupervised_repeatability,
    extract_views,
)
from run_chemolab_v23_p0_p1_p2 import invert_raw_td_batch
from run_v3_math_breakthrough_opt import (
    SEED,
    build_multiview_bank,
    load_inhouse_with_td,
    load_luo2026,
    load_mendeley2026,
    load_rdg_stones,
)

N_JOBS = min(12, max(1, (os.cpu_count() or 4) - 2))
SEEDS_10 = [42, 100, 2026, 7, 13, 21, 77, 123, 314, 999]


# ==============================================================================
# 1. Lean 3-View Physics Representation & Inductive Shift-Gated MKF (ISG-MKF)
# ==============================================================================
def build_v4_physics_views(ra, rr, freq, sg_w=19):
    """Strictly 3 intra-sample physical views: V_inv, V_diel, V_amp (zero bloat)."""
    return build_multiview_bank(ra, rr, freq, td_feats=None, sg_w=sg_w)


def _v4_candidate_weights(view_names):
    has_diel = "V_diel" in view_names
    cands = []
    if has_diel:
        raw = [
            {"V_inv": 0.50, "V_diel": 0.25, "V_amp": 0.25},
            {"V_inv": 0.65, "V_diel": 0.20, "V_amp": 0.15},
            {"V_inv": 0.80, "V_diel": 0.10, "V_amp": 0.10},
            {"V_inv": 0.35, "V_diel": 0.35, "V_amp": 0.30},
            {"V_inv": 0.25, "V_diel": 0.25, "V_amp": 0.50},
            {"V_inv": 0.15, "V_diel": 0.15, "V_amp": 0.70},
            {"V_inv": 0.10, "V_diel": 0.10, "V_amp": 0.80},
            {"V_inv": 0.40, "V_diel": 0.40, "V_amp": 0.20},
        ]
    else:
        raw = [
            {"V_inv": 0.70, "V_amp": 0.30},
            {"V_inv": 0.85, "V_amp": 0.15},
            {"V_inv": 0.50, "V_amp": 0.50},
            {"V_inv": 0.30, "V_amp": 0.70},
        ]
    for cw in raw:
        sub = {k: cw[k] for k in view_names if k in cw}
        tot = sum(sub.values())
        cands.append({k: v / tot for k, v in sub.items()})
    return cands


class InductiveShiftGatedMKF:
    """
    ISG-MKF: Single unified Dual-Metric (L2-RBF + L1-Laplacian) Multi-Kernel SVM
    paired with an Inductive Per-Object Nearest-Centroid Shift Gate (batch_size = 1 capable).
    """
    def __init__(self, eta=6.0, seed=42, fast_mode=False):
        self.eta = eta
        self.seed = seed
        self.fast_mode = fast_mode

    def _prep_views(self, views_tr, g_tr=None):
        scalers, weights, X_tr_norm, Z_tr_raw = {}, {}, {}, {}
        for vk, X in views_tr.items():
            sc = StandardScaler().fit(X)
            Xs = sc.transform(X)
            Z_tr_raw[vk] = Xs
            p = Xs.shape[1]
            if g_tr is not None and len(np.unique(g_tr)) < len(g_tr) and p > 12:
                r_vec = compute_unsupervised_repeatability(Xs, g_tr)
                w = (r_vec / (np.max(r_vec) + 1e-12)) ** 0.5
            else:
                w = np.ones(p, dtype=np.float64)
            Xw = (Xs * w) / np.sqrt(max(1.0, float(np.sum(w ** 2))))
            scalers[vk] = sc
            weights[vk] = w
            X_tr_norm[vk] = Xw
        return scalers, weights, X_tr_norm, Z_tr_raw

    def _transform_views(self, views_te, scalers, weights):
        out, Z_te_raw = {}, {}
        for vk, X in views_te.items():
            Xs = scalers[vk].transform(X)
            Z_te_raw[vk] = Xs
            w = weights[vk]
            out[vk] = (Xs * w) / np.sqrt(max(1.0, float(np.sum(w ** 2))))
        return out, Z_te_raw

    @staticmethod
    def _compute_centroids(Z_tr_raw, y_tr, classes, amp_keys):
        centroids = {}
        for k in amp_keys:
            centroids[k] = np.vstack([Z_tr_raw[k][y_tr == c].mean(axis=0) for c in classes])  # (K, p_k)
        return centroids

    @staticmethod
    def _object_d_amp(Z_raw, centroids, amp_keys, groups=None):
        """
        Compute inductive nearest-centroid shift energy d_amp(G) for each object G
        (or per single scan if groups is None, supporting batch_size=1 online inference).
        """
        n = len(Z_raw[amp_keys[0]])
        if groups is None:
            d_scans = np.zeros(n, dtype=np.float64)
            for k in amp_keys:
                C_k = centroids[k]  # (K, p_k)
                dist_k = euclidean_distances(Z_raw[k], C_k, squared=True) / float(C_k.shape[1])
                d_scans += np.min(dist_k, axis=1) / float(len(amp_keys))
            return d_scans
        d_scans = np.zeros(n, dtype=np.float64)
        for g_val in np.unique(groups):
            m = groups == g_val
            d_g = 0.0
            for k in amp_keys:
                mu_g = Z_raw[k][m].mean(axis=0, keepdims=True)  # (1, p_k)
                dist_k = euclidean_distances(mu_g, centroids[k], squared=True) / float(centroids[k].shape[1])
                d_g += float(np.min(dist_k)) / float(len(amp_keys))
            d_scans[m] = d_g
        return d_scans

    def fit(self, views_tr, y_tr, g_tr=None, inner_splits=None):
        self.view_names = sorted(views_tr.keys())
        self.amp_keys = [k for k in ("V_amp", "V_diel") if k in views_tr]
        self.classes_ = np.unique(y_tr)
        cands = _v4_candidate_weights(self.view_names)
        betas = (0.0, 0.5) if self.fast_mode else (0.0, 0.35, 0.5, 0.75)
        gammas = (0.5, 1.0, 2.0) if self.fast_mode else (0.35, 0.7, 1.0, 1.5, 2.5)
        Cs = (2.0, 10.0, 30.0)

        best_cfg = (cands[0], 0.35, 1.0, 10.0)
        best_inv_cfg = (0.35, 1.0, 10.0)

        if inner_splits is not None and len(inner_splits) >= 2:
            inner_cache = []
            oof_d_objs = []
            oof_d_scans = []
            for itr, iva in inner_splits:
                v_itr = {k: v[itr] for k, v in views_tr.items()}
                v_iva = {k: v[iva] for k, v in views_tr.items()}
                sc_i, w_i, Xtr_n, Ztr_r = self._prep_views(v_itr, g_tr=g_tr[itr] if g_tr is not None else None)
                Xva_n, Zva_r = self._transform_views(v_iva, sc_i, w_i)
                D2_tr = {k: euclidean_distances(Xtr_n[k], Xtr_n[k], squared=True) for k in self.view_names}
                D2_va = {k: euclidean_distances(Xva_n[k], Xtr_n[k], squared=True) for k in self.view_names}
                D1_tr = {k: manhattan_distances(Xtr_n[k], Xtr_n[k]) for k in self.view_names}
                D1_va = {k: manhattan_distances(Xva_n[k], Xtr_n[k]) for k in self.view_names}
                inner_cache.append((itr, iva, D2_tr, D2_va, D1_tr, D1_va))

                if self.amp_keys:
                    c_i = self._compute_centroids(Ztr_r, y_tr[itr], self.classes_, self.amp_keys)
                    g_va = g_tr[iva] if g_tr is not None else None
                    oof_d_objs.append(self._object_d_amp(Zva_r, c_i, self.amp_keys, groups=g_va))
                    oof_d_scans.append(self._object_d_amp(Zva_r, c_i, self.amp_keys, groups=None))

            if oof_d_objs:
                all_obj_d = np.concatenate(oof_d_objs)
                all_scan_d = np.concatenate(oof_d_scans)
                self.tau_obj = float(max(0.85, np.quantile(all_obj_d, 0.98) * 1.25))
                self.tau_scan = float(max(1.00, np.quantile(all_scan_d, 0.98) * 1.25))
                # Legacy batch-mean threshold baseline for mixed-batch comparison
                d_batch_vals = [float(np.mean(x)) for x in oof_d_objs]
                self.tau_batch_legacy = float(max(0.65, np.max(d_batch_vals) * 1.5))
            else:
                self.tau_obj, self.tau_scan, self.tau_batch_legacy = 0.85, 1.00, 0.65

            best_acc = -1.0
            for cw in cands:
                m_cache = []
                for itr, iva, D2_tr, D2_va, D1_tr, D1_va in inner_cache:
                    M2_tr = sum(cw[k] * D2_tr[k] for k in self.view_names)
                    M2_va = sum(cw[k] * D2_va[k] for k in self.view_names)
                    M1_tr = sum(cw[k] * D1_tr[k] for k in self.view_names)
                    M1_va = sum(cw[k] * D1_va[k] for k in self.view_names)
                    med1 = max(1e-6, float(np.median(M1_tr)))
                    m_cache.append((itr, iva, M2_tr, M2_va, M1_tr / med1, M1_va / med1))
                for beta in betas:
                    for gam in gammas:
                        for C in Cs:
                            oof_i = np.empty_like(y_tr)
                            for itr, iva, M2_tr, M2_va, M1n_tr, M1n_va in m_cache:
                                Ktr = (1.0 - beta) * np.exp(-gam * M2_tr) + beta * np.exp(-gam * M1n_tr)
                                Kva = (1.0 - beta) * np.exp(-gam * M2_va) + beta * np.exp(-gam * M1n_va)
                                oof_i[iva] = SVC(kernel="precomputed", C=C, random_state=self.seed).fit(Ktr, y_tr[itr]).predict(Kva)
                            acc = float(accuracy_score(y_tr, oof_i))
                            if acc > best_acc + 1e-9:
                                best_acc = acc
                                best_cfg = (cw, beta, gam, C)

            # Tune Inv-Only Dual-Metric MKF
            best_inv_acc = -1.0
            m_inv_cache = []
            for itr, iva, D2_tr, D2_va, D1_tr, D1_va in inner_cache:
                med1_i = max(1e-6, float(np.median(D1_tr["V_inv"])))
                m_inv_cache.append((itr, iva, D2_tr["V_inv"], D2_va["V_inv"], D1_tr["V_inv"] / med1_i, D1_va["V_inv"] / med1_i))
            for beta_i in betas:
                for gam_i in gammas:
                    for C_i in Cs:
                        oof_inv = np.empty_like(y_tr)
                        for itr, iva, M2_tr, M2_va, M1n_tr, M1n_va in m_inv_cache:
                            Ktr = (1.0 - beta_i) * np.exp(-gam_i * M2_tr) + beta_i * np.exp(-gam_i * M1n_tr)
                            Kva = (1.0 - beta_i) * np.exp(-gam_i * M2_va) + beta_i * np.exp(-gam_i * M1n_va)
                            oof_inv[iva] = SVC(kernel="precomputed", C=C_i, random_state=self.seed).fit(Ktr, y_tr[itr]).predict(Kva)
                        acc_i = float(accuracy_score(y_tr, oof_inv))
                        if acc_i > best_inv_acc + 1e-9:
                            best_inv_acc = acc_i
                            best_inv_cfg = (beta_i, gam_i, C_i)
        else:
            self.tau_obj, self.tau_scan, self.tau_batch_legacy = 0.85, 1.00, 0.65

        self.best_cfg = best_cfg
        self.best_inv_cfg = best_inv_cfg
        self.scalers, self.weights, self.X_tr_norm, self.Z_tr_raw = self._prep_views(views_tr, g_tr=g_tr)
        self.centroids = self._compute_centroids(self.Z_tr_raw, y_tr, self.classes_, self.amp_keys) if self.amp_keys else {}

        cw, beta, gam, C = best_cfg
        D2_full = {k: euclidean_distances(self.X_tr_norm[k], self.X_tr_norm[k], squared=True) for k in self.view_names}
        D1_full = {k: manhattan_distances(self.X_tr_norm[k], self.X_tr_norm[k]) for k in self.view_names}
        M2_f = sum(cw[k] * D2_full[k] for k in self.view_names)
        M1_f = sum(cw[k] * D1_full[k] for k in self.view_names)
        self.med1_full = max(1e-6, float(np.median(M1_f)))
        K_f = (1.0 - beta) * np.exp(-gam * M2_f) + beta * np.exp(-(gam / self.med1_full) * M1_f)
        self.clf_mkf = SVC(kernel="precomputed", C=C, probability=True, random_state=self.seed).fit(K_f, y_tr)

        bi, gi, ci = best_inv_cfg
        self.med1_inv = max(1e-6, float(np.median(D1_full["V_inv"])))
        K_inv = (1.0 - bi) * np.exp(-gi * D2_full["V_inv"]) + bi * np.exp(-(gi / self.med1_inv) * D1_full["V_inv"])
        self.clf_inv = SVC(kernel="precomputed", C=ci, probability=True, random_state=self.seed).fit(K_inv, y_tr)
        return self

    def predict(self, views_te, g_te=None):
        X_te_norm, Z_te_raw = self._transform_views(views_te, self.scalers, self.weights)
        cw, beta, gam, _ = self.best_cfg
        D2_te = {k: euclidean_distances(X_te_norm[k], self.X_tr_norm[k], squared=True) for k in self.view_names}
        D1_te = {k: manhattan_distances(X_te_norm[k], self.X_tr_norm[k]) for k in self.view_names}
        M2_te = sum(cw[k] * D2_te[k] for k in self.view_names)
        M1_te = sum(cw[k] * D1_te[k] for k in self.view_names)
        K_te = (1.0 - beta) * np.exp(-gam * M2_te) + beta * np.exp(-(gam / self.med1_full) * M1_te)
        p_mkf = self.clf_mkf.predict_proba(K_te)

        bi, gi, _ = self.best_inv_cfg
        K_te_inv = (1.0 - bi) * np.exp(-gi * D2_te["V_inv"]) + bi * np.exp(-(gi / self.med1_inv) * D1_te["V_inv"])
        p_inv = self.clf_inv.predict_proba(K_te_inv)

        n = len(p_mkf)
        if self.amp_keys:
            # 1) Per-object inductive gate (or single-scan if g_te is None)
            d_obj = self._object_d_amp(Z_te_raw, self.centroids, self.amp_keys, groups=g_te)
            tau = self.tau_obj if g_te is not None else self.tau_scan
            g_ind = np.exp(-self.eta * np.maximum(0.0, d_obj - tau))[:, None]

            # 2) Single-scan batch_size=1 gate (even when g_te is passed, also report single-scan gate)
            d_scan1 = self._object_d_amp(Z_te_raw, self.centroids, self.amp_keys, groups=None)
            g_scan1 = np.exp(-self.eta * np.maximum(0.0, d_scan1 - self.tau_scan))[:, None]

            # 3) Legacy batch-mean gate (single scalar across the whole test batch)
            d_batch_scalar = float(np.mean([np.mean((Z_te_raw[k].mean(axis=0)) ** 2) for k in self.amp_keys]))
            g_batch_scalar = float(np.exp(-self.eta * max(0.0, d_batch_scalar - self.tau_batch_legacy)))
        else:
            d_obj = np.zeros(n)
            g_ind = np.ones((n, 1))
            g_scan1 = np.ones((n, 1))
            g_batch_scalar = 1.0

        p_ind = g_ind * p_mkf + (1.0 - g_ind) * p_inv
        p_scan1 = g_scan1 * p_mkf + (1.0 - g_scan1) * p_inv
        p_batch = g_batch_scalar * p_mkf + (1.0 - g_batch_scalar) * p_inv

        return {
            "preds_mkf": self.classes_[np.argmax(p_mkf, axis=1)],
            "preds_inv": self.classes_[np.argmax(p_inv, axis=1)],
            "preds_ind_obj": self.classes_[np.argmax(p_ind, axis=1)],
            "preds_ind_scan1": self.classes_[np.argmax(p_scan1, axis=1)],
            "preds_batch_legacy": self.classes_[np.argmax(p_batch, axis=1)],
            "probs_ind_obj": p_ind,
            "g_ind": g_ind[:, 0],
            "g_scan1": g_scan1[:, 0],
            "g_batch_scalar": g_batch_scalar,
            "d_obj": d_obj,
        }


def fit_predict_v4_fold(cd, tr, te, seed=42, fast_mode=False):
    y, g = cd["y"], cd["g"]
    assert len(set(g[tr]) & set(g[te])) == 0
    in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed + 11).split(cd["ra"][tr], y[tr], g[tr]))
    freq = cd["freq"]
    best_f_hi = float(np.max(freq))
    if len(freq) >= 200:
        cand_f = [float(np.max(freq)), 0.85, 0.78]
        best_f_acc = -1.0
        for fh in cand_f:
            fm = freq <= (fh + 1e-4)
            vb = build_v4_physics_views(cd["ra"][:, fm], cd["rr"][:, fm], freq[fm], sg_w=17)
            oof_f = np.empty_like(y[tr])
            for itr, iva in in_sp:
                Xtr_c = np.hstack([vb[k][tr][itr] / np.sqrt(vb[k].shape[1]) for k in sorted(vb.keys())])
                Xva_c = np.hstack([vb[k][tr][iva] / np.sqrt(vb[k].shape[1]) for k in sorted(vb.keys())])
                sc_f = StandardScaler().fit(Xtr_c)
                oof_f[iva] = SVC(C=10.0, gamma="scale", random_state=seed).fit(sc_f.transform(Xtr_c), y[tr][itr]).predict(sc_f.transform(Xva_c))
            acc_f = float(accuracy_score(y[tr], oof_f))
            if acc_f > best_f_acc + 1e-9:
                best_f_acc, best_f_hi = acc_f, fh
        fm = freq <= (best_f_hi + 1e-4)
        views_all = build_v4_physics_views(cd["ra"][:, fm], cd["rr"][:, fm], freq[fm], sg_w=17)
    else:
        views_all = cd["views"]

    v_tr = {k: v[tr] for k, v in views_all.items()}
    v_te = {k: v[te] for k, v in views_all.items()}
    model = InductiveShiftGatedMKF(seed=seed, fast_mode=fast_mode).fit(v_tr, y[tr], g_tr=g[tr], inner_splits=in_sp)
    pr = model.predict(v_te, g_te=g[te])
    return model, pr, best_f_hi


def _suite1_worker(dk, cd, sd):
    y, g = cd["y"], cd["g"]
    sp5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(cd["ra"], y, g))
    X_raw = np.hstack([cd["ra"], cd["rr"]])

    oof_raw = np.empty_like(y)
    oof_inv = np.empty_like(y)
    oof_mkf = np.empty_like(y)
    oof_ind = np.empty_like(y)
    f_his, gates = [], []
    cw_acc = {}

    for fi, (tr, te) in enumerate(sp5, 1):
        assert len(set(g[tr]) & set(g[te])) == 0
        sc_r = StandardScaler().fit(X_raw[tr])
        oof_raw[te] = SVC(C=10.0, gamma="scale", random_state=sd).fit(sc_r.transform(X_raw[tr]), y[tr]).predict(sc_r.transform(X_raw[te]))
        model, pr, f_hi = fit_predict_v4_fold(cd, tr, te, seed=sd + fi, fast_mode=True)
        oof_inv[te] = pr["preds_inv"]
        oof_mkf[te] = pr["preds_mkf"]
        oof_ind[te] = pr["preds_ind_obj"]
        f_his.append(f_hi)
        gates.append(float(np.mean(pr["g_ind"])))
        for k, v in model.best_cfg[0].items():
            cw_acc[k] = cw_acc.get(k, 0.0) + float(v) / 5.0

    def m_eval(oof):
        sc_a = float(accuracy_score(y, oof) * 100.0)
        p_a, _, _, _ = compute_pellet_vote(y, oof, g)
        mf1 = float(f1_score(y, oof, average="macro") * 100.0)
        return {"scan": round(sc_a, 2), "pellet": round(float(p_a), 2), "macro_f1": round(mf1, 2)}

    return dk, sd, {
        "Raw_SVM": m_eval(oof_raw),
        "V_inv_Only": m_eval(oof_inv),
        "MKF_Ungated": m_eval(oof_mkf),
        "ISG_MKF": m_eval(oof_ind),
        "mean_f_hi": round(float(np.mean(f_his)), 3),
        "mean_gate": round(float(np.mean(gates)), 4),
        "mean_weights": {k: round(v, 3) for k, v in cw_acc.items()},
    }


def _rdg_v4_worker(rdg, fi, tr, te, seed):
    model, pr, _ = fit_predict_v4_fold(rdg, tr, te, seed=seed + fi, fast_mode=True)
    return fi, tr, te, pr, model.best_cfg[0]


def compute_oof_snr(X_feat, y, groups, n_folds=5, seed=42):
    classes = np.unique(y)
    K = len(classes)
    ug = np.unique(groups)
    X_grp = np.vstack([X_feat[groups == g].mean(axis=0) for g in ug])
    y_grp = np.array([y[groups == g][0] for g in ug])
    n_f = min(n_folds, int(np.min(np.bincount(np.unique(y_grp, return_inverse=True)[1]))))
    skf = StratifiedKFold(n_splits=max(2, n_f), shuffle=True, random_state=seed)
    Z_oof = np.zeros((len(y_grp), K - 1), dtype=np.float64)
    for tr_i, te_i in skf.split(X_grp, y_grp):
        sc_f = StandardScaler().fit(X_grp[tr_i])
        Xtr_f, Xte_f = sc_f.transform(X_grp[tr_i]), sc_f.transform(X_grp[te_i])
        npc = min(32, Xtr_f.shape[0] - 2, Xtr_f.shape[1])
        pca_f = PCA(n_components=npc, random_state=seed).fit(Xtr_f)
        lda_f = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(pca_f.transform(Xtr_f), y_grp[tr_i])
        Z_oof[te_i] = lda_f.transform(pca_f.transform(Xte_f))
    Z_oof = StandardScaler().fit_transform(Z_oof)
    mu_tot = Z_oof.mean(axis=0)
    Sw = np.zeros((K - 1, K - 1))
    Sb = np.zeros((K - 1, K - 1))
    for c in classes:
        Zc = Z_oof[y_grp == c]
        mc = Zc.mean(axis=0)
        Sw += (Zc - mc).T @ (Zc - mc)
        dm = (mc - mu_tot)[:, None]
        Sb += len(Zc) * (dm @ dm.T)
    Sw /= len(Z_oof)
    Sb /= len(Z_oof)
    return round(float(np.trace(np.linalg.pinv(Sw + 1e-3 * np.eye(K - 1)) @ Sb)), 3)


def _yscramble_worker(Xn, y_grp_orig, g_idx, sp5, it_seed):
    rng = np.random.default_rng(it_seed)
    y_perm = rng.permutation(y_grp_orig)[g_idx]
    oof = np.empty_like(y_perm)
    for tr, te in sp5:
        oof[te] = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=it_seed).fit(Xn[tr], y_perm[tr]).predict(Xn[te])
    return float(accuracy_score(y_perm, oof) * 100.0)


def eval_within_lab_loo_ood(X_feat, y, groups, lab_name):
    """
    Zero time-drift confounding within-laboratory Leave-One-Class-Out OOD benchmark
    evaluating LDA T^2 vs PCA Q_res vs SVM U_prob vs Q_2U at the physical object level.
    """
    classes = np.unique(y)
    ug = np.unique(groups)
    t2_aucs, q_aucs, u_aucs, q2u_aucs = [], [], [], []
    per_cls = {}
    for ood_cls in classes:
        id_m = y != ood_cls
        ood_m = y == ood_cls
        # Split ID groups 70/30 into ID-train and ID-test (object-disjoint!)
        id_grps = np.unique(groups[id_m])
        id_cls_per_g = np.array([y[groups == g][0] for g in id_grps])
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
        tr_idx_g, te_idx_g = next(skf.split(id_grps, id_cls_per_g))
        tr_g_set = set(id_grps[tr_idx_g])
        te_g_set = set(id_grps[te_idx_g])
        tr_mask = np.array([g in tr_g_set for g in groups])
        te_id_mask = np.array([g in te_g_set for g in groups])

        sc = StandardScaler().fit(X_feat[tr_mask])
        Xtr_s = sc.transform(X_feat[tr_mask])
        Xid_s = sc.transform(X_feat[te_id_mask])
        Xood_s = sc.transform(X_feat[ood_m])

        # 1) LDA T^2 (projection onto K_id - 1 axes after orthonormal PCA <= 64)
        npc = min(64, Xtr_s.shape[0] - 2, Xtr_s.shape[1])
        pca_l = PCA(n_components=npc, random_state=SEED).fit(Xtr_s)
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(pca_l.transform(Xtr_s), y[tr_mask])
        Ztr = lda.transform(pca_l.transform(Xtr_s))
        Zid = lda.transform(pca_l.transform(Xid_s))
        Zood = lda.transform(pca_l.transform(Xood_s))
        t2_tr_sd = np.maximum(Ztr.std(axis=0), 1e-6)
        t2_id = np.sum((Zid / t2_tr_sd) ** 2, axis=1)
        t2_ood = np.sum((Zood / t2_tr_sd) ** 2, axis=1)

        # 2) Orthogonal PCA 95% Q-residual
        pca_q = PCA(n_components=min(0.95, min(Xtr_s.shape[0] - 2, Xtr_s.shape[1] - 1)), random_state=SEED).fit(Xtr_s)
        q_tr = np.sum((Xtr_s - pca_q.inverse_transform(pca_q.transform(Xtr_s))) ** 2, axis=1)
        q95 = max(float(np.quantile(q_tr, 0.95)), 1e-12)
        q_id = np.sum((Xid_s - pca_q.inverse_transform(pca_q.transform(Xid_s))) ** 2, axis=1) / q95
        q_ood = np.sum((Xood_s - pca_q.inverse_transform(pca_q.transform(Xood_s))) ** 2, axis=1) / q95

        # 3) Calibrated RBF-SVM uncertainty U_prob = 1 - max(prob)
        clf = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=SEED).fit(Xtr_s, y[tr_mask])
        u_id = 1.0 - np.max(clf.predict_proba(Xid_s), axis=1)
        u_ood = 1.0 - np.max(clf.predict_proba(Xood_s), axis=1)

        # Aggregate strictly to object-level scores (no scan duplication)
        def obj_scores(s_id, s_ood):
            o_id = [float(np.mean(s_id[groups[te_id_mask] == g])) for g in np.unique(groups[te_id_mask])]
            o_ood = [float(np.mean(s_ood[groups[ood_m] == g])) for g in np.unique(groups[ood_m])]
            return float(roc_auc_score(np.r_[np.zeros(len(o_id)), np.ones(len(o_ood))], np.r_[o_id, o_ood]))

        a_t2 = obj_scores(t2_id, t2_ood)
        a_q = obj_scores(q_id, q_ood)
        a_u = obj_scores(u_id, u_ood)
        a_q2u = obj_scores(q_id / (np.median(q_id) + 1e-6) + 2.0 * u_id, q_ood / (np.median(q_id) + 1e-6) + 2.0 * u_ood)
        t2_aucs.append(a_t2); q_aucs.append(a_q); u_aucs.append(a_u); q2u_aucs.append(a_q2u)
        per_cls[str(ood_cls)] = {"T2": round(a_t2, 4), "PCA_Q": round(a_q, 4), "U_prob": round(a_u, 4), "Q_2U": round(a_q2u, 4)}

    return {
        "lab": lab_name,
        "n_withheld_classes": int(len(classes)),
        "mean_AUROC": {
            "T2": round(float(np.mean(t2_aucs)), 4),
            "PCA_Q": round(float(np.mean(q_aucs)), 4),
            "U_prob": round(float(np.mean(u_aucs)), 4),
            "Q_2U": round(float(np.mean(q2u_aucs)), 4),
        },
        "per_class": per_cls,
    }


def _conformal_worker(nm, X, y, g, no, alphas, seed):
    from run_v3_master_engine import run_multi_alpha_conformal
    return nm, run_multi_alpha_conformal(X, y, g, alphas=alphas, n_outer=no, seed=seed)


# ==============================================================================
# 2. Main Lean V4 Master Pipeline
# ==============================================================================
def main():
    t0 = time.time()
    print("=" * 90)
    print(f"  ISG-MKF V4 LEAN MASTER ENGINE (3-Pillar Architecture, n_jobs={N_JOBS})")
    print("=" * 90)

    ih_raw = load_inhouse_with_td()
    inhouse = {}
    for dk, cd in ih_raw.items():
        cd["views"] = build_v4_physics_views(cd["ra"], cd["rr"], cd["freq"], sg_w=19)
        inhouse[dk] = cd

    rdg = load_rdg_stones()
    rdg["views"] = build_v4_physics_views(rdg["ra"], rdg["rr"], rdg["freq"], sg_w=5)

    luo = load_luo2026()
    luo["views"] = {"V_inv": luo["views"]["V_inv"], "V_amp": luo["views"]["V_amp"]}

    m26 = load_mendeley2026()
    m26["views"] = build_v4_physics_views(m26["ra"], m26["rr"], m26["freq"], sg_w=5)

    summary = {
        "suite1_main_benchmark_and_yscramble": {},
        "suite2_fft_and_mixed_contamination": {},
        "suite3_within_lab_ood_and_filtered_tta": {},
        "suite4_group_cv_plus_conformal": {},
    }
    plot_data = {}

    # --------------------------------------------------------------------------
    # SUITE 1: 10-Seed In-House + Public Cohorts + 4-Step Ablation + OOF-SNR + Y-Scramble
    # --------------------------------------------------------------------------
    print("\n[SUITE 1] 10-Seed In-House (30 jobs) + Public Cohorts + 4-Step Ablation...")
    jobs_1 = [(dk, inhouse[dk], sd) for dk in inhouse for sd in SEEDS_10]
    res_1 = Parallel(n_jobs=min(len(jobs_1), N_JOBS), prefer="processes")(delayed(_suite1_worker)(*j) for j in jobs_1)

    by_dk = {}
    for dk, sd, out in res_1:
        by_dk.setdefault(dk, {})[sd] = out

    inhouse_10s = {}
    for dk in inhouse:
        dk_sum = {}
        for mnm in ("Raw_SVM", "V_inv_Only", "MKF_Ungated", "ISG_MKF"):
            sc_a = np.array([by_dk[dk][s][mnm]["scan"] for s in SEEDS_10])
            pl_a = np.array([by_dk[dk][s][mnm]["pellet"] for s in SEEDS_10])
            f1_a = np.array([by_dk[dk][s][mnm]["macro_f1"] for s in SEEDS_10])
            dk_sum[mnm] = {
                "scan_mean": round(float(sc_a.mean()), 2), "scan_sd": round(float(sc_a.std()), 2),
                "scan_ci95": round(float(1.96 * sc_a.std(ddof=1) / np.sqrt(10)), 2),
                "pellet_mean": round(float(pl_a.mean()), 2), "pellet_sd": round(float(pl_a.std()), 2),
                "macro_f1_mean": round(float(f1_a.mean()), 2),
            }
        v4_s = [by_dk[dk][s]["ISG_MKF"]["scan"] for s in SEEDS_10]
        raw_s = [by_dk[dk][s]["Raw_SVM"]["scan"] for s in SEEDS_10]
        inv_s = [by_dk[dk][s]["V_inv_Only"]["scan"] for s in SEEDS_10]
        dk_sum["stats"] = {
            "paired_t_vs_raw_p": round(float(ttest_rel(v4_s, raw_s).pvalue), 6),
            "wilcoxon_vs_raw_p": round(float(wilcoxon(v4_s, raw_s, zero_method="zsplit").pvalue), 6),
            "paired_t_vs_inv_p": round(float(ttest_rel(v4_s, inv_s).pvalue), 6),
            "mean_f_hi": round(float(np.mean([by_dk[dk][s]["mean_f_hi"] for s in SEEDS_10])), 3),
            "mean_clean_gate": round(float(np.mean([by_dk[dk][s]["mean_gate"] for s in SEEDS_10])), 4),
            "mean_kernel_weights": {k: round(float(np.mean([by_dk[dk][s]["mean_weights"][k] for s in SEEDS_10])), 3) for k in by_dk[dk][42]["mean_weights"]},
        }
        inhouse_10s[dk] = dk_sum
        print(f"  [10-Seed {dk:22s}] Raw={dk_sum['Raw_SVM']['scan_mean']:.2f}% | V_inv={dk_sum['V_inv_Only']['scan_mean']:.2f}% | "
              f"ISG-MKF={dk_sum['ISG_MKF']['scan_mean']:.2f}±{dk_sum['ISG_MKF']['scan_sd']:.2f}% (Pel={dk_sum['ISG_MKF']['pellet_mean']:.2f}%, "
              f"gate={dk_sum['stats']['mean_clean_gate']:.4f}, f_hi={dk_sum['stats']['mean_f_hi']:.3f})")

    inhouse_10s["cross_matrix_avg"] = {
        mnm: {
            "scan_mean": round(float(np.mean([inhouse_10s[dk][mnm]["scan_mean"] for dk in inhouse])), 2),
            "pellet_mean": round(float(np.mean([inhouse_10s[dk][mnm]["pellet_mean"] for dk in inhouse])), 2),
        }
        for mnm in ("Raw_SVM", "V_inv_Only", "MKF_Ungated", "ISG_MKF")
    }
    print("  [In-House 10-Seed Avg] ISG-MKF:", inhouse_10s["cross_matrix_avg"]["ISG_MKF"])

    # RDG 4-Fold LOSO
    rdg_sp = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(rdg["ra"], rdg["y"], rdg["g"]))
    rdg_list = Parallel(n_jobs=4, prefer="processes")(delayed(_rdg_v4_worker)(rdg, fi, tr, te, SEED) for fi, (tr, te) in enumerate(rdg_sp, 1))
    oof_rdg_mkf, oof_rdg_ind, oof_rdg_inv = np.empty_like(rdg["y"]), np.empty_like(rdg["y"]), np.empty_like(rdg["y"])
    rdg_cw, rdg_g = {}, []
    for fi, tr, te, pr, cw in rdg_list:
        oof_rdg_mkf[te] = pr["preds_mkf"]
        oof_rdg_ind[te] = pr["preds_ind_obj"]
        oof_rdg_inv[te] = pr["preds_inv"]
        rdg_g.append(float(np.mean(pr["g_ind"])))
        for k, v in cw.items():
            rdg_cw[k] = rdg_cw.get(k, 0.0) + float(v) / 4.0
    st_r_ind, rc, rtot, _ = compute_pellet_vote(rdg["y"], oof_rdg_ind, rdg["g"])
    st_r_mkf, _, _, _ = compute_pellet_vote(rdg["y"], oof_rdg_mkf, rdg["g"])

    # Luo 2026 State Shifts (pre -> pst, pre -> rdry)
    pre_m = luo["state"] == "pre"
    in_sp_l = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(luo["views"]["V_inv"][pre_m], luo["y"][pre_m], luo["g"][pre_m]))
    sys_luo = InductiveShiftGatedMKF(seed=SEED, fast_mode=False).fit(
        {k: v[pre_m] for k, v in luo["views"].items()}, luo["y"][pre_m], g_tr=luo["g"][pre_m], inner_splits=in_sp_l
    )
    sc_rl = StandardScaler().fit(luo["views"]["V_amp"][pre_m])
    clf_rl = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sc_rl.transform(luo["views"]["V_amp"][pre_m]), luo["y"][pre_m])
    luo_res = {}
    for st_t in ("pst", "rdry"):
        tm = luo["state"] == st_t
        pr_l = sys_luo.predict({k: v[tm] for k, v in luo["views"].items()}, g_te=luo["g"][tm])
        m_v, mc, mtot, _ = compute_pellet_vote(luo["y"][tm], pr_l["preds_ind_obj"], luo["g"][tm])
        raw_p = clf_rl.predict(sc_rl.transform(luo["views"]["V_amp"][tm]))
        luo_res[f"pre_to_{st_t}"] = {
            "Raw_SVM_scan": round(float(accuracy_score(luo["y"][tm], raw_p) * 100.0), 2),
            "MKF_Ungated_scan": round(float(accuracy_score(luo["y"][tm], pr_l["preds_mkf"]) * 100.0), 2),
            "V_inv_scan": round(float(accuracy_score(luo["y"][tm], pr_l["preds_inv"]) * 100.0), 2),
            "ISG_MKF_scan": round(float(accuracy_score(luo["y"][tm], pr_l["preds_ind_obj"]) * 100.0), 2),
            "ISG_MKF_mount": round(float(m_v), 2),
            "ratio": f"{mc}/{mtot}",
            "mean_gate": round(float(np.mean(pr_l["g_ind"])), 4),
        }

    # Mendeley 2026 (Official 6 tablet-disjoint folds)
    m26_sp = [(m26["fold_id"] != fidx, m26["fold_id"] == fidx) for fidx in range(1, 7)]
    oof_m_raw, oof_m_inv, oof_m_ind = np.empty_like(m26["y"]), np.empty_like(m26["y"]), np.empty_like(m26["y"])
    X_m_raw = np.hstack([m26["ra"], m26["rr"]])
    for fidx, (tr, te) in enumerate(m26_sp, 1):
        sc_m = StandardScaler().fit(X_m_raw[tr])
        oof_m_raw[te] = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sc_m.transform(X_m_raw[tr]), m26["y"][tr]).predict(sc_m.transform(X_m_raw[te]))
        _, pr_m, _ = fit_predict_v4_fold(m26, tr, te, seed=SEED + fidx, fast_mode=False)
        oof_m_inv[te] = pr_m["preds_inv"]
        oof_m_ind[te] = pr_m["preds_ind_obj"]

    public_res = {
        "RDG_KidneyStones": {
            "Raw_pixel": round(float(accuracy_score(rdg["y"], np.empty_like(rdg["y"]))), 2),
            "V_inv_pixel": round(float(accuracy_score(rdg["y"], oof_rdg_inv) * 100.0), 2),
            "MKF_Ungated_pixel": round(float(accuracy_score(rdg["y"], oof_rdg_mkf) * 100.0), 2),
            "ISG_MKF_pixel": round(float(accuracy_score(rdg["y"], oof_rdg_ind) * 100.0), 2),
            "ISG_MKF_stone": round(float(st_r_ind), 2),
            "ratio": f"{rc}/{rtot}",
            "mean_gate": round(float(np.mean(rdg_g)), 4),
            "mean_weights": {k: round(v, 3) for k, v in rdg_cw.items()},
        },
        "Zenodo_Luo2026": luo_res,
        "Mendeley_2026": {
            "Raw_scan": round(float(accuracy_score(m26["y"], oof_m_raw) * 100.0), 2),
            "Raw_tablet": round(float(compute_pellet_vote(m26["y"], oof_m_raw, m26["g"])[0]), 2),
            "V_inv_scan": round(float(accuracy_score(m26["y"], oof_m_inv) * 100.0), 2),
            "ISG_MKF_scan": round(float(accuracy_score(m26["y"], oof_m_ind) * 100.0), 2),
            "ISG_MKF_tablet": round(float(compute_pellet_vote(m26["y"], oof_m_ind, m26["g"])[0]), 2),
        },
    }
    # Fill exact Raw RDG pixel accuracy
    oof_r_raw = np.empty_like(rdg["y"])
    Xr_raw = np.hstack([rdg["ra"], rdg["rr"]])
    for tr, te in rdg_sp:
        sc_rr = StandardScaler().fit(Xr_raw[tr])
        oof_r_raw[te] = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sc_rr.transform(Xr_raw[tr]), rdg["y"][tr]).predict(sc_rr.transform(Xr_raw[te]))
    public_res["RDG_KidneyStones"]["Raw_pixel"] = round(float(accuracy_score(rdg["y"], oof_r_raw) * 100.0), 2)
    public_res["RDG_KidneyStones"]["Raw_stone"] = round(float(compute_pellet_vote(rdg["y"], oof_r_raw, rdg["g"])[0]), 2)
    print("  [Public Cohorts V4]", public_res["RDG_KidneyStones"], public_res["Zenodo_Luo2026"], public_res["Mendeley_2026"])

    # Clean 4-step ablation (Seed 42 / LOSO)
    def run_sv(X, y, g, splits):
        oof = np.empty_like(y)
        for tr, te in splits:
            sc = StandardScaler().fit(X[tr])
            oof[te] = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
        return round(float(accuracy_score(y, oof) * 100.0), 2), round(float(compute_pellet_vote(y, oof, g)[0]), 2)

    ablation_4 = {}
    for dk, cd in inhouse.items():
        sp5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(cd["ra"], cd["y"], cd["g"]))
        s1 = run_sv(np.hstack([cd["ra"], cd["rr"]]), cd["y"], cd["g"], sp5)
        s2 = run_sv(np.hstack([cd["views"]["V_amp"], cd["views"]["V_inv"]]), cd["y"], cd["g"], sp5)
        # Step 3: +V_diel + BandPrune concat
        oof3 = np.empty_like(cd["y"])
        for fi, (tr, te) in enumerate(sp5, 1):
            in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED + fi).split(cd["ra"][tr], cd["y"][tr], cd["g"][tr]))
            bf, ba = 1.04, -1.0
            for fh in (1.04, 0.85, 0.78):
                fm = cd["freq"] <= fh + 1e-4
                vb = build_v4_physics_views(cd["ra"][:, fm], cd["rr"][:, fm], cd["freq"][fm], sg_w=17)
                Xc = np.hstack([vb[k] / np.sqrt(vb[k].shape[1]) for k in sorted(vb.keys())])
                oi = np.empty_like(cd["y"][tr])
                for itr, iva in in_sp:
                    sci = StandardScaler().fit(Xc[tr][itr])
                    oi[iva] = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sci.transform(Xc[tr][itr]), cd["y"][tr][itr]).predict(sci.transform(Xc[tr][iva]))
                a = accuracy_score(cd["y"][tr], oi)
                if a > ba:
                    ba, bf = a, fh
            fm = cd["freq"] <= bf + 1e-4
            vb = build_v4_physics_views(cd["ra"][:, fm], cd["rr"][:, fm], cd["freq"][fm], sg_w=17)
            Xc = np.hstack([vb[k] / np.sqrt(vb[k].shape[1]) for k in sorted(vb.keys())])
            sc3 = StandardScaler().fit(Xc[tr])
            oof3[te] = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sc3.transform(Xc[tr]), cd["y"][tr]).predict(sc3.transform(Xc[te]))
        s3 = (round(float(accuracy_score(cd["y"], oof3) * 100.0), 2), round(float(compute_pellet_vote(cd["y"], oof3, cd["g"])[0]), 2))
        s4 = (by_dk[dk][SEED]["ISG_MKF"]["scan"], by_dk[dk][SEED]["ISG_MKF"]["pellet"])
        ablation_4[dk] = {"1_Raw": s1, "2_plus_Vinv": s2, "3_plus_Vdiel_Prune": s3, "4_ISG_MKF": s4}
    ablation_4["RDG_KidneyStones"] = {
        "1_Raw": (public_res["RDG_KidneyStones"]["Raw_pixel"], public_res["RDG_KidneyStones"]["Raw_stone"]),
        "2_plus_Vinv": run_sv(np.hstack([rdg["views"]["V_amp"], rdg["views"]["V_inv"]]), rdg["y"], rdg["g"], rdg_sp),
        "3_plus_Vdiel": run_sv(np.hstack([rdg["views"][k] / np.sqrt(rdg["views"][k].shape[1]) for k in sorted(rdg["views"].keys())]), rdg["y"], rdg["g"], rdg_sp),
        "4_ISG_MKF": (public_res["RDG_KidneyStones"]["ISG_MKF_pixel"], public_res["RDG_KidneyStones"]["ISG_MKF_stone"]),
    }

    # OOF-SNR + 100-Iteration Group Y-Scrambling (zero Cover-Hart ceiling claims)
    oof_snr = {}
    for nm, pd_c in [("Astragali_Radix", inhouse["Astragali_Radix"]), ("Ziziphi_Spinosae_Semen", inhouse["Ziziphi_Spinosae_Semen"]),
                     ("Gastrodia_elata", inhouse["Gastrodia_elata"]), ("RDG_KidneyStones", rdg), ("Zenodo_Luo2026", luo), ("Mendeley_2026", m26)]:
        Xc = np.hstack([pd_c["views"][k] / np.sqrt(pd_c["views"][k].shape[1]) for k in sorted(pd_c["views"].keys())])
        oof_snr[nm] = compute_oof_snr(Xc, pd_c["y"], pd_c["g"], seed=SEED)

    yscram = {}
    for dk, cd in inhouse.items():
        Xc = np.hstack([cd["views"][k] / np.sqrt(cd["views"][k].shape[1]) for k in sorted(cd["views"].keys())])
        Xn = StandardScaler().fit_transform(Xc)
        ug, g_idx = np.unique(cd["g"], return_inverse=True)
        y_grp_o = np.array([cd["y"][cd["g"] == u][0] for u in ug])
        sp5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xn, cd["y"], cd["g"]))
        null_arr = np.array(Parallel(n_jobs=N_JOBS, prefer="processes")(delayed(_yscramble_worker)(Xn, y_grp_o, g_idx, sp5, 1000 + it) for it in range(100)))
        obs = inhouse_10s[dk]["ISG_MKF"]["scan_mean"]
        yscram[dk] = {"observed": obs, "null_mean": round(float(null_arr.mean()), 2), "null_sd": round(float(null_arr.std()), 2), "null_max": round(float(null_arr.max()), 2), "p_value": round((float(np.sum(null_arr >= obs)) + 1.0) / 101.0, 4)}
        plot_data[f"yscram_{dk}"] = null_arr

    summary["suite1_main_benchmark_and_yscramble"] = {
        "inhouse_10seed": inhouse_10s,
        "public_cohorts": public_res,
        "ablation_4step": ablation_4,
        "oof_fisher_snr": oof_snr,
        "group_y_scrambling_100": yscram,
    }

    # --------------------------------------------------------------------------
    # SUITE 2: Inductive Gate (±30% FFT + batch_size=1 + Mixed-Batch Contamination)
    # --------------------------------------------------------------------------
    print("\n[SUITE 2] Inductive Gate: ±30% Raw-TD FFT, batch_size=1 & Mixed-Batch Contamination...")
    d_grid = [1.05, 1.20, 1.35, 1.50, 1.65, 1.80, 1.95]
    fft_res, mixed_res, bs1_res = {}, {}, {}
    rng_mix = np.random.default_rng(SEED)

    for dk, cd in inhouse.items():
        y, g = cd["y"], cd["g"]
        sp5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(cd["ra"], y, g))
        fitted = []
        for fi, (tr, te) in enumerate(sp5, 1):
            in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED + fi).split(cd["ra"][tr], y[tr], g[tr]))
            fitted.append((te, InductiveShiftGatedMKF(seed=SEED, fast_mode=True).fit({k: v[tr] for k, v in cd["views"].items()}, y[tr], g_tr=g[tr], inner_splits=in_sp)))

        # Invert raw TD across 1.05..1.95 mm once
        re_views = {}
        for d_mm in d_grid:
            ra_re, rr_re = invert_raw_td_batch(cd["t_ps"], cd["E_ref"], cd["E_sam"], cd["freq"], d_mm=d_mm, windowed=False)
            re_views[f"{d_mm:.2f}"] = build_v4_physics_views(ra_re, rr_re, cd["freq"], sg_w=19)

        dk_fft = {}
        for d_str, vr in re_views.items():
            o_u, o_b, o_i, o_s1 = np.empty_like(y), np.empty_like(y), np.empty_like(y), np.empty_like(y)
            gi_l, gs1_l, gb_l = [], [], []
            for te, mod in fitted:
                pr = mod.predict({k: v[te] for k, v in vr.items()}, g_te=g[te])
                o_u[te] = pr["preds_mkf"]
                o_b[te] = pr["preds_batch_legacy"]
                o_i[te] = pr["preds_ind_obj"]
                o_s1[te] = pr["preds_ind_scan1"]
                gi_l.append(float(np.mean(pr["g_ind"])))
                gs1_l.append(float(np.mean(pr["g_scan1"])))
                gb_l.append(pr["g_batch_scalar"])
            dk_fft[d_str] = {
                "ungated_scan": round(float(accuracy_score(y, o_u) * 100.0), 2),
                "batch_gate_scan": round(float(accuracy_score(y, o_b) * 100.0), 2),
                "ind_obj_scan": round(float(accuracy_score(y, o_i) * 100.0), 2),
                "ind_scan1_bs1": round(float(accuracy_score(y, o_s1) * 100.0), 2),
                "ind_obj_pellet": round(float(compute_pellet_vote(y, o_i, g)[0]), 2),
                "g_ind": round(float(np.mean(gi_l)), 4),
                "g_scan1": round(float(np.mean(gs1_l)), 4),
                "g_batch": round(float(np.mean(gb_l)), 4),
            }
        fft_res[dk] = dk_fft
        bs1_res[dk] = {k: {"scan1_bs1": dk_fft[k]["ind_scan1_bs1"], "g_scan1": dk_fft[k]["g_scan1"]} for k in ("1.20", "1.50", "1.80")}
        plot_data[f"fft_{dk}_u"] = np.array([dk_fft[f"{d:.2f}"]["ungated_scan"] for d in d_grid])
        plot_data[f"fft_{dk}_i"] = np.array([dk_fft[f"{d:.2f}"]["ind_obj_scan"] for d in d_grid])
        plot_data[f"fft_{dk}_s1"] = np.array([dk_fft[f"{d:.2f}"]["ind_scan1_bs1"] for d in d_grid])
        plot_data[f"fft_{dk}_gi"] = np.array([dk_fft[f"{d:.2f}"]["g_ind"] for d in d_grid])

        # 2B. Mixed-Batch Contamination Stress Test (5%, 10%, 20%, 50%, 100% abnormal 1.20/1.80mm pellets)
        mix_ratios = [0.0, 0.05, 0.10, 0.20, 0.50, 1.0]
        dk_mix = {}
        v_clean = cd["views"]
        v_abn_120 = re_views["1.20"]
        v_abn_180 = re_views["1.80"]
        for ratio in mix_ratios:
            acc_u_all, acc_b_all, acc_i_all = [], [], []
            acc_u_abn, acc_b_abn, acc_i_abn = [], [], []
            acc_b_cln, acc_i_cln = [], []
            gi_abn, gi_cln, gb_vals = [], [], []
            for abn_v in (v_abn_120, v_abn_180):
                for rep in range(5):
                    for te, mod in fitted:
                        ug_te = np.unique(g[te])
                        n_abn_g = int(round(ratio * len(ug_te))) if ratio not in (0.0, 1.0) else (0 if ratio == 0.0 else len(ug_te))
                        if ratio > 0.0 and n_abn_g == 0:
                            n_abn_g = 1
                        abn_g_set = set(rng_mix.choice(ug_te, size=n_abn_g, replace=False)) if n_abn_g > 0 else set()
                        is_abn = np.array([gv in abn_g_set for gv in g[te]])
                        v_mix = {}
                        for vk in v_clean:
                            arr = v_clean[vk][te].copy()
                            if np.any(is_abn):
                                arr[is_abn] = abn_v[vk][te][is_abn]
                            v_mix[vk] = arr
                        pr = mod.predict(v_mix, g_te=g[te])
                        yt = y[te]
                        acc_u_all.append(accuracy_score(yt, pr["preds_mkf"]) * 100.0)
                        acc_b_all.append(accuracy_score(yt, pr["preds_batch_legacy"]) * 100.0)
                        acc_i_all.append(accuracy_score(yt, pr["preds_ind_obj"]) * 100.0)
                        gb_vals.append(pr["g_batch_scalar"])
                        if np.any(is_abn):
                            acc_u_abn.append(accuracy_score(yt[is_abn], pr["preds_mkf"][is_abn]) * 100.0)
                            acc_b_abn.append(accuracy_score(yt[is_abn], pr["preds_batch_legacy"][is_abn]) * 100.0)
                            acc_i_abn.append(accuracy_score(yt[is_abn], pr["preds_ind_obj"][is_abn]) * 100.0)
                            gi_abn.append(float(np.mean(pr["g_ind"][is_abn])))
                        if np.any(~is_abn):
                            acc_b_cln.append(accuracy_score(yt[~is_abn], pr["preds_batch_legacy"][~is_abn]) * 100.0)
                            acc_i_cln.append(accuracy_score(yt[~is_abn], pr["preds_ind_obj"][~is_abn]) * 100.0)
                            gi_cln.append(float(np.mean(pr["g_ind"][~is_abn])))
            dk_mix[f"{int(round(ratio*100))}pct"] = {
                "overall_ungated": round(float(np.mean(acc_u_all)), 2),
                "overall_batch_gate": round(float(np.mean(acc_b_all)), 2),
                "overall_ind_gate": round(float(np.mean(acc_i_all)), 2),
                "abn_ungated": round(float(np.mean(acc_u_abn)), 2) if acc_u_abn else None,
                "abn_batch_gate": round(float(np.mean(acc_b_abn)), 2) if acc_b_abn else None,
                "abn_ind_gate": round(float(np.mean(acc_i_abn)), 2) if acc_i_abn else None,
                "cln_batch_gate": round(float(np.mean(acc_b_cln)), 2) if acc_b_cln else None,
                "cln_ind_gate": round(float(np.mean(acc_i_cln)), 2) if acc_i_cln else None,
                "g_batch_mean": round(float(np.mean(gb_vals)), 4),
                "g_ind_clean": round(float(np.mean(gi_cln)), 4) if gi_cln else None,
                "g_ind_abn": round(float(np.mean(gi_abn)), 4) if gi_abn else None,
            }
        mixed_res[dk] = dk_mix
        print(f"  [Mixed Contam {dk:22s}] 10% abn: BatchGate_abn={dk_mix['10pct']['abn_batch_gate']}% (g_b={dk_mix['10pct']['g_batch_mean']:.3f}) "
              f"vs IndGate_abn={dk_mix['10pct']['abn_ind_gate']}% (g_ind_abn={dk_mix['10pct']['g_ind_abn']:.3f}, g_cln={dk_mix['10pct']['g_ind_clean']:.3f})")

    plot_data["fft_d_grid"] = np.array(d_grid)
    summary["suite2_fft_and_mixed_contamination"] = {
        "fft_30pct_curve": fft_res,
        "batch_size_1_single_scan_check": bs1_res,
        "mixed_batch_contamination": mixed_res,
    }

    # --------------------------------------------------------------------------
    # SUITE 3: Within-Lab LOO-Class OOD (21 classes) + Per-Object OOD-Filtered JS-TTA
    # --------------------------------------------------------------------------
    print("\n[SUITE 3] Within-Lab Zero-Confounding OOD (21 classes) & Contaminated JS-TTA...")
    ood_labs = {}
    for dk, cd in inhouse.items():
        X_tf = extract_views(cd["ra"], cd["rr"])["Strictly_TF_Fusion"]
        ood_labs[dk] = eval_within_lab_loo_ood(X_tf, cd["y"], cd["g"], dk)
        print(f"  [Within-Lab OOD {dk:22s}]", ood_labs[dk]["mean_AUROC"])
    ood_labs["RDG_KidneyStones"] = eval_within_lab_loo_ood(np.hstack([rdg["views"]["V_amp"], rdg["views"]["V_inv"]]), rdg["y"], rdg["g"], "RDG_KidneyStones")
    ood_labs["Zenodo_Luo2026"] = eval_within_lab_loo_ood(luo["views"]["V_inv"], luo["y"], luo["g"], "Zenodo_Luo2026")
    print("  [Within-Lab OOD RDG / Luo]", ood_labs["RDG_KidneyStones"]["mean_AUROC"], ood_labs["Zenodo_Luo2026"]["mean_AUROC"])

    # 3B. Same-session Mixed-Contamination OOD-Filtered James-Stein TTA (0%, 10%, 20% OOD injected)
    # Use directional Thin->Thick and Thick->Thin shifts + strictly OUT-OF-FOLD PCA-Q calibration
    tta_contam = {}
    rng_tta = np.random.default_rng(SEED + 7)
    for dk, cd in inhouse.items():
        X_tf = extract_views(cd["ra"], cd["rr"])["Strictly_TF_Fusion"]
        y, g, dt_p = cd["y"], cd["g"], cd["dt_p"]
        classes = np.unique(y)
        dk_t = {}
        for ood_pct in (0, 10, 20):
            m_frz, m_full, m_bmed, m_indf, ood_rej_ind, ood_rej_bmed, id_pass_rate = [], [], [], [], [], [], []
            for ood_cls in classes:
                id_classes = [c for c in classes if c != ood_cls]
                for dir_mode in ("thin_to_thick", "thick_to_thin"):
                    tr_m = np.zeros(len(y), dtype=bool)
                    te_id_m = np.zeros(len(y), dtype=bool)
                    for c in id_classes:
                        cgs = sorted([gi for gi in np.unique(g[y == c])], key=lambda gi: float(np.mean(dt_p[g == gi])))
                        ntr = max(2, int(round(0.6 * len(cgs))))
                        tr_s = set(cgs[:ntr]) if dir_mode == "thin_to_thick" else set(cgs[-ntr:])
                        te_s = set(cgs) - tr_s
                        for i in range(len(y)):
                            if g[i] in tr_s:
                                tr_m[i] = True
                            elif g[i] in te_s:
                                te_id_m[i] = True
                    ood_gs = np.unique(g[y == ood_cls])
                    id_te_gs = np.unique(g[te_id_m])
                    n_inj = int(round((ood_pct / 100.0) * len(id_te_gs)))
                    if ood_pct > 0 and n_inj == 0:
                        n_inj = 1
                    inj_gs = set(rng_tta.choice(ood_gs, size=min(n_inj, len(ood_gs)), replace=False)) if n_inj > 0 else set()
                    inj_m = np.array([gi in inj_gs for gi in g])
                    comb_m = te_id_m | inj_m

                    sc = StandardScaler().fit(X_tf[tr_m])
                    Xtr_s = sc.transform(X_tf[tr_m])
                    Xcb_s = sc.transform(X_tf[comb_m])
                    g_tr_id = g[tr_m]
                    y_tr_id = y[tr_m]
                    g_cb = g[comb_m]
                    y_cb = y[comb_m]
                    is_id_cb = te_id_m[comb_m]

                    # Strictly OUT-OF-FOLD PCA-Q calibration inside training ID groups (zero in-sample optimism)
                    in_sp_q = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(Xtr_s, y_tr_id, g_tr_id))
                    q_oof_objs = []
                    for qi_tr, qi_va in in_sp_q:
                        sci_q = StandardScaler().fit(X_tf[tr_m][qi_tr])
                        Xqi_tr, Xqi_va = sci_q.transform(X_tf[tr_m][qi_tr]), sci_q.transform(X_tf[tr_m][qi_va])
                        pqi = PCA(n_components=min(0.95, min(Xqi_tr.shape[0] - 2, Xqi_tr.shape[1] - 1)), random_state=SEED).fit(Xqi_tr)
                        q_in = np.sum((Xqi_tr - pqi.inverse_transform(pqi.transform(Xqi_tr))) ** 2, axis=1)
                        q95_i = max(float(np.quantile(q_in, 0.95)), 1e-12)
                        q_va = np.sum((Xqi_va - pqi.inverse_transform(pqi.transform(Xqi_va))) ** 2, axis=1) / q95_i
                        for gv in np.unique(g_tr_id[qi_va]):
                            q_oof_objs.append(float(np.mean(q_va[g_tr_id[qi_va] == gv])))
                    tau_oof = max(1.5, float(np.quantile(q_oof_objs, 0.98)) * 1.15)

                    pca_q = PCA(n_components=min(0.95, min(Xtr_s.shape[0] - 2, Xtr_s.shape[1] - 1)), random_state=SEED).fit(Xtr_s)
                    q_tr = np.sum((Xtr_s - pca_q.inverse_transform(pca_q.transform(Xtr_s))) ** 2, axis=1)
                    q95 = max(float(np.quantile(q_tr, 0.95)), 1e-12)
                    q_cb_scan = np.sum((Xcb_s - pca_q.inverse_transform(pca_q.transform(Xcb_s))) ** 2, axis=1) / q95
                    q_cb_obj = np.zeros(len(Xcb_s))
                    for gi in np.unique(g_cb):
                        m = g_cb == gi
                        q_cb_obj[m] = float(np.mean(q_cb_scan[m]))

                    def fit_pred_tta(X_ad_id):
                        st_r = compute_unsupervised_repeatability(Xtr_s, g_tr_id)
                        idx = np.sort(np.argsort(st_r)[::-1][:max(10, int(0.40 * Xtr_s.shape[1]))])
                        w = (st_r[idx] / (np.max(st_r[idx]) + 1e-12)) ** 0.5
                        Xp_tr, Xp_te = Xtr_s[:, idx] * w, X_ad_id[:, idx] * w
                        npc = min(150, Xp_tr.shape[0] - 2, Xp_tr.shape[1])
                        pl = PCA(n_components=npc, random_state=SEED).fit(Xp_tr) if Xp_tr.shape[1] > 180 else None
                        Xl_tr = pl.transform(Xp_tr) if pl else Xp_tr
                        Xl_te = pl.transform(Xp_te) if pl else Xp_te
                        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Xl_tr, y_tr_id)
                        zsc = StandardScaler().fit(lda.transform(Xl_tr))
                        Ft = np.hstack([Xp_tr, 1.5 * zsc.transform(lda.transform(Xl_tr))])
                        Fe = np.hstack([Xp_te, 1.5 * zsc.transform(lda.transform(Xl_te))])
                        return SVC(kernel="rbf", C=10.0, gamma="scale", random_state=SEED).fit(Ft, y_tr_id).predict(Fe)

                    p_frz = fit_pred_tta(Xcb_s[is_id_cb])
                    dmu_full = Xcb_s.mean(axis=0, keepdims=True)
                    p_full = fit_pred_tta((Xcb_s - dmu_full)[is_id_cb])

                    pass_bmed = float(np.median(q_cb_obj)) <= tau_oof
                    if pass_bmed:
                        gam_bm = max(0.0, 1.0 - (Xtr_s.shape[1] / max(1, len(Xcb_s))) / (float(np.sum(dmu_full ** 2)) + 1e-12))
                        p_bmed = fit_pred_tta((Xcb_s - gam_bm * dmu_full)[is_id_cb])
                    else:
                        p_bmed = p_frz
                    if np.any(~is_id_cb):
                        ood_rej_bmed.append(0.0 if pass_bmed else 100.0)

                    pass_obj_m = q_cb_obj <= tau_oof
                    id_pass_rate.append(float(np.mean(pass_obj_m[is_id_cb]) * 100.0))
                    if np.sum(pass_obj_m) >= 5:
                        dmu_clean = Xcb_s[pass_obj_m].mean(axis=0, keepdims=True)
                        gam_cl = max(0.0, 1.0 - (Xtr_s.shape[1] / max(1, int(np.sum(pass_obj_m)))) / (float(np.sum(dmu_clean ** 2)) + 1e-12))
                    else:
                        dmu_clean, gam_cl = np.zeros((1, Xtr_s.shape[1])), 0.0
                    p_indf = fit_pred_tta((Xcb_s - gam_cl * dmu_clean)[is_id_cb])
                    if np.any(~is_id_cb):
                        ood_rej_ind.append(float(np.mean(~pass_obj_m[~is_id_cb]) * 100.0))

                    m_frz.append(accuracy_score(y_cb[is_id_cb], p_frz) * 100.0)
                    m_full.append(accuracy_score(y_cb[is_id_cb], p_full) * 100.0)
                    m_bmed.append(accuracy_score(y_cb[is_id_cb], p_bmed) * 100.0)
                    m_indf.append(accuracy_score(y_cb[is_id_cb], p_indf) * 100.0)

            dk_t[f"ood_{ood_pct}pct"] = {
                "ID_Frozen": round(float(np.mean(m_frz)), 2),
                "ID_Naive_Full_TTA": round(float(np.mean(m_full)), 2),
                "ID_BatchMedian_TTA": round(float(np.mean(m_bmed)), 2),
                "ID_PerObj_Filtered_JSTTA": round(float(np.mean(m_indf)), 2),
                "ID_Pass_Rate_pct": round(float(np.mean(id_pass_rate)), 1),
                "OOD_Reject_BatchMed_pct": round(float(np.mean(ood_rej_bmed)), 1) if ood_rej_bmed else None,
                "OOD_Reject_PerObj_pct": round(float(np.mean(ood_rej_ind)), 1) if ood_rej_ind else None,
            }
        tta_contam[dk] = dk_t
        print(f"  [TTA Contam {dk:22s}] 20% OOD: Naive={dk_t['ood_20pct']['ID_Naive_Full_TTA']:.2f}% | BatchMed_Rej={dk_t['ood_20pct']['OOD_Reject_BatchMed_pct']}% | "
              f"PerObj_JSTTA={dk_t['ood_20pct']['ID_PerObj_Filtered_JSTTA']:.2f}% (OOD_Rej={dk_t['ood_20pct']['OOD_Reject_PerObj_pct']}%)")

    summary["suite3_within_lab_ood_and_filtered_tta"] = {
        "within_lab_loo_ood_21_classes": ood_labs,
        "contaminated_id_ood_js_tta": tta_contam,
    }

    # --------------------------------------------------------------------------
    # SUITE 4: Multi-Alpha Group-CV+ Conformal Across All 6 Cohorts
    # --------------------------------------------------------------------------
    print("\n[SUITE 4] Multi-Alpha Group-CV+ Conformal Calibration (alpha=0.05..0.20)...")
    alphas = (0.05, 0.10, 0.15, 0.20)
    conf_jobs = [
        ("Astragali_Radix", extract_views(inhouse["Astragali_Radix"]["ra"], inhouse["Astragali_Radix"]["rr"])["Strictly_TF_Fusion"], inhouse["Astragali_Radix"]["y"], inhouse["Astragali_Radix"]["g"], 5),
        ("Ziziphi_Spinosae_Semen", extract_views(inhouse["Ziziphi_Spinosae_Semen"]["ra"], inhouse["Ziziphi_Spinosae_Semen"]["rr"])["Strictly_TF_Fusion"], inhouse["Ziziphi_Spinosae_Semen"]["y"], inhouse["Ziziphi_Spinosae_Semen"]["g"], 5),
        ("Gastrodia_elata", extract_views(inhouse["Gastrodia_elata"]["ra"], inhouse["Gastrodia_elata"]["rr"])["Strictly_TF_Fusion"], inhouse["Gastrodia_elata"]["y"], inhouse["Gastrodia_elata"]["g"], 5),
        ("RDG_KidneyStones", np.hstack([rdg["views"]["V_amp"], rdg["views"]["V_inv"][:, :rdg["ra"].shape[1]*2]]), rdg["y"], rdg["g"], 4),
        ("Zenodo_Luo2026_Polymers", luo["views"]["V_inv"], luo["y"], luo["g"], 5),
        ("Mendeley_2026_Ginseng", m26["views"]["V_amp"], m26["y"], m26["g"], 6),
    ]
    conf_res = Parallel(n_jobs=6, prefer="processes")(delayed(_conformal_worker)(*cj, alphas, SEED) for cj in conf_jobs)
    for nm, cr in conf_res:
        summary["suite4_group_cv_plus_conformal"][nm] = cr
        print(f"  [Conformal {nm:22s}] a=0.10: Naive={cr['alpha_0.10']['naive_scan_cov']:.1f}% | GrpSplit={cr['alpha_0.10']['group_split_cov']:.1f}% | "
              f"GroupCV+={cr['alpha_0.10']['group_cv_plus_cov']:.1f}% (size={cr['alpha_0.10']['group_cv_plus_size']:.2f}, singAcc={cr['alpha_0.10']['singleton_acc_pct']}%)")

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT_V4_DIR / "V4_Master_Summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(OUT_V4_DIR / "V4_Plot_Data.npz", **plot_data)
    print(f"\n[DONE in {summary['elapsed_sec']:.1f}s] Saved V4_Master_Summary.json & V4_Plot_Data.npz -> {OUT_V4_DIR}")


if __name__ == "__main__":
    main()
