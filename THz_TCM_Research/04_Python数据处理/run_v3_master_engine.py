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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, _cov
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances, manhattan_distances
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
print = functools.partial(print, flush=True)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUT_PILOT_DIR = PROJECT_DIR / "05_实验结果" / "V3_Pilot"
OUT_MASTER_DIR = PROJECT_DIR / "05_实验结果" / "V3_Master"
OUT_MASTER_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
from run_chemolab_v2_master import (
    compute_pellet_vote,
    compute_unsupervised_repeatability,
    extract_views,
)
from run_chemolab_v23_p0_p1_p2 import invert_raw_td_batch
from run_v3_cross_domain_transfer_arena import EPOProjector, extract_cepstral_features
from run_v3_math_breakthrough_opt import (
    RAW_TD_CACHE_PATH,
    SEED,
    build_multiview_bank,
    eval_james_stein_tta,
    load_inhouse_with_td,
    load_luo2026,
    load_mendeley2026,
    load_rdg_stones,
)

N_JOBS = min(12, max(1, (os.cpu_count() or 4) - 2))
SEEDS_10 = [42, 100, 2026, 7, 13, 21, 77, 123, 314, 999]


# ==============================================================================
# 1. Unified THz-ShieldNet V3 (Dual-Metric MKF + 6-Expert Stacker + Obj + Gate)
# ==============================================================================
def build_v3_views(ra, rr, freq, td_feats=None, sg_w=19, keep_start=2, keep_end=28):
    views = build_multiview_bank(ra, rr, freq, td_feats=td_feats, sg_w=sg_w)
    views["V_cep"] = extract_cepstral_features(ra, rr, keep_start=keep_start, keep_end=keep_end)
    return views


def _candidate_weights_for_views(view_names):
    has_diel = "V_diel" in view_names
    has_td = "V_td" in view_names
    has_cep = "V_cep" in view_names
    cands = []
    if has_diel and has_td and has_cep:
        raw_cands = [
            {"V_inv": 0.40, "V_diel": 0.20, "V_amp": 0.20, "V_cep": 0.10, "V_td": 0.10},
            {"V_inv": 0.25, "V_diel": 0.25, "V_amp": 0.25, "V_cep": 0.15, "V_td": 0.10},
            {"V_inv": 0.50, "V_diel": 0.15, "V_amp": 0.15, "V_cep": 0.10, "V_td": 0.10},
            {"V_inv": 0.30, "V_diel": 0.20, "V_amp": 0.15, "V_cep": 0.20, "V_td": 0.15},
            {"V_inv": 0.35, "V_diel": 0.15, "V_amp": 0.30, "V_cep": 0.10, "V_td": 0.10},
            {"V_inv": 0.60, "V_diel": 0.10, "V_amp": 0.10, "V_cep": 0.10, "V_td": 0.10},
            {"V_inv": 0.20, "V_diel": 0.30, "V_amp": 0.30, "V_cep": 0.10, "V_td": 0.10},
            {"V_inv": 0.20, "V_diel": 0.10, "V_amp": 0.50, "V_cep": 0.10, "V_td": 0.10},
            {"V_inv": 0.70, "V_diel": 0.05, "V_amp": 0.05, "V_cep": 0.10, "V_td": 0.10},
            {"V_inv": 0.20, "V_diel": 0.20, "V_amp": 0.20, "V_cep": 0.20, "V_td": 0.20},
        ]
    elif has_diel and has_cep:
        raw_cands = [
            {"V_inv": 0.35, "V_diel": 0.25, "V_amp": 0.25, "V_cep": 0.15},
            {"V_inv": 0.25, "V_diel": 0.25, "V_amp": 0.20, "V_cep": 0.30},
            {"V_inv": 0.15, "V_diel": 0.20, "V_amp": 0.15, "V_cep": 0.50},
            {"V_inv": 0.15, "V_diel": 0.15, "V_amp": 0.60, "V_cep": 0.10},
            {"V_inv": 0.10, "V_diel": 0.10, "V_amp": 0.75, "V_cep": 0.05},
            {"V_inv": 0.05, "V_diel": 0.05, "V_amp": 0.85, "V_cep": 0.05},
            {"V_inv": 0.50, "V_diel": 0.20, "V_amp": 0.15, "V_cep": 0.15},
            {"V_inv": 0.70, "V_diel": 0.10, "V_amp": 0.05, "V_cep": 0.15},
            {"V_inv": 0.25, "V_diel": 0.35, "V_amp": 0.30, "V_cep": 0.10},
            {"V_inv": 0.25, "V_diel": 0.25, "V_amp": 0.25, "V_cep": 0.25},
        ]
    else:
        raw_cands = [
            {"V_inv": 0.55, "V_amp": 0.25, "V_cep": 0.20},
            {"V_inv": 0.35, "V_amp": 0.45, "V_cep": 0.20},
            {"V_inv": 0.70, "V_amp": 0.10, "V_cep": 0.20},
            {"V_inv": 0.20, "V_amp": 0.65, "V_cep": 0.15},
            {"V_inv": 0.45, "V_amp": 0.15, "V_cep": 0.40},
            {"V_inv": 0.80, "V_amp": 0.10, "V_cep": 0.10},
        ]
    for cw in raw_cands:
        sub = {k: cw[k] for k in view_names if k in cw}
        tot = sum(sub.values())
        cands.append({k: v / tot for k, v in sub.items()})
    return cands


class THzShieldNetV3:
    """
    Unified V3 System:
      - Dual-metric (RBF L2 + Laplacian L1) Multi-Kernel SVM across 5 physical/transferred views
      - 6-Expert Cross-Paradigm Stacker (MKF-Dual-SVM, EPO-SVM, Shrinkage-LDA-SVM, Calibrated-MLP, ExtraTrees, Cepstral-SVM)
      - Strictly calibrated Theorem-1 Deployment Amplitude Gate (tau_clean = max(0.45, 2.0 * max_inner_d_amp))
    """
    def __init__(self, eta=2.0, seed=42, fast_mode=False):
        self.eta = eta
        self.seed = seed
        self.fast_mode = fast_mode

    def _prep_views(self, views_tr, g_tr=None):
        scalers, weights, X_tr_norm = {}, {}, {}
        for vk, X in views_tr.items():
            sc = StandardScaler().fit(X)
            Xs = sc.transform(X)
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
        return scalers, weights, X_tr_norm

    def _transform_views(self, views_te, scalers, weights):
        out = {}
        for vk, X in views_te.items():
            Xs = scalers[vk].transform(X)
            w = weights[vk]
            out[vk] = (Xs * w) / np.sqrt(max(1.0, float(np.sum(w ** 2))))
        return out

    def _fit_6_experts(self, X_tr_norm, views_raw_tr, y_tr, g_tr, cfg, epo_r=2, inner_sp_for_mk=None):
        cw, beta, gam, C = cfg
        X_full = np.hstack([np.sqrt(cw[k]) * X_tr_norm[k] for k in self.view_names])
        D2 = {k: euclidean_distances(X_tr_norm[k], X_tr_norm[k], squared=True) for k in self.view_names}
        D1 = {k: manhattan_distances(X_tr_norm[k], X_tr_norm[k]) for k in self.view_names}
        M2 = sum(cw[k] * D2[k] for k in self.view_names)
        M1 = sum(cw[k] * D1[k] for k in self.view_names)
        med1 = max(1e-6, float(np.median(M1)))
        K_mk = (1.0 - beta) * np.exp(-gam * M2) + beta * np.exp(-(gam / med1) * M1)
        exp1_mk = SVC(kernel="precomputed", C=C, probability=True, random_state=self.seed).fit(K_mk, y_tr)

        # Expert 2: EPO + RBF-SVM
        epo = EPOProjector().fit(X_full, y_tr, g_tr, r=epo_r)
        exp2_epo = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=self.seed).fit(epo.transform(X_full), y_tr)

        # Orthonormal PCA subspace (<=128) for fast Shrinkage-LDA + MLP
        n_pc = min(128, X_full.shape[0] - 2, X_full.shape[1])
        pca_sub = PCA(n_components=n_pc, random_state=self.seed).fit(X_full)
        pca_sc = StandardScaler().fit(pca_sub.transform(X_full))
        P_tr = pca_sc.transform(pca_sub.transform(X_full))

        # Expert 3: Shrinkage-LDA + RBF-SVM
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(P_tr, y_tr)
        z_sc = StandardScaler().fit(lda.transform(P_tr))
        F_lda = np.hstack([X_full, 0.5 * z_sc.transform(lda.transform(P_tr))])
        exp3_lda = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=self.seed).fit(F_lda, y_tr)

        # Expert 4: Calibrated MLP on PCA subspace
        exp4_mlp = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=2.0, max_iter=350, random_state=self.seed).fit(P_tr, y_tr)

        # Expert 5: ExtraTrees
        exp5_et = ExtraTreesClassifier(n_estimators=300, random_state=self.seed, n_jobs=1).fit(X_full, y_tr)

        # Expert 6: Cepstral-Specialist Dual-Metric SVM (or Amp-Specialist if no V_cep)
        cep_key = "V_cep" if "V_cep" in self.view_names else "V_inv"
        Xc = X_tr_norm[cep_key]
        Dc2 = euclidean_distances(Xc, Xc, squared=True)
        Dc1 = manhattan_distances(Xc, Xc)
        medc1 = max(1e-6, float(np.median(Dc1)))
        Kc = 0.5 * np.exp(-1.0 * Dc2) + 0.5 * np.exp(-(1.0 / medc1) * Dc1)
        exp6_cep = SVC(kernel="precomputed", C=10.0, probability=True, random_state=self.seed).fit(Kc, y_tr)

        return {
            "X_tr_norm": X_tr_norm,
            "med1": med1,
            "medc1": medc1,
            "cep_key": cep_key,
            "exp1_mk": exp1_mk,
            "epo": epo,
            "exp2_epo": exp2_epo,
            "pca_sub": pca_sub,
            "pca_sc": pca_sc,
            "lda": lda,
            "z_sc": z_sc,
            "exp3_lda": exp3_lda,
            "exp4_mlp": exp4_mlp,
            "exp5_et": exp5_et,
            "exp6_cep": exp6_cep,
        }

    def _predict_6_experts(self, pack, X_te_norm, cfg):
        cw, beta, gam, C = cfg
        X_full_te = np.hstack([np.sqrt(cw[k]) * X_te_norm[k] for k in self.view_names])
        D2_te = {k: euclidean_distances(X_te_norm[k], pack["X_tr_norm"][k], squared=True) for k in self.view_names}
        D1_te = {k: manhattan_distances(X_te_norm[k], pack["X_tr_norm"][k]) for k in self.view_names}
        M2_te = sum(cw[k] * D2_te[k] for k in self.view_names)
        M1_te = sum(cw[k] * D1_te[k] for k in self.view_names)
        K_te = (1.0 - beta) * np.exp(-gam * M2_te) + beta * np.exp(-(gam / pack["med1"]) * M1_te)
        p1 = pack["exp1_mk"].predict_proba(K_te)
        p2 = pack["exp2_epo"].predict_proba(pack["epo"].transform(X_full_te))
        P_te = pack["pca_sc"].transform(pack["pca_sub"].transform(X_full_te))
        F_te = np.hstack([X_full_te, 0.5 * pack["z_sc"].transform(pack["lda"].transform(P_te))])
        p3 = pack["exp3_lda"].predict_proba(F_te)
        p4 = pack["exp4_mlp"].predict_proba(P_te)
        p5 = pack["exp5_et"].predict_proba(X_full_te)
        ck = pack["cep_key"]
        Dc2_te = euclidean_distances(X_te_norm[ck], pack["X_tr_norm"][ck], squared=True)
        Dc1_te = manhattan_distances(X_te_norm[ck], pack["X_tr_norm"][ck])
        Kc_te = 0.5 * np.exp(-1.0 * Dc2_te) + 0.5 * np.exp(-(1.0 / pack["medc1"]) * Dc1_te)
        p6 = pack["exp6_cep"].predict_proba(Kc_te)
        return [p1, p2, p3, p4, p5, p6]

    def fit(self, views_tr, y_tr, g_tr=None, inner_splits=None):
        self.view_names = sorted(views_tr.keys())
        self.classes_ = np.unique(y_tr)
        cands = _candidate_weights_for_views(self.view_names)

        betas = (0.0, 0.5) if self.fast_mode else (0.0, 0.35, 0.5, 0.75, 1.0)
        gammas = (0.5, 1.0) if self.fast_mode else (0.35, 0.7, 1.0, 1.5, 2.5)
        Cs = (10.0, 30.0) if self.fast_mode else (2.0, 10.0, 30.0, 60.0)
        epo_rs = (1, 3) if self.fast_mode else (1, 2, 3, 5)

        best_cfg = (cands[0], 0.35, 1.0, 10.0)
        best_epo_r = 2
        best_inv_C = 10.0
        best_stack_w = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        if inner_splits is not None and len(inner_splits) >= 2:
            inner_cache = []
            d_clean_vals = []
            for itr, iva in inner_splits:
                v_itr = {k: v[itr] for k, v in views_tr.items()}
                v_iva = {k: v[iva] for k, v in views_tr.items()}
                sc_i, w_i, Xtr_n = self._prep_views(v_itr, g_tr=g_tr[itr] if g_tr is not None else None)
                Xva_n = self._transform_views(v_iva, sc_i, w_i)
                D2_tr = {k: euclidean_distances(Xtr_n[k], Xtr_n[k], squared=True) for k in self.view_names}
                D2_va = {k: euclidean_distances(Xva_n[k], Xtr_n[k], squared=True) for k in self.view_names}
                D1_tr = {k: manhattan_distances(Xtr_n[k], Xtr_n[k]) for k in self.view_names}
                D1_va = {k: manhattan_distances(Xva_n[k], Xtr_n[k]) for k in self.view_names}
                inner_cache.append((itr, iva, Xtr_n, Xva_n, D2_tr, D2_va, D1_tr, D1_va, v_itr))
                amp_keys = [k for k in ("V_amp", "V_diel") if k in v_itr]
                d_val = np.mean([np.mean((sc_i[k].transform(v_iva[k]).mean(axis=0)) ** 2) for k in amp_keys]) if amp_keys else 0.0
                d_clean_vals.append(float(d_val))
            # Calibrated clean threshold eliminates small-group false gates (like RDG 16 stones)
            self.tau_clean = float(max(0.45, 2.0 * np.max(d_clean_vals)))

            best_score = (-1.0, 1e9)
            for cw in cands:
                # Pre-accumulate distance matrices for this cw once per fold
                m_cache = []
                for itr, iva, _, _, D2_tr, D2_va, D1_tr, D1_va, _ in inner_cache:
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
                            if acc > best_score[0] + 1e-9:
                                best_score = (acc, C)
                                best_cfg = (cw, beta, gam, C)

            # Tune Inv-only C
            best_inv_acc = -1.0
            for C in (2.0, 10.0, 30.0):
                oof_inv = np.empty_like(y_tr)
                for itr, iva, _, _, D2_tr, D2_va, _, _, _ in inner_cache:
                    Ktr = np.exp(-1.0 * D2_tr["V_inv"])
                    Kva = np.exp(-1.0 * D2_va["V_inv"])
                    oof_inv[iva] = SVC(kernel="precomputed", C=C, random_state=self.seed).fit(Ktr, y_tr[itr]).predict(Kva)
                acc = float(accuracy_score(y_tr, oof_inv))
                if acc > best_inv_acc:
                    best_inv_acc, best_inv_C = acc, C

            # Tune EPO rank r on concatenated selected view space
            cw_opt = best_cfg[0]
            best_epo_acc = -1.0
            for r_val in epo_rs:
                oof_ep = np.empty_like(y_tr)
                for itr, iva, Xtr_n, Xva_n, _, _, _, _, _ in inner_cache:
                    Xf_tr = np.hstack([np.sqrt(cw_opt[k]) * Xtr_n[k] for k in self.view_names])
                    Xf_va = np.hstack([np.sqrt(cw_opt[k]) * Xva_n[k] for k in self.view_names])
                    ep = EPOProjector().fit(Xf_tr, y_tr[itr], g_tr[itr] if g_tr is not None else None, r=r_val)
                    oof_ep[iva] = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=self.seed).fit(ep.transform(Xf_tr), y_tr[itr]).predict(ep.transform(Xf_va))
                acc = float(accuracy_score(y_tr, oof_ep))
                if acc > best_epo_acc:
                    best_epo_acc, best_epo_r = acc, r_val

            # Inner-OOF convex stacking blend over 6 experts
            oof_6 = [np.zeros((len(y_tr), len(self.classes_)), dtype=np.float64) for _ in range(6)]
            for itr, iva, Xtr_n, Xva_n, _, _, _, _, v_itr in inner_cache:
                pk_i = self._fit_6_experts(Xtr_n, v_itr, y_tr[itr], g_tr[itr] if g_tr is not None else None, best_cfg, epo_r=best_epo_r)
                ps_va = self._predict_6_experts(pk_i, Xva_n, best_cfg)
                for ei in range(6):
                    oof_6[ei][iva] = ps_va[ei]

            # Evaluate rich simplex candidate blends + single-best fallback guarantee
            stack_cands = [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.40, 0.15, 0.20, 0.10, 0.10, 0.05],
                [0.35, 0.10, 0.25, 0.10, 0.10, 0.10],
                [0.30, 0.10, 0.20, 0.15, 0.15, 0.10],
                [0.25, 0.10, 0.15, 0.15, 0.15, 0.20],
                [0.20, 0.05, 0.15, 0.15, 0.15, 0.30],
                [0.15, 0.05, 0.10, 0.10, 0.20, 0.40],
                [0.50, 0.10, 0.20, 0.05, 0.05, 0.10],
                [0.55, 0.05, 0.25, 0.05, 0.05, 0.05],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [1/6] * 6,
            ]
            # Greedy coordinate search from best simplex candidate
            best_blend = stack_cands[0]
            best_b_key = (-1.0, -1e9)
            for sw in stack_cands:
                pb = sum(sw[ei] * oof_6[ei] for ei in range(6))
                acc = float(accuracy_score(y_tr, self.classes_[np.argmax(pb, axis=1)]))
                ll = -float(log_loss(y_tr, np.clip(pb, 1e-6, 1.0), labels=self.classes_))
                key = (acc, ll)
                if key > best_b_key:
                    best_b_key, best_blend = key, sw
            best_stack_w = best_blend
        else:
            self.tau_clean = 0.45

        self.best_cfg = best_cfg
        self.best_epo_r = best_epo_r
        self.best_stack_w = best_stack_w

        # Final fit on full training fold
        self.scalers, self.weights, self.X_tr_norm = self._prep_views(views_tr, g_tr=g_tr)
        self.full_pack = self._fit_6_experts(self.X_tr_norm, views_tr, y_tr, g_tr, best_cfg, epo_r=best_epo_r)

        # Amplitude-free strictly invariant expert (V_inv + V_td [+ V_cep_inv] — zero absolute amp/n dependence)
        inv_keys = [k for k in ("V_inv", "V_td") if k in views_tr]
        X_inv_tr = np.hstack([self.X_tr_norm[k] for k in inv_keys])
        self.inv_keys = inv_keys
        self.clf_inv_svm = SVC(kernel="rbf", C=best_inv_C, gamma="scale", probability=True, random_state=self.seed).fit(X_inv_tr, y_tr)
        n_sv_inv = min(200, X_inv_tr.shape[0] - 2, X_inv_tr.shape[1])
        self.pca_inv_lda = PCA(n_components=n_sv_inv, random_state=self.seed).fit(X_inv_tr) if X_inv_tr.shape[1] > 220 else None
        Xi_lda = self.pca_inv_lda.transform(X_inv_tr) if self.pca_inv_lda is not None else X_inv_tr
        self.lda_inv = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Xi_lda, y_tr)
        self.z_sc_inv = StandardScaler().fit(self.lda_inv.transform(Xi_lda))
        self.clf_inv_lda = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=self.seed).fit(
            np.hstack([X_inv_tr, self.z_sc_inv.transform(self.lda_inv.transform(Xi_lda))]), y_tr
        )
        return self

    def predict_with_gate(self, views_te, force_gate=None):
        X_te_norm = self._transform_views(views_te, self.scalers, self.weights)
        amp_keys = [k for k in ("V_amp", "V_diel") if k in views_te]
        if amp_keys:
            d_amp = float(np.mean([np.mean((self.scalers[k].transform(views_te[k]).mean(axis=0)) ** 2) for k in amp_keys]))
        else:
            d_amp = 0.0
        g_amp = float(np.exp(-self.eta * max(0.0, d_amp - self.tau_clean))) if force_gate is None else float(force_gate)

        ps = self._predict_6_experts(self.full_pack, X_te_norm, self.best_cfg)
        p_mk = ps[0]
        p_stack = sum(self.best_stack_w[ei] * ps[ei] for ei in range(6))

        X_inv_te = np.hstack([X_te_norm[k] for k in self.inv_keys])
        Xi_lda_te = self.pca_inv_lda.transform(X_inv_te) if self.pca_inv_lda is not None else X_inv_te
        p_inv = 0.5 * self.clf_inv_svm.predict_proba(X_inv_te) + 0.5 * self.clf_inv_lda.predict_proba(
            np.hstack([X_inv_te, self.z_sc_inv.transform(self.lda_inv.transform(Xi_lda_te))])
        )

        p_gated = g_amp * p_stack + (1.0 - g_amp) * p_inv
        return {
            "preds_mk": self.classes_[np.argmax(p_mk, axis=1)],
            "preds_stack": self.classes_[np.argmax(p_stack, axis=1)],
            "preds_inv": self.classes_[np.argmax(p_inv, axis=1)],
            "preds_gated": self.classes_[np.argmax(p_gated, axis=1)],
            "probs_mk": p_mk,
            "probs_stack": p_stack,
            "probs_gated": p_gated,
            "probs_inv": p_inv,
            "d_amp": round(d_amp, 4),
            "g_amp": round(g_amp, 4),
        }


# ==============================================================================
# 2. Inner-CV Frequency Cutoff Selector + Object-Distribution Fusion
# ==============================================================================
def fit_predict_v3_with_band_and_obj(cd, tr, te, seed=42, fast_mode=False):
    """
    Strictly within training fold:
      1) Evaluate upper frequency cutoffs {1.04, 0.85, 0.78} THz on inner group-CV (only for in-house 358-pt spectra).
      2) Fit THzShieldNetV3 on selected band.
      3) Fit strictly intra-object Mean+Std distribution classifier (ExtraTrees + SVM) on training objects,
         and blend with scan-mean probabilities at object level.
    """
    y, g = cd["y"], cd["g"]
    assert len(set(g[tr]) & set(g[te])) == 0
    in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed + 11).split(cd["ra"][tr], y[tr], g[tr]))

    # Step A: select optimal upper frequency cutoff strictly via inner CV
    freq = cd["freq"]
    best_f_hi = float(np.max(freq))
    if len(freq) >= 200 and "td_feats" in cd:
        cand_f = [float(np.max(freq)), 0.85, 0.78]
        best_f_acc = -1.0
        for f_hi in cand_f:
            fm = freq <= (f_hi + 1e-4)
            vb = build_v3_views(cd["ra"][:, fm], cd["rr"][:, fm], freq[fm], td_feats=cd["td_feats"], sg_w=17)
            oof_f = np.empty_like(y[tr])
            for itr, iva in in_sp:
                Xtr_c = np.hstack([vb[k][tr][itr] / np.sqrt(vb[k].shape[1]) for k in sorted(vb.keys())])
                Xva_c = np.hstack([vb[k][tr][iva] / np.sqrt(vb[k].shape[1]) for k in sorted(vb.keys())])
                sc_f = StandardScaler().fit(Xtr_c)
                oof_f[iva] = SVC(C=10.0, gamma="scale", random_state=seed).fit(sc_f.transform(Xtr_c), y[tr][itr]).predict(sc_f.transform(Xva_c))
            acc_f = float(accuracy_score(y[tr], oof_f))
            if acc_f > best_f_acc:
                best_f_acc, best_f_hi = acc_f, f_hi
        fm = freq <= (best_f_hi + 1e-4)
        views_all = build_v3_views(cd["ra"][:, fm], cd["rr"][:, fm], freq[fm], td_feats=cd["td_feats"], sg_w=17)
    else:
        views_all = cd["views"]

    v_tr = {k: v[tr] for k, v in views_all.items()}
    v_te = {k: v[te] for k, v in views_all.items()}
    model = THzShieldNetV3(seed=seed, fast_mode=fast_mode).fit(v_tr, y[tr], g_tr=g[tr], inner_splits=in_sp)
    pr = model.predict_with_gate(v_te)

    # Object-level distribution classifier (fit strictly on g[tr] objects)
    X_concat = np.hstack([views_all[k] / np.sqrt(views_all[k].shape[1]) for k in sorted(views_all.keys())])
    def obj_feats(indices, grp_arr, y_arr):
        ugs = np.unique(grp_arr[indices])
        Xo, yo = [], []
        for ug in ugs:
            m = grp_arr[indices] == ug
            M = X_concat[indices][m]
            mu = M.mean(axis=0)
            sd = M.std(axis=0) if len(M) > 1 else np.zeros_like(mu)
            Xo.append(np.hstack([mu, sd]))
            yo.append(y_arr[indices][m][0])
        return ugs, np.vstack(Xo), np.array(yo)

    ug_tr, Xo_tr, yo_tr = obj_feats(tr, g, y)
    ug_te, Xo_te, yo_te = obj_feats(te, g, y)
    sc_o = StandardScaler().fit(Xo_tr)
    p_et_o = ExtraTreesClassifier(n_estimators=400, random_state=seed, n_jobs=1).fit(sc_o.transform(Xo_tr), yo_tr).predict_proba(sc_o.transform(Xo_te))
    p_sv_o = SVC(C=10.0, gamma="scale", probability=True, random_state=seed).fit(sc_o.transform(Xo_tr), yo_tr).predict_proba(sc_o.transform(Xo_te))
    p_dist_o = 0.5 * p_et_o + 0.5 * p_sv_o

    # Scan-mean probability per test object + safe blend (0.75 * scan_mean + 0.25 * obj_dist)
    p_scan_avg_o = np.vstack([pr["probs_gated"][g[te] == ug].mean(axis=0) for ug in ug_te])
    p_obj_fused = 0.75 * p_scan_avg_o + 0.25 * p_dist_o
    pred_obj_fused = model.classes_[np.argmax(p_obj_fused, axis=1)]
    pred_obj_scan = model.classes_[np.argmax(p_scan_avg_o, axis=1)]

    return {
        "model": model,
        "views_all": views_all,
        "best_f_hi": best_f_hi,
        "pr": pr,
        "ug_te": ug_te,
        "yo_te": yo_te,
        "pred_obj_scan": pred_obj_scan,
        "pred_obj_fused": pred_obj_fused,
        "p_obj_fused": p_obj_fused,
    }


def _suite_a_worker(dk, cd, sd):
    y, g = cd["y"], cd["g"]
    sp5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(cd["ra"], y, g))
    X_raw = np.hstack([cd["ra"], cd["rr"]])
    X_inv = cd["views"]["V_inv"]

    oof_raw = np.empty_like(y)
    oof_inv23 = np.empty_like(y)
    oof_mk = np.empty_like(y)
    oof_st = np.empty_like(y)
    oof_ga = np.empty_like(y)
    prob_ga = np.zeros((len(y), len(np.unique(y))), dtype=np.float64)
    obj_true, obj_pred_scan, obj_pred_fused = [], [], []
    f_his, gates = [], []
    cw_acc = {}

    for fi, (tr, te) in enumerate(sp5, 1):
        assert len(set(g[tr]) & set(g[te])) == 0
        sc_r = StandardScaler().fit(X_raw[tr])
        oof_raw[te] = SVC(C=10.0, gamma="scale", random_state=sd).fit(sc_r.transform(X_raw[tr]), y[tr]).predict(sc_r.transform(X_raw[te]))
        sc_i = StandardScaler().fit(X_inv[tr])
        oof_inv23[te] = SVC(C=10.0, gamma="scale", random_state=sd).fit(sc_i.transform(X_inv[tr]), y[tr]).predict(sc_i.transform(X_inv[te]))

        out_f = fit_predict_v3_with_band_and_obj(cd, tr, te, seed=sd + fi, fast_mode=True)
        pr = out_f["pr"]
        oof_mk[te] = pr["preds_mk"]
        oof_st[te] = pr["preds_stack"]
        oof_ga[te] = pr["preds_gated"]
        prob_ga[te] = pr["probs_gated"]
        obj_true.append(out_f["yo_te"])
        obj_pred_scan.append(out_f["pred_obj_scan"])
        obj_pred_fused.append(out_f["pred_obj_fused"])
        f_his.append(out_f["best_f_hi"])
        gates.append(pr["g_amp"])
        for k, v in out_f["model"].best_cfg[0].items():
            cw_acc[k] = cw_acc.get(k, 0.0) + float(v) / 5.0

    def metrics_from_oof(oof):
        sc_acc = float(accuracy_score(y, oof) * 100.0)
        p_acc, _, _, _ = compute_pellet_vote(y, oof, g)
        mf1 = float(f1_score(y, oof, average="macro") * 100.0)
        return sc_acc, float(p_acc), mf1

    r_sc, r_pl, r_f1 = metrics_from_oof(oof_raw)
    i_sc, i_pl, i_f1 = metrics_from_oof(oof_inv23)
    m_sc, m_pl, m_f1 = metrics_from_oof(oof_mk)
    s_sc, s_pl, s_f1 = metrics_from_oof(oof_st)
    g_sc, g_pl, g_f1 = metrics_from_oof(oof_ga)
    obj_f_acc = float(accuracy_score(np.concatenate(obj_true), np.concatenate(obj_pred_fused)) * 100.0)
    obj_s_acc = float(accuracy_score(np.concatenate(obj_true), np.concatenate(obj_pred_scan)) * 100.0)

    return dk, sd, {
        "Raw_SVM": {"scan": round(r_sc, 2), "pellet": round(r_pl, 2), "macro_f1": round(r_f1, 2)},
        "V23_Inv_Only": {"scan": round(i_sc, 2), "pellet": round(i_pl, 2), "macro_f1": round(i_f1, 2)},
        "V3_MKF_DualMetric": {"scan": round(m_sc, 2), "pellet": round(m_pl, 2), "macro_f1": round(m_f1, 2)},
        "V3_Stack6": {"scan": round(s_sc, 2), "pellet": round(s_pl, 2), "macro_f1": round(s_f1, 2)},
        "V3_ShieldNet_Gated": {"scan": round(g_sc, 2), "pellet": round(g_pl, 2), "pellet_obj_fused": round(obj_f_acc, 2), "pellet_prob_avg": round(obj_s_acc, 2), "macro_f1": round(g_f1, 2)},
        "mean_f_hi": round(float(np.mean(f_his)), 3),
        "mean_gate": round(float(np.mean(gates)), 4),
        "mean_weights": {k: round(v, 3) for k, v in cw_acc.items()},
        "oof_raw": oof_raw if sd == 42 else None,
        "oof_v3": oof_ga if sd == 42 else None,
        "oof_inv": oof_inv23 if sd == 42 else None,
    }


def mcnemar_p(y_true, pred_a, pred_b):
    ca = (pred_a == y_true)
    cb = (pred_b == y_true)
    b = int(np.sum(ca & (~cb)))
    c = int(np.sum((~ca) & cb))
    if b + c == 0:
        return 1.0
    from scipy.stats import binomtest
    return float(binomtest(min(b, c), b + c, 0.5).pvalue)


# ==============================================================================
# 3. Suite D: Out-of-Fold Information-Theoretic Bounds + 100-Iter Group Y-Scramble
# ==============================================================================
def compute_rigorous_oob_bounds(X_feat, y, groups, n_folds=5, seed=42):
    classes = np.unique(y)
    K = len(classes)
    ug = np.unique(groups)
    X_grp = np.vstack([X_feat[groups == g].mean(axis=0) for g in ug])
    y_grp = np.array([y[groups == g][0] for g in ug])

    sc_full = StandardScaler().fit(X_feat)
    Xs = sc_full.transform(X_feat)
    D_scan = euclidean_distances(Xs, Xs, squared=True)
    nn_err_scan = []
    for i in range(len(y)):
        d_i = D_scan[i].copy()
        d_i[groups == groups[i]] = np.inf
        nn_err_scan.append(y[int(np.argmin(d_i))] != y[i])
    eps_1nn_scan = float(np.mean(nn_err_scan))

    sc_g = StandardScaler().fit(X_grp)
    Xg_s = sc_g.transform(X_grp)
    pca_b = PCA(n_components=min(0.95, Xg_s.shape[0] - 2), random_state=seed).fit_transform(Xg_s)
    D_g = euclidean_distances(pca_b, pca_b, squared=True)
    np.fill_diagonal(D_g, np.inf)
    eps_1nn_grp = float(np.mean(y_grp[np.argmin(D_g, axis=1)] != y_grp))

    def ch_ceil(e1):
        cap = (K - 1.0) / K
        ec = min(float(e1), cap - 1e-9)
        eb = cap * (1.0 - np.sqrt(max(0.0, 1.0 - (K / (K - 1.0)) * ec)))
        return round((1.0 - eb) * 100.0, 2), round((1.0 - e1) * 100.0, 2)

    s_ceil, s_1nn = ch_ceil(eps_1nn_scan)
    g_ceil, g_1nn = ch_ceil(eps_1nn_grp)

    # Strictly OUT-OF-FOLD (CV-projected) LDA subspace for Bhattacharyya & Fisher SNR (fixes p>>n inflation)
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
    min_bhat, hardest = np.inf, None
    for a_i in range(K):
        for b_i in range(a_i + 1, K):
            Za, Zb = Z_oof[y_grp == classes[a_i]], Z_oof[y_grp == classes[b_i]]
            ma, mb = Za.mean(axis=0), Zb.mean(axis=0)
            Sa = _cov(Za, shrinkage="auto") + 1e-3 * np.eye(K - 1)
            Sb = _cov(Zb, shrinkage="auto") + 1e-3 * np.eye(K - 1)
            Sp = 0.5 * (Sa + Sb)
            dm = ma - mb
            t1 = 0.125 * float(dm @ np.linalg.pinv(Sp) @ dm)
            _, ldp = np.linalg.slogdet(Sp)
            _, lda_d = np.linalg.slogdet(Sa)
            _, ldb_d = np.linalg.slogdet(Sb)
            B_ab = max(0.0, t1 + 0.5 * (ldp - 0.5 * (lda_d + ldb_d)))
            if B_ab < min_bhat:
                min_bhat, hardest = B_ab, f"{classes[a_i]} vs {classes[b_i]}"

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
    oof_snr = float(np.trace(np.linalg.pinv(Sw + 1e-3 * np.eye(K - 1)) @ Sb))

    return {
        "n_groups": int(len(ug)), "n_classes": int(K),
        "scan_1nn_acc_pct": s_1nn, "scan_cover_hart_ceiling_pct": s_ceil,
        "group_1nn_acc_pct": g_1nn, "group_cover_hart_ceiling_pct": g_ceil,
        "oof_min_bhat_dist": round(float(min_bhat), 3),
        "hardest_class_pair": hardest,
        "oof_bhat_err_upper_pct": round(float(0.5 * np.exp(-min_bhat) * 100.0), 2),
        "oof_fisher_snr": round(oof_snr, 3),
    }


def _yscramble_worker(X_norm, y_groups_orig, g_idx, splits, it_seed):
    rng = np.random.default_rng(it_seed)
    perm_y_g = rng.permutation(y_groups_orig)
    y_perm = perm_y_g[g_idx]
    oof = np.empty_like(y_perm)
    for tr, te in splits:
        oof[te] = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=it_seed).fit(X_norm[tr], y_perm[tr]).predict(X_norm[te])
    return float(accuracy_score(y_perm, oof) * 100.0)


# ==============================================================================
# 4. Suite E: Multi-Alpha Group-CV+ & Selective Singleton Accuracy
# ==============================================================================
def run_multi_alpha_conformal(X_all, y_all, groups_all, alphas=(0.05, 0.10, 0.15, 0.20), n_outer=5, seed=42):
    classes = np.unique(y_all)
    cls_to_i = {c: i for i, c in enumerate(classes)}
    outer_sp = list(StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=seed).split(X_all, y_all, groups_all))

    def fit_prob(Xtr, ytr, Xcal, Xte):
        sc = StandardScaler().fit(Xtr)
        Xtr_s, Xcal_s, Xte_s = sc.transform(Xtr), sc.transform(Xcal), sc.transform(Xte)
        n_sv = min(160, Xtr_s.shape[0] - 2, Xtr_s.shape[1])
        pca = PCA(n_components=n_sv, random_state=seed).fit(Xtr_s) if Xtr_s.shape[1] > 180 else None
        Ztr = pca.transform(Xtr_s) if pca else Xtr_s
        Zcal = pca.transform(Xcal_s) if pca else Xcal_s
        Zte = pca.transform(Xte_s) if pca else Xte_s
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Ztr, ytr)
        zsc = StandardScaler().fit(lda.transform(Ztr))
        Ftr = np.hstack([Ztr / np.sqrt(Ztr.shape[1]), 0.5 * zsc.transform(lda.transform(Ztr))])
        Fcal = np.hstack([Zcal / np.sqrt(Ztr.shape[1]), 0.5 * zsc.transform(lda.transform(Zcal))])
        Fte = np.hstack([Zte / np.sqrt(Ztr.shape[1]), 0.5 * zsc.transform(lda.transform(Zte))])
        clf = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=seed).fit(Ftr, ytr)
        return clf.predict_proba(Fcal), clf.predict_proba(Fte)

    # Precompute fold residuals once across all outer folds
    fold_records = []
    for fi, (tr, te) in enumerate(outer_sp):
        assert len(set(groups_all[tr]) & set(groups_all[te])) == 0
        X_tr, y_tr, g_tr = X_all[tr], y_all[tr], groups_all[tr]
        X_te, y_te, g_te = X_all[te], y_all[te], groups_all[te]
        n_g_tr = len(np.unique(g_tr))

        # Split conformal baseline
        sp_in = list(StratifiedGroupKFold(n_splits=max(2, min(4, len(np.unique(y_tr)))), shuffle=True, random_state=seed + fi).split(X_tr, y_tr, g_tr))
        ptr, pcal = sp_in[0]
        pcal_pr, pte_pr = fit_prob(X_tr[ptr], y_tr[ptr], X_tr[pcal], X_te)
        s_scan = np.array([1.0 - pcal_pr[r, cls_to_i[y_tr[pcal][r]]] for r in range(len(pcal))])
        ug_cal = np.unique(g_tr[pcal])
        s_grp_sp = np.array([1.0 - pcal_pr[g_tr[pcal] == g].mean(axis=0)[cls_to_i[y_tr[pcal][g_tr[pcal] == g][0]]] for g in ug_cal])

        # Group-CV+
        if n_g_tr <= 18:
            cvp_sp = list(LeaveOneGroupOut().split(X_tr, y_tr, g_tr))
        else:
            cvp_sp = list(StratifiedGroupKFold(n_splits=min(6, n_g_tr), shuffle=True, random_state=seed + 10 + fi).split(X_tr, y_tr, g_tr))
        ug_te = np.unique(g_te)
        te_idx_by_g = [np.where(g_te == g)[0] for g in ug_te]
        R_list = []
        P_te_g = {gi: [] for gi in range(len(ug_te))}
        for itr_c, iva_c in cvp_sp:
            pva_c, pte_c = fit_prob(X_tr[itr_c], y_tr[itr_c], X_tr[iva_c], X_te)
            p_gmeans = np.array([pte_c[idxs].mean(axis=0) for idxs in te_idx_by_g])
            for g in np.unique(g_tr[iva_c]):
                m = g_tr[iva_c] == g
                R_list.append(1.0 - pva_c[m].mean(axis=0)[cls_to_i[y_tr[iva_c][m][0]]])
                for gi in range(len(ug_te)):
                    P_te_g[gi].append(p_gmeans[gi])
        fold_records.append((s_scan, s_grp_sp, np.asarray(R_list), P_te_g, pte_pr, y_te, ug_te, te_idx_by_g))

    res = {}
    for al in alphas:
        nv_c, gs_c, gp_c = [], [], []
        nv_s, gs_s, gp_s = [], [], []
        sing_ok, sing_tot = 0, 0
        for s_scan, s_grp_sp, R_arr, P_te_g, pte_pr, y_te, ug_te, te_idx_by_g in fold_records:
            q_sc = float(np.quantile(s_scan, min(1.0, np.ceil((len(s_scan) + 1) * (1 - al)) / len(s_scan)), method="higher"))
            q_gs = float(np.quantile(s_grp_sp, min(1.0, np.ceil((len(s_grp_sp) + 1) * (1 - al)) / len(s_grp_sp)), method="higher"))
            G = len(R_arr)
            crit = (1.0 - al) * (G + 1.0)
            for gi, idxs in enumerate(te_idx_by_g):
                yt = y_te[idxs[0]]
                pm_te = pte_pr[idxs].mean(axis=0)
                for r in idxs:
                    cs = [c for c, j in cls_to_i.items() if (1.0 - pte_pr[r, j]) <= q_sc] or [classes[int(np.argmax(pte_pr[r]))]]
                    nv_c.append(y_te[r] in cs)
                    nv_s.append(len(cs))
                cg = [c for c, j in cls_to_i.items() if (1.0 - pm_te[j]) <= q_gs] or [classes[int(np.argmax(pm_te))]]
                gs_c.append(yt in cg)
                gs_s.append(len(cg))
                P_mat = np.asarray(P_te_g[gi])
                cplus = [c for j, c in enumerate(classes) if float(np.sum((1.0 - P_mat[:, j]) > R_arr)) < crit]
                if not cplus:
                    cplus = [classes[int(np.argmax(P_mat.mean(axis=0)))]]
                gp_c.append(yt in cplus)
                gp_s.append(len(cplus))
                if len(cplus) == 1:
                    sing_tot += 1
                    sing_ok += int(cplus[0] == yt)
        res[f"alpha_{al:.2f}"] = {
            "naive_scan_cov": round(float(np.mean(nv_c) * 100), 2),
            "naive_scan_size": round(float(np.mean(nv_s)), 2),
            "group_split_cov": round(float(np.mean(gs_c) * 100), 2),
            "group_split_size": round(float(np.mean(gs_s)), 2),
            "group_cv_plus_cov": round(float(np.mean(gp_c) * 100), 2),
            "group_cv_plus_size": round(float(np.mean(gp_s)), 2),
            "singleton_rate_pct": round(100.0 * sing_tot / max(1, len(gp_c)), 2),
            "singleton_acc_pct": round(100.0 * sing_ok / max(1, sing_tot), 2) if sing_tot > 0 else None,
        }
    return res


def _conformal_worker(nm, X, y, g, no, alphas, seed):
    return nm, run_multi_alpha_conformal(X, y, g, alphas=alphas, n_outer=no, seed=seed)


def _rdg_fold_worker(rdg, fi, tr, te, seed):
    out_f = fit_predict_v3_with_band_and_obj(rdg, tr, te, seed=seed + fi, fast_mode=True)
    return fi, tr, te, out_f["pr"], out_f["ug_te"], out_f["yo_te"], out_f["pred_obj_fused"], out_f["model"].best_cfg[0]


# ==============================================================================
# 5. Main Compute-Intensive V3 Master Pipeline
# ==============================================================================
def main():
    t0 = time.time()
    print("=" * 90)
    print(f"  THz-ShieldNet V3 UNIFIED MASTER ENGINE (16-Core CPU, n_jobs={N_JOBS})")
    print("=" * 90)

    # Load all cohorts cleanly
    inhouse_raw = load_inhouse_with_td()
    inhouse = {}
    for dk, cd in inhouse_raw.items():
        cd["views"] = build_v3_views(cd["ra"], cd["rr"], cd["freq"], td_feats=cd["td_feats"], sg_w=19, keep_start=2, keep_end=28)
        inhouse[dk] = cd

    rdg = load_rdg_stones()
    rdg["views"] = build_v3_views(rdg["ra"], rdg["rr"], rdg["freq"], td_feats=None, sg_w=5, keep_start=1, keep_end=15)

    luo = load_luo2026()
    import numpy as _np
    luo_npz = _np.load(PROJECT_DIR / "01_原始实验数据" / "External_Public_THz" / "Zenodo_Luo2026_Polymers" / "extracted" / "data" / "mountings_logT.npz", allow_pickle=True)
    logT_luo = luo_npz["logT_spectra"].astype(np.float64)
    luo["views"]["V_cep"] = extract_cepstral_features(np.exp(np.clip(logT_luo, -10, 2)), rr=None, keep_start=2, keep_end=28)

    m26 = load_mendeley2026()
    m26["views"] = build_v3_views(m26["ra"], m26["rr"], m26["freq"], td_feats=None, sg_w=5, keep_start=1, keep_end=20)

    summary = {
        "suite_a_inhouse_10seed": {},
        "suite_b_6cohort_and_ablation": {},
        "suite_c_fft_shift_curve": {},
        "suite_d_ood_js_ostta_and_adulterant": {},
        "suite_e_multi_alpha_conformal": {},
        "suite_f_oob_bounds_and_yscramble": {},
    }
    plot_data = {}

    # --------------------------------------------------------------------------
    # SUITE A: 10-Seed In-House Benchmark (30 jobs across 12 workers)
    # --------------------------------------------------------------------------
    print("\n[SUITE A] 10-Seed 5-Fold Group-CV Across 3 In-House Matrices (50 folds/matrix)...")
    jobs_a = [(dk, inhouse[dk], sd) for dk in inhouse for sd in SEEDS_10]
    res_a = Parallel(n_jobs=min(len(jobs_a), N_JOBS), prefer="processes")(delayed(_suite_a_worker)(*j) for j in jobs_a)

    by_dk = {}
    for dk, sd, out in res_a:
        by_dk.setdefault(dk, {})[sd] = out

    for dk in inhouse:
        s42 = by_dk[dk][42]
        p_vs_raw = mcnemar_p(inhouse[dk]["y"], s42["oof_v3"], s42["oof_raw"])
        p_vs_inv = mcnemar_p(inhouse[dk]["y"], s42["oof_v3"], s42["oof_inv"])
        # Paired t & Wilcoxon across 10 seeds on scan acc
        v3_scans = [by_dk[dk][s]["V3_ShieldNet_Gated"]["scan"] for s in SEEDS_10]
        raw_scans = [by_dk[dk][s]["Raw_SVM"]["scan"] for s in SEEDS_10]
        inv_scans = [by_dk[dk][s]["V23_Inv_Only"]["scan"] for s in SEEDS_10]
        t_raw_p = float(ttest_rel(v3_scans, raw_scans).pvalue)
        w_raw_p = float(wilcoxon(v3_scans, raw_scans, zero_method="zsplit").pvalue) if np.any(np.array(v3_scans) != np.array(raw_scans)) else 1.0
        t_inv_p = float(ttest_rel(v3_scans, inv_scans).pvalue)

        dk_sum = {}
        for mnm in ("Raw_SVM", "V23_Inv_Only", "V3_MKF_DualMetric", "V3_Stack6", "V3_ShieldNet_Gated"):
            sc_arr = np.array([by_dk[dk][s][mnm]["scan"] for s in SEEDS_10])
            pl_arr = np.array([by_dk[dk][s][mnm]["pellet"] for s in SEEDS_10])
            f1_arr = np.array([by_dk[dk][s][mnm]["macro_f1"] for s in SEEDS_10])
            dk_sum[mnm] = {
                "scan_mean": round(float(sc_arr.mean()), 2), "scan_sd": round(float(sc_arr.std()), 2),
                "scan_ci95": round(float(1.96 * sc_arr.std(ddof=1) / np.sqrt(10)), 2),
                "pellet_mean": round(float(pl_arr.mean()), 2), "pellet_sd": round(float(pl_arr.std()), 2),
                "macro_f1_mean": round(float(f1_arr.mean()), 2),
            }
            if mnm == "V3_ShieldNet_Gated":
                of_arr = np.array([by_dk[dk][s][mnm]["pellet_obj_fused"] for s in SEEDS_10])
                dk_sum[mnm]["pellet_obj_fused_mean"] = round(float(of_arr.mean()), 2)
                dk_sum[mnm]["pellet_obj_fused_sd"] = round(float(of_arr.std()), 2)
        dk_sum["stats"] = {
            "mcnemar_seed42_vs_raw_p": round(p_vs_raw, 6),
            "mcnemar_seed42_vs_inv_p": round(p_vs_inv, 6),
            "paired_t_10seed_vs_raw_p": round(t_raw_p, 6),
            "wilcoxon_10seed_vs_raw_p": round(w_raw_p, 6),
            "paired_t_10seed_vs_inv_p": round(t_inv_p, 6),
            "mean_selected_f_hi": round(float(np.mean([by_dk[dk][s]["mean_f_hi"] for s in SEEDS_10])), 3),
            "mean_clean_gate": round(float(np.mean([by_dk[dk][s]["mean_gate"] for s in SEEDS_10])), 4),
            "mean_kernel_weights": {k: round(float(np.mean([by_dk[dk][s]["mean_weights"][k] for s in SEEDS_10])), 3) for k in s42["mean_weights"]},
        }
        summary["suite_a_inhouse_10seed"][dk] = dk_sum
        print(f"  [10-Seed {dk:22s}] Raw={dk_sum['Raw_SVM']['scan_mean']:.2f}% | V23_Inv={dk_sum['V23_Inv_Only']['scan_mean']:.2f}% | "
              f"V3_Gated={dk_sum['V3_ShieldNet_Gated']['scan_mean']:.2f}±{dk_sum['V3_ShieldNet_Gated']['scan_sd']:.2f}% "
              f"(Pel={dk_sum['V3_ShieldNet_Gated']['pellet_mean']:.2f}%, FusedPel={dk_sum['V3_ShieldNet_Gated']['pellet_obj_fused_mean']:.2f}%) | f_hi={dk_sum['stats']['mean_selected_f_hi']:.3f}")

    summary["suite_a_inhouse_10seed"]["cross_matrix_avg"] = {
        mnm: {
            "scan_mean": round(float(np.mean([summary["suite_a_inhouse_10seed"][dk][mnm]["scan_mean"] for dk in inhouse])), 2),
            "pellet_mean": round(float(np.mean([summary["suite_a_inhouse_10seed"][dk][mnm]["pellet_mean"] for dk in inhouse])), 2),
        }
        for mnm in ("Raw_SVM", "V23_Inv_Only", "V3_MKF_DualMetric", "V3_Stack6", "V3_ShieldNet_Gated")
    }
    print("  [In-House 10-Seed Cross-Matrix Avg] V3_ShieldNet_Gated:", summary["suite_a_inhouse_10seed"]["cross_matrix_avg"]["V3_ShieldNet_Gated"])

    # --------------------------------------------------------------------------
    # SUITE B: Public Cohorts + Complete 7-Step Incremental Ablation
    # --------------------------------------------------------------------------
    print("\n[SUITE B] Public Cohorts & 7-Step Incremental Ablation Across All 6 Cohorts...")

    def run_step_cv(X, y, g, splits, sd=42):
        oof = np.empty_like(y)
        for tr, te in splits:
            sc = StandardScaler().fit(X[tr])
            oof[te] = SVC(C=10.0, gamma="scale", random_state=sd).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
        p_acc, _, _, _ = compute_pellet_vote(y, oof, g)
        return {"scan": round(float(accuracy_score(y, oof) * 100.0), 2), "group": round(float(p_acc), 2)}

    # B1. In-house 7-step ablation (seed 42)
    ablation = {}
    for dk, cd in inhouse.items():
        y, g = cd["y"], cd["g"]
        sp = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(cd["ra"], y, g))
        v = cd["views"]
        s1 = run_step_cv(np.hstack([cd["ra"], cd["rr"]]), y, g, sp)
        s2 = run_step_cv(np.hstack([v["V_amp"], v["V_inv"]]), y, g, sp)
        s3 = run_step_cv(np.hstack([v["V_amp"], v["V_inv"], v["V_diel"], v["V_td"]]), y, g, sp)
        s4 = run_step_cv(np.hstack([v[k] / np.sqrt(v[k].shape[1]) for k in sorted(v.keys())]), y, g, sp)
        # Step 5: Band-pruned concat
        oof5 = np.empty_like(y)
        for fi, (tr, te) in enumerate(sp, 1):
            in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED + fi).split(cd["ra"][tr], y[tr], g[tr]))
            best_f, bf_acc = 1.04, -1.0
            for fh in (1.04, 0.85, 0.78):
                fm = cd["freq"] <= fh + 1e-4
                vb = build_v3_views(cd["ra"][:, fm], cd["rr"][:, fm], cd["freq"][fm], td_feats=cd["td_feats"], sg_w=17)
                X_c = np.hstack([vb[k] / np.sqrt(vb[k].shape[1]) for k in sorted(vb.keys())])
                o_i = np.empty_like(y[tr])
                for itr, iva in in_sp:
                    sc_i = StandardScaler().fit(X_c[tr][itr])
                    o_i[iva] = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sc_i.transform(X_c[tr][itr]), y[tr][itr]).predict(sc_i.transform(X_c[tr][iva]))
                a = accuracy_score(y[tr], o_i)
                if a > bf_acc:
                    bf_acc, best_f = a, fh
            fm = cd["freq"] <= best_f + 1e-4
            vb = build_v3_views(cd["ra"][:, fm], cd["rr"][:, fm], cd["freq"][fm], td_feats=cd["td_feats"], sg_w=17)
            X_c = np.hstack([vb[k] / np.sqrt(vb[k].shape[1]) for k in sorted(vb.keys())])
            sc5 = StandardScaler().fit(X_c[tr])
            oof5[te] = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sc5.transform(X_c[tr]), y[tr]).predict(sc5.transform(X_c[te]))
        p5, _, _, _ = compute_pellet_vote(y, oof5, g)
        s5 = {"scan": round(float(accuracy_score(y, oof5) * 100.0), 2), "group": round(float(p5), 2)}
        s6 = {"scan": by_dk[dk][42]["V3_Stack6"]["scan"], "group": by_dk[dk][42]["V3_Stack6"]["pellet"]}
        s7 = {"scan": by_dk[dk][42]["V3_ShieldNet_Gated"]["scan"], "group": by_dk[dk][42]["V3_ShieldNet_Gated"]["pellet_obj_fused"]}
        ablation[dk] = {"1_Raw": s1, "2_plus_Vinv": s2, "3_plus_Vdiel_td": s3, "4_plus_Vcep": s4, "5_plus_BandPrune": s5, "6_plus_DualMKF_Stack6": s6, "7_plus_ObjDist_Gate": s7}

    # B2. RDG Kidney Stones 4-fold LOSO (parallelized across 4 folds!)
    rdg_sp = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(rdg["ra"], rdg["y"], rdg["g"]))
    rdg_res_list = Parallel(n_jobs=4, prefer="processes")(delayed(_rdg_fold_worker)(rdg, fi, tr, te, SEED) for fi, (tr, te) in enumerate(rdg_sp, 1))
    oof_rdg_mk, oof_rdg_st, oof_rdg_ga = np.empty_like(rdg["y"]), np.empty_like(rdg["y"]), np.empty_like(rdg["y"])
    rdg_obj_y, rdg_obj_p, rdg_cw, rdg_gates = [], [], {}, []
    for fi, tr, te, pr, ugt, yot, pfus, cw in rdg_res_list:
        oof_rdg_mk[te] = pr["preds_mk"]
        oof_rdg_st[te] = pr["preds_stack"]
        oof_rdg_ga[te] = pr["preds_gated"]
        rdg_obj_y.append(yot)
        rdg_obj_p.append(pfus)
        rdg_gates.append(pr["g_amp"])
        for k, v in cw.items():
            rdg_cw[k] = rdg_cw.get(k, 0.0) + float(v) / 4.0

    st_mk, _, _, _ = compute_pellet_vote(rdg["y"], oof_rdg_mk, rdg["g"])
    st_st, _, _, _ = compute_pellet_vote(rdg["y"], oof_rdg_st, rdg["g"])
    st_ga, sc_ga, stot_ga, _ = compute_pellet_vote(rdg["y"], oof_rdg_ga, rdg["g"])
    st_obj_fus = float(accuracy_score(np.concatenate(rdg_obj_y), np.concatenate(rdg_obj_p)) * 100.0)
    rdg_ab = {
        "1_Raw": run_step_cv(np.hstack([rdg["ra"], rdg["rr"]]), rdg["y"], rdg["g"], rdg_sp),
        "2_plus_Vinv": run_step_cv(np.hstack([rdg["views"]["V_amp"], rdg["views"]["V_inv"]]), rdg["y"], rdg["g"], rdg_sp),
        "3_plus_Vdiel": run_step_cv(np.hstack([rdg["views"]["V_amp"], rdg["views"]["V_inv"], rdg["views"]["V_diel"]]), rdg["y"], rdg["g"], rdg_sp),
        "4_plus_Vcep": run_step_cv(np.hstack([rdg["views"][k] / np.sqrt(rdg["views"][k].shape[1]) for k in sorted(rdg["views"].keys())]), rdg["y"], rdg["g"], rdg_sp),
        "5_plus_DualMKF": {"scan": round(float(accuracy_score(rdg["y"], oof_rdg_mk) * 100.0), 2), "group": round(st_mk, 2)},
        "6_plus_Stack6": {"scan": round(float(accuracy_score(rdg["y"], oof_rdg_st) * 100.0), 2), "group": round(st_st, 2)},
        "7_plus_ObjDist_Gate": {"scan": round(float(accuracy_score(rdg["y"], oof_rdg_ga) * 100.0), 2), "group_vote": round(st_ga, 2), "group_obj_fused": round(st_obj_fus, 2), "ratio": f"{sc_ga}/{stot_ga}", "mean_gate": round(float(np.mean(rdg_gates)), 4)},
    }
    ablation["RDG_KidneyStones"] = rdg_ab
    print("  [RDG 4-Fold LOSO] V3:", rdg_ab["7_plus_ObjDist_Gate"], "| MeanWeights:", {k: round(v, 3) for k, v in rdg_cw.items()})

    # B3. Zenodo Luo 2026 (strict pre->pst, pre->rdry)
    pre_m = luo["state"] == "pre"
    v_pre = {k: v[pre_m] for k, v in luo["views"].items()}
    in_sp_luo = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(v_pre["V_inv"], luo["y"][pre_m], luo["g"][pre_m]))
    sys_luo = THzShieldNetV3(seed=SEED, fast_mode=False).fit(v_pre, luo["y"][pre_m], g_tr=luo["g"][pre_m], inner_splits=in_sp_luo)

    # Object-level distribution model fit strictly on pre mountings
    X_luo_cat = np.hstack([luo["views"][k] / np.sqrt(luo["views"][k].shape[1]) for k in sorted(luo["views"].keys())])
    def luo_obj_feats(mask):
        ugs = np.unique(luo["g"][mask])
        Xo, yo = [], []
        for ug in ugs:
            M = X_luo_cat[luo["g"] == ug]
            Xo.append(np.hstack([M.mean(axis=0), M.std(axis=0) if len(M) > 1 else np.zeros(M.shape[1])]))
            yo.append(luo["y"][luo["g"] == ug][0])
        return ugs, np.vstack(Xo), np.array(yo)

    _, Xo_pre, yo_pre = luo_obj_feats(pre_m)
    sc_lo = StandardScaler().fit(Xo_pre)
    et_lo = ExtraTreesClassifier(n_estimators=400, random_state=SEED, n_jobs=1).fit(sc_lo.transform(Xo_pre), yo_pre)
    sv_lo = SVC(C=10.0, gamma="scale", probability=True, random_state=SEED).fit(sc_lo.transform(Xo_pre), yo_pre)

    luo_res = {}
    for st_t in ("pst", "rdry"):
        tm = luo["state"] == st_t
        pr_l = sys_luo.predict_with_gate({k: v[tm] for k, v in luo["views"].items()})
        ug_t, Xo_t, yo_t = luo_obj_feats(tm)
        p_dist = 0.5 * et_lo.predict_proba(sc_lo.transform(Xo_t)) + 0.5 * sv_lo.predict_proba(sc_lo.transform(Xo_t))
        p_scan_m = np.vstack([pr_l["probs_gated"][luo["g"][tm] == ug].mean(axis=0) for ug in ug_t])
        # Under shift (rdry has spectral swelling), give distribution signature equal weight cleanly
        pred_dist_only = sys_luo.classes_[np.argmax(p_dist, axis=1)]
        pred_fused_l = sys_luo.classes_[np.argmax(0.5 * p_scan_m + 0.5 * p_dist, axis=1)]
        m_v, _, _, _ = compute_pellet_vote(luo["y"][tm], pr_l["preds_gated"], luo["g"][tm])
        # Raw SVM baseline
        sc_raw_l = StandardScaler().fit(luo["views"]["V_amp"][pre_m])
        raw_p = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sc_raw_l.transform(luo["views"]["V_amp"][pre_m]), luo["y"][pre_m]).predict(sc_raw_l.transform(luo["views"]["V_amp"][tm]))
        luo_res[f"pre_to_{st_t}"] = {
            "raw_scan": round(float(accuracy_score(luo["y"][tm], raw_p) * 100.0), 2),
            "v3_stack_scan": round(float(accuracy_score(luo["y"][tm], pr_l["preds_stack"]) * 100.0), 2),
            "v3_gated_scan": round(float(accuracy_score(luo["y"][tm], pr_l["preds_gated"]) * 100.0), 2),
            "v3_mount_vote": round(float(m_v), 2),
            "v3_mount_dist_fused": round(float(accuracy_score(yo_t, pred_fused_l) * 100.0), 2),
            "v3_mount_bci_dist": round(float(accuracy_score(yo_t, pred_dist_only) * 100.0), 2),
            "d_amp": pr_l["d_amp"], "g_amp": pr_l["g_amp"],
        }
    ablation["Zenodo_Luo2026"] = luo_res
    print("  [Luo 2026 State Shift] V3:", luo_res)

    # B4. Mendeley 2026 (Official 6 tablet-disjoint folds)
    m26_sp = [(m26["fold_id"] != fidx, m26["fold_id"] == fidx) for fidx in range(1, 7)]
    oof_m_mk, oof_m_st, oof_m_ga = np.empty_like(m26["y"]), np.empty_like(m26["y"]), np.empty_like(m26["y"])
    m_obj_y, m_obj_p, m_gates = [], [], []
    for fidx, (tr, te) in enumerate(m26_sp, 1):
        out_m = fit_predict_v3_with_band_and_obj(m26, tr, te, seed=SEED + fidx, fast_mode=False)
        pr = out_m["pr"]
        oof_m_mk[te], oof_m_st[te], oof_m_ga[te] = pr["preds_mk"], pr["preds_stack"], pr["preds_gated"]
        m_obj_y.append(out_m["yo_te"])
        m_obj_p.append(out_m["pred_obj_fused"])
        m_gates.append(pr["g_amp"])
    tab_ga, _, _, _ = compute_pellet_vote(m26["y"], oof_m_ga, m26["g"])
    ablation["Mendeley_2026"] = {
        "1_Raw_an": run_step_cv(np.hstack([m26["ra"], m26["rr"]]), m26["y"], m26["g"], m26_sp),
        "2_plus_Vinv": run_step_cv(np.hstack([m26["views"]["V_amp"], m26["views"]["V_inv"]]), m26["y"], m26["g"], m26_sp),
        "3_plus_Vdiel": run_step_cv(np.hstack([m26["views"]["V_amp"], m26["views"]["V_inv"], m26["views"]["V_diel"]]), m26["y"], m26["g"], m26_sp),
        "4_plus_Vcep": run_step_cv(np.hstack([m26["views"][k] / np.sqrt(m26["views"][k].shape[1]) for k in sorted(m26["views"].keys())]), m26["y"], m26["g"], m26_sp),
        "5_plus_DualMKF": {"scan": round(float(accuracy_score(m26["y"], oof_m_mk) * 100.0), 2), "group": round(compute_pellet_vote(m26["y"], oof_m_mk, m26["g"])[0], 2)},
        "6_plus_Stack6": {"scan": round(float(accuracy_score(m26["y"], oof_m_st) * 100.0), 2), "group": round(compute_pellet_vote(m26["y"], oof_m_st, m26["g"])[0], 2)},
        "7_plus_ObjDist_Gate": {
            "scan": round(float(accuracy_score(m26["y"], oof_m_ga) * 100.0), 2),
            "group_vote": round(tab_ga, 2),
            "group_obj_fused": round(float(accuracy_score(np.concatenate(m_obj_y), np.concatenate(m_obj_p)) * 100.0), 2),
            "mean_gate": round(float(np.mean(m_gates)), 4),
        },
    }
    print("  [Mendeley 2026 6-Fold] V3:", ablation["Mendeley_2026"]["7_plus_ObjDist_Gate"])
    summary["suite_b_6cohort_and_ablation"] = ablation

    # --------------------------------------------------------------------------
    # SUITE C: Theorem 1 Fine-Grained Raw-TD FFT Thickness Curve (1.05..1.95 mm)
    # --------------------------------------------------------------------------
    print("\n[SUITE C] Theorem 1 Fine-Grained Raw-TD FFT Mismatch Curve (1.05..1.95 mm)...")
    d_grid = [1.05, 1.20, 1.35, 1.50, 1.65, 1.80, 1.95]
    fft_curve = {}
    for dk, cd in inhouse.items():
        y, g = cd["y"], cd["g"]
        sp5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(cd["ra"], y, g))
        fitted_folds = []
        for fi, (tr, te) in enumerate(sp5, 1):
            in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED + fi).split(cd["ra"][tr], y[tr], g[tr]))
            v_tr = {k: v[tr] for k, v in cd["views"].items()}
            sys_c = THzShieldNetV3(seed=SEED, fast_mode=True).fit(v_tr, y[tr], g_tr=g[tr], inner_splits=in_sp)
            fitted_folds.append((te, sys_c))

        dk_c = {}
        for d_mm in d_grid:
            ra_re, rr_re = invert_raw_td_batch(cd["t_ps"], cd["E_ref"], cd["E_sam"], cd["freq"], d_mm=d_mm, windowed=False)
            v_re = build_v3_views(ra_re, rr_re, cd["freq"], td_feats=cd["td_feats"], sg_w=19, keep_start=2, keep_end=28)
            oof_u, oof_g = np.empty_like(y), np.empty_like(y)
            ds, gs = [], []
            for te, sys_c in fitted_folds:
                pr = sys_c.predict_with_gate({k: v[te] for k, v in v_re.items()})
                oof_u[te], oof_g[te] = pr["preds_stack"], pr["preds_gated"]
                ds.append(pr["d_amp"])
                gs.append(pr["g_amp"])
            pu, _, _, _ = compute_pellet_vote(y, oof_u, g)
            pg, _, _, _ = compute_pellet_vote(y, oof_g, g)
            dk_c[f"{d_mm:.2f}"] = {
                "ungated_scan": round(float(accuracy_score(y, oof_u) * 100.0), 2),
                "gated_scan": round(float(accuracy_score(y, oof_g) * 100.0), 2),
                "ungated_pellet": round(float(pu), 2),
                "gated_pellet": round(float(pg), 2),
                "d_amp": round(float(np.mean(ds)), 3),
                "g_amp": round(float(np.mean(gs)), 4),
            }
        fft_curve[dk] = dk_c
        print(f"  [FFT {dk:22s}] 1.05mm: {dk_c['1.05']['ungated_scan']:.1f}%->{dk_c['1.05']['gated_scan']:.1f}% (g={dk_c['1.05']['g_amp']:.3f}) | "
              f"1.50mm: {dk_c['1.50']['gated_scan']:.1f}% | 1.95mm: {dk_c['1.95']['ungated_scan']:.1f}%->{dk_c['1.95']['gated_scan']:.1f}%")
    summary["suite_c_fft_shift_curve"] = fft_curve
    plot_data["fft_d_grid"] = np.array(d_grid)
    for dk in inhouse:
        plot_data[f"fft_{dk}_ungated"] = np.array([fft_curve[dk][f"{d:.2f}"]["ungated_scan"] for d in d_grid])
        plot_data[f"fft_{dk}_gated"] = np.array([fft_curve[dk][f"{d:.2f}"]["gated_scan"] for d in d_grid])
        plot_data[f"fft_{dk}_gamp"] = np.array([fft_curve[dk][f"{d:.2f}"]["g_amp"] for d in d_grid])

    # --------------------------------------------------------------------------
    # SUITE D: Theorem 2 OOD-Gated JS-OSTTA + Real Adulterant & 17-Day Yan'an Drift
    # --------------------------------------------------------------------------
    print("\n[SUITE D] Theorem 2 JS-OSTTA (9 Extrap Splits) + Real Adulterant & 17-Day Drift...")
    def js_clf(Xtr, ytr, gtr, Xte_ad):
        st_r = compute_unsupervised_repeatability(Xtr, gtr)
        idx = np.sort(np.argsort(st_r)[::-1][:max(10, int(0.40 * Xtr.shape[1]))])
        w = (st_r[idx] / (np.max(st_r[idx]) + 1e-12)) ** 0.5
        Xp_tr, Xp_te = Xtr[:, idx] * w, Xte_ad[:, idx] * w
        n_sv = min(200, Xp_tr.shape[0] - 2, Xp_tr.shape[1])
        pca_l = PCA(n_components=n_sv, random_state=SEED).fit(Xp_tr) if Xp_tr.shape[1] > 220 else None
        Xli_tr = pca_l.transform(Xp_tr) if pca_l else Xp_tr
        Xli_te = pca_l.transform(Xp_te) if pca_l else Xp_te
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Xli_tr, ytr)
        zsc = StandardScaler().fit(lda.transform(Xli_tr))
        Ftr = np.hstack([Xp_tr, 2.0 * zsc.transform(lda.transform(Xli_tr))])
        Fte = np.hstack([Xp_te, 2.0 * zsc.transform(lda.transform(Xli_te))])
        return SVC(kernel="rbf", C=10.0, gamma="scale", random_state=SEED).fit(Ftr, ytr).predict(Fte)

    extrap_d = {}
    for dk, cd in inhouse.items():
        X_tf = extract_views(cd["ra"], cd["rr"])["Strictly_TF_Fusion"]
        y, g, dt_p = cd["y"], cd["g"], cd["dt_p"]
        p_dt = {gi: float(np.mean(dt_p[g == gi])) for gi in np.unique(g)}
        p_y = {gi: y[g == gi][0] for gi in np.unique(g)}
        acc_modes, gams = {"frozen": [], "full": [], "js": []}, []
        for mode_s in ("mid", "thin", "thick"):
            tr_m = np.zeros(len(y), dtype=bool)
            for cls in np.unique(y):
                cgs = sorted([gi for gi, yc in p_y.items() if yc == cls], key=lambda gi: p_dt[gi])
                n_tr = max(2, int(round(0.6 * len(cgs))))
                lo = (len(cgs) - n_tr) // 2
                keep = set(cgs[lo:lo+n_tr]) if mode_s == "mid" else (set(cgs[:n_tr]) if mode_s == "thin" else set(cgs[-n_tr:]))
                for i in range(len(y)):
                    if g[i] in keep:
                        tr_m[i] = True
            te_m = ~tr_m
            for md in ("frozen", "full", "js"):
                pr_t, gam_v, _ = eval_james_stein_tta(X_tf[tr_m], y[tr_m], g[tr_m], X_tf[te_m], js_clf, tta_gamma_mode=md)
                acc_modes[md].append(float(accuracy_score(y[te_m], pr_t) * 100.0))
                if md == "js":
                    gams.append(gam_v)
        extrap_d[dk] = {
            "Frozen": round(float(np.mean(acc_modes["frozen"])), 2),
            "Naive_Full_TTA": round(float(np.mean(acc_modes["full"])), 2),
            "JS_OSTTA": round(float(np.mean(acc_modes["js"])), 2),
            "gamma_js_mean": round(float(np.mean(gams)), 3),
        }

    # Real Adulterant Dian-Zaoren (u0) & 17-day Yan'an Drift (u4) vs Ziziphi 0607
    probe_local = np.load(OUT_PILOT_DIR / "local_unused_20260521_probe.npz", allow_pickle=True)
    sz = inhouse["Ziziphi_Spinosae_Semen"]
    X_sz = extract_views(sz["ra"], sz["rr"])["Strictly_TF_Fusion"]
    u0_ok = probe_local["u0__qc_ok"].astype(bool)
    u4_ok = probe_local["u4__qc_ok"].astype(bool)
    X_dian = extract_views(probe_local["u0__ra"][u0_ok], probe_local["u0__rr"][u0_ok])["Strictly_TF_Fusion"]
    X_yanan = extract_views(probe_local["u4__ra"][u4_ok], probe_local["u4__rr"][u4_ok])["Strictly_TF_Fusion"]

    # Out-of-fold ID Q_res distribution vs Dian-Zaoren and Yan'an 0521
    sp_sz = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_sz, sz["y"], sz["g"]))
    Q_id_oof = np.zeros(len(sz["y"]), dtype=np.float64)
    T2_id_oof = np.zeros(len(sz["y"]), dtype=np.float64)
    for tr, te in sp_sz:
        sc_f = StandardScaler().fit(X_sz[tr])
        Xtr_s, Xte_s = sc_f.transform(X_sz[tr]), sc_f.transform(X_sz[te])
        pca_f = PCA(n_components=0.95, random_state=SEED).fit(Xtr_s)
        qtr = np.sum((Xtr_s - pca_f.inverse_transform(pca_f.transform(Xtr_s))) ** 2, axis=1)
        q95 = float(np.quantile(qtr, 0.95))
        Q_id_oof[te] = np.sum((Xte_s - pca_f.inverse_transform(pca_f.transform(Xte_s))) ** 2, axis=1) / q95
        npc = min(48, Xtr_s.shape[0] - 2)
        pca_l = PCA(n_components=npc, random_state=SEED).fit(Xtr_s)
        lda_f = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(pca_l.transform(Xtr_s), sz["y"][tr])
        Ztr_l, Zte_l = lda_f.transform(pca_l.transform(Xtr_s)), lda_f.transform(pca_l.transform(Xte_s))
        t95 = float(np.quantile(np.sum(Ztr_l ** 2, axis=1), 0.95))
        T2_id_oof[te] = np.sum(Zte_l ** 2, axis=1) / max(t95, 1e-8)

    sc_full_sz = StandardScaler().fit(X_sz)
    X_sz_s = sc_full_sz.transform(X_sz)
    pca_full = PCA(n_components=0.95, random_state=SEED).fit(X_sz_s)
    q95_full = float(np.quantile(np.sum((X_sz_s - pca_full.inverse_transform(pca_full.transform(X_sz_s))) ** 2, axis=1), 0.95))
    tau_99 = float(np.quantile(Q_id_oof, 0.99))
    Q_dian = np.sum((sc_full_sz.transform(X_dian) - pca_full.inverse_transform(pca_full.transform(sc_full_sz.transform(X_dian)))) ** 2, axis=1) / q95_full
    Q_yanan = np.sum((sc_full_sz.transform(X_yanan) - pca_full.inverse_transform(pca_full.transform(sc_full_sz.transform(X_yanan)))) ** 2, axis=1) / q95_full

    plot_data["ood_sz_id_Q"] = Q_id_oof
    plot_data["ood_dian_Q"] = Q_dian
    plot_data["ood_yanan_Q"] = Q_yanan
    plot_data["ood_tau_q99"] = np.array([tau_99])

    summary["suite_d_ood_js_ostta_and_adulterant"] = {
        "inhouse_9_extrap": extrap_d,
        "dian_zaoren_adulterant": {
            "tau_q99_oof": round(tau_99, 3),
            "id_oof_q_med": round(float(np.median(Q_id_oof)), 3),
            "dian_q_min_med_max": [round(float(np.min(Q_dian)), 2), round(float(np.median(Q_dian)), 2), round(float(np.max(Q_dian)), 2)],
            "dian_blocked_pct": round(float(np.mean(Q_dian > tau_99) * 100.0), 1),
            "auroc_Q": round(float(roc_auc_score(np.r_[np.zeros(len(Q_id_oof)), np.ones(len(Q_dian))], np.r_[Q_id_oof, Q_dian])), 4),
        },
        "yanan_17day_unseen_origin": {
            "n_scans": int(len(Q_yanan)),
            "yanan_q_min_med_max": [round(float(np.min(Q_yanan)), 2), round(float(np.median(Q_yanan)), 2), round(float(np.max(Q_yanan)), 2)],
            "yanan_blocked_pct": round(float(np.mean(Q_yanan > tau_99) * 100.0), 1),
            "auroc_Q": round(float(roc_auc_score(np.r_[np.zeros(len(Q_id_oof)), np.ones(len(Q_yanan))], np.r_[Q_id_oof, Q_yanan])), 4),
        },
    }
    print("  [Suite D]", summary["suite_d_ood_js_ostta_and_adulterant"]["dian_zaoren_adulterant"])

    # --------------------------------------------------------------------------
    # SUITE E: Multi-Alpha Group-CV+ Conformal Across All 6 Cohorts
    # --------------------------------------------------------------------------
    print("\n[SUITE E] Multi-Alpha Group-CV+ Conformal Calibration (alpha=0.05, 0.10, 0.15, 0.20)...")
    alphas = (0.05, 0.10, 0.15, 0.20)
    conf_jobs = [
        ("Astragali_Radix", extract_views(inhouse["Astragali_Radix"]["ra"], inhouse["Astragali_Radix"]["rr"])["Strictly_TF_Fusion"], inhouse["Astragali_Radix"]["y"], inhouse["Astragali_Radix"]["g"], 5),
        ("Ziziphi_Spinosae_Semen", extract_views(inhouse["Ziziphi_Spinosae_Semen"]["ra"], inhouse["Ziziphi_Spinosae_Semen"]["rr"])["Strictly_TF_Fusion"], inhouse["Ziziphi_Spinosae_Semen"]["y"], inhouse["Ziziphi_Spinosae_Semen"]["g"], 5),
        ("Gastrodia_elata", extract_views(inhouse["Gastrodia_elata"]["ra"], inhouse["Gastrodia_elata"]["rr"])["Strictly_TF_Fusion"], inhouse["Gastrodia_elata"]["y"], inhouse["Gastrodia_elata"]["g"], 5),
        ("RDG_KidneyStones", np.hstack([rdg["views"]["V_amp"], rdg["views"]["V_cep"]]), rdg["y"], rdg["g"], 4),
        ("Zenodo_Luo2026_Polymers", luo["views"]["V_inv"], luo["y"], luo["g"], 5),
        ("Mendeley_2026_Ginseng", m26["views"]["V_amp"], m26["y"], m26["g"], 6),
    ]
    conf_res = Parallel(n_jobs=6, prefer="processes")(
        delayed(_conformal_worker)(*cj, alphas, SEED) for cj in conf_jobs
    )
    for nm, cr in conf_res:
        summary["suite_e_multi_alpha_conformal"][nm] = cr
        print(f"  [Conformal {nm:22s}] a=0.10: Naive={cr['alpha_0.10']['naive_scan_cov']:.1f}% | GrpSplit={cr['alpha_0.10']['group_split_cov']:.1f}% | "
              f"GroupCV+={cr['alpha_0.10']['group_cv_plus_cov']:.1f}% (size={cr['alpha_0.10']['group_cv_plus_size']:.2f}, sing={cr['alpha_0.10']['singleton_rate_pct']:.1f}%, singAcc={cr['alpha_0.10']['singleton_acc_pct']}%)")

    # --------------------------------------------------------------------------
    # SUITE F: Leak-Free Out-of-Fold Bounds & 100-Iteration Group Y-Scrambling
    # --------------------------------------------------------------------------
    print("\n[SUITE F] Out-of-Fold Bayes Bounds & 100-Iteration Group-Permuted Y-Scrambling...")
    for nm, pdict in [
        ("Astragali_Radix", inhouse["Astragali_Radix"]),
        ("Ziziphi_Spinosae_Semen", inhouse["Ziziphi_Spinosae_Semen"]),
        ("Gastrodia_elata", inhouse["Gastrodia_elata"]),
        ("RDG_KidneyStones", rdg),
        ("Zenodo_Luo2026_Polymers", luo),
        ("Mendeley_2026_Ginseng", m26),
    ]:
        X_all = np.hstack([pdict["views"][k] / np.sqrt(pdict["views"][k].shape[1]) for k in sorted(pdict["views"].keys())])
        summary["suite_f_oob_bounds_and_yscramble"][nm] = compute_rigorous_oob_bounds(X_all, pdict["y"], pdict["g"], seed=SEED)
        print(f"  [Bounds {nm:22s}] ScanCH<={summary['suite_f_oob_bounds_and_yscramble'][nm]['scan_cover_hart_ceiling_pct']:.2f}% | "
              f"GrpCH<={summary['suite_f_oob_bounds_and_yscramble'][nm]['group_cover_hart_ceiling_pct']:.2f}% | "
              f"OOF-BhatDist={summary['suite_f_oob_bounds_and_yscramble'][nm]['oof_min_bhat_dist']:.2f} | OOF-SNR={summary['suite_f_oob_bounds_and_yscramble'][nm]['oof_fisher_snr']:.2f}")

    # 100-Iteration Group-Permuted Y-Scrambling on the 3 in-house matrices
    yscram_res = {}
    for dk, cd in inhouse.items():
        X_full = np.hstack([cd["views"][k] / np.sqrt(cd["views"][k].shape[1]) for k in sorted(cd["views"].keys())])
        sc_x = StandardScaler().fit(X_full)
        Xn = sc_x.transform(X_full)
        ug, g_idx = np.unique(cd["g"], return_inverse=True)
        y_grp_orig = np.array([cd["y"][cd["g"] == u][0] for u in ug])
        sp5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xn, cd["y"], cd["g"]))
        null_accs = Parallel(n_jobs=N_JOBS, prefer="processes")(
            delayed(_yscramble_worker)(Xn, y_grp_orig, g_idx, sp5, 1000 + it) for it in range(100)
        )
        null_arr = np.array(null_accs)
        obs_acc = summary["suite_a_inhouse_10seed"][dk]["V3_ShieldNet_Gated"]["scan_mean"]
        p_perm = (float(np.sum(null_arr >= obs_acc)) + 1.0) / 101.0
        yscram_res[dk] = {
            "observed_v3_scan": obs_acc,
            "null_mean": round(float(null_arr.mean()), 2),
            "null_sd": round(float(null_arr.std()), 2),
            "null_max": round(float(null_arr.max()), 2),
            "p_value": round(p_perm, 4),
        }
        plot_data[f"yscram_{dk}"] = null_arr
        print(f"  [Y-Scramble 100-iter {dk:22s}] Null={null_arr.mean():.2f}±{null_arr.std():.2f}% (max={null_arr.max():.2f}%) vs V3={obs_acc:.2f}% (p={p_perm:.4f})")
    summary["suite_f_oob_bounds_and_yscramble"]["group_y_scrambling_100"] = yscram_res

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT_MASTER_DIR / "V3_Master_Summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(OUT_MASTER_DIR / "V3_Plot_Data.npz", **plot_data)
    print(f"\n[DONE in {summary['elapsed_sec']:.1f}s] Saved V3_Master_Summary.json & V3_Plot_Data.npz -> {OUT_MASTER_DIR}")


if __name__ == "__main__":
    main()
