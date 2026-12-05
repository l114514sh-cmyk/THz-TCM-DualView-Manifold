# -*- coding: utf-8 -*-
"""
V4.1 Scientific Audit & External Baselines Addendum:
  1. Exact 6-cohort sample & physical Thin<->Thick optical-path accounting
  2. Clean apples-to-apples Leakage Audit across all 6 cohorts (RBF-SVM, Luo within-pre)
  3. Complete external baselines (PLS-DA, Random Forest, Regularized MLP) + zero-blank Table 2 metrics
  4. Aligned 10-seed 4-step ablation matching Table 2 at Step 4
  5. Gate sensitivity sweep (eta in {2,4,6,10,15} x tau_mult in {1.00, 1.10, 1.25} * q98)
  6. Expanded 21-class Within-Lab OOD (DD-SIMCA, PLS-DA T2+Q, LDA-T2, PCA-Q, U_prob) + Joint (Q+U) JS-TTA
  7. Physical THz spectra, dynamic range (DR), and ±30% FFT vs rho_TF invariance curves
"""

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
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances, manhattan_distances
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
print = functools.partial(print, flush=True)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUT_V4_DIR = PROJECT_DIR / "05_实验结果" / "V4_Master"
V4_JSON = OUT_V4_DIR / "V4_Master_Summary.json"

sys.path.insert(0, str(SCRIPT_DIR))
from run_chemolab_v2_master import compute_pellet_vote, compute_unsupervised_repeatability, extract_views
from run_chemolab_v23_p0_p1_p2 import invert_raw_td_batch
from run_v3_math_breakthrough_opt import (
    SEED,
    build_multiview_bank,
    load_inhouse_with_td,
    load_luo2026,
    load_mendeley2026,
    load_rdg_stones,
)
from run_v4_lean_master import InductiveShiftGatedMKF, N_JOBS, SEEDS_10, build_v4_physics_views


def fit_predict_plsda(Xtr, ytr, Xte, gtr=None, seed=42):
    classes = np.unique(ytr)
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    max_nc = min(16, Xtr_s.shape[0] - 3, Xtr_s.shape[1])
    cand_nc = [nc for nc in (2, 4, 6, 8, 12, 16) if nc <= max_nc] or [max(1, max_nc)]

    best_nc = cand_nc[0]
    if len(cand_nc) > 1 and len(np.unique(ytr)) >= 2:
        if gtr is not None and len(np.unique(gtr)) >= 6:
            sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(Xtr_s, ytr, gtr))
        else:
            sp = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(Xtr_s, ytr))
        best_acc = -1.0
        for nc in cand_nc:
            oof = np.empty_like(ytr)
            for itr, iva in sp:
                if len(np.unique(ytr[itr])) < len(classes):
                    continue
                nc_i = min(nc, len(itr) - 2, Xtr_s.shape[1])
                oh = np.eye(len(classes))[np.searchsorted(classes, ytr[itr])]
                pls = PLSRegression(n_components=max(1, nc_i), scale=False).fit(Xtr_s[itr], oh)
                pred_c = pls.predict(Xtr_s[iva])
                oof[iva] = classes[np.argmax(pred_c, axis=1)]
            acc = accuracy_score(ytr, oof)
            if acc > best_acc + 1e-9:
                best_acc, best_nc = acc, nc

    oh_full = np.eye(len(classes))[np.searchsorted(classes, ytr)]
    pls_full = PLSRegression(n_components=max(1, best_nc), scale=False).fit(Xtr_s, oh_full)
    return classes[np.argmax(pls_full.predict(Xte_s), axis=1)]


def fit_predict_rf(Xtr, ytr, Xte, seed=42):
    sc = StandardScaler().fit(Xtr)
    clf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1).fit(sc.transform(Xtr), ytr)
    return clf.predict(sc.transform(Xte))


def fit_predict_mlp(Xtr, ytr, Xte, seed=42):
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    npc = min(64, Xtr_s.shape[0] - 2, Xtr_s.shape[1])
    pca = PCA(n_components=max(2, npc), random_state=seed).fit(Xtr_s)
    Ztr, Zte = pca.transform(Xtr_s), pca.transform(Xte_s)
    clf = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1.0, max_iter=300, random_state=seed).fit(Ztr, ytr)
    return clf.predict(Zte)


def _ext_inhouse_worker(dk, cd, sd):
    y, g = cd["y"], cd["g"]
    sp5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(cd["ra"], y, g))
    X_inv = cd["views"]["V_inv"]
    X_comb = np.hstack([
        cd["views"]["V_inv"] / np.sqrt(cd["views"]["V_inv"].shape[1]),
        cd["views"]["V_amp"] / np.sqrt(cd["views"]["V_amp"].shape[1]),
    ])
    oof_pls = np.empty_like(y)
    oof_rf = np.empty_like(y)
    oof_mlp = np.empty_like(y)
    for fi, (tr, te) in enumerate(sp5, 1):
        oof_pls[te] = fit_predict_plsda(X_inv[tr], y[tr], X_inv[te], gtr=g[tr], seed=sd + fi)
        oof_rf[te] = fit_predict_rf(X_comb[tr], y[tr], X_comb[te], seed=sd + fi)
        oof_mlp[te] = fit_predict_mlp(X_comb[tr], y[tr], X_comb[te], seed=sd + fi)

    def m_eval(oof):
        return {
            "scan": round(float(accuracy_score(y, oof) * 100.0), 2),
            "pellet": round(float(compute_pellet_vote(y, oof, g)[0]), 2),
            "macro_f1": round(float(f1_score(y, oof, average="macro") * 100.0), 2),
        }
    return dk, sd, {"PLS_DA": m_eval(oof_pls), "Random_Forest": m_eval(oof_rf), "Reg_MLP": m_eval(oof_mlp)}


def _abl10_worker(dk, cd, sd):
    """Aligned 10-seed 4-step ablation matching Table 2 exactly at Step 4."""
    y, g = cd["y"], cd["g"]
    sp5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(cd["ra"], y, g))
    X_s1 = cd["views"]["V_amp"]
    X_s2 = np.hstack([
        cd["views"]["V_amp"] / np.sqrt(cd["views"]["V_amp"].shape[1]),
        cd["views"]["V_inv"] / np.sqrt(cd["views"]["V_inv"].shape[1]),
    ])
    oof1, oof2, oof3 = np.empty_like(y), np.empty_like(y), np.empty_like(y)
    for fi, (tr, te) in enumerate(sp5, 1):
        sc1 = StandardScaler().fit(X_s1[tr])
        oof1[te] = SVC(C=10.0, gamma="scale", random_state=sd).fit(sc1.transform(X_s1[tr]), y[tr]).predict(sc1.transform(X_s1[te]))
        sc2 = StandardScaler().fit(X_s2[tr])
        oof2[te] = SVC(C=10.0, gamma="scale", random_state=sd).fit(sc2.transform(X_s2[tr]), y[tr]).predict(sc2.transform(X_s2[te]))

        in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=sd + 11 + fi).split(cd["ra"][tr], y[tr], g[tr]))
        bf, ba = float(np.max(cd["freq"])), -1.0
        for fh in (float(np.max(cd["freq"])), 0.85, 0.78):
            fm = cd["freq"] <= fh + 1e-4
            vb = build_v4_physics_views(cd["ra"][:, fm], cd["rr"][:, fm], cd["freq"][fm], sg_w=17)
            Xc = np.hstack([vb[k] / np.sqrt(vb[k].shape[1]) for k in sorted(vb.keys())])
            oi = np.empty_like(y[tr])
            for itr, iva in in_sp:
                sci = StandardScaler().fit(Xc[tr][itr])
                oi[iva] = SVC(C=10.0, gamma="scale", random_state=sd).fit(sci.transform(Xc[tr][itr]), y[tr][itr]).predict(sci.transform(Xc[tr][iva]))
            acc = accuracy_score(y[tr], oi)
            if acc > ba + 1e-9:
                ba, bf = acc, fh
        fm = cd["freq"] <= bf + 1e-4
        vb = build_v4_physics_views(cd["ra"][:, fm], cd["rr"][:, fm], cd["freq"][fm], sg_w=17)
        Xc = np.hstack([vb[k] / np.sqrt(vb[k].shape[1]) for k in sorted(vb.keys())])
        sc3 = StandardScaler().fit(Xc[tr])
        oof3[te] = SVC(C=10.0, gamma="scale", random_state=sd).fit(sc3.transform(Xc[tr]), y[tr]).predict(sc3.transform(Xc[te]))

    def ev(oof):
        return {"scan": round(float(accuracy_score(y, oof) * 100.0), 2),
                "pellet": round(float(compute_pellet_vote(y, oof, g)[0]), 2)}
    return dk, sd, {"1_Vamp": ev(oof1), "2_Vamp_plus_Vinv": ev(oof2), "3_3View_plus_Prune": ev(oof3)}


def _agg_10seed(raw_list, keys, metrics):
    by_dk = {}
    for dk, sd, out in raw_list:
        by_dk.setdefault(dk, {})[sd] = out
    res = {}
    for dk in keys:
        res[dk] = {}
        for m in metrics:
            sc_a = np.array([by_dk[dk][s][m]["scan"] for s in SEEDS_10])
            pl_a = np.array([by_dk[dk][s][m]["pellet"] for s in SEEDS_10])
            entry = {
                "scan_mean": round(float(sc_a.mean()), 2),
                "scan_sd": round(float(sc_a.std()), 2),
                "pellet_mean": round(float(pl_a.mean()), 2),
                "pellet_sd": round(float(pl_a.std()), 2),
            }
            if "macro_f1" in by_dk[dk][42][m]:
                f1_a = np.array([by_dk[dk][s][m]["macro_f1"] for s in SEEDS_10])
                entry["macro_f1_mean"] = round(float(f1_a.mean()), 2)
            res[dk][m] = entry
    return res


def run_clean_leakage_audit(inhouse, rdg, luo, m26):
    """Exact same classifier (StandardScaler + RBF-SVM C=10) on Random Scan/Pixel CV vs Object-Grouped CV."""
    def svm_cv(X, y, splits):
        oof = np.empty_like(y)
        for tr, te in splits:
            sc = StandardScaler().fit(X[tr])
            oof[te] = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
        return round(float(accuracy_score(y, oof) * 100.0), 2)

    out = {}
    for dk, cd in inhouse.items():
        X = np.hstack([cd["ra"], cd["rr"]])
        y, g = cd["y"], cd["g"]
        sp_rand = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
        sp_grp = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, g))
        r_acc, g_acc = svm_cv(X, y, sp_rand), svm_cv(X, y, sp_grp)
        out[dk] = {"random_scan_acc": r_acc, "grouped_scan_acc": g_acc, "inflation_pct": round(r_acc - g_acc, 2)}

    # RDG (4-fold random pixel vs 4-fold stone-grouped)
    Xr = np.hstack([rdg["ra"], rdg["rr"]])
    sp_rr = list(StratifiedKFold(4, shuffle=True, random_state=SEED).split(Xr, rdg["y"]))
    sp_rg = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(Xr, rdg["y"], rdg["g"]))
    rr_a, rg_a = svm_cv(Xr, rdg["y"], sp_rr), svm_cv(Xr, rdg["y"], sp_rg)
    out["RDG_KidneyStones"] = {"random_scan_acc": rr_a, "grouped_scan_acc": rg_a, "inflation_pct": round(rr_a - rg_a, 2)}

    # Luo 2026 strictly within baseline `pre` state (650 scans, 26 mountings) -> zero cross-day shift confounding
    pre_m = luo["state"] == "pre"
    Xl = luo["views"]["V_amp"][pre_m]
    yl, gl = luo["y"][pre_m], luo["g"][pre_m]
    sp_lr = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xl, yl))
    sp_lg = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xl, yl, gl))
    lr_a, lg_a = svm_cv(Xl, yl, sp_lr), svm_cv(Xl, yl, sp_lg)
    out["Luo_2026_PreStateOnly"] = {"random_scan_acc": lr_a, "grouped_scan_acc": lg_a, "inflation_pct": round(lr_a - lg_a, 2)}

    # Mendeley 2026 (6-fold random scan vs official 6 tablet-disjoint folds)
    Xm = np.hstack([m26["ra"], m26["rr"]])
    sp_mr = list(StratifiedKFold(6, shuffle=True, random_state=SEED).split(Xm, m26["y"]))
    sp_mg = [(m26["fold_id"] != fi, m26["fold_id"] == fi) for fi in range(1, 7)]
    mr_a, mg_a = svm_cv(Xm, m26["y"], sp_mr), svm_cv(Xm, m26["y"], sp_mg)
    out["Mendeley_2026"] = {"random_scan_acc": mr_a, "grouped_scan_acc": mg_a, "inflation_pct": round(mr_a - mg_a, 2)}
    return out


def eval_expanded_ood_21(X_feat, y, groups, lab_name):
    """Add DD-SIMCA (Pomerantsev 2008) and PLS-DA (T2+Q) alongside LDA-T2, PCA-Q, and Kernel U_prob."""
    classes = np.unique(y)
    metrics_list = ("LDA_T2", "DD_SIMCA", "PLS_T2Q", "PCA_Q", "U_prob")
    aucs = {m: [] for m in metrics_list}
    per_cls = {}
    for ood_cls in classes:
        id_m = y != ood_cls
        ood_m = y == ood_cls
        id_grps = np.unique(groups[id_m])
        id_cls_per_g = np.array([y[groups == g][0] for g in id_grps])
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
        tr_idx_g, te_idx_g = next(skf.split(id_grps, id_cls_per_g))
        tr_g_set, te_g_set = set(id_grps[tr_idx_g]), set(id_grps[te_idx_g])
        tr_mask = np.array([g in tr_g_set for g in groups])
        te_id_mask = np.array([g in te_g_set for g in groups])

        sc = StandardScaler().fit(X_feat[tr_mask])
        Xtr_s, Xid_s, Xood_s = sc.transform(X_feat[tr_mask]), sc.transform(X_feat[te_id_mask]), sc.transform(X_feat[ood_m])

        # 1) LDA-T2
        npc_l = min(64, Xtr_s.shape[0] - 2, Xtr_s.shape[1])
        pca_l = PCA(n_components=npc_l, random_state=SEED).fit(Xtr_s)
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(pca_l.transform(Xtr_s), y[tr_mask])
        Ztr_l = lda.transform(pca_l.transform(Xtr_s))
        t2_sd = np.maximum(Ztr_l.std(axis=0), 1e-6)
        t2_id = np.sum((lda.transform(pca_l.transform(Xid_s)) / t2_sd) ** 2, axis=1)
        t2_ood = np.sum((lda.transform(pca_l.transform(Xood_s)) / t2_sd) ** 2, axis=1)

        # 2) PCA-Q & DD-SIMCA (h/h0 + v/v0 in 95% PCA space)
        pca_q = PCA(n_components=min(0.95, min(Xtr_s.shape[0] - 2, Xtr_s.shape[1] - 1)), random_state=SEED).fit(Xtr_s)
        T_tr = pca_q.transform(Xtr_s)
        T_id = pca_q.transform(Xid_s)
        T_ood = pca_q.transform(Xood_s)
        lam = np.maximum(pca_q.explained_variance_, 1e-12)
        h_tr = np.sum((T_tr ** 2) / lam, axis=1)
        h_id = np.sum((T_id ** 2) / lam, axis=1)
        h_ood = np.sum((T_ood ** 2) / lam, axis=1)
        v_tr = np.sum((Xtr_s - pca_q.inverse_transform(T_tr)) ** 2, axis=1)
        v_id = np.sum((Xid_s - pca_q.inverse_transform(T_id)) ** 2, axis=1)
        v_ood = np.sum((Xood_s - pca_q.inverse_transform(T_ood)) ** 2, axis=1)
        h0 = max(float(np.mean(h_tr)), 1e-12)
        v0 = max(float(np.mean(v_tr)), 1e-12)
        dd_id = h_id / h0 + v_id / v0
        dd_ood = h_ood / h0 + v_ood / v0

        # 3) PLS-DA (T2 + Q_X)
        id_cls_u = np.unique(y[tr_mask])
        nc_p = min(len(id_cls_u) + 3, 8, Xtr_s.shape[0] - 2, Xtr_s.shape[1])
        oh_tr = np.eye(len(id_cls_u))[np.searchsorted(id_cls_u, y[tr_mask])]
        pls = PLSRegression(n_components=max(2, nc_p), scale=False).fit(Xtr_s, oh_tr)
        Tp_tr = pls.transform(Xtr_s)
        Tp_id = pls.transform(Xid_s)
        Tp_ood = pls.transform(Xood_s)
        tp_var = np.maximum(Tp_tr.var(axis=0), 1e-12)
        pt2_tr = np.sum((Tp_tr ** 2) / tp_var, axis=1)
        pt2_id = np.sum((Tp_id ** 2) / tp_var, axis=1)
        pt2_ood = np.sum((Tp_ood ** 2) / tp_var, axis=1)
        P_load = pls.x_loadings_
        qx_tr = np.sum((Xtr_s - Tp_tr @ P_load.T) ** 2, axis=1)
        qx_id = np.sum((Xid_s - Tp_id @ P_load.T) ** 2, axis=1)
        qx_ood = np.sum((Xood_s - Tp_ood @ P_load.T) ** 2, axis=1)
        pt2_95 = max(float(np.quantile(pt2_tr, 0.95)), 1e-12)
        qx_95 = max(float(np.quantile(qx_tr, 0.95)), 1e-12)
        pls_id = pt2_id / pt2_95 + qx_id / qx_95
        pls_ood = pt2_ood / pt2_95 + qx_ood / qx_95

        # 4) Kernel U_prob = 1 - max_c p_c
        clf = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=SEED).fit(Xtr_s, y[tr_mask])
        u_id = 1.0 - np.max(clf.predict_proba(Xid_s), axis=1)
        u_ood = 1.0 - np.max(clf.predict_proba(Xood_s), axis=1)

        def obj_auc(s_id, s_ood):
            o_id = [float(np.mean(s_id[groups[te_id_mask] == g])) for g in np.unique(groups[te_id_mask])]
            o_ood = [float(np.mean(s_ood[groups[ood_m] == g])) for g in np.unique(groups[ood_m])]
            return float(roc_auc_score(np.r_[np.zeros(len(o_id)), np.ones(len(o_ood))], np.r_[o_id, o_ood]))

        res_c = {
            "LDA_T2": round(obj_auc(t2_id, t2_ood), 4),
            "DD_SIMCA": round(obj_auc(dd_id, dd_ood), 4),
            "PLS_T2Q": round(obj_auc(pls_id, pls_ood), 4),
            "PCA_Q": round(obj_auc(v_id, v_ood), 4),
            "U_prob": round(obj_auc(u_id, u_ood), 4),
        }
        for m in metrics_list:
            aucs[m].append(res_c[m])
        per_cls[str(ood_cls)] = res_c

    return {
        "lab": lab_name,
        "n_withheld_classes": int(len(classes)),
        "mean_AUROC": {m: round(float(np.mean(aucs[m])), 4) for m in metrics_list},
        "per_class": per_cls,
    }


def run_suite3b_joint_filter(inhouse):
    """Real physical Thin<->Thick optical-path shifts under 0/10/20% OOD with Joint (PCA-Q OR U_prob) JS-TTA."""
    tta_res = {}
    rng_tta = np.random.default_rng(SEED + 7)
    for dk, cd in inhouse.items():
        X_tf = extract_views(cd["ra"], cd["rr"])["Strictly_TF_Fusion"]
        y, g, dt_p = cd["y"], cd["g"], cd["dt_p"]
        classes = np.unique(y)
        dk_t = {}
        for ood_pct in (0, 10, 20):
            m_frz, m_full, m_bmed, m_q, m_qu = [], [], [], [], []
            id_pass_q, id_pass_qu, ood_rej_q, ood_rej_qu = [], [], [], []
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
                    Xtr_s, Xcb_s = sc.transform(X_tf[tr_m]), sc.transform(X_tf[comb_m])
                    g_tr_id, y_tr_id = g[tr_m], y[tr_m]
                    g_cb, y_cb, is_id_cb = g[comb_m], y[comb_m], te_id_m[comb_m]

                    def fit_pred_tta(X_ad_id, return_u_clf=False, X_tr_sub=None, y_tr_sub=None, g_tr_sub=None):
                        Xs_tr = X_tr_sub if X_tr_sub is not None else Xtr_s
                        ys_tr = y_tr_sub if y_tr_sub is not None else y_tr_id
                        gs_tr = g_tr_sub if g_tr_sub is not None else g_tr_id
                        st_r = compute_unsupervised_repeatability(Xs_tr, gs_tr)
                        idx = np.sort(np.argsort(st_r)[::-1][:max(10, int(0.40 * Xs_tr.shape[1]))])
                        w = (st_r[idx] / (np.max(st_r[idx]) + 1e-12)) ** 0.5
                        Xp_tr, Xp_te = Xs_tr[:, idx] * w, X_ad_id[:, idx] * w
                        npc = min(150, Xp_tr.shape[0] - 2, Xp_tr.shape[1])
                        pl = PCA(n_components=npc, random_state=SEED).fit(Xp_tr) if Xp_tr.shape[1] > 180 else None
                        Xl_tr = pl.transform(Xp_tr) if pl else Xp_tr
                        Xl_te = pl.transform(Xp_te) if pl else Xp_te
                        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Xl_tr, ys_tr)
                        zsc = StandardScaler().fit(lda.transform(Xl_tr))
                        Ft = np.hstack([Xp_tr, 1.5 * zsc.transform(lda.transform(Xl_tr))])
                        Fe = np.hstack([Xp_te, 1.5 * zsc.transform(lda.transform(Xl_te))])
                        svc = SVC(kernel="rbf", C=10.0, gamma="scale", probability=return_u_clf, random_state=SEED).fit(Ft, ys_tr)
                        if return_u_clf:
                            return svc.predict(Fe), 1.0 - np.max(svc.predict_proba(Fe), axis=1)
                        return svc.predict(Fe)

                    # Strictly out-of-fold calibration for BOTH PCA-Q and SVM U_prob
                    in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(Xtr_s, y_tr_id, g_tr_id))
                    q_oof_objs, u_oof_objs = [], []
                    for qi_tr, qi_va in in_sp:
                        sci_q = StandardScaler().fit(X_tf[tr_m][qi_tr])
                        Xqi_tr, Xqi_va = sci_q.transform(X_tf[tr_m][qi_tr]), sci_q.transform(X_tf[tr_m][qi_va])
                        pqi = PCA(n_components=min(0.95, min(Xqi_tr.shape[0] - 2, Xqi_tr.shape[1] - 1)), random_state=SEED).fit(Xqi_tr)
                        q_in = np.sum((Xqi_tr - pqi.inverse_transform(pqi.transform(Xqi_tr))) ** 2, axis=1)
                        q95_i = max(float(np.quantile(q_in, 0.95)), 1e-12)
                        q_va = np.sum((Xqi_va - pqi.inverse_transform(pqi.transform(Xqi_va))) ** 2, axis=1) / q95_i
                        _, u_va = fit_pred_tta(Xqi_va, return_u_clf=True, X_tr_sub=Xqi_tr, y_tr_sub=y_tr_id[qi_tr], g_tr_sub=g_tr_id[qi_tr])
                        for gv in np.unique(g_tr_id[qi_va]):
                            gm = g_tr_id[qi_va] == gv
                            q_oof_objs.append(float(np.mean(q_va[gm])))
                            u_oof_objs.append(float(np.mean(u_va[gm])))

                    tau_q_oof = max(1.5, float(np.quantile(q_oof_objs, 0.98)) * 1.15)
                    tau_u_oof = float(np.quantile(u_oof_objs, 0.92))

                    pca_q = PCA(n_components=min(0.95, min(Xtr_s.shape[0] - 2, Xtr_s.shape[1] - 1)), random_state=SEED).fit(Xtr_s)
                    q_tr = np.sum((Xtr_s - pca_q.inverse_transform(pca_q.transform(Xtr_s))) ** 2, axis=1)
                    q95 = max(float(np.quantile(q_tr, 0.95)), 1e-12)
                    q_cb_scan = np.sum((Xcb_s - pca_q.inverse_transform(pca_q.transform(Xcb_s))) ** 2, axis=1) / q95
                    _, u_cb_scan = fit_pred_tta(Xcb_s, return_u_clf=True)

                    q_cb_obj, u_cb_obj = np.zeros(len(Xcb_s)), np.zeros(len(Xcb_s))
                    for gi in np.unique(g_cb):
                        gm = g_cb == gi
                        q_cb_obj[gm] = float(np.mean(q_cb_scan[gm]))
                        u_cb_obj[gm] = float(np.mean(u_cb_scan[gm]))

                    p_frz = fit_pred_tta(Xcb_s[is_id_cb])
                    dmu_full = Xcb_s.mean(axis=0, keepdims=True)
                    p_full = fit_pred_tta((Xcb_s - dmu_full)[is_id_cb])

                    if float(np.median(q_cb_obj)) <= tau_q_oof:
                        gam_bm = max(0.0, 1.0 - (Xtr_s.shape[1] / max(1, len(Xcb_s))) / (float(np.sum(dmu_full ** 2)) + 1e-12))
                        p_bmed = fit_pred_tta((Xcb_s - gam_bm * dmu_full)[is_id_cb])
                    else:
                        p_bmed = p_frz

                    def run_js(pass_mask):
                        if np.sum(pass_mask) >= 5:
                            dmu_cl = Xcb_s[pass_mask].mean(axis=0, keepdims=True)
                            gam_cl = max(0.0, 1.0 - (Xtr_s.shape[1] / max(1, int(np.sum(pass_mask)))) / (float(np.sum(dmu_cl ** 2)) + 1e-12))
                        else:
                            dmu_cl, gam_cl = np.zeros((1, Xtr_s.shape[1])), 0.0
                        return fit_pred_tta((Xcb_s - gam_cl * dmu_cl)[is_id_cb])

                    pass_q = q_cb_obj <= tau_q_oof
                    pass_qu = (q_cb_obj <= tau_q_oof) & (u_cb_obj <= tau_u_oof)
                    p_q = run_js(pass_q)
                    p_qu = run_js(pass_qu)

                    id_pass_q.append(float(np.mean(pass_q[is_id_cb]) * 100.0))
                    id_pass_qu.append(float(np.mean(pass_qu[is_id_cb]) * 100.0))
                    if np.any(~is_id_cb):
                        ood_rej_q.append(float(np.mean(~pass_q[~is_id_cb]) * 100.0))
                        ood_rej_qu.append(float(np.mean(~pass_qu[~is_id_cb]) * 100.0))

                    m_frz.append(accuracy_score(y_cb[is_id_cb], p_frz) * 100.0)
                    m_full.append(accuracy_score(y_cb[is_id_cb], p_full) * 100.0)
                    m_bmed.append(accuracy_score(y_cb[is_id_cb], p_bmed) * 100.0)
                    m_q.append(accuracy_score(y_cb[is_id_cb], p_q) * 100.0)
                    m_qu.append(accuracy_score(y_cb[is_id_cb], p_qu) * 100.0)

            dk_t[f"ood_{ood_pct}pct"] = {
                "ID_Frozen": round(float(np.mean(m_frz)), 2),
                "ID_Naive_Full_TTA": round(float(np.mean(m_full)), 2),
                "ID_BatchMedian_TTA": round(float(np.mean(m_bmed)), 2),
                "ID_PCAQ_JSTTA": round(float(np.mean(m_q)), 2),
                "ID_Joint_QU_JSTTA": round(float(np.mean(m_qu)), 2),
                "ID_Pass_Q_pct": round(float(np.mean(id_pass_q)), 1),
                "ID_Pass_QU_pct": round(float(np.mean(id_pass_qu)), 1),
                "OOD_Reject_Q_pct": round(float(np.mean(ood_rej_q)), 1) if ood_rej_q else None,
                "OOD_Reject_QU_pct": round(float(np.mean(ood_rej_qu)), 1) if ood_rej_qu else None,
            }
        tta_res[dk] = dk_t
        print(f"  [Joint QU TTA {dk:22s}] 20% OOD: Q_rej={dk_t['ood_20pct']['OOD_Reject_Q_pct']}% vs QU_rej={dk_t['ood_20pct']['OOD_Reject_QU_pct']}% | "
              f"ID Acc Q={dk_t['ood_20pct']['ID_PCAQ_JSTTA']:.2f}% QU={dk_t['ood_20pct']['ID_Joint_QU_JSTTA']:.2f}%")
    return tta_res


def run_gate_sensitivity_and_physics(inhouse, v4_sum):
    """Sweep gate slope eta and tau multiplier + extract physical THz spectra & Jepsen DR curves."""
    d_grid = [1.05, 1.20, 1.35, 1.50, 1.65, 1.80, 1.95]
    etas = [2.0, 4.0, 6.0, 10.0, 15.0]
    tau_mults = [1.00, 1.10, 1.25]  # relative to q_0.98 (default 1.25)

    sens_out = {}
    phys_npz = {}
    raw_td_cache = np.load(PROJECT_DIR / "05_实验结果" / "CHEMOLAB_V2" / "CHEMOLAB_V23_RawTD_Aligned_Cache.npz", allow_pickle=True)

    for dk, cd in inhouse.items():
        y, g, freq = cd["y"], cd["g"], cd["freq"]
        # Physical spectra + Jepsen & Fischer Dynamic Range
        E_ref = raw_td_cache[f"{dk}__E_ref_q"].astype(np.float64)
        E_sam = raw_td_cache[f"{dk}__E_sam_q"].astype(np.float64)
        t_ps = raw_td_cache[f"{dk}__t_ps"].astype(np.float64)
        dt = float(t_ps[1] - t_ps[0])
        rf = np.fft.rfftfreq(len(t_ps), d=dt)
        hi_nf = rf >= 3.5

        dr_ref_list, dr_sam_list = [], []
        for i in range(len(E_ref)):
            mr = np.abs(np.fft.rfft(E_ref[i]))
            ms = np.abs(np.fft.rfft(E_sam[i]))
            nf = max(float(np.mean(mr[hi_nf])), 1e-12)
            dr_ref_f = 20.0 * np.log10(np.maximum(mr, 1e-12) / nf)
            dr_sam_f = 20.0 * np.log10(np.maximum(ms, 1e-12) / nf)
            dr_ref_list.append(np.interp(freq, rf, dr_ref_f))
            dr_sam_list.append(np.interp(freq, rf, dr_sam_f))

        phys_npz[f"{dk}_freq"] = freq
        phys_npz[f"{dk}_alpha_mean"] = cd["ra"].mean(axis=0)
        phys_npz[f"{dk}_alpha_sd"] = cd["ra"].std(axis=0)
        phys_npz[f"{dk}_n_mean"] = cd["rr"].mean(axis=0)
        phys_npz[f"{dk}_n_sd"] = cd["rr"].std(axis=0)
        phys_npz[f"{dk}_dr_ref_mean"] = np.mean(dr_ref_list, axis=0)
        phys_npz[f"{dk}_dr_sam_mean"] = np.mean(dr_sam_list, axis=0)

        if dk == "Astragali_Radix":
            # Representative single pellet raw alpha(f) vs rho_TF(f) across d_in in {1.05, 1.50, 1.95}
            for dm in (1.05, 1.50, 1.95):
                ra_i, rr_i = invert_raw_td_batch(t_ps, E_ref[:1], E_sam[:1], freq, d_mm=dm, windowed=False)
                rho_i = ra_i[0] / np.maximum(rr_i[0] - 1.0, 0.05)
                phys_npz[f"rep_alpha_{dm:.2f}"] = ra_i[0]
                phys_npz[f"rep_rho_{dm:.2f}"] = rho_i

        # Gate sensitivity cache across 5 folds
        sp5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(cd["ra"], y, g))
        folds_cache = []
        for fi, (tr, te) in enumerate(sp5, 1):
            in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED + fi).split(cd["ra"][tr], y[tr], g[tr]))
            mod = InductiveShiftGatedMKF(seed=SEED, fast_mode=True).fit({k: v[tr] for k, v in cd["views"].items()}, y[tr], g_tr=g[tr], inner_splits=in_sp)
            # Recover exact q98 inside oof_d without clamping at 0.85 so tau_mult is clean
            folds_cache.append((te, mod))

        re_views = {}
        for d_mm in d_grid:
            ra_re, rr_re = invert_raw_td_batch(t_ps, E_ref, E_sam, freq, d_mm=d_mm, windowed=False)
            re_views[f"{d_mm:.2f}"] = build_v4_physics_views(ra_re, rr_re, freq, sg_w=19)

        # Precompute probabilities & distances once per d_mm
        cache_by_d = {}
        for d_mm in d_grid:
            ds = f"{d_mm:.2f}"
            p_mkf_all = np.zeros((len(y), len(np.unique(y))))
            p_inv_all = np.zeros((len(y), len(np.unique(y))))
            d_obj_all = np.zeros(len(y))
            d_s1_all = np.zeros(len(y))
            tau_o_all = np.zeros(len(y))
            tau_s_all = np.zeros(len(y))
            for te, mod in folds_cache:
                vr = {k: v[te] for k, v in re_views[ds].items()}
                X_te_n, Z_te_r = mod._transform_views(vr, mod.scalers, mod.weights)
                cw, beta, gam, _ = mod.best_cfg
                D2_te = {k: euclidean_distances(X_te_n[k], mod.X_tr_norm[k], squared=True) for k in mod.view_names}
                D1_te = {k: manhattan_distances(X_te_n[k], mod.X_tr_norm[k]) for k in mod.view_names}
                M2 = sum(cw[k] * D2_te[k] for k in mod.view_names)
                M1 = sum(cw[k] * D1_te[k] for k in mod.view_names)
                K_te = (1.0 - beta) * np.exp(-gam * M2) + beta * np.exp(-(gam / mod.med1_full) * M1)
                p_mkf_all[te] = mod.clf_mkf.predict_proba(K_te)
                bi, gi, _ = mod.best_inv_cfg
                K_inv = (1.0 - bi) * np.exp(-gi * D2_te["V_inv"]) + bi * np.exp(-(gi / mod.med1_inv) * D1_te["V_inv"])
                p_inv_all[te] = mod.clf_inv.predict_proba(K_inv)
                d_obj_all[te] = mod._object_d_amp(Z_te_r, mod.centroids, mod.amp_keys, groups=g[te])
                d_s1_all[te] = mod._object_d_amp(Z_te_r, mod.centroids, mod.amp_keys, groups=None)
                tau_o_all[te] = mod.tau_obj
                tau_s_all[te] = mod.tau_scan
            cache_by_d[ds] = (p_mkf_all, p_inv_all, d_obj_all, d_s1_all, tau_o_all, tau_s_all)

        classes = folds_cache[0][1].classes_
        sens_dk = {}
        for tm in tau_mults:
            scale_t = tm / 1.25
            for eta in etas:
                key = f"eta_{int(eta)}_tm_{tm:.2f}"
                curve_obj, curve_bs1 = [], []
                for d_mm in d_grid:
                    ds = f"{d_mm:.2f}"
                    p_mkf_a, p_inv_a, d_o, d_s, to, ts = cache_by_d[ds]
                    go = np.exp(-eta * np.maximum(0.0, d_o - to * scale_t))[:, None]
                    gs = np.exp(-eta * np.maximum(0.0, d_s - ts * scale_t))[:, None]
                    pr_o = classes[np.argmax(go * p_mkf_a + (1.0 - go) * p_inv_a, axis=1)]
                    pr_s = classes[np.argmax(gs * p_mkf_a + (1.0 - gs) * p_inv_a, axis=1)]
                    curve_obj.append(round(float(accuracy_score(y, pr_o) * 100.0), 2))
                    curve_bs1.append(round(float(accuracy_score(y, pr_s) * 100.0), 2))
                sens_dk[key] = {
                    "acc_150_clean": curve_obj[3],
                    "acc_180_obj": curve_obj[5],
                    "acc_180_bs1": curve_bs1[5],
                    "worst_obj": round(float(min(curve_obj)), 2),
                    "worst_bs1": round(float(min(curve_bs1)), 2),
                    "mean_obj": round(float(np.mean(curve_obj)), 2),
                    "mean_bs1": round(float(np.mean(curve_bs1)), 2),
                    "curve_obj": curve_obj,
                    "curve_bs1": curve_bs1,
                }
        sens_out[dk] = sens_dk
        print(f"  [Gate Sens {dk:22s}] eta=6/tm=1.25 bs1@1.80={sens_dk['eta_6_tm_1.25']['acc_180_bs1']}% | "
              f"eta=15/tm=1.00 bs1@1.80={sens_dk['eta_15_tm_1.00']['acc_180_bs1']}% (clean={sens_dk['eta_15_tm_1.00']['acc_150_clean']}%)")

    return sens_out, phys_npz


def main():
    t0 = time.time()
    print("=" * 88)
    print("  ISG-MKF V4.1 AUDIT & EXTERNAL BASELINES ADDENDUM")
    print("=" * 88)
    v4_sum = json.loads(V4_JSON.read_text(encoding="utf-8"))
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

    # 1. Exact accounting + physical Thin<->Thick optical-path metadata
    accounting = {}
    for dk, cd in inhouse.items():
        ug = np.unique(cd["g"])
        dt_g = np.array([cd["dt_p"][cd["g"] == u].mean() for u in ug])
        n_g = np.array([cd["rr"][cd["g"] == u].mean() for u in ug])
        d_est = 0.299792 * dt_g / np.maximum(n_g - 1.0, 0.1)
        accounting[dk] = {
            "qc_scans": int(len(cd["y"])),
            "pellets": int(len(ug)),
            "dt_p_min_ps": round(float(dt_g.min()), 2),
            "dt_p_max_ps": round(float(dt_g.max()), 2),
            "dt_p_rel_spread_pct": round(float((dt_g.max() - dt_g.min()) / np.median(dt_g) * 100.0), 1),
            "d_est_min_mm": round(float(d_est.min()), 2),
            "d_est_max_mm": round(float(d_est.max()), 2),
        }
    accounting["totals"] = {
        "inhouse_qc_scans": 397 + 499 + 404,
        "inhouse_raw_scans": 403 + 500 + 405,
        "inhouse_pellets": 80 + 100 + 82,
        "point_qc_scans_5cohorts": 397 + 499 + 404 + 1840 + 172,
        "point_raw_scans_5cohorts": 403 + 500 + 405 + 1840 + 172,
        "rdg_pixels": int(len(rdg["y"])),
        "rdg_stones": int(len(np.unique(rdg["g"]))),
        "all_evaluated_spectra": 397 + 499 + 404 + 1840 + 172 + int(len(rdg["y"])),
        "all_raw_spectra": 403 + 500 + 405 + 1840 + 172 + int(len(rdg["y"])),
        "total_specimens": 80 + 100 + 82 + 16 + 74 + 43,
    }
    print("[1/6] Exact accounting:", accounting["totals"])

    # 2. Clean 6-cohort Leakage Audit (uniform RBF-SVM, Luo within pre)
    leak_clean = run_clean_leakage_audit(inhouse, rdg, luo, m26)
    print("[2/6] Clean Leakage Audit:", leak_clean)

    # 3. External baselines (10-seed in-house + public cohorts) & zero-blank Table 2 metrics
    jobs_ext = [(dk, inhouse[dk], sd) for dk in inhouse for sd in SEEDS_10]
    raw_ext = Parallel(n_jobs=min(len(jobs_ext), N_JOBS), prefer="processes")(delayed(_ext_inhouse_worker)(*j) for j in jobs_ext)
    ext_inhouse = _agg_10seed(raw_ext, list(inhouse.keys()), ("PLS_DA", "Random_Forest", "Reg_MLP"))
    ext_inhouse["cross_matrix_avg"] = {
        m: {
            "scan_mean": round(float(np.mean([ext_inhouse[dk][m]["scan_mean"] for dk in inhouse])), 2),
            "pellet_mean": round(float(np.mean([ext_inhouse[dk][m]["pellet_mean"] for dk in inhouse])), 2),
        }
        for m in ("PLS_DA", "Random_Forest", "Reg_MLP")
    }
    print("[3/6] In-house External Baselines Cross-Avg:", ext_inhouse["cross_matrix_avg"])

    # Public external baselines + fill ALL missing object votes in Table 2
    from run_v4_lean_master import fit_predict_v4_fold
    # 3A. RDG
    rdg_sp = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(rdg["ra"], rdg["y"], rdg["g"]))
    oof_rp, oof_rrf, oof_rmlp, oof_rinv, oof_rmkf = [np.empty_like(rdg["y"]) for _ in range(5)]
    Xr_c = np.hstack([rdg["views"]["V_inv"] / np.sqrt(rdg["views"]["V_inv"].shape[1]), rdg["views"]["V_amp"] / np.sqrt(rdg["views"]["V_amp"].shape[1])])
    for fi, (tr, te) in enumerate(rdg_sp, 1):
        oof_rp[te] = fit_predict_plsda(rdg["views"]["V_inv"][tr], rdg["y"][tr], rdg["views"]["V_inv"][te], gtr=rdg["g"][tr], seed=SEED + fi)
        oof_rrf[te] = fit_predict_rf(Xr_c[tr], rdg["y"][tr], Xr_c[te], seed=SEED + fi)
        oof_rmlp[te] = fit_predict_mlp(Xr_c[tr], rdg["y"][tr], Xr_c[te], seed=SEED + fi)
        _, pr_r, _ = fit_predict_v4_fold(rdg, tr, te, seed=SEED + fi, fast_mode=True)
        oof_rinv[te] = pr_r["preds_inv"]
        oof_rmkf[te] = pr_r["preds_mkf"]

    # 3B. Luo 2026 (pre -> pst, pre -> rdry)
    pre_m = luo["state"] == "pre"
    in_sp_l = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(luo["views"]["V_inv"][pre_m], luo["y"][pre_m], luo["g"][pre_m]))
    sys_l = InductiveShiftGatedMKF(seed=SEED, fast_mode=False).fit({k: v[pre_m] for k, v in luo["views"].items()}, luo["y"][pre_m], g_tr=luo["g"][pre_m], inner_splits=in_sp_l)
    sc_rl = StandardScaler().fit(luo["views"]["V_amp"][pre_m])
    clf_rl = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sc_rl.transform(luo["views"]["V_amp"][pre_m]), luo["y"][pre_m])
    Xl_c_tr = np.hstack([luo["views"]["V_inv"][pre_m] / np.sqrt(luo["views"]["V_inv"].shape[1]), luo["views"]["V_amp"][pre_m] / np.sqrt(luo["views"]["V_amp"].shape[1])])
    ext_luo = {}
    for st_t in ("pst", "rdry"):
        tm = luo["state"] == st_t
        pr_l = sys_l.predict({k: v[tm] for k, v in luo["views"].items()}, g_te=luo["g"][tm])
        raw_p = clf_rl.predict(sc_rl.transform(luo["views"]["V_amp"][tm]))
        Xl_c_te = np.hstack([luo["views"]["V_inv"][tm] / np.sqrt(luo["views"]["V_inv"].shape[1]), luo["views"]["V_amp"][tm] / np.sqrt(luo["views"]["V_amp"].shape[1])])
        pls_p = fit_predict_plsda(luo["views"]["V_inv"][pre_m], luo["y"][pre_m], luo["views"]["V_inv"][tm], gtr=luo["g"][pre_m], seed=SEED)
        rf_p = fit_predict_rf(Xl_c_tr, luo["y"][pre_m], Xl_c_te, seed=SEED)
        mlp_p = fit_predict_mlp(Xl_c_tr, luo["y"][pre_m], Xl_c_te, seed=SEED)
        ext_luo[f"pre_to_{st_t}"] = {
            "Raw_mount": round(float(compute_pellet_vote(luo["y"][tm], raw_p, luo["g"][tm])[0]), 2),
            "V_inv_mount": round(float(compute_pellet_vote(luo["y"][tm], pr_l["preds_inv"], luo["g"][tm])[0]), 2),
            "MKF_Ungated_mount": round(float(compute_pellet_vote(luo["y"][tm], pr_l["preds_mkf"], luo["g"][tm])[0]), 2),
            "PLS_DA_scan": round(float(accuracy_score(luo["y"][tm], pls_p) * 100.0), 2),
            "PLS_DA_mount": round(float(compute_pellet_vote(luo["y"][tm], pls_p, luo["g"][tm])[0]), 2),
            "RF_scan": round(float(accuracy_score(luo["y"][tm], rf_p) * 100.0), 2),
            "RF_mount": round(float(compute_pellet_vote(luo["y"][tm], rf_p, luo["g"][tm])[0]), 2),
            "MLP_scan": round(float(accuracy_score(luo["y"][tm], mlp_p) * 100.0), 2),
            "MLP_mount": round(float(compute_pellet_vote(luo["y"][tm], mlp_p, luo["g"][tm])[0]), 2),
        }

    # 3C. Mendeley 2026
    m26_sp = [(m26["fold_id"] != fidx, m26["fold_id"] == fidx) for fidx in range(1, 7)]
    oof_mp, oof_mrf, oof_mmlp, oof_minv, oof_mmkf = [np.empty_like(m26["y"]) for _ in range(5)]
    Xm_c = np.hstack([m26["views"]["V_inv"] / np.sqrt(m26["views"]["V_inv"].shape[1]), m26["views"]["V_amp"] / np.sqrt(m26["views"]["V_amp"].shape[1])])
    for fi, (tr, te) in enumerate(m26_sp, 1):
        oof_mp[te] = fit_predict_plsda(m26["views"]["V_inv"][tr], m26["y"][tr], m26["views"]["V_inv"][te], gtr=m26["g"][tr], seed=SEED + fi)
        oof_mrf[te] = fit_predict_rf(Xm_c[tr], m26["y"][tr], Xm_c[te], seed=SEED + fi)
        oof_mmlp[te] = fit_predict_mlp(Xm_c[tr], m26["y"][tr], Xm_c[te], seed=SEED + fi)
        _, pr_m, _ = fit_predict_v4_fold(m26, tr, te, seed=SEED + fi, fast_mode=False)
        oof_minv[te] = pr_m["preds_inv"]
        oof_mmkf[te] = pr_m["preds_mkf"]

    ext_public = {
        "RDG_KidneyStones": {
            "V_inv_stone": round(float(compute_pellet_vote(rdg["y"], oof_rinv, rdg["g"])[0]), 2),
            "MKF_Ungated_stone": round(float(compute_pellet_vote(rdg["y"], oof_rmkf, rdg["g"])[0]), 2),
            "PLS_DA_pixel": round(float(accuracy_score(rdg["y"], oof_rp) * 100.0), 2),
            "PLS_DA_stone": round(float(compute_pellet_vote(rdg["y"], oof_rp, rdg["g"])[0]), 2),
            "RF_pixel": round(float(accuracy_score(rdg["y"], oof_rrf) * 100.0), 2),
            "RF_stone": round(float(compute_pellet_vote(rdg["y"], oof_rrf, rdg["g"])[0]), 2),
            "MLP_pixel": round(float(accuracy_score(rdg["y"], oof_rmlp) * 100.0), 2),
            "MLP_stone": round(float(compute_pellet_vote(rdg["y"], oof_rmlp, rdg["g"])[0]), 2),
        },
        "Zenodo_Luo2026": ext_luo,
        "Mendeley_2026": {
            "V_inv_tablet": round(float(compute_pellet_vote(m26["y"], oof_minv, m26["g"])[0]), 2),
            "MKF_Ungated_scan": round(float(accuracy_score(m26["y"], oof_mmkf) * 100.0), 2),
            "MKF_Ungated_tablet": round(float(compute_pellet_vote(m26["y"], oof_mmkf, m26["g"])[0]), 2),
            "PLS_DA_scan": round(float(accuracy_score(m26["y"], oof_mp) * 100.0), 2),
            "PLS_DA_tablet": round(float(compute_pellet_vote(m26["y"], oof_mp, m26["g"])[0]), 2),
            "RF_scan": round(float(accuracy_score(m26["y"], oof_mrf) * 100.0), 2),
            "RF_tablet": round(float(compute_pellet_vote(m26["y"], oof_mrf, m26["g"])[0]), 2),
            "MLP_scan": round(float(accuracy_score(m26["y"], oof_mmlp) * 100.0), 2),
            "MLP_tablet": round(float(compute_pellet_vote(m26["y"], oof_mmlp, m26["g"])[0]), 2),
        },
    }

    # 4. Aligned 10-seed 4-step ablation (Table 3) matching Table 2 at Step 4
    jobs_abl = [(dk, inhouse[dk], sd) for dk in inhouse for sd in SEEDS_10]
    raw_abl = Parallel(n_jobs=min(len(jobs_abl), N_JOBS), prefer="processes")(delayed(_abl10_worker)(*j) for j in jobs_abl)
    abl_10 = _agg_10seed(raw_abl, list(inhouse.keys()), ("1_Vamp", "2_Vamp_plus_Vinv", "3_3View_plus_Prune"))
    inh_v4 = v4_sum["suite1_main_benchmark_and_yscramble"]["inhouse_10seed"]
    for dk in inhouse:
        abl_10[dk]["4_ISG_MKF"] = inh_v4[dk]["ISG_MKF"]
    # Also aligned 4-fold LOSO for RDG Step 1..4
    oof_r1, oof_r2, oof_r3 = [np.empty_like(rdg["y"]) for _ in range(3)]
    Xr1 = rdg["views"]["V_amp"]
    Xr2 = np.hstack([rdg["views"]["V_amp"] / np.sqrt(rdg["views"]["V_amp"].shape[1]), rdg["views"]["V_inv"] / np.sqrt(rdg["views"]["V_inv"].shape[1])])
    Xr3 = np.hstack([rdg["views"][k] / np.sqrt(rdg["views"][k].shape[1]) for k in sorted(rdg["views"].keys())])
    for tr, te in rdg_sp:
        for arr, o in ((Xr1, oof_r1), (Xr2, oof_r2), (Xr3, oof_r3)):
            sci = StandardScaler().fit(arr[tr])
            o[te] = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sci.transform(arr[tr]), rdg["y"][tr]).predict(sci.transform(arr[te]))
    rdg_v4 = v4_sum["suite1_main_benchmark_and_yscramble"]["public_cohorts"]["RDG_KidneyStones"]
    abl_10["RDG_KidneyStones"] = {
        "1_Vamp": {"scan_mean": round(float(accuracy_score(rdg["y"], oof_r1) * 100.0), 2), "pellet_mean": round(float(compute_pellet_vote(rdg["y"], oof_r1, rdg["g"])[0]), 2)},
        "2_Vamp_plus_Vinv": {"scan_mean": round(float(accuracy_score(rdg["y"], oof_r2) * 100.0), 2), "pellet_mean": round(float(compute_pellet_vote(rdg["y"], oof_r2, rdg["g"])[0]), 2)},
        "3_3View_plus_Prune": {"scan_mean": round(float(accuracy_score(rdg["y"], oof_r3) * 100.0), 2), "pellet_mean": round(float(compute_pellet_vote(rdg["y"], oof_r3, rdg["g"])[0]), 2)},
        "4_ISG_MKF": {"scan_mean": rdg_v4["ISG_MKF_pixel"], "pellet_mean": rdg_v4["ISG_MKF_stone"]},
    }
    print("[4/6] Aligned 10-Seed 4-Step Ablation ready.")

    # 5. Expanded 21-class Within-Lab OOD + Joint (Q+U) JS-TTA
    ood_21 = {}
    for dk, cd in inhouse.items():
        X_tf = extract_views(cd["ra"], cd["rr"])["Strictly_TF_Fusion"]
        ood_21[dk] = eval_expanded_ood_21(X_tf, cd["y"], cd["g"], dk)
        print(f"  [OOD 21 {dk:22s}]", ood_21[dk]["mean_AUROC"])
    ood_21["RDG_KidneyStones"] = eval_expanded_ood_21(np.hstack([rdg["views"]["V_amp"], rdg["views"]["V_inv"]]), rdg["y"], rdg["g"], "RDG_KidneyStones")
    ood_21["Zenodo_Luo2026"] = eval_expanded_ood_21(luo["views"]["V_inv"], luo["y"], luo["g"], "Zenodo_Luo2026")
    print("  [OOD 21 RDG / Luo]", ood_21["RDG_KidneyStones"]["mean_AUROC"], ood_21["Zenodo_Luo2026"]["mean_AUROC"])

    print("[5/6] Running Joint (PCA-Q + U_prob) JS-TTA on real physical Thin<->Thick shifts...")
    tta_joint = run_suite3b_joint_filter(inhouse)

    # 6. Gate sensitivity + physical spectra/DR curves
    print("[6/6] Running Gate sensitivity sweep & extracting physical THz curves...")
    gate_sens, phys_npz = run_gate_sensitivity_and_physics(inhouse, v4_sum)

    out_json = {
        "accounting": accounting,
        "clean_leakage_audit": leak_clean,
        "external_baselines_inhouse_10seed": ext_inhouse,
        "external_baselines_public_and_fills": ext_public,
        "aligned_10seed_4step_ablation": abl_10,
        "expanded_within_lab_ood_21": ood_21,
        "suite3b_joint_qu_tta": tta_joint,
        "gate_sensitivity_sweep": gate_sens,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_V4_DIR / "V41_Upgrades_Summary.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(OUT_V4_DIR / "V41_Physics_Plot_Data.npz", **phys_npz)
    print(f"[DONE in {out_json['elapsed_sec']:.1f}s] Saved V41_Upgrades_Summary.json & V41_Physics_Plot_Data.npz")


if __name__ == "__main__":
    main()
