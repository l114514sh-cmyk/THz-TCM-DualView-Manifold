import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import ast
import functools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, _class_cov, _cov
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
print = functools.partial(print, flush=True)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_ROOT = PROJECT_DIR / "01_原始实验数据"
EXT_PUBLIC_DIR = DATA_ROOT / "External_Public_THz"
GINSENG_V2_DIR = DATA_ROOT / "External_Ginseng_Mendeley" / "Dataset"
GINSENG_2026_DIR = EXT_PUBLIC_DIR / "Mendeley_Ginseng_2026"
LUO_DIR = EXT_PUBLIC_DIR / "Zenodo_Luo2026_Polymers" / "extracted"
RDG_DIR = EXT_PUBLIC_DIR / "RDG_KidneyStones" / "extracted"
OUT_PILOT_DIR = PROJECT_DIR / "05_实验结果" / "V3_Pilot"
RAW_TD_CACHE_PATH = PROJECT_DIR / "05_实验结果" / "CHEMOLAB_V2" / "CHEMOLAB_V23_RawTD_Aligned_Cache.npz"

sys.path.insert(0, str(SCRIPT_DIR))
from run_chemolab_v2_master import (
    INHOUSE_SPECS,
    assign_pellet_groups,
    compute_pellet_vote,
    compute_unsupervised_repeatability,
    extract_views,
    unified_physical_qc,
)
from run_chemolab_v21_physics_addendum import C_CM_THZ

SEED = 42


# ==============================================================================
# Shared Helpers (Leak-Free Extractors, Repeatability, LDA+SVM, TTA, Conformal)
# ==============================================================================
def snv_rows(M: np.ndarray) -> np.ndarray:
    return (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-8)


def extract_generic_dual_views(ra: np.ndarray, rr: np.ndarray, sg_w: int = 7) -> dict:
    """Generic strictly intra-sample dual-view extractor for any frequency grid size."""
    n_pts = ra.shape[1]
    w = min(sg_w, n_pts if n_pts % 2 == 1 else n_pts - 1)
    if w < 5:
        w = 3
    a_snv = snv_rows(ra)
    r_snv = snv_rows(rr)
    rho = ra / np.maximum(rr - 1.0, 0.05)

    def sg(M, d):
        p = min(2, w - 1)
        return savgol_filter(M, window_length=w, polyorder=p, deriv=d, axis=1)

    v1 = np.hstack([sg(a_snv, 0), snv_rows(sg(a_snv, 1)), snv_rows(sg(a_snv, 2)), sg(r_snv, 0), snv_rows(sg(r_snv, 1))])
    v2_tf = np.hstack([sg(rho, 0), sg(rho, 1), sg(rho, 2)])
    return {
        "Raw_an": np.hstack([ra, rr]),
        "n_only": rr.copy(),
        "alpha_only": ra.copy(),
        "rho_TF": rho,
        "SNV_an": np.hstack([a_snv, r_snv]),
        "Strict_TF": np.hstack([v1, v2_tf]),
    }


def extract_dielectric_features(ra: np.ndarray, rr: np.ndarray, freq_thz: np.ndarray, sg_w: int = 15) -> np.ndarray:
    """Strictly intra-sample complex permittivity, loss tangent, dispersion slope & power-law scattering residual."""
    n_pts = ra.shape[1]
    w = min(sg_w, n_pts if n_pts % 2 == 1 else n_pts - 1)
    if w < 5:
        w = 3
    f = np.maximum(freq_thz, 0.05)[None, :]
    kappa = (C_CM_THZ * ra) / (4.0 * np.pi * f)
    eps_real = rr ** 2 - kappa ** 2
    eps_imag = 2.0 * rr * kappa
    tan_delta = eps_imag / np.maximum(eps_real, 0.05)
    dn_df = savgol_filter(rr, window_length=w, polyorder=min(2, w - 1), deriv=1, axis=1)
    da_df = savgol_filter(ra, window_length=w, polyorder=min(2, w - 1), deriv=1, axis=1)

    # Single-spectrum power-law scattering subtraction residual in log-log / polynomial space: fit alpha = A*f^B per scan
    log_f = np.log(f.ravel())
    X_poly = np.vstack([np.ones_like(log_f), log_f, log_f ** 2]).T
    pinv = np.linalg.pinv(X_poly)
    alpha_pos = np.maximum(ra, 1e-3)
    log_a = np.log(alpha_pos)
    fit_log_a = (log_a @ pinv.T) @ X_poly.T
    scat_res = ra - np.exp(np.clip(fit_log_a, -10.0, 10.0))

    return np.hstack([
        snv_rows(eps_real),
        snv_rows(eps_imag),
        snv_rows(tan_delta),
        snv_rows(dn_df),
        snv_rows(da_df),
        snv_rows(scat_res),
    ])


def compute_weighted_lda_svm_state(X_tr, y_tr, g_tr=None, keep_ratio=0.35, alpha_w=0.5, selector="unsup_r"):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    n_features = X_tr_s.shape[1]
    if selector == "unsup_r" and g_tr is not None and len(np.unique(g_tr)) < len(g_tr):
        stab = compute_unsupervised_repeatability(X_tr_s, g_tr)
    else:
        stab = np.ones(n_features, dtype=np.float64)

    n_keep = max(10, min(n_features, int(n_features * keep_ratio)))
    pure_idx = np.sort(np.argsort(stab)[::-1][:n_keep])
    w = (stab[pure_idx] / (np.max(stab[pure_idx]) + 1e-12)) ** alpha_w
    X_tr_phys = X_tr_s[:, pure_idx] * w

    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(X_tr_phys, y_tr)
    Z_tr = lda.transform(X_tr_phys)
    z_scaler = StandardScaler().fit(Z_tr)
    Z_tr_s = z_scaler.transform(Z_tr)

    # PCA 95% residual calibration & LDA T2 Mahalanobis calibration (strictly on X_tr_s / Z_tr_s)
    pca = PCA(n_components=min(0.95, min(X_tr_s.shape[0] - 2, X_tr_s.shape[1] - 1)), random_state=SEED)
    if X_tr_s.shape[1] < 50:
        pca = PCA(n_components=max(1, min(X_tr_s.shape[1] - 2, int(0.8 * X_tr_s.shape[1]))), random_state=SEED)
    pca.fit(X_tr_s)
    Q_tr = np.sum((X_tr_s - pca.inverse_transform(pca.transform(X_tr_s))) ** 2, axis=1)
    q95_Q = max(float(np.quantile(Q_tr, 0.95)), 1e-12)

    cov_z = _cov(Z_tr_s, shrinkage="auto")
    cov_z_inv = np.linalg.pinv(cov_z)
    dz = Z_tr_s - Z_tr_s.mean(axis=0, keepdims=True)
    T2_tr = np.sum((dz @ cov_z_inv) * dz, axis=1)
    q95_T2 = max(float(np.quantile(T2_tr, 0.95)), 1e-12)

    return {
        "scaler": scaler, "pure_idx": pure_idx, "pure_w": w, "lda": lda, "z_scaler": z_scaler,
        "X_tr_s": X_tr_s, "X_tr_phys": X_tr_phys, "Z_tr_s": Z_tr_s,
        "pca": pca, "q95_Q": q95_Q, "cov_z_inv": cov_z_inv, "z_mean": Z_tr_s.mean(axis=0, keepdims=True), "q95_T2": q95_T2,
    }


def score_state_and_ood(st, X_te, clf, lam=2.0, tta_mode=None):
    """Transform test matrix X_te (optionally with unsupervised TTA on X_te_s), predict probs, and compute OOD scores."""
    X_te_s = st["scaler"].transform(X_te)
    if tta_mode == "zmatch" and len(X_te_s) >= 4:
        # Unsupervised Target Mean-Variance Alignment in standardized feature space (shrunk toward training distribution)
        mu_tr = st["X_tr_s"].mean(axis=0, keepdims=True)
        sd_tr = st["X_tr_s"].std(axis=0, keepdims=True) + 1e-6
        mu_te = X_te_s.mean(axis=0, keepdims=True)
        sd_te = X_te_s.std(axis=0, keepdims=True) + 1e-6
        X_te_s_aligned = (X_te_s - mu_te) / sd_te * sd_tr + mu_tr
        X_te_s_use = X_te_s_aligned
    elif tta_mode == "mean_shift" and len(X_te_s) >= 2:
        mu_tr = st["X_tr_s"].mean(axis=0, keepdims=True)
        mu_te = X_te_s.mean(axis=0, keepdims=True)
        X_te_s_use = X_te_s - mu_te + mu_tr
    elif tta_mode == "coral" and len(X_te_s) >= 6:
        # Subspace-shrinkage CORAL in kept physical subspace + mean match elsewhere
        mu_tr = st["X_tr_s"].mean(axis=0, keepdims=True)
        mu_te = X_te_s.mean(axis=0, keepdims=True)
        X_te_c = X_te_s - mu_te
        idx = st["pure_idx"]
        # Regularized CORAL transform in kept indices
        Cs = np.cov(st["X_tr_s"][:, idx], rowvar=False) + 0.1 * np.eye(len(idx))
        Ct = np.cov(X_te_c[:, idx], rowvar=False) + 0.1 * np.eye(len(idx))
        es, Us = np.linalg.eigh(Cs)
        et, Ut = np.linalg.eigh(Ct)
        Cs_half = (Us * np.sqrt(np.maximum(es, 1e-6))) @ Us.T
        Ct_inv_half = (Ut / np.sqrt(np.maximum(et, 1e-6))) @ Ut.T
        X_te_s_use = X_te_s - mu_te + mu_tr
        X_te_s_use[:, idx] = (X_te_c[:, idx] @ Ct_inv_half @ Cs_half) + mu_tr[:, idx]
    else:
        X_te_s_use = X_te_s

    X_te_phys = X_te_s_use[:, st["pure_idx"]] * st["pure_w"]
    Z_te_s = st["z_scaler"].transform(st["lda"].transform(X_te_phys))
    F_te = np.hstack([X_te_phys, Z_te_s * lam])

    probs = clf.predict_proba(F_te)
    preds = clf.classes_[np.argmax(probs, axis=1)]

    Q_te = np.sum((X_te_s - st["pca"].inverse_transform(st["pca"].transform(X_te_s))) ** 2, axis=1) / st["q95_Q"]
    dz = Z_te_s - st["z_mean"]
    T2_te = np.sum((dz @ st["cov_z_inv"]) * dz, axis=1) / st["q95_T2"]
    U_prob = 1.0 - np.max(probs, axis=1)
    comb = Q_te + 2.0 * U_prob
    return {
        "preds": preds, "probs": probs,
        "T2": T2_te, "Q_res": Q_te, "U_prob": U_prob, "Q_2U": comb,
    }


def group_mean_auroc(id_scores, ood_scores, id_groups=None, ood_groups=None):
    if id_groups is not None:
        id_vals = np.array([np.mean(id_scores[id_groups == g]) for g in np.unique(id_groups)])
    else:
        id_vals = np.asarray(id_scores)
    if ood_groups is not None:
        ood_vals = np.array([np.mean(ood_scores[ood_groups == g]) for g in np.unique(ood_groups)])
    else:
        ood_vals = np.asarray(ood_scores)
    y_bin = np.concatenate([np.zeros(len(id_vals)), np.ones(len(ood_vals))])
    s_all = np.concatenate([id_vals, ood_vals])
    return round(float(roc_auc_score(y_bin, s_all)), 4)


def conformal_compare(probs_cal, y_cal, g_cal, probs_te, y_te, g_te, classes, alpha=0.10):
    """Compare naive scan-level conformal quantile vs group-level quantile on scan & group evaluation."""
    cls_to_i = {c: i for i, c in enumerate(classes)}
    # Scan nonconformity scores
    s_scan = np.array([1.0 - probs_cal[r, cls_to_i[y_cal[r]]] for r in range(len(y_cal))])
    n_cal = len(s_scan)
    q_scan = float(np.quantile(s_scan, min(1.0, np.ceil((n_cal + 1) * (1 - alpha)) / n_cal), method="higher"))

    # Group-mean probability per calibration group
    ug_cal = np.unique(g_cal)
    s_grp = []
    for g in ug_cal:
        m = g_cal == g
        pm = probs_cal[m].mean(axis=0)
        yt = y_cal[m][0]
        s_grp.append(1.0 - pm[cls_to_i[yt]])
    s_grp = np.asarray(s_grp)
    ng = len(s_grp)
    q_grp = float(np.quantile(s_grp, min(1.0, np.ceil((ng + 1) * (1 - alpha)) / ng), method="higher"))

    def eval_cov(probs_eval, y_eval, groups_eval, q_thresh, agg_group=False):
        if not agg_group:
            covs, sizes, sing_acc = [], [], []
            for r in range(len(y_eval)):
                cset = [c for c, j in cls_to_i.items() if (1.0 - probs_eval[r, j]) <= q_thresh]
                if not cset:
                    cset = [classes[int(np.argmax(probs_eval[r]))]]
                covs.append(y_eval[r] in cset)
                sizes.append(len(cset))
                if len(cset) == 1:
                    sing_acc.append(cset[0] == y_eval[r])
            return {
                "cov_pct": round(float(np.mean(covs) * 100), 2),
                "mean_size": round(float(np.mean(sizes)), 2),
                "singleton_pct": round(float(len(sing_acc) / len(covs) * 100), 1),
            }
        covs, sizes, sing_acc = [], [], []
        for g in np.unique(groups_eval):
            m = groups_eval == g
            pm = probs_eval[m].mean(axis=0)
            yt = y_eval[m][0]
            cset = [c for c, j in cls_to_i.items() if (1.0 - pm[j]) <= q_thresh]
            if not cset:
                cset = [classes[int(np.argmax(pm))]]
            covs.append(yt in cset)
            sizes.append(len(cset))
            if len(cset) == 1:
                sing_acc.append(cset[0] == yt)
        return {
            "cov_pct": round(float(np.mean(covs) * 100), 2),
            "mean_size": round(float(np.mean(sizes)), 2),
            "singleton_pct": round(float(len(sing_acc) / len(covs) * 100), 1),
        }

    return {
        "scan_q_on_scans": eval_cov(probs_te, y_te, g_te, q_scan, agg_group=False),
        "scan_q_on_groups": eval_cov(probs_te, y_te, g_te, q_scan, agg_group=True),
        "group_q_on_groups": eval_cov(probs_te, y_te, g_te, q_grp, agg_group=True),
    }


# ==============================================================================
# PILOT A: Accuracy & Root-Cause Diagnosis (Mendeley V2 vs 2026 + Astragali Radix)
# ==============================================================================
def run_pilot_a():
    print("\n" + "=" * 88)
    print("[PILOT A] Accuracy & Root-Cause Diagnosis (Ginseng V2 vs 2026 + In-House Matrices)")
    print("=" * 88)
    out = {}

    # A1. Mendeley V2 (42 tablets) diagnostics
    ra_l, rr_l, y_l, g_l = [], [], [], []
    freq_v2 = None
    for j in range(1, 7):
        da = pd.read_csv(GINSENG_V2_DIR / f"data_a{j}.csv")
        dn = pd.read_csv(GINSENG_V2_DIR / f"data_n{j}.csv")
        lbl = pd.read_csv(GINSENG_V2_DIR / f"label_{j}.csv", header=None).values.ravel().astype(int)
        if freq_v2 is None:
            freq_v2 = da.iloc[:, 0].values.astype(float)
        ra_l.append(da.iloc[:, 1:].values.T.astype(float))
        rr_l.append(dn.iloc[:, 1:].values.T.astype(float))
        y_l.append(lbl)
        g_l.extend([j] * len(lbl))
    ra_v2, rr_v2, y_v2, g_v2 = np.vstack(ra_l), np.vstack(rr_l), np.concatenate(y_l), np.array(g_l)
    feats_v2 = extract_generic_dual_views(ra_v2, rr_v2, sg_w=7)
    feats_v2["Dielectric"] = extract_dielectric_features(ra_v2, rr_v2, freq_v2, sg_w=5)

    v2_res = {"logo_per_fold": {}, "cv_summary": {}}
    for fkey, X in feats_v2.items():
        for cname, clf_fn in [
            ("RBF_SVM", lambda: SVC(C=10, gamma="scale", random_state=SEED)),
            ("LR", lambda: LogisticRegression(max_iter=1000, random_state=SEED)),
            ("RF", lambda: RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=4)),
            ("ExtraTrees", lambda: ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=4)),
        ]:
            # LOGO & Stratified 6-Fold
            for cv_name, splits in [
                ("LOGO_6grp", list(LeaveOneGroupOut().split(X, y_v2, g_v2))),
                ("Strat_6Fold", list(StratifiedKFold(6, shuffle=True, random_state=SEED).split(X, y_v2))),
            ]:
                oof = np.empty_like(y_v2)
                fold_accs = {}
                for fi, (tr, te) in enumerate(splits, 1):
                    sc = StandardScaler()
                    Xtr, Xte = sc.fit_transform(X[tr]), sc.transform(X[te])
                    clf = clf_fn().fit(Xtr, y_v2[tr])
                    oof[te] = clf.predict(Xte)
                    if cv_name == "LOGO_6grp":
                        fold_accs[f"G{fi}"] = round(float(accuracy_score(y_v2[te], oof[te]) * 100), 2)
                acc = round(float(accuracy_score(y_v2, oof) * 100), 2)
                v2_res["cv_summary"].setdefault(fkey, {})[f"{cname}__{cv_name}"] = acc
                if fkey in ("Raw_an", "n_only", "Strict_TF", "Dielectric") and cname == "RBF_SVM" and cv_name == "LOGO_6grp":
                    v2_res["logo_per_fold"][f"{fkey}__{cname}"] = fold_accs

    print("  Mendeley V2 (42 tablets) top LOGO vs Strat6F:")
    for fk in ["Raw_an", "n_only", "alpha_only", "rho_TF", "SNV_an", "Strict_TF", "Dielectric"]:
        s = v2_res["cv_summary"][fk]
        print(f"    {fk:12s}: SVM(LOGO={s['RBF_SVM__LOGO_6grp']:5.1f}%, S6={s['RBF_SVM__Strat_6Fold']:5.1f}%) | "
              f"RF(LOGO={s['RF__LOGO_6grp']:5.1f}%, S6={s['RF__Strat_6Fold']:5.1f}%) | "
              f"ET(LOGO={s['ExtraTrees__LOGO_6grp']:5.1f}%, S6={s['ExtraTrees__Strat_6Fold']:5.1f}%)")
    print("  Mendeley V2 LOGO per-group breakdown (Raw_an SVM):", v2_res["logo_per_fold"].get("Raw_an__RBF_SVM"))
    out["mendeley_v2_42tabs"] = v2_res

    # A2. Mendeley 2026 (172 scans across 43 tablets, official 6 tablet-disjoint folds!)
    m26_res = {"folds": 6, "n_total_scans": 0, "results": {}}
    # Load Scheme_1 (n, 40pts) and Scheme_2 (alpha, 40pts) across folds 1..6
    fold_data = []
    for fidx in range(1, 7):
        n_tr = pd.read_csv(GINSENG_2026_DIR / "Scheme_1" / f"data_train_{fidx}.csv").values.T.astype(float)
        n_te = pd.read_csv(GINSENG_2026_DIR / "Scheme_1" / f"data_test_{fidx}.csv").values.T.astype(float)
        a_tr = pd.read_csv(GINSENG_2026_DIR / "Scheme_2" / f"data_train_{fidx}.csv").values.T.astype(float)
        a_te = pd.read_csv(GINSENG_2026_DIR / "Scheme_2" / f"data_test_{fidx}.csv").values.T.astype(float)
        df_s3_tr = pd.read_csv(GINSENG_2026_DIR / "Scheme_3" / f"data_train_{fidx}.csv").values.T.astype(float)
        df_s3_te = pd.read_csv(GINSENG_2026_DIR / "Scheme_3" / f"data_test_{fidx}.csv").values.T.astype(float)
        df_s4_tr = pd.read_csv(GINSENG_2026_DIR / "Scheme_4" / f"data_train_{fidx}.csv").values.T.astype(float)
        df_s4_te = pd.read_csv(GINSENG_2026_DIR / "Scheme_4" / f"data_test_{fidx}.csv").values.T.astype(float)

        ltr = pd.read_csv(GINSENG_2026_DIR / "Scheme_1" / f"label_train_{fidx}.csv", header=None)
        lte = pd.read_csv(GINSENG_2026_DIR / "Scheme_1" / f"label_test_{fidx}.csv", header=None)
        tid_tr = ltr.iloc[0].values.astype(str)
        y_tr = ltr.iloc[1].values.astype(int)
        tid_te = lte.iloc[0].values.astype(str)
        y_te = lte.iloc[1].values.astype(int)
        assert len(set(tid_tr) & set(tid_te)) == 0
        m26_res["n_total_scans"] += len(y_te)

        # Approximate 40-pt uniform grid between 0.20 and 1.60 THz (or exact index weighting)
        f40 = np.linspace(0.25, 1.50, n_tr.shape[1])
        ftr = extract_generic_dual_views(a_tr, n_tr, sg_w=5)
        fte = extract_generic_dual_views(a_te, n_te, sg_w=5)
        ftr["Official_S3"] = df_s3_tr
        fte["Official_S3"] = df_s3_te
        ftr["Official_S4"] = df_s4_tr
        fte["Official_S4"] = df_s4_te
        ftr["Strict_TF_Dielec"] = np.hstack([ftr["Strict_TF"], extract_dielectric_features(a_tr, n_tr, f40, sg_w=5)])
        fte["Strict_TF_Dielec"] = np.hstack([fte["Strict_TF"], extract_dielectric_features(a_te, n_te, f40, sg_w=5)])
        fold_data.append((ftr, fte, y_tr, y_te, tid_tr, tid_te))

    for fname in ["n_only", "alpha_only", "Raw_an", "rho_TF", "SNV_an", "Strict_TF", "Strict_TF_Dielec", "Official_S3", "Official_S4"]:
        m26_res["results"][fname] = {}
        for mname in ["RBF_SVM", "RF", "ExtraTrees", "LR", "SoftVoting", "TIRG_UnsupR"]:
            all_yt, all_yp, all_tid = [], [], []
            for ftr, fte, y_tr, y_te, tid_tr, tid_te in fold_data:
                Xtr, Xte = ftr[fname], fte[fname]
                if mname == "TIRG_UnsupR":
                    st = compute_weighted_lda_svm_state(Xtr, y_tr, g_tr=tid_tr, keep_ratio=0.50, alpha_w=0.5, selector="unsup_r")
                    F_tr = np.hstack([st["X_tr_phys"], st["Z_tr_s"] * 2.0])
                    clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED).fit(F_tr, y_tr)
                    preds = score_state_and_ood(st, Xte, clf, lam=2.0)["preds"]
                else:
                    sc = StandardScaler()
                    Xtr_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xte)
                    if mname == "RBF_SVM":
                        clf = SVC(C=10, gamma="scale", random_state=SEED)
                    elif mname == "RF":
                        clf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=4)
                    elif mname == "ExtraTrees":
                        clf = ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=4)
                    elif mname == "LR":
                        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
                    else:
                        clf = VotingClassifier(
                            estimators=[
                                ("svm", SVC(C=10, gamma="scale", probability=True, random_state=SEED)),
                                ("et", ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=4)),
                                ("rf", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=4)),
                                ("lr", LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)),
                            ],
                            voting="soft",
                        )
                    preds = clf.fit(Xtr_s, y_tr).predict(Xte_s)
                all_yt.append(y_te)
                all_yp.append(preds)
                all_tid.append(tid_te)
            yt_all = np.concatenate(all_yt)
            yp_all = np.concatenate(all_yp)
            tid_all = np.concatenate(all_tid)
            s_acc = round(float(accuracy_score(yt_all, yp_all) * 100), 2)
            t_acc, t_c, t_n, _ = compute_pellet_vote(yt_all, yp_all, tid_all)
            m26_res["results"][fname][mname] = {"scan_acc": s_acc, "tablet_acc": round(t_acc, 2), "tablet_ratio": f"{t_c}/{t_n}"}

    print("\n  Mendeley 2026 (43 tablets x 4 scans = 172 scans, official 6 tablet-disjoint folds):")
    for fname in ["n_only", "alpha_only", "Raw_an", "rho_TF", "SNV_an", "Strict_TF", "Strict_TF_Dielec", "Official_S3", "Official_S4"]:
        r = m26_res["results"][fname]
        print(f"    {fname:16s} | SVM={r['RBF_SVM']['scan_acc']:5.2f}({r['RBF_SVM']['tablet_acc']:5.1f}%) | "
              f"ET={r['ExtraTrees']['scan_acc']:5.2f}({r['ExtraTrees']['tablet_acc']:5.1f}%) | "
              f"Vote={r['SoftVoting']['scan_acc']:5.2f}({r['SoftVoting']['tablet_acc']:5.1f}%) | "
              f"TIRG={r['TIRG_UnsupR']['scan_acc']:5.2f}({r['TIRG_UnsupR']['tablet_acc']:5.1f}%)")
    out["mendeley_2026_43tabs"] = m26_res

    # A3. In-House Pure Cohorts (Astragali Radix, Suanzaoren, Tianma, 5-fold pellet-grouped, seed 42)
    inhouse_res = {}
    for spec in INHOUSE_SPECS:
        dk = spec["key"]
        d = np.load(spec["cache"], allow_pickle=True)
        ra, rr, y, g, _ = unified_physical_qc(d["raw_a"], d["raw_r"], d["y"], assign_pellet_groups(d["y"]))
        freq = d["freq"].astype(np.float64)
        views = extract_views(ra, rr)
        X_stf = views["Strictly_TF_Fusion"]
        X_diel = extract_dielectric_features(ra, rr, freq, sg_w=19)
        X_comb = np.hstack([X_stf, X_diel])

        splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_stf, y, g))
        mat_res = {}
        for f_lbl, X_in in [("StrictTF", X_stf), ("Dielectric_Only", X_diel), ("StrictTF_Plus_Dielectric", X_comb)]:
            for m_lbl in ["TIRG_UnsupR", "ExtraTrees", "SoftVoting_TIRG_ET"]:
                oof = np.empty_like(y)
                for tr, te in splits:
                    if m_lbl == "ExtraTrees":
                        sc = StandardScaler()
                        clf = ExtraTreesClassifier(n_estimators=500, random_state=SEED, n_jobs=6).fit(sc.fit_transform(X_in[tr]), y[tr])
                        oof[te] = clf.predict(sc.transform(X_in[te]))
                    elif m_lbl == "TIRG_UnsupR":
                        st = compute_weighted_lda_svm_state(X_in[tr], y[tr], g_tr=g[tr], keep_ratio=0.35, alpha_w=0.5, selector="unsup_r")
                        F_tr = np.hstack([st["X_tr_phys"], st["Z_tr_s"] * 2.0])
                        clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED).fit(F_tr, y[tr])
                        oof[te] = score_state_and_ood(st, X_in[te], clf, lam=2.0)["preds"]
                    else:
                        # Soft-vote TIRG-SVM + ExtraTrees + LogisticRegression (all strictly inside tr fold)
                        st = compute_weighted_lda_svm_state(X_in[tr], y[tr], g_tr=g[tr], keep_ratio=0.35, alpha_w=0.5, selector="unsup_r")
                        F_tr = np.hstack([st["X_tr_phys"], st["Z_tr_s"] * 2.0])
                        c_svm = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED).fit(F_tr, y[tr])
                        p_svm = score_state_and_ood(st, X_in[te], c_svm, lam=2.0)["probs"]
                        c_et = ExtraTreesClassifier(n_estimators=500, random_state=SEED, n_jobs=6).fit(st["X_tr_s"], y[tr])
                        p_et = c_et.predict_proba(st["scaler"].transform(X_in[te]))
                        c_lr = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED).fit(st["X_tr_phys"], y[tr])
                        p_lr = c_lr.predict_proba(st["scaler"].transform(X_in[te])[:, st["pure_idx"]] * st["pure_w"])
                        p_avg = (p_svm + p_et + p_lr) / 3.0
                        oof[te] = c_svm.classes_[np.argmax(p_avg, axis=1)]
                s_acc = round(float(accuracy_score(y, oof) * 100), 2)
                p_acc, pc, pn, _ = compute_pellet_vote(y, oof, g)
                mat_res[f"{f_lbl}__{m_lbl}"] = {"scan_acc": s_acc, "pellet_acc": round(p_acc, 2), "ratio": f"{pc}/{pn}"}
        inhouse_res[dk] = mat_res
        print(f"  [In-House {dk}] StrictTF+TIRG={mat_res['StrictTF__TIRG_UnsupR']['scan_acc']}% ({mat_res['StrictTF__TIRG_UnsupR']['pellet_acc']}%) | "
              f"Comb+TIRG={mat_res['StrictTF_Plus_Dielectric__TIRG_UnsupR']['scan_acc']}% | "
              f"Comb+Vote={mat_res['StrictTF_Plus_Dielectric__SoftVoting_TIRG_ET']['scan_acc']}% ({mat_res['StrictTF_Plus_Dielectric__SoftVoting_TIRG_ET']['pellet_acc']}%) | "
              f"Diel+ET={mat_res['Dielectric_Only__ExtraTrees']['scan_acc']}%")
    out["inhouse_feature_diag"] = inhouse_res
    return out


# ==============================================================================
# PILOT B: Local Real Temporal Shift & Real Pharmacopeial Adulterant OOD
# ==============================================================================
def run_pilot_b():
    print("\n" + "=" * 88)
    print("[PILOT B] Local Real Temporal Shift (2026-06-07 -> 2026-05-21 Yan'an) & Real Adulterant (Dian-Zaoren)")
    print("=" * 88)
    sz_spec = INHOUSE_SPECS[1]  # Ziziphi_Spinosae_Semen
    d = np.load(sz_spec["cache"], allow_pickle=True)
    ra_id, rr_id, y_id, g_id, _ = unified_physical_qc(d["raw_a"], d["raw_r"], d["y"], assign_pellet_groups(d["y"]))
    X_id = extract_views(ra_id, rr_id)["Strictly_TF_Fusion"]

    probe = np.load(OUT_PILOT_DIR / "local_unused_20260521_probe.npz", allow_pickle=True)
    u0_ok = probe["u0__qc_ok"].astype(bool)
    u4_ok = probe["u4__qc_ok"].astype(bool)
    X_dian = extract_views(probe["u0__ra"][u0_ok], probe["u0__rr"][u0_ok])["Strictly_TF_Fusion"]   # 5 QC scans real adulterant
    X_yanan = extract_views(probe["u4__ra"][u4_ok], probe["u4__rr"][u4_ok])["Strictly_TF_Fusion"]  # 347 QC scans Yan'an 05-21

    # Small batches u1, u2, u3 pooled as small 05-21 control (9 scans)
    ra_u13 = np.vstack([probe[f"u{i}__ra"][probe[f"u{i}__qc_ok"].astype(bool)] for i in (1, 2, 3)])
    rr_u13 = np.vstack([probe[f"u{i}__rr"][probe[f"u{i}__qc_ok"].astype(bool)] for i in (1, 2, 3)])
    X_u13 = extract_views(ra_u13, rr_u13)["Strictly_TF_Fusion"]

    # Held-out ID reference via 5-fold pellet-grouped CV + frozen full model tested against held-out ID vs OODs
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_id, y_id, g_id))
    id_scores = {k: np.zeros(len(y_id)) for k in ("T2", "Q_res", "U_prob", "Q_2U")}
    # Average OOD scores over the 5 fold models evaluated strictly on the same out-of-sample protocol
    ood_acc_scores = {name: {k: [] for k in ("T2", "Q_res", "U_prob", "Q_2U")} for name in ("dian_zaoren", "yanan_0521", "u13_0521")}
    yanan_preds_fold0 = None

    for fi, (tr, te) in enumerate(splits):
        st = compute_weighted_lda_svm_state(X_id[tr], y_id[tr], g_tr=g_id[tr], keep_ratio=0.35, alpha_w=0.5, selector="unsup_r")
        F_tr = np.hstack([st["X_tr_phys"], st["Z_tr_s"] * 2.0])
        clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED).fit(F_tr, y_id[tr])

        sc_id = score_state_and_ood(st, X_id[te], clf, lam=2.0)
        for k in ("T2", "Q_res", "U_prob", "Q_2U"):
            id_scores[k][te] = sc_id[k]

        for name, X_o in [("dian_zaoren", X_dian), ("yanan_0521", X_yanan), ("u13_0521", X_u13)]:
            sc_o = score_state_and_ood(st, X_o, clf, lam=2.0)
            for k in ("T2", "Q_res", "U_prob", "Q_2U"):
                ood_acc_scores[name][k].append(sc_o[k])
            if fi == 0 and name == "yanan_0521":
                yanan_preds_fold0 = pd.Series(sc_o["preds"]).value_counts().to_dict()

    out = {"yanan_pred_distribution_fold0": yanan_preds_fold0, "auroc": {}}
    for name in ("dian_zaoren", "yanan_0521", "u13_0521"):
        out["auroc"][name] = {}
        for k in ("T2", "Q_res", "U_prob", "Q_2U"):
            mean_ood_sc = np.mean(ood_acc_scores[name][k], axis=0)
            # ID evaluated per-scan and per-pellet (for 5-pellet or scan check)
            au_scan = group_mean_auroc(id_scores[k], mean_ood_sc)
            out["auroc"][name][f"{k}_scan"] = au_scan
        print(f"  [ID 0607 vs {name:12s}] T2={out['auroc'][name]['T2_scan']:.4f} | "
              f"Q_res={out['auroc'][name]['Q_res_scan']:.4f} | "
              f"U_prob={out['auroc'][name]['U_prob_scan']:.4f} | "
              f"Q+2U={out['auroc'][name]['Q_2U_scan']:.4f}")
    print("  Yan'an 05-21 predicted as 06-07 classes (fold 0):", yanan_preds_fold0)
    return out


# ==============================================================================
# PILOT C: Public Multi-Cohort Generalization, Leakage, OOD-Gated TTA & Group-Conformal
# ==============================================================================
def run_pilot_c():
    print("\n" + "=" * 88)
    print("[PILOT C] Public Datasets: Zenodo Luo 2026 (74 mountings) & RDG Kidney Stones (16 stones)")
    print("=" * 88)
    out = {}

    # ------------------------------------------------------------------
    # C1. Zenodo Luo 2026 Cold-Pressed Polymers (1840 scans, 74 mountings)
    # ------------------------------------------------------------------
    idx_df = pd.read_csv(LUO_DIR / "data" / "index.csv")
    npz = np.load(LUO_DIR / "data" / "mountings_logT.npz", allow_pickle=True)
    logT = npz["logT_spectra"].astype(np.float64)        # (1840, 275)
    scan_folder = npz["scan_folder"].astype(str)
    freq_luo = npz["freq"].astype(np.float64)

    fmap = idx_df.set_index("folder").to_dict(orient="index")
    pellet = np.array([fmap[f]["pellet"] for f in scan_folder])
    # Polymer chemical species (4 classes: PEEK, PES, PPO, PTFE)
    species = np.array([re_sub_digits(p) for p in pellet])
    state = np.array([fmap[f]["state"] for f in scan_folder])

    # Amplitude-only feature extractors for log10|T|
    sg1 = savgol_filter(logT, window_length=15, polyorder=2, deriv=1, axis=1)
    sg2 = savgol_filter(logT, window_length=19, polyorder=2, deriv=2, axis=1)
    X_luo_raw = logT
    X_luo_snv = np.hstack([snv_rows(logT), snv_rows(sg1), snv_rows(sg2)])

    # 1) Leakage Audit: Random 5-Fold vs Mounting-Grouped 5-Fold (all species, pre+pst+rdry)
    luo_leak = {}
    for fn, X_l in [("Raw_logT", X_luo_raw), ("SNV_MultiDeriv", X_luo_snv)]:
        for split_mode, splits in [
            ("Random_Scan_5F", list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_l, species))),
            ("Mounting_Grouped_5F", list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_l, species, scan_folder))),
        ]:
            oof_svm, oof_rf = np.empty_like(species), np.empty_like(species)
            for tr, te in splits:
                sc = StandardScaler()
                Xtr, Xte = sc.fit_transform(X_l[tr]), sc.transform(X_l[te])
                oof_svm[te] = SVC(C=10, gamma="scale", random_state=SEED).fit(Xtr, species[tr]).predict(Xte)
                oof_rf[te] = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=6).fit(Xtr, species[tr]).predict(Xte)
            luo_leak[f"{fn}__{split_mode}"] = {
                "SVM": round(float(accuracy_score(species, oof_svm) * 100), 2),
                "RF": round(float(accuracy_score(species, oof_rf) * 100), 2),
            }

    # 2) Real State-Shift Evaluation: Train on pre, test on unseen pst & rdry (Frozen vs Unsupervised TTA)
    pre_m = state == "pre"
    pst_m = state == "pst"
    rdry_m = state == "rdry"
    st_luo = compute_weighted_lda_svm_state(X_luo_snv[pre_m], species[pre_m], g_tr=scan_folder[pre_m], keep_ratio=0.5, alpha_w=0.5, selector="unsup_r")
    F_pre = np.hstack([st_luo["X_tr_phys"], st_luo["Z_tr_s"] * 2.0])
    clf_luo = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED).fit(F_pre, species[pre_m])

    # Also test Raw_logT + RBF-SVM/RF on pre -> pst/rdry to see shift fragility
    sc_raw = StandardScaler().fit(X_luo_raw[pre_m])
    svm_raw = SVC(C=10, gamma="scale", random_state=SEED).fit(sc_raw.transform(X_luo_raw[pre_m]), species[pre_m])
    rf_raw = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=6).fit(sc_raw.transform(X_luo_raw[pre_m]), species[pre_m])

    shift_res = {}
    for tgt_name, tgt_m in [("pst", pst_m), ("rdry", rdry_m)]:
        p_raw_svm = svm_raw.predict(sc_raw.transform(X_luo_raw[tgt_m]))
        p_raw_rf = rf_raw.predict(sc_raw.transform(X_luo_raw[tgt_m]))
        res_frozen = score_state_and_ood(st_luo, X_luo_snv[tgt_m], clf_luo, lam=2.0, tta_mode=None)
        res_ztta = score_state_and_ood(st_luo, X_luo_snv[tgt_m], clf_luo, lam=2.0, tta_mode="zmatch")
        res_coral = score_state_and_ood(st_luo, X_luo_snv[tgt_m], clf_luo, lam=2.0, tta_mode="coral")
        m_acc_froz, _, _, _ = compute_pellet_vote(species[tgt_m], res_frozen["preds"], scan_folder[tgt_m])
        m_acc_ztta, _, _, _ = compute_pellet_vote(species[tgt_m], res_ztta["preds"], scan_folder[tgt_m])
        m_acc_coral, _, _, _ = compute_pellet_vote(species[tgt_m], res_coral["preds"], scan_folder[tgt_m])
        shift_res[f"pre_to_{tgt_name}"] = {
            "Raw_SVM": round(float(accuracy_score(species[tgt_m], p_raw_svm) * 100), 2),
            "Raw_RF": round(float(accuracy_score(species[tgt_m], p_raw_rf) * 100), 2),
            "TIRG_Frozen_scan": round(float(accuracy_score(species[tgt_m], res_frozen["preds"]) * 100), 2),
            "TIRG_Frozen_mount": round(m_acc_froz, 2),
            "TIRG_TTA_zmatch_scan": round(float(accuracy_score(species[tgt_m], res_ztta["preds"]) * 100), 2),
            "TIRG_TTA_zmatch_mount": round(m_acc_ztta, 2),
            "TIRG_TTA_coral_scan": round(float(accuracy_score(species[tgt_m], res_coral["preds"]) * 100), 2),
            "TIRG_TTA_coral_mount": round(m_acc_coral, 2),
        }

    # 3) Leave-One-Species-Out OOD Gating on Luo 2026 (train on 3 known species in pre, test OOD on 4th species in pst/rdry + shifted known species!)
    luo_ood = {}
    for hold_sp in sorted(np.unique(species)):
        tr_m = (species != hold_sp) & pre_m
        id_shift_m = (species != hold_sp) & (pst_m | rdry_m)
        ood_m = (species == hold_sp) & (pst_m | rdry_m)
        st_o = compute_weighted_lda_svm_state(X_luo_snv[tr_m], species[tr_m], g_tr=scan_folder[tr_m], keep_ratio=0.5, alpha_w=0.5, selector="unsup_r")
        F_tr_o = np.hstack([st_o["X_tr_phys"], st_o["Z_tr_s"] * 2.0])
        clf_o = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED).fit(F_tr_o, species[tr_m])
        sc_id_s = score_state_and_ood(st_o, X_luo_snv[id_shift_m], clf_o, lam=2.0)
        sc_ood_s = score_state_and_ood(st_o, X_luo_snv[ood_m], clf_o, lam=2.0)
        luo_ood[hold_sp] = {
            "T2_mount_auroc": group_mean_auroc(sc_id_s["T2"], sc_ood_s["T2"], scan_folder[id_shift_m], scan_folder[ood_m]),
            "Q_mount_auroc": group_mean_auroc(sc_id_s["Q_res"], sc_ood_s["Q_res"], scan_folder[id_shift_m], scan_folder[ood_m]),
            "U_mount_auroc": group_mean_auroc(sc_id_s["U_prob"], sc_ood_s["U_prob"], scan_folder[id_shift_m], scan_folder[ood_m]),
            "Q2U_mount_auroc": group_mean_auroc(sc_id_s["Q_2U"], sc_ood_s["Q_2U"], scan_folder[id_shift_m], scan_folder[ood_m]),
        }
    luo_ood_mean = {k: round(float(np.mean([v[k] for v in luo_ood.values()])), 4) for k in ("T2_mount_auroc", "Q_mount_auroc", "U_mount_auroc", "Q2U_mount_auroc")}

    # 4) Group-Conformal vs Scan-Conformal under state shift on Luo 2026 (proper train vs cal disjoint by mounting inside pre)
    pre_splits = list(StratifiedGroupKFold(2, shuffle=True, random_state=SEED).split(X_luo_snv[pre_m], species[pre_m], scan_folder[pre_m]))
    ptr, pcal = pre_splits[0]
    X_pre, y_pre, g_pre = X_luo_snv[pre_m], species[pre_m], scan_folder[pre_m]
    st_c = compute_weighted_lda_svm_state(X_pre[ptr], y_pre[ptr], g_tr=g_pre[ptr], keep_ratio=0.5, alpha_w=0.5, selector="unsup_r")
    clf_c = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED).fit(np.hstack([st_c["X_tr_phys"], st_c["Z_tr_s"] * 2.0]), y_pre[ptr])
    p_cal = score_state_and_ood(st_c, X_pre[pcal], clf_c, lam=2.0)["probs"]
    p_shift = score_state_and_ood(st_c, X_luo_snv[pst_m | rdry_m], clf_c, lam=2.0)["probs"]
    luo_conf = conformal_compare(p_cal, y_pre[pcal], g_pre[pcal], p_shift, species[pst_m | rdry_m], scan_folder[pst_m | rdry_m], clf_c.classes_, alpha=0.10)

    out["zenodo_luo2026_polymers"] = {
        "leakage_audit": luo_leak,
        "state_shift": shift_res,
        "leave_one_species_out_ood": {"per_species": luo_ood, "mean": luo_ood_mean},
        "conformal_state_shift_alpha010": luo_conf,
    }
    print("  Luo2026 Leakage (Raw SVM Rand vs Mount):", luo_leak["Raw_logT__Random_Scan_5F"]["SVM"], "vs", luo_leak["Raw_logT__Mounting_Grouped_5F"]["SVM"])
    print("  Luo2026 pre->pst:", shift_res["pre_to_pst"])
    print("  Luo2026 pre->rdry:", shift_res["pre_to_rdry"])
    print("  Luo2026 LOO-Species OOD Mean AUROC:", luo_ood_mean)
    print("  Luo2026 Conformal (alpha=0.10):", luo_conf)

    # ------------------------------------------------------------------
    # C2. RDG Kidney Stones (3,672 pixels across 16 stones, 4 classes, 21 freqs)
    # ------------------------------------------------------------------
    ra_rdg, rr_rdg, y_rdg, stone_id_rdg, freq_rdg = load_rdg_kidney_stones()
    feats_rdg = extract_generic_dual_views(ra_rdg, rr_rdg, sg_w=5)
    feats_rdg["Strict_TF_Dielec"] = np.hstack([feats_rdg["Strict_TF"], extract_dielectric_features(ra_rdg, rr_rdg, freq_rdg, sg_w=5)])

    # Create stone-grouped patch_id for within-stone repeatability (stone + patch)
    rdg_bench = {"leakage_gap": {}, "loso_4fold": {}, "ood_leave_one_type": {}, "conformal_alpha010": {}}
    # 4-fold LOSO (each fold holds out 1 stone per type = 4 stones out, 12 stones train)
    loso_splits = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(ra_rdg, y_rdg, stone_id_rdg))
    rand_splits = list(StratifiedKFold(4, shuffle=True, random_state=SEED).split(ra_rdg, y_rdg))

    for fn in ["Raw_an", "n_only", "alpha_only", "rho_TF", "SNV_an", "Strict_TF", "Strict_TF_Dielec"]:
        X_r = feats_rdg[fn]
        rdg_bench["loso_4fold"][fn] = {}
        for mname in ["kNN5", "RBF_SVM", "RF", "ExtraTrees", "PLS_DA", "TIRG_NoSel"]:
            oof = np.empty_like(y_rdg)
            for tr, te in loso_splits:
                if mname == "TIRG_NoSel":
                    st = compute_weighted_lda_svm_state(X_r[tr], y_rdg[tr], g_tr=stone_id_rdg[tr], keep_ratio=0.70, alpha_w=0.5, selector="unsup_r")
                    F_tr = np.hstack([st["X_tr_phys"], st["Z_tr_s"] * 2.0])
                    clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED).fit(F_tr, y_rdg[tr])
                    oof[te] = score_state_and_ood(st, X_r[te], clf, lam=2.0)["preds"]
                else:
                    sc = StandardScaler()
                    Xtr, Xte = sc.fit_transform(X_r[tr]), sc.transform(X_r[te])
                    if mname == "kNN5":
                        oof[te] = KNeighborsClassifier(n_neighbors=5).fit(Xtr, y_rdg[tr]).predict(Xte)
                    elif mname == "RBF_SVM":
                        oof[te] = SVC(C=10, gamma="scale", random_state=SEED).fit(Xtr, y_rdg[tr]).predict(Xte)
                    elif mname == "RF":
                        oof[te] = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=6).fit(Xtr, y_rdg[tr]).predict(Xte)
                    elif mname == "ExtraTrees":
                        oof[te] = ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=6).fit(Xtr, y_rdg[tr]).predict(Xte)
                    else:
                        Ytr_oh = pd.get_dummies(y_rdg[tr]).values.astype(float)
                        pls = PLSRegression(n_components=min(8, Xtr.shape[1], len(np.unique(y_rdg[tr])) + 4)).fit(Xtr, Ytr_oh)
                        clss = np.array(sorted(np.unique(y_rdg[tr])))
                        oof[te] = clss[np.argmax(pls.predict(Xte), axis=1)]
            pix_acc = round(float(accuracy_score(y_rdg, oof) * 100), 2)
            st_acc, scorr, stot, _ = compute_pellet_vote(y_rdg, oof, stone_id_rdg)
            rdg_bench["loso_4fold"][fn][mname] = {"pixel_acc": pix_acc, "stone_acc": round(st_acc, 2), "stone_ratio": f"{scorr}/{stot}"}

            if fn == "Raw_an" and mname in ("kNN5", "RBF_SVM", "RF"):
                oof_rnd = np.empty_like(y_rdg)
                for tr, te in rand_splits:
                    sc = StandardScaler()
                    Xtr, Xte = sc.fit_transform(X_r[tr]), sc.transform(X_r[te])
                    if mname == "kNN5":
                        oof_rnd[te] = KNeighborsClassifier(n_neighbors=5).fit(Xtr, y_rdg[tr]).predict(Xte)
                    elif mname == "RBF_SVM":
                        oof_rnd[te] = SVC(C=10, gamma="scale", random_state=SEED).fit(Xtr, y_rdg[tr]).predict(Xte)
                    else:
                        oof_rnd[te] = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=6).fit(Xtr, y_rdg[tr]).predict(Xte)
                rnd_acc = round(float(accuracy_score(y_rdg, oof_rnd) * 100), 2)
                rdg_bench["leakage_gap"][mname] = {
                    "random_pixel_acc": rnd_acc,
                    "loso_pixel_acc": pix_acc,
                    "optimism_gap_pct": round(rnd_acc - pix_acc, 2),
                }

    # RDG Leave-One-Type-Out OOD + Stone-Conformal
    X_r_best = feats_rdg["Raw_an"]
    rdg_ood = {}
    for hold_tp in sorted(np.unique(y_rdg)):
        tr_m = y_rdg != hold_tp
        ood_m = y_rdg == hold_tp
        in_splits = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(X_r_best[tr_m], y_rdg[tr_m], stone_id_rdg[tr_m]))
        id_sc = {k: np.zeros(np.sum(tr_m)) for k in ("T2", "Q_res", "U_prob", "Q_2U")}
        ood_list = {k: [] for k in ("T2", "Q_res", "U_prob", "Q_2U")}
        for itr, ite in in_splits:
            st_r = compute_weighted_lda_svm_state(X_r_best[tr_m][itr], y_rdg[tr_m][itr], g_tr=stone_id_rdg[tr_m][itr], keep_ratio=0.7, alpha_w=0.5, selector="unsup_r")
            clf_r = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED).fit(np.hstack([st_r["X_tr_phys"], st_r["Z_tr_s"] * 2.0]), y_rdg[tr_m][itr])
            r_id = score_state_and_ood(st_r, X_r_best[tr_m][ite], clf_r, lam=2.0)
            r_ood = score_state_and_ood(st_r, X_r_best[ood_m], clf_r, lam=2.0)
            for k in ("T2", "Q_res", "U_prob", "Q_2U"):
                id_sc[k][ite] = r_id[k]
                ood_list[k].append(r_ood[k])
        rdg_ood[hold_tp] = {
            k: group_mean_auroc(id_sc[k], np.mean(ood_list[k], axis=0), stone_id_rdg[tr_m], stone_id_rdg[ood_m])
            for k in ("T2", "Q_res", "U_prob", "Q_2U")
        }
    rdg_bench["ood_leave_one_type"] = {
        "per_type": rdg_ood,
        "mean": {k: round(float(np.mean([v[k] for v in rdg_ood.values()])), 4) for k in ("T2", "Q_res", "U_prob", "Q_2U")},
    }

    # RDG Conformal (calibrate on fold 0 proper-train/cal stones, evaluate held-out fold 0 stones, average 4 folds)
    c_agg = {"scan_q_on_scans": [], "scan_q_on_groups": [], "group_q_on_groups": []}
    for tr, te in loso_splits:
        in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(X_r_best[tr], y_rdg[tr], stone_id_rdg[tr]))
        ptr, pcal = in_sp[0]
        st_rc = compute_weighted_lda_svm_state(X_r_best[tr][ptr], y_rdg[tr][ptr], g_tr=stone_id_rdg[tr][ptr], keep_ratio=0.7, alpha_w=0.5, selector="unsup_r")
        clf_rc = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED).fit(np.hstack([st_rc["X_tr_phys"], st_rc["Z_tr_s"] * 2.0]), y_rdg[tr][ptr])
        pcal_pr = score_state_and_ood(st_rc, X_r_best[tr][pcal], clf_rc, lam=2.0)["probs"]
        pte_pr = score_state_and_ood(st_rc, X_r_best[te], clf_rc, lam=2.0)["probs"]
        cc = conformal_compare(pcal_pr, y_rdg[tr][pcal], stone_id_rdg[tr][pcal], pte_pr, y_rdg[te], stone_id_rdg[te], clf_rc.classes_, alpha=0.10)
        for ck in c_agg:
            c_agg[ck].append(cc[ck]["cov_pct"])
    rdg_bench["conformal_alpha010"] = {ck: round(float(np.mean(v)), 2) for ck, v in c_agg.items()}

    out["rdg_kidney_stones"] = rdg_bench
    print("  RDG Leakage Gap (Random pixel vs LOSO stone):", rdg_bench["leakage_gap"])
    for fn in ["Raw_an", "n_only", "alpha_only", "rho_TF", "SNV_an", "Strict_TF", "Strict_TF_Dielec"]:
        rr_f = rdg_bench["loso_4fold"][fn]
        print(f"    RDG {fn:16s} | kNN5={rr_f['kNN5']['pixel_acc']:5.2f}({rr_f['kNN5']['stone_acc']:5.1f}%) | "
              f"SVM={rr_f['RBF_SVM']['pixel_acc']:5.2f}({rr_f['RBF_SVM']['stone_acc']:5.1f}%) | "
              f"RF={rr_f['RF']['pixel_acc']:5.2f}({rr_f['RF']['stone_acc']:5.1f}%) | "
              f"TIRG={rr_f['TIRG_NoSel']['pixel_acc']:5.2f}({rr_f['TIRG_NoSel']['stone_acc']:5.1f}%)")
    print("  RDG LOO-Type OOD Mean Stone AUROC:", rdg_bench["ood_leave_one_type"]["mean"])
    print("  RDG Conformal Cov (alpha=0.10):", rdg_bench["conformal_alpha010"])
    return out


def re_sub_digits(s: str) -> str:
    return "".join(ch for ch in s if not ch.isdigit())


def load_rdg_kidney_stones():
    ra_l, rr_l, y_l, st_l = [], [], [], []
    freq_out = None
    for tdir in sorted([d for d in RDG_DIR.iterdir() if d.is_dir() and d.name.startswith("Type_")]):
        tname = tdir.name
        for sdir in sorted([s for s in tdir.iterdir() if s.is_dir()]):
            sname = sdir.name
            for csvf in sorted(sdir.rglob("*.csv")):
                df = pd.read_csv(csvf)
                if freq_out is None:
                    freq_out = np.asarray(ast.literal_eval(df["frequency_THz"].iloc[0]), dtype=np.float64)
                n_arr = np.asarray([ast.literal_eval(v) for v in df["refractive_index"]], dtype=np.float64)
                a_arr = np.asarray([ast.literal_eval(v) for v in df["absorption_coefficient"]], dtype=np.float64)
                # Filter any non-finite rows
                ok = np.all(np.isfinite(n_arr), axis=1) & np.all(np.isfinite(a_arr), axis=1)
                ra_l.append(a_arr[ok])
                rr_l.append(n_arr[ok])
                y_l.extend([tname] * int(np.sum(ok)))
                st_l.extend([sname] * int(np.sum(ok)))
    return np.vstack(ra_l), np.vstack(rr_l), np.array(y_l), np.array(st_l), freq_out


# ==============================================================================
# PILOT D: Pure In-House OOD-Gated TTA (9 Real dt_p Splits) & Pellet-Grouped Conformal
# ==============================================================================
def run_pilot_d():
    print("\n" + "=" * 88)
    print("[PILOT D] In-House Pure Cohorts: Unsupervised TTA on 9 Real dt_p Splits & Group-Conformal")
    print("=" * 88)
    raw_td = np.load(RAW_TD_CACHE_PATH, allow_pickle=True)
    out = {"extrap_tta": {}, "conformal_scan_vs_pellet": {}}

    for spec in INHOUSE_SPECS:
        dk = spec["key"]
        ra = raw_td[f"{dk}__ra_q"]
        rr = raw_td[f"{dk}__rr_q"]
        y = raw_td[f"{dk}__y_q"]
        g = raw_td[f"{dk}__g_q"]
        dt_p = raw_td[f"{dk}__dt_p_q"]
        X_amp = extract_views(ra, rr)["Original_DualView"]
        X_tf = extract_views(ra, rr)["Strictly_TF_Fusion"]

        # Reconstruct exact 3 pellet-dt_p extrapolation splits per matrix
        p_dt, p_y = {}, {}
        for gi in np.unique(g):
            m = g == gi
            p_dt[gi] = float(np.mean(dt_p[m]))
            p_y[gi] = y[m][0]

        tr_m_mid, te_m_mid = np.zeros(len(y), dtype=bool), np.zeros(len(y), dtype=bool)
        tr_m_thin, te_m_thin = np.zeros(len(y), dtype=bool), np.zeros(len(y), dtype=bool)
        tr_m_thk, te_m_thk = np.zeros(len(y), dtype=bool), np.zeros(len(y), dtype=bool)
        for cls in np.unique(y):
            cls_gs = sorted([gi for gi, yc in p_y.items() if yc == cls], key=lambda gi: p_dt[gi])
            n_g = len(cls_gs)
            n_tr = max(2, int(round(0.6 * n_g)))
            lo = (n_g - n_tr) // 2
            mid_tr = set(cls_gs[lo:lo + n_tr])
            thin_tr = set(cls_gs[:n_tr])
            thick_tr = set(cls_gs[-n_tr:])
            for idx_r in range(len(y)):
                if y[idx_r] != cls:
                    continue
                if g[idx_r] in mid_tr:
                    tr_m_mid[idx_r] = True
                else:
                    te_m_mid[idx_r] = True
                if g[idx_r] in thin_tr:
                    tr_m_thin[idx_r] = True
                else:
                    te_m_thin[idx_r] = True
                if g[idx_r] in thick_tr:
                    tr_m_thk[idx_r] = True
                else:
                    te_m_thk[idx_r] = True

        ext_res = {}
        for rname, tr_m, te_m in [("Mid60_to_Tails40", tr_m_mid, te_m_mid), ("Thin60_to_Thick40", tr_m_thin, te_m_thin), ("Thick60_to_Thin40", tr_m_thk, te_m_thk)]:
            # AmpRet Frozen & Z-TTA
            st_a = compute_weighted_lda_svm_state(X_amp[tr_m], y[tr_m], g_tr=g[tr_m], keep_ratio=0.35, alpha_w=0.5, selector="unsup_r")
            clf_a = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED).fit(np.hstack([st_a["X_tr_phys"], st_a["Z_tr_s"] * 2.0]), y[tr_m])
            pa_f = score_state_and_ood(st_a, X_amp[te_m], clf_a, lam=2.0, tta_mode=None)["preds"]
            pa_t = score_state_and_ood(st_a, X_amp[te_m], clf_a, lam=2.0, tta_mode="zmatch")["preds"]

            # TIRG Frozen & Z-TTA & Mean-Shift TTA
            st_t = compute_weighted_lda_svm_state(X_tf[tr_m], y[tr_m], g_tr=g[tr_m], keep_ratio=0.35, alpha_w=0.5, selector="unsup_r")
            clf_t = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED).fit(np.hstack([st_t["X_tr_phys"], st_t["Z_tr_s"] * 2.0]), y[tr_m])
            pt_f = score_state_and_ood(st_t, X_tf[te_m], clf_t, lam=2.0, tta_mode=None)["preds"]
            pt_zt = score_state_and_ood(st_t, X_tf[te_m], clf_t, lam=2.0, tta_mode="zmatch")["preds"]
            pt_ms = score_state_and_ood(st_t, X_tf[te_m], clf_t, lam=2.0, tta_mode="mean_shift")["preds"]

            ext_res[rname] = {
                "Amp_Frozen": round(float(accuracy_score(y[te_m], pa_f) * 100), 2),
                "Amp_ZTTA": round(float(accuracy_score(y[te_m], pa_t) * 100), 2),
                "TIRG_Frozen": round(float(accuracy_score(y[te_m], pt_f) * 100), 2),
                "TIRG_ZTTA": round(float(accuracy_score(y[te_m], pt_zt) * 100), 2),
                "TIRG_MeanShift": round(float(accuracy_score(y[te_m], pt_ms) * 100), 2),
            }
        out["extrap_tta"][dk] = ext_res
        avg_f = np.mean([v["TIRG_Frozen"] for v in ext_res.values()])
        avg_zt = np.mean([v["TIRG_ZTTA"] for v in ext_res.values()])
        avg_ms = np.mean([v["TIRG_MeanShift"] for v in ext_res.values()])
        avg_af = np.mean([v["Amp_Frozen"] for v in ext_res.values()])
        avg_at = np.mean([v["Amp_ZTTA"] for v in ext_res.values()])
        print(f"  [Extrap TTA {dk:22s}] Amp(Froz={avg_af:.2f}%, ZTTA={avg_at:.2f}%) | TIRG(Froz={avg_f:.2f}%, ZTTA={avg_zt:.2f}%, MeanShift={avg_ms:.2f}%)")

        # Group-Conformal vs Scan-Conformal (5-fold pellet-grouped)
        sp5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_tf, y, g))
        cov_agg = {"scan_q_on_scans": [], "scan_q_on_groups": [], "group_q_on_groups": []}
        for tr, te in sp5:
            insp = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(X_tf[tr], y[tr], g[tr]))
            ptr, pcal = insp[0]
            st_c = compute_weighted_lda_svm_state(X_tf[tr][ptr], y[tr][ptr], g_tr=g[tr][ptr], keep_ratio=0.35, alpha_w=0.5, selector="unsup_r")
            clf_c = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED).fit(np.hstack([st_c["X_tr_phys"], st_c["Z_tr_s"] * 2.0]), y[tr][ptr])
            pcal_pr = score_state_and_ood(st_c, X_tf[tr][pcal], clf_c, lam=2.0)["probs"]
            pte_pr = score_state_and_ood(st_c, X_tf[te], clf_c, lam=2.0)["probs"]
            cc = conformal_compare(pcal_pr, y[tr][pcal], g[tr][pcal], pte_pr, y[te], g[te], clf_c.classes_, alpha=0.10)
            for ck in cov_agg:
                cov_agg[ck].append(cc[ck]["cov_pct"])
        out["conformal_scan_vs_pellet"][dk] = {ck: round(float(np.mean(v)), 2) for ck, v in cov_agg.items()}
        print(f"  [Conformal {dk:22s}]", out["conformal_scan_vs_pellet"][dk])

    return out


def main():
    t0 = time.time()
    print("=" * 88)
    print("  V3 FEASIBILITY PILOT: PURE MULTI-COHORT DIAGNOSIS, TTA, OOD & GROUP-CONFORMAL")
    print("=" * 88)

    res = {
        "pilot_a_accuracy_diag": run_pilot_a(),
        "pilot_b_local_temporal_adulterant": run_pilot_b(),
        "pilot_c_public_benchmarks": run_pilot_c(),
        "pilot_d_inhouse_tta_conformal": run_pilot_d(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = OUT_PILOT_DIR / "v3_feasibility_pilot.json"
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE in {res['elapsed_sec']:.1f}s] Saved pilot results -> {out_path}")


if __name__ == "__main__":
    main()
