import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import savgol_filter
from sklearn.covariance import LedoitWolf
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

SEED = 42
SEEDS = [42, 100, 2026]

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_ROOT = PROJECT_DIR / "01_原始实验数据"
OUT_RES_DIR = PROJECT_DIR / "05_实验结果" / "模型结果"
OUT_RES_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_RES_DIR / "Unified_Framework_V2_Validation.json"

INHOUSE_DATASETS = [
    ("Astragali Radix (Root)", DATA_ROOT / "黄芪" / "huangqi_fast_cache.npz"),
    ("Ziziphi Spinosae Semen (Seed)", DATA_ROOT / "酸枣仁" / "suanzaoren_fast_cache.npz"),
    ("Gastrodia elata (Tuber)", DATA_ROOT / "天麻" / "tianma_fast_cache.npz"),
]
GINSENG_DIR = DATA_ROOT / "External_Ginseng_Mendeley" / "Dataset"


# ==============================================================================
# 1. Data Loaders & Intra-Sample Feature Representations
# ==============================================================================
def assign_pellet_groups(y):
    groups = np.empty(len(y), dtype=object)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        for local_i, g_i in enumerate(idx):
            groups[g_i] = f"{c}__P{local_i // 5:02d}"
    return groups


def unified_physical_qc(raw_a, raw_r, y, groups):
    ma = raw_a.mean(axis=1)
    mr = raw_r.mean(axis=1)
    mask = (mr >= 1.2) & (mr <= 2.6) & (ma <= 55.0)
    return raw_a[mask], raw_r[mask], y[mask], groups[mask], mask


def load_external_ginseng():
    ra_list, rr_list, y_list, g_list = [], [], [], []
    freq_ref = None
    for j in range(1, 7):
        da = pd.read_csv(GINSENG_DIR / f"data_a{j}.csv")
        dn = pd.read_csv(GINSENG_DIR / f"data_n{j}.csv")
        lbl = pd.read_csv(GINSENG_DIR / f"label_{j}.csv", header=None).values.ravel().astype(int)
        freq = da.iloc[:, 0].values.astype(float)
        if freq_ref is None:
            freq_ref = freq
        a_arr = da.iloc[:, 1:].values.T.astype(float)
        n_arr = dn.iloc[:, 1:].values.T.astype(float)
        assert len(lbl) == a_arr.shape[0] == n_arr.shape[0]
        ra_list.append(a_arr)
        rr_list.append(n_arr)
        y_list.append(lbl)
        g_list.extend([f"G{j}"] * len(lbl))
    ra = np.vstack(ra_list)
    rr = np.vstack(rr_list)
    y = np.concatenate(y_list)
    groups = np.array(g_list, dtype=object)
    ra_q, rr_q, y_q, g_q, qc_mask = unified_physical_qc(ra, rr, y, groups)
    assert len(y_q) == len(y) == 42, f"Unexpected Ginseng QC count: {len(y_q)}"
    return ra_q, rr_q, y_q, g_q, freq_ref


def sample_wise_snv(spec_1d):
    return (spec_1d - np.mean(spec_1d)) / (np.std(spec_1d) + 1e-8)


def extract_all_feature_views(raw_a_all, raw_r_all):
    """
    Adaptive Savitzky-Golay windows matched to spectral grid density:
    - In-house 358 pts (df=0.00229 THz): w_long=19 (~0.043 THz), w_short=15 (~0.034 THz)
    - External Ginseng 65 pts (df=0.0219 THz): w_long=7 (~0.15 THz), w_short=5 (~0.11 THz)
    """
    n_pts = raw_a_all.shape[1]
    w_long, w_short = (19, 15) if n_pts >= 150 else (7, 5)

    X_dual, X_snv, X_rho, X_strict_tf, X_raw = [], [], [], [], []
    for i in range(len(raw_a_all)):
        ra, rr = raw_a_all[i], raw_r_all[i]

        # View 1: SNV-normalized morphology (exact scaling invariance)
        snv_a = sample_wise_snv(ra)
        snv_r = sample_wise_snv(rr)
        env_a = savgol_filter(snv_a, window_length=w_long, polyorder=2, deriv=0)
        d1_a = sample_wise_snv(savgol_filter(snv_a, window_length=w_long, polyorder=2, deriv=1))
        d2_a = sample_wise_snv(savgol_filter(snv_a, window_length=w_short, polyorder=2, deriv=2))
        env_r = savgol_filter(snv_r, window_length=w_long, polyorder=2, deriv=0)
        d1_r = sample_wise_snv(savgol_filter(snv_r, window_length=w_short, polyorder=2, deriv=1))
        v1 = np.hstack([env_a, d1_a, d2_a, env_r, d1_r])

        # View 2: Raw amplitude-preserving envelopes & derivatives
        raw_env_a = savgol_filter(ra, window_length=w_long, polyorder=2, deriv=0)
        raw_d2_a = savgol_filter(ra, window_length=w_short, polyorder=2, deriv=2)
        raw_env_r = savgol_filter(rr, window_length=w_long, polyorder=2, deriv=0)
        raw_d1_r = savgol_filter(rr, window_length=w_short, polyorder=2, deriv=1)
        v2 = np.hstack([raw_env_a, raw_d2_a, raw_env_r, raw_d1_r])

        # Strictly Thickness-Invariant Optical Ratio rho_TF = alpha / max(n - 1, 0.05)
        rho_tf = ra / np.maximum(rr - 1.0, 0.05)
        rho_d0 = savgol_filter(rho_tf, window_length=w_long, polyorder=2, deriv=0)
        rho_d1 = savgol_filter(rho_tf, window_length=w_long, polyorder=2, deriv=1)
        rho_d2 = savgol_filter(rho_tf, window_length=w_short, polyorder=2, deriv=2)
        v_rho = np.hstack([rho_d0, rho_d1, rho_d2])

        X_dual.append(np.hstack([v1, v2]))
        X_snv.append(v1)
        X_rho.append(v_rho)
        X_strict_tf.append(np.hstack([v1, v_rho]))
        X_raw.append(np.hstack([ra, rr]))

    return {
        "Locked_DualView": np.asarray(X_dual),
        "SNV_Only": np.asarray(X_snv),
        "Pure_rhoTF_Only": np.asarray(X_rho),
        "Strictly_TF_Fusion": np.asarray(X_strict_tf),
        "TrackA_Raw": np.asarray(X_raw),
    }


def compute_pellet_vote(y_true, y_pred, groups):
    uniq_p = np.unique(groups)
    p_true, p_pred = [], []
    for p in uniq_p:
        m = groups == p
        p_true.append(y_true[m][0])
        vals, cnts = np.unique(y_pred[m], return_counts=True)
        p_pred.append(vals[np.argmax(cnts)])
    p_true, p_pred = np.asarray(p_true), np.asarray(p_pred)
    corr = int(np.sum(p_true == p_pred))
    tot = int(len(uniq_p))
    return float(corr / tot * 100.0), corr, tot


# ==============================================================================
# 2. Core Selection + Shrinkage-LDA + Nested CV Engine
# ==============================================================================
def compute_unsupervised_repeatability(X_tr_s, g_tr):
    n_features = X_tr_s.shape[1]
    ss_within = np.zeros(n_features, dtype=np.float64)
    dof = 0
    for p in np.unique(g_tr):
        m = g_tr == p
        k = int(m.sum())
        if k >= 2:
            xp = X_tr_s[m]
            ss_within += np.sum((xp - xp.mean(axis=0)) ** 2, axis=0)
            dof += (k - 1)
    var_within = ss_within / max(1, dof)
    var_total = np.var(X_tr_s, axis=0) + 1e-8
    return np.clip(1.0 - var_within / var_total, 0.05, 1.0)


def compute_fold_state(X_tr, y_tr, X_te, g_tr=None, selector="mcuve", n_mc=30, pure_ratio=0.35, seed=42):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    t_sel0 = time.perf_counter()
    n_samples, n_features = X_tr_s.shape
    if selector == "unsup_r":
        stability = compute_unsupervised_repeatability(X_tr_s, g_tr)
    else:
        y_dummy = pd.get_dummies(y_tr).values[:, :-1].astype(float)
        actual_comp = max(1, y_dummy.shape[1])
        coefs = np.zeros((n_mc, n_features))
        rng = np.random.RandomState(seed)
        sample_size = max(actual_comp + 2, int(n_samples * 0.8))
        for i in range(n_mc):
            sub_idx = rng.choice(n_samples, sample_size, replace=False)
            pls = PLSRegression(n_components=actual_comp, max_iter=50, tol=1e-3)
            pls.fit(X_tr_s[sub_idx], y_dummy[sub_idx])
            c = np.abs(pls.coef_)
            if c.ndim > 1 and c.shape[0] != n_features:
                c = c.T
            coefs[i, :] = np.mean(c, axis=1) if c.ndim > 1 else c
        stability = np.mean(coefs, axis=0) / (np.std(coefs, axis=0) + 1e-8)
    sel_time = time.perf_counter() - t_sel0

    n_pure = min(n_features, max(20, int(n_features * pure_ratio)))
    pure_idx = np.sort(np.argsort(stability)[::-1][:n_pure])
    pure_w = np.sqrt(stability[pure_idx] / (np.max(stability[pure_idx]) + 1e-8))

    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")
    Z_tr = lda.fit_transform(X_tr_s[:, pure_idx] * pure_w, y_tr)
    Z_te = lda.transform(X_te_s[:, pure_idx] * pure_w)

    z_scaler = StandardScaler()
    Z_tr_s = z_scaler.fit_transform(Z_tr)
    Z_te_s = z_scaler.transform(Z_te)

    return {
        "scaler": scaler,
        "X_tr_s": X_tr_s,
        "X_te_s": X_te_s,
        "stability": stability,
        "Z_tr_s": Z_tr_s,
        "Z_te_s": Z_te_s,
        "lda": lda,
        "z_scaler": z_scaler,
        "pure_idx": pure_idx,
        "pure_w": pure_w,
        "sel_time": sel_time,
    }


def build_features(st, keep_ratio=0.35, alpha_w=0.5, latent_w=2.0):
    stab = st["stability"]
    n_keep = min(len(stab), max(20, int(len(stab) * keep_ratio)))
    top_idx = np.sort(np.argsort(stab)[::-1][:n_keep])
    sel_stab = stab[top_idx]
    w = np.power(sel_stab / (np.max(sel_stab) + 1e-8), alpha_w)
    F_tr = st["X_tr_s"][:, top_idx] * w
    F_te = st["X_te_s"][:, top_idx] * w
    if latent_w > 0:
        F_tr = np.hstack([F_tr, st["Z_tr_s"] * latent_w])
        F_te = np.hstack([F_te, st["Z_te_s"] * latent_w])
    return F_tr, F_te


def transform_new_with_state(st, X_new, latent_w=2.0, keep_ratio=0.35, alpha_w=0.5):
    X_new_s = st["scaler"].transform(X_new)
    Z_new_s = st["z_scaler"].transform(st["lda"].transform(X_new_s[:, st["pure_idx"]] * st["pure_w"]))
    stab = st["stability"]
    n_keep = min(len(stab), max(20, int(len(stab) * keep_ratio)))
    top_idx = np.sort(np.argsort(stab)[::-1][:n_keep])
    w = np.power(stab[top_idx] / (np.max(stab[top_idx]) + 1e-8), alpha_w)
    F_new = X_new_s[:, top_idx] * w
    if latent_w > 0:
        F_new = np.hstack([F_new, Z_new_s * latent_w])
    return X_new_s, Z_new_s, F_new


def run_nested_proposed(X, y, groups, selector="mcuve", n_mc=30, seed=42, logo=False):
    if logo:
        outer_splits = list(LeaveOneGroupOut().split(X, y, groups))
    else:
        outer_splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, groups))

    oof_preds = np.empty_like(y)
    fold_accs = []
    sel_times = []
    outer_models = []

    for fold_i, (tr_out, te_out) in enumerate(outer_splits, 1):
        assert len(set(groups[tr_out]) & set(groups[te_out])) == 0, "Outer group leakage!"
        X_tr_out, y_tr_out, g_tr_out = X[tr_out], y[tr_out], groups[tr_out]
        X_te_out, y_te_out = X[te_out], y[te_out]

        if logo:
            inner_splits = list(LeaveOneGroupOut().split(X_tr_out, y_tr_out, g_tr_out))
        else:
            inner_splits = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + fold_i).split(X_tr_out, y_tr_out, g_tr_out))

        inner_states = []
        for itr, iva in inner_splits:
            assert len(set(g_tr_out[itr]) & set(g_tr_out[iva])) == 0, "Inner group leakage!"
            inner_states.append(compute_fold_state(X_tr_out[itr], y_tr_out[itr], X_tr_out[iva], g_tr=g_tr_out[itr],
                                                   selector=selector, n_mc=n_mc, seed=seed + fold_i))

        best_acc, best_cfg = -1.0, None
        for lw in [1.0, 2.0, 3.0]:
            for C in [1, 5, 10, 50]:
                for gamma in ["scale", 0.002, 0.005]:
                    in_oof = np.empty_like(y_tr_out)
                    for (itr, iva), st in zip(inner_splits, inner_states):
                        F_itr, F_iva = build_features(st, latent_w=lw)
                        in_oof[iva] = SVC(kernel="rbf", C=C, gamma=gamma, random_state=seed).fit(F_itr, y_tr_out[itr]).predict(F_iva)
                    acc = accuracy_score(y_tr_out, in_oof)
                    if acc > best_acc:
                        best_acc, best_cfg = acc, (lw, C, gamma)

        st_out = compute_fold_state(X_tr_out, y_tr_out, X_te_out, g_tr=g_tr_out, selector=selector, n_mc=n_mc, seed=seed + fold_i)
        sel_times.append(st_out["sel_time"])
        F_tr, F_te = build_features(st_out, latent_w=best_cfg[0])
        clf = SVC(kernel="rbf", C=best_cfg[1], gamma=best_cfg[2], random_state=seed).fit(F_tr, y_tr_out)
        preds = clf.predict(F_te)
        oof_preds[te_out] = preds
        fold_accs.append(float(accuracy_score(y_te_out, preds) * 100.0))
        outer_models.append((te_out, best_cfg[0], st_out, clf))

    scan_acc = float(accuracy_score(y, oof_preds) * 100.0)
    macro_f1 = float(f1_score(y, oof_preds, average="macro"))
    pellet_acc, p_corr, p_tot = compute_pellet_vote(y, oof_preds, groups)
    return {
        "scan_acc": round(scan_acc, 2),
        "fold_sd": round(float(np.std(fold_accs)), 2),
        "macro_f1": round(macro_f1, 4),
        "pellet_acc": round(pellet_acc, 2),
        "pellet_ratio": f"{p_corr}/{p_tot}",
        "avg_sel_sec_per_fold": round(float(np.mean(sel_times)), 5),
        "outer_models": outer_models,
    }


def run_nested_plain_baseline(X, y, groups, model_type, seed=42, logo=False):
    if logo:
        outer_splits = list(LeaveOneGroupOut().split(X, y, groups))
    else:
        outer_splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, groups))

    oof = np.empty_like(y)
    uniq_classes = np.unique(y)
    for fold_i, (tr_out, te_out) in enumerate(outer_splits, 1):
        assert len(set(groups[tr_out]) & set(groups[te_out])) == 0
        X_tr_out, y_tr_out, g_tr_out = X[tr_out], y[tr_out], groups[tr_out]
        X_te_out = X[te_out]
        if logo:
            inner_splits = list(LeaveOneGroupOut().split(X_tr_out, y_tr_out, g_tr_out))
        else:
            inner_splits = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + fold_i).split(X_tr_out, y_tr_out, g_tr_out))

        scaled_in = []
        for itr, iva in inner_splits:
            sc = StandardScaler()
            scaled_in.append((sc.fit_transform(X_tr_out[itr]), sc.transform(X_tr_out[iva]), itr, iva))
        sc_out = StandardScaler()
        X_tr_s, X_te_s = sc_out.fit_transform(X_tr_out), sc_out.transform(X_te_out)

        if model_type == "SVM":
            best_acc, best_cfg = -1.0, None
            for C in [1, 5, 10, 50]:
                for gamma in ["scale", 0.002, 0.005]:
                    in_oof = np.empty_like(y_tr_out)
                    for X_itr, X_iva, itr, iva in scaled_in:
                        in_oof[iva] = SVC(kernel="rbf", C=C, gamma=gamma, random_state=seed).fit(X_itr, y_tr_out[itr]).predict(X_iva)
                    acc = accuracy_score(y_tr_out, in_oof)
                    if acc > best_acc:
                        best_acc, best_cfg = acc, (C, gamma)
            oof[te_out] = SVC(kernel="rbf", C=best_cfg[0], gamma=best_cfg[1], random_state=seed).fit(X_tr_s, y_tr_out).predict(X_te_s)
        elif model_type == "PLSDA":
            best_acc, best_nc = -1.0, 3
            for nc in [3, 5, 8, 12]:
                if nc >= len(y_tr_out) // 2:
                    continue
                in_oof = np.empty_like(y_tr_out)
                for X_itr, X_iva, itr, iva in scaled_in:
                    Yd = pd.get_dummies(y_tr_out[itr]).reindex(columns=uniq_classes, fill_value=0).values.astype(float)
                    pls = PLSRegression(n_components=nc, max_iter=150).fit(X_itr, Yd)
                    in_oof[iva] = uniq_classes[np.argmax(pls.predict(X_iva), axis=1)]
                acc = accuracy_score(y_tr_out, in_oof)
                if acc > best_acc:
                    best_acc, best_nc = acc, nc
            Yd_out = pd.get_dummies(y_tr_out).reindex(columns=uniq_classes, fill_value=0).values.astype(float)
            pls_f = PLSRegression(n_components=best_nc, max_iter=150).fit(X_tr_s, Yd_out)
            oof[te_out] = uniq_classes[np.argmax(pls_f.predict(X_te_s), axis=1)]

    pellet_acc, p_corr, p_tot = compute_pellet_vote(y, oof, groups)
    return {
        "scan_acc": round(float(accuracy_score(y, oof) * 100.0), 2),
        "macro_f1": round(float(f1_score(y, oof, average="macro")), 4),
        "pellet_acc": round(pellet_acc, 2),
        "pellet_ratio": f"{p_corr}/{p_tot}",
    }


# ==============================================================================
# 3. Parallel Workers (Top-level for Windows spawn)
# ==============================================================================
def _s2_stress_job(raw_a, raw_r, y, groups, feat_key, draw, logo):
    uniq_p = np.unique(groups)
    rng = np.random.RandomState(900 + draw)
    s_map = {p: float(rng.uniform(0.85, 1.15)) for p in uniq_p}
    s_vec = np.array([s_map[g] for g in groups])[:, None]
    ra_p = raw_a / s_vec
    rr_p = 1.0 + (raw_r - 1.0) / s_vec
    Xp = extract_all_feature_views(ra_p, rr_p)[feat_key]
    r_p = run_nested_proposed(Xp, y, groups, selector="mcuve", n_mc=20, seed=SEED, logo=logo)
    return feat_key, r_p["scan_acc"]


def _exp_b_seed_job(ds_name, feat_key, X, y, g, selector, seed):
    r = run_nested_proposed(X, y, g, selector=selector, n_mc=30, seed=seed, logo=False)
    r.pop("outer_models", None)
    return ds_name, feat_key, selector, seed, r


# ==============================================================================
# 4. Experiment Modules
# ==============================================================================
def run_experiment_a(ds_name, raw_a, raw_r, y, groups, logo=False):
    feats = extract_all_feature_views(raw_a, raw_r)
    models_out = {}
    outer_caches = {}

    for fk in ["Locked_DualView", "SNV_Only", "Pure_rhoTF_Only", "Strictly_TF_Fusion"]:
        r = run_nested_proposed(feats[fk], y, groups, selector="mcuve", n_mc=30, seed=SEED, logo=logo)
        outer_caches[fk] = r.pop("outer_models")
        models_out[fk] = r

    models_out["TrackA_Raw_SVM"] = run_nested_plain_baseline(feats["TrackA_Raw"], y, groups, "SVM", seed=SEED, logo=logo)
    models_out["TrackB_DualView_PLSDA"] = run_nested_plain_baseline(feats["Locked_DualView"], y, groups, "PLSDA", seed=SEED, logo=logo)
    models_out["TrackB_StrictTF_PLSDA"] = run_nested_plain_baseline(feats["Strictly_TF_Fusion"], y, groups, "PLSDA", seed=SEED, logo=logo)

    # Stress Test S1 (+-10% test-only pellet thickness drift, 5 draws) & S2 (+-15% all-pellet drift, 3 draws)
    uniq_p = np.unique(groups)
    stress_keys = ["Locked_DualView", "SNV_Only", "Pure_rhoTF_Only", "Strictly_TF_Fusion"]
    s1_accs = {k: [] for k in stress_keys}

    for draw in range(5):
        rng = np.random.RandomState(700 + draw)
        s_map = {p: float(rng.uniform(0.90, 1.10)) for p in uniq_p}
        s_vec = np.array([s_map[g] for g in groups])[:, None]
        ra_p = raw_a / s_vec
        rr_p = 1.0 + (raw_r - 1.0) / s_vec
        feats_p = extract_all_feature_views(ra_p, rr_p)
        for fk in stress_keys:
            Xp = feats_p[fk]
            oof_p = np.empty_like(y)
            for te_out, lw, st_out, clf in outer_caches[fk]:
                _, _, F_te = transform_new_with_state(st_out, Xp[te_out], latent_w=lw)
                oof_p[te_out] = clf.predict(F_te)
            s1_accs[fk].append(float(accuracy_score(y, oof_p) * 100.0))

    s2_jobs = [(fk, draw) for draw in range(3) for fk in stress_keys]
    s2_res = Parallel(n_jobs=min(12, len(s2_jobs)), prefer="processes")(
        delayed(_s2_stress_job)(raw_a, raw_r, y, groups, fk, dr, logo) for fk, dr in s2_jobs
    )
    s2_accs = {k: [] for k in stress_keys}
    for fk, acc in s2_res:
        s2_accs[fk].append(acc)

    stress_out = {}
    for fk in stress_keys:
        clean = models_out[fk]["scan_acc"]
        s1_m = float(np.mean(s1_accs[fk]))
        s2_m = float(np.mean(s2_accs[fk]))
        stress_out[fk] = {
            "clean_acc": clean,
            "S1_test10pct_mean": round(s1_m, 2),
            "S1_drop": round(s1_m - clean, 2),
            "S2_all15pct_mean": round(s2_m, 2),
            "S2_drop": round(s2_m - clean, 2),
        }
    return {"clean_models": models_out, "thickness_stress": stress_out}


def run_experiment_c_ood_and_conformal(ds_name, X, y, groups, X_bad=None, logo=False):
    """
    1) Dual-Statistic OOD:
       - In-subspace Hotelling T^2 (LedoitWolf Mahalanobis on Z_tr_s)
       - Orthogonal Q-Residual / SPE (PCA keeping >=95% variance on X_tr_s)
       - RBF-SVM Uncertainty (1 - max_prob)
       - Combined Chemometric OOD = T2/q95 + Q/q95 + U_prob (normalized strictly on training fold!)
    2) Non-Empty Split-Conformal Prediction across all 4 datasets.
    """
    res = {}

    # Part 1: C1 Real QC-Corrupted Pellet OOD (in-house matrices only)
    if X_bad is not None and len(X_bad) > 0:
        outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        scores_id = {k: np.empty(len(y), dtype=float) for k in ["T2", "Q_res", "U_prob", "Dual_T2+Q", "Tri_T2+Q+Prob"]}
        scores_bad = {k: [] for k in scores_id}

        for fold_i, (tr_out, te_out) in enumerate(outer_cv.split(X, y, groups), 1):
            st = compute_fold_state(X[tr_out], y[tr_out], X[te_out], g_tr=groups[tr_out], selector="mcuve", n_mc=25, seed=SEED + fold_i)
            F_tr, F_te = build_features(st, latent_w=2.0)
            clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED + fold_i).fit(F_tr, y[tr_out])

            lw_cov = LedoitWolf().fit(st["Z_tr_s"])
            pca = PCA(n_components=min(0.95, st["X_tr_s"].shape[0] - 2) if st["X_tr_s"].shape[0] > 50 else 0.95, svd_solver="full").fit(st["X_tr_s"])

            t2_tr = lw_cov.mahalanobis(st["Z_tr_s"])
            q_tr = np.sum((st["X_tr_s"] - pca.inverse_transform(pca.transform(st["X_tr_s"]))) ** 2, axis=1)
            q95_t2 = float(np.percentile(t2_tr, 95)) + 1e-8
            q95_q = float(np.percentile(q_tr, 95)) + 1e-8

            t2_te = lw_cov.mahalanobis(st["Z_te_s"])
            q_te = np.sum((st["X_te_s"] - pca.inverse_transform(pca.transform(st["X_te_s"]))) ** 2, axis=1)
            u_te = 1.0 - np.max(clf.predict_proba(F_te), axis=1)

            scores_id["T2"][te_out] = t2_te / q95_t2
            scores_id["Q_res"][te_out] = q_te / q95_q
            scores_id["U_prob"][te_out] = u_te
            scores_id["Dual_T2+Q"][te_out] = (t2_te / q95_t2) + (q_te / q95_q)
            scores_id["Tri_T2+Q+Prob"][te_out] = (t2_te / q95_t2) + (q_te / q95_q) + 2.0 * u_te

            Xb_s, Zb_s, F_bad = transform_new_with_state(st, X_bad, latent_w=2.0)
            t2_b = lw_cov.mahalanobis(Zb_s)
            q_b = np.sum((Xb_s - pca.inverse_transform(pca.transform(Xb_s))) ** 2, axis=1)
            u_b = 1.0 - np.max(clf.predict_proba(F_bad), axis=1)

            scores_bad["T2"].append(t2_b / q95_t2)
            scores_bad["Q_res"].append(q_b / q95_q)
            scores_bad["U_prob"].append(u_b)
            scores_bad["Dual_T2+Q"].append((t2_b / q95_t2) + (q_b / q95_q))
            scores_bad["Tri_T2+Q+Prob"].append((t2_b / q95_t2) + (q_b / q95_q) + 2.0 * u_b)

        res["C1_real_corrupted_auroc"] = {}
        for k in scores_id:
            b_arr = np.mean(scores_bad[k], axis=0)
            lbl = np.hstack([np.zeros(len(y)), np.ones(len(X_bad))])
            res["C1_real_corrupted_auroc"][k] = round(float(roc_auc_score(lbl, np.hstack([scores_id[k], b_arr]))), 4)

    # Part 2: C2 Leave-One-Origin-Out Unseen-Class OOD (for multi-class >=3 in-house matrices)
    classes = sorted(np.unique(y).tolist())
    if len(classes) >= 3:
        auroc_scan = {k: [] for k in ["T2", "Q_res", "U_prob", "Q+U_prob", "T2+Q+U_prob"]}
        auroc_pel = {k: [] for k in auroc_scan}

        for held in classes:
            km, om = (y != held), (y == held)
            Xk, yk, gk = X[km], y[km], groups[km]
            Xo, go = X[om], groups[om]

            id_s = {k: np.empty(len(yk), dtype=float) for k in auroc_scan}
            ood_f = {k: [] for k in auroc_scan}
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
            for fold_i, (tr_k, te_k) in enumerate(cv.split(Xk, yk, gk), 1):
                st = compute_fold_state(Xk[tr_k], yk[tr_k], Xk[te_k], g_tr=gk[tr_k], selector="mcuve", n_mc=20, seed=SEED + fold_i)
                F_tr, F_te = build_features(st, latent_w=2.0)
                clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED + fold_i).fit(F_tr, yk[tr_k])

                lw_cov = LedoitWolf().fit(st["Z_tr_s"])
                pca = PCA(n_components=0.95, svd_solver="full").fit(st["X_tr_s"])

                q95_t2 = float(np.percentile(lw_cov.mahalanobis(st["Z_tr_s"]), 95)) + 1e-8
                q_tr = np.sum((st["X_tr_s"] - pca.inverse_transform(pca.transform(st["X_tr_s"]))) ** 2, axis=1)
                q95_q = float(np.percentile(q_tr, 95)) + 1e-8

                t2_te = lw_cov.mahalanobis(st["Z_te_s"]) / q95_t2
                q_te = np.sum((st["X_te_s"] - pca.inverse_transform(pca.transform(st["X_te_s"]))) ** 2, axis=1) / q95_q
                u_te = 1.0 - np.max(clf.predict_proba(F_te), axis=1)

                id_s["T2"][te_k] = t2_te
                id_s["Q_res"][te_k] = q_te
                id_s["U_prob"][te_k] = u_te
                id_s["Q+U_prob"][te_k] = q_te + 2.0 * u_te
                id_s["T2+Q+U_prob"][te_k] = t2_te + q_te + 2.0 * u_te

                Xo_s, Zo_s, Fo = transform_new_with_state(st, Xo, latent_w=2.0)
                t2_o = lw_cov.mahalanobis(Zo_s) / q95_t2
                q_o = np.sum((Xo_s - pca.inverse_transform(pca.transform(Xo_s))) ** 2, axis=1) / q95_q
                u_o = 1.0 - np.max(clf.predict_proba(Fo), axis=1)

                ood_f["T2"].append(t2_o)
                ood_f["Q_res"].append(q_o)
                ood_f["U_prob"].append(u_o)
                ood_f["Q+U_prob"].append(q_o + 2.0 * u_o)
                ood_f["T2+Q+U_prob"].append(t2_o + q_o + 2.0 * u_o)

            lbl_s = np.hstack([np.zeros(len(yk)), np.ones(len(Xo))])
            uniq_gk, uniq_go = np.unique(gk), np.unique(go)
            lbl_p = np.hstack([np.zeros(len(uniq_gk)), np.ones(len(uniq_go))])
            for k in auroc_scan:
                o_s = np.mean(ood_f[k], axis=0)
                auroc_scan[k].append(float(roc_auc_score(lbl_s, np.hstack([id_s[k], o_s]))))
                p_id = [float(id_s[k][gk == p].mean()) for p in uniq_gk]
                p_ood = [float(o_s[go == p].mean()) for p in uniq_go]
                auroc_pel[k].append(float(roc_auc_score(lbl_p, np.hstack([p_id, p_ood]))))

        res["C2_unseen_origin_scan_auroc"] = {k: round(float(np.mean(v)), 4) for k, v in auroc_scan.items()}
        res["C2_unseen_origin_pellet_auroc"] = {k: round(float(np.mean(v)), 4) for k, v in auroc_pel.items()}

    # Part 3: Regularized Non-Empty Split-Conformal Prediction (All 4 datasets!)
    c2i = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c2i[c] for c in y])
    if logo:
        outer_splits = list(LeaveOneGroupOut().split(X, y_idx, groups))
    else:
        outer_splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y_idx, groups))

    oof_probs = np.zeros((len(y_idx), len(classes)), dtype=float)
    q_scan_fold = {0.10: np.zeros(len(y_idx)), 0.05: np.zeros(len(y_idx))}
    q_pel_fold = {0.10: {}, 0.05: {}}

    for fold_i, (tr_out, te_out) in enumerate(outer_splits, 1):
        assert len(set(groups[tr_out]) & set(groups[te_out])) == 0
        # For Ginseng (5 remaining groups in tr_out), split 2 groups (~40%) or 1-2 groups via StratifiedGroupKFold(3)
        n_cal_splits = 3 if logo else 4
        cal_cv = StratifiedGroupKFold(n_splits=n_cal_splits, shuffle=True, random_state=SEED + fold_i)
        prop_i, cal_i = next(cal_cv.split(X[tr_out], y_idx[tr_out], groups[tr_out]))
        prop_g, cal_g = tr_out[prop_i], tr_out[cal_i]
        assert len(set(groups[prop_g]) & set(groups[cal_g])) == 0

        st = compute_fold_state(X[prop_g], y_idx[prop_g], X[cal_g], g_tr=groups[prop_g], selector="mcuve", n_mc=25, seed=SEED + fold_i)
        F_prop, F_cal = build_features(st, latent_w=2.0)
        _, _, F_te = transform_new_with_state(st, X[te_out], latent_w=2.0)

        clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED + fold_i).fit(F_prop, y_idx[prop_g])
        p_cal = clf.predict_proba(F_cal)
        p_te = clf.predict_proba(F_te)
        oof_probs[te_out] = p_te

        s_cal_scan = 1.0 - p_cal[np.arange(len(cal_g)), y_idx[cal_g]]
        n_c = len(s_cal_scan)

        uniq_cal_p = np.unique(groups[cal_g])
        s_cal_pel = []
        for gp in uniq_cal_p:
            m = groups[cal_g] == gp
            mp = p_cal[m].mean(axis=0)
            yt = y_idx[cal_g][m][0]
            s_cal_pel.append(1.0 - mp[yt])
        s_cal_pel = np.asarray(s_cal_pel)
        n_cp = len(s_cal_pel)

        te_pellets = np.unique(groups[te_out])
        for alpha in [0.10, 0.05]:
            ql_s = min(1.0, np.ceil((n_c + 1) * (1.0 - alpha)) / n_c)
            q_scan_fold[alpha][te_out] = float(np.quantile(s_cal_scan, ql_s, method="higher"))

            ql_p = min(1.0, np.ceil((n_cp + 1) * (1.0 - alpha)) / n_cp)
            qv_p = float(np.quantile(s_cal_pel, ql_p, method="higher"))
            for gp in te_pellets:
                q_pel_fold[alpha][gp] = qv_p

    conformal_out = {}
    for alpha in [0.10, 0.05]:
        # Non-empty Split Conformal at sample/scan level
        sets_s = (1.0 - oof_probs) <= q_scan_fold[alpha][:, None]
        empty_s = sets_s.sum(axis=1) == 0
        if np.any(empty_s):
            sets_s[empty_s, np.argmax(oof_probs[empty_s], axis=1)] = True
        cov_s = float(np.mean(sets_s[np.arange(len(y_idx)), y_idx]) * 100.0)
        sizes_s = sets_s.sum(axis=1)
        single_m = sizes_s == 1
        single_acc_s = float(np.mean(np.argmax(oof_probs[single_m], axis=1) == y_idx[single_m]) * 100.0) if single_m.sum() > 0 else 0.0

        # Non-empty Split Conformal at group/pellet level (skip if group has mixed classes, e.g. Ginseng!)
        # Note: On Ginseng, group = tablet batch containing BOTH class 0 & class 1 tablets!
        if not logo:
            uniq_p = np.unique(groups)
            p_covs, p_sizes, p_sing_ok, p_sing_tot = [], [], 0, 0
            for gp in uniq_p:
                m = groups == gp
                mp = oof_probs[m].mean(axis=0)
                yt = y_idx[m][0]
                cset = (1.0 - mp) <= q_pel_fold[alpha][gp]
                if cset.sum() == 0:
                    cset[int(np.argmax(mp))] = True
                p_covs.append(bool(cset[yt]))
                p_sizes.append(int(cset.sum()))
                if cset.sum() == 1:
                    p_sing_tot += 1
                    if int(np.argmax(mp)) == yt:
                        p_sing_ok += 1
            pel_dict = {
                "pellet_coverage_pct": round(float(np.mean(p_covs) * 100.0), 2),
                "pellet_avg_set_size": round(float(np.mean(p_sizes)), 2),
                "pellet_singleton_rate_pct": round(float(p_sing_tot / len(uniq_p) * 100.0), 2),
                "pellet_singleton_acc_pct": round(float(p_sing_ok / max(1, p_sing_tot) * 100.0), 2),
            }
        else:
            pel_dict = {}

        conformal_out[f"alpha={alpha:.2f}"] = {
            "sample_coverage_pct": round(cov_s, 2),
            "sample_avg_set_size": round(float(np.mean(sizes_s)), 2),
            "sample_singleton_rate_pct": round(float(np.mean(single_m) * 100.0), 2),
            "sample_singleton_acc_pct": round(single_acc_s, 2),
            **pel_dict,
        }

    res["NonEmpty_Split_Conformal"] = conformal_out
    return res


def main():
    t0 = time.time()
    print("=" * 94, flush=True)
    print("  UNIFIED V2 FRAMEWORK VALIDATION (3 IN-HOUSE MATRICES + EXTERNAL GINSENG MENDELEY DATA)", flush=True)
    print("=" * 94, flush=True)

    datasets = []
    for ds_name, cache_path in INHOUSE_DATASETS:
        d = np.load(cache_path, allow_pickle=True)
        ra, rr, y = d["raw_a"], d["raw_r"], d["y"]
        g = assign_pellet_groups(y)
        ra_q, rr_q, y_q, g_q, qc_mask = unified_physical_qc(ra, rr, y, g)
        datasets.append((ds_name, ra_q, rr_q, y_q, g_q, ra[~qc_mask], rr[~qc_mask], False))
        print(f"  Loaded {ds_name:32s}: QC={len(y_q)}/{len(y)} scans ({len(np.unique(g_q))} pellets)", flush=True)

    ra_g, rr_g, y_g, g_g, _ = load_external_ginseng()
    datasets.append(("External Ginseng (NTHU Mendeley)", ra_g, rr_g, y_g, g_g, np.empty((0, ra_g.shape[1])), np.empty((0, rr_g.shape[1])), True))
    print(f"  Loaded External Ginseng (NTHU Mendeley): QC={len(y_g)}/42 tablets across {len(np.unique(g_g))} independent groups", flush=True)

    report = {"Experiment_A_Thickness_Invariant": {}, "Experiment_B_UnsupR_MultiSeed": {}, "Experiment_C_DualStat_OOD_Conformal": {}}

    # EXPERIMENT A: Strictly Thickness-Invariant Fusion across ALL 4 DATASETS + S1/S2 Stress
    print("\n[EXPERIMENT A] Thickness-Invariant Representation & Stress Tests across All 4 Datasets...", flush=True)
    for ds_name, ra_q, rr_q, y_q, g_q, _, _, is_logo in datasets:
        exp_a = run_experiment_a(ds_name, ra_q, rr_q, y_q, g_q, logo=is_logo)
        report["Experiment_A_Thickness_Invariant"][ds_name] = exp_a
        cm = exp_a["clean_models"]
        st = exp_a["thickness_stress"]
        print(f"  [{ds_name}]", flush=True)
        print(f"    Clean: DualView={cm['Locked_DualView']['scan_acc']}% | StrictTF={cm['Strictly_TF_Fusion']['scan_acc']}% | "
              f"SNV={cm['SNV_Only']['scan_acc']}% | PureRho={cm['Pure_rhoTF_Only']['scan_acc']}% | "
              f"RawSVM={cm['TrackA_Raw_SVM']['scan_acc']}% | PLSDA={cm['TrackB_DualView_PLSDA']['scan_acc']}%", flush=True)
        print(f"    Stress S1 (+-10% test): DualView={st['Locked_DualView']['S1_test10pct_mean']}% ({st['Locked_DualView']['S1_drop']:+.2f}%) | "
              f"StrictTF={st['Strictly_TF_Fusion']['S1_test10pct_mean']}% ({st['Strictly_TF_Fusion']['S1_drop']:+.2f}%)", flush=True)
        print(f"    Stress S2 (+-15% all ): DualView={st['Locked_DualView']['S2_all15pct_mean']}% ({st['Locked_DualView']['S2_drop']:+.2f}%) | "
              f"StrictTF={st['Strictly_TF_Fusion']['S2_all15pct_mean']}% ({st['Strictly_TF_Fusion']['S2_drop']:+.2f}%)", flush=True)

    # EXPERIMENT B: Unsupervised R_j vs Supervised MC-UVE (3 Seeds x 3 In-House Matrices)
    print("\n[EXPERIMENT B] Multi-Seed Stability & Speedup: Unsupervised R_j vs Supervised MC-UVE...", flush=True)
    exp_b_jobs = []
    inhouse_feats = {}
    for ds_name, ra_q, rr_q, y_q, g_q, _, _, is_logo in datasets[:3]:
        fv = extract_all_feature_views(ra_q, rr_q)
        inhouse_feats[ds_name] = (fv, y_q, g_q)
        for fk in ["Locked_DualView", "Strictly_TF_Fusion"]:
            for sel in ["mcuve", "unsup_r"]:
                for sd in SEEDS:
                    exp_b_jobs.append((ds_name, fk, fv[fk], y_q, g_q, sel, sd))

    b_results = Parallel(n_jobs=12, prefer="processes")(
        delayed(_exp_b_seed_job)(*job) for job in exp_b_jobs
    )

    agg_b = {}
    for ds_name, fk, sel, sd, r in b_results:
        agg_b.setdefault(ds_name, {}).setdefault(f"{fk}__{sel}", {})[str(sd)] = r

    for ds_name in agg_b:
        report["Experiment_B_UnsupR_MultiSeed"][ds_name] = {}
        print(f"  [{ds_name}]", flush=True)
        for combo, per_seed in agg_b[ds_name].items():
            scans = [per_seed[str(s)]["scan_acc"] for s in SEEDS]
            pels = [per_seed[str(s)]["pellet_acc"] for s in SEEDS]
            f1s = [per_seed[str(s)]["macro_f1"] for s in SEEDS]
            t_sels = [per_seed[str(s)]["avg_sel_sec_per_fold"] for s in SEEDS]
            summary = {
                "scan_mean": round(float(np.mean(scans)), 2),
                "scan_sd": round(float(np.std(scans)), 2),
                "pellet_mean": round(float(np.mean(pels)), 2),
                "pellet_sd": round(float(np.std(pels)), 2),
                "f1_mean": round(float(np.mean(f1s)), 4),
                "avg_sel_sec_per_fold": round(float(np.mean(t_sels)), 5),
                "per_seed": per_seed,
            }
            report["Experiment_B_UnsupR_MultiSeed"][ds_name][combo] = summary
            print(f"    {combo:30s}: Scan={summary['scan_mean']:.2f}±{summary['scan_sd']:.2f}% | "
                  f"Pellet={summary['pellet_mean']:.2f}±{summary['pellet_sd']:.2f}% | SelTime={summary['avg_sel_sec_per_fold']:.4f}s", flush=True)

    # EXPERIMENT C: Dual-Statistic OOD (T2 + Q-Residual + Prob) & Non-Empty Conformal Prediction
    print("\n[EXPERIMENT C] Dual-Statistic OOD (T2 + Q-Residual + Prob) & Non-Empty Split-Conformal (All 4 Datasets)...", flush=True)
    for ds_name, ra_q, rr_q, y_q, g_q, ra_bad, rr_bad, is_logo in datasets:
        X_use = extract_all_feature_views(ra_q, rr_q)["Locked_DualView"]
        X_bad = extract_all_feature_views(ra_bad, rr_bad)["Locked_DualView"] if len(ra_bad) > 0 else None
        # Test Dual-Statistic OOD on BOTH Locked_DualView and Strictly_TF_Fusion for completeness!
        rc_locked = run_experiment_c_ood_and_conformal(ds_name, X_use, y_q, g_q, X_bad=X_bad, logo=is_logo)
        X_stf = extract_all_feature_views(ra_q, rr_q)["Strictly_TF_Fusion"]
        X_stf_bad = extract_all_feature_views(ra_bad, rr_bad)["Strictly_TF_Fusion"] if len(ra_bad) > 0 else None
        rc_stf = run_experiment_c_ood_and_conformal(ds_name, X_stf, y_q, g_q, X_bad=X_stf_bad, logo=is_logo)
        report["Experiment_C_DualStat_OOD_Conformal"][ds_name] = {"Locked_DualView": rc_locked, "Strictly_TF_Fusion": rc_stf}
        print(f"  [{ds_name}]", flush=True)
        for tag, rc in [("Locked_DualView", rc_locked), ("Strictly_TF_Fusion", rc_stf)]:
            print(f"    <{tag}> Conformal(a=0.10): {rc['NonEmpty_Split_Conformal']['alpha=0.10']}", flush=True)
            if "C1_real_corrupted_auroc" in rc:
                print(f"      C1 Real Bad AUROC: {rc['C1_real_corrupted_auroc']}", flush=True)
            if "C2_unseen_origin_pellet_auroc" in rc:
                print(f"      C2 Unseen Origin Pellet AUROC: {rc['C2_unseen_origin_pellet_auroc']} (Scan: {rc['C2_unseen_origin_scan_auroc']})", flush=True)

    report["total_elapsed_sec"] = round(time.time() - t0, 2)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 94, flush=True)
    print(f"  [V2 VALIDATION COMPLETE] Saved to {OUT_JSON} in {report['total_elapsed_sec']}s", flush=True)
    print("=" * 94, flush=True)


if __name__ == "__main__":
    main()
