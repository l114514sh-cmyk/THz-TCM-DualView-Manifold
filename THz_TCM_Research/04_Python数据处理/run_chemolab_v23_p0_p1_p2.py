import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import functools
import glob
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import scipy.linalg
from joblib import Parallel, delayed
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, _class_cov, _cov
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
print = functools.partial(print, flush=True)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_ROOT = PROJECT_DIR / "01_原始实验数据"
OUT_V2_DIR = PROJECT_DIR / "05_实验结果" / "CHEMOLAB_V2"
SUMMARY_PATH = OUT_V2_DIR / "CHEMOLAB_V2_Master_Summary.json"
PLOT_NPZ_PATH = OUT_V2_DIR / "CHEMOLAB_V2_Plot_Data.npz"
RAW_TD_CACHE_PATH = OUT_V2_DIR / "CHEMOLAB_V23_RawTD_Aligned_Cache.npz"

sys.path.insert(0, str(SCRIPT_DIR))
from run_chemolab_v2_master import (
    INHOUSE_SPECS,
    SEED,
    assign_pellet_groups,
    compute_pellet_vote,
    compute_unsupervised_repeatability,
    extract_views,
    paired_pellet_bootstrap,
    transform_new_with_state,
    unified_physical_qc,
)
from run_chemolab_v21_physics_addendum import C_CM_THZ, D0_CM, RAW_EXCEL_FOLDERS, sim_f2_full_fp_dr

N_JOBS_V23 = min(12, max(1, (os.cpu_count() or 4) - 2))

MODELS_6 = [
    ("AmpRet_DualView_MCUVE", "Original_DualView", "mcuve"),
    ("SNV_Only_MCUVE", "SNV_Only", "mcuve"),
    ("Pure_rhoTF_MCUVE", "Pure_rhoTF_Only", "mcuve"),
    ("TIRG_StrictTF_Uniform", "Strictly_TF_Fusion", "uniform"),
    ("TIRG_StrictTF_Sup_MCUVE", "Strictly_TF_Fusion", "mcuve"),
    ("TIRG_StrictTF_Unsup_R", "Strictly_TF_Fusion", "unsup_r"),
]

MODELS_3_P1 = [
    ("AmpRet_DualView_MCUVE", "Original_DualView", "mcuve"),
    ("SNV_Only_MCUVE", "SNV_Only", "mcuve"),
    ("TIRG_StrictTF_Unsup_R", "Strictly_TF_Fusion", "unsup_r"),
]

MODELS_4_10SEED = [
    ("AmpRet_DualView_MCUVE", "Original_DualView", "mcuve"),
    ("TIRG_StrictTF_Uniform", "Strictly_TF_Fusion", "uniform"),
    ("TIRG_StrictTF_Sup_MCUVE", "Strictly_TF_Fusion", "mcuve"),
    ("TIRG_StrictTF_Unsup_R", "Strictly_TF_Fusion", "unsup_r"),
]

SEEDS_10 = [42, 100, 2026, 7, 13, 21, 77, 123, 512, 999]
KEEP_RATIOS_P2 = [0.15, 0.25, 0.35, 0.50, 0.75, 1.00]
ALPHA_WS_P2 = [0.0, 0.25, 0.5, 1.0, 2.0]
DELTA_D_GRID = np.linspace(-0.20, 0.20, 9)   # -20% .. +20% (step 5%)
DELTA_F_GRID = np.linspace(-0.08, 0.08, 9)   # -8% .. +8% porosity (step 2%)


# ==============================================================================
# Exact Partial-Eigen Shrinkage-LDA + Precomputed RBF Gram Helpers
# ==============================================================================
class ExactPartialShrinkageLDA:
    """
    Mathematically exact equivalent of LinearDiscriminantAnalysis(solver='eigen',
    shrinkage='auto'), extracting only the top (K - 1) generalized eigenvectors via
    scipy.linalg.eigh(..., subset_by_index=[p-(K-1), p-1], driver='gvx').
    """
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        classes, y_idx = np.unique(y, return_inverse=True)
        K = len(classes)
        p = X.shape[1]
        priors = np.bincount(y_idx) / float(len(y))
        means = np.vstack([X[y_idx == k].mean(axis=0) for k in range(K)])
        self.xbar_ = priors @ means
        try:
            Sw = _class_cov(X, y, priors, shrinkage="auto")
            St = _cov(X, shrinkage="auto")
            Sb = St - Sw
            lo = max(0, p - (K - 1))
            _, evecs = scipy.linalg.eigh(Sb, Sw, subset_by_index=[lo, p - 1], driver="gvx")
            evecs = evecs[:, ::-1]
            for j in range(evecs.shape[1]):
                if evecs[np.argmax(np.abs(evecs[:, j])), j] < 0:
                    evecs[:, j] *= -1.0
            self.scalings_ = evecs
        except Exception:
            ref = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(X, y)
            self.xbar_ = priors @ ref.means_
            self.scalings_ = ref.scalings_[:, :K - 1]
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=np.float64) - self.xbar_) @ self.scalings_


def _fast_compute_fold_state(X_tr, y_tr, X_te, g_tr=None, selector="unsup_r",
                             n_mc=30, keep_ratio=0.35, alpha_w=0.5, seed=42):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    n_samples, n_features = X_tr_s.shape

    t_sel0 = time.perf_counter()
    if selector == "uniform":
        stability = np.ones(n_features, dtype=np.float64)
        pure_idx = np.arange(n_features)
        pure_w = np.ones(n_features, dtype=np.float64)
        lda_in_tr, lda_in_te = X_tr_s, X_te_s
    else:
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

        n_pure = min(n_features, max(20, int(n_features * keep_ratio)))
        pure_idx = np.sort(np.argsort(stability)[::-1][:n_pure])
        pure_w = np.power(stability[pure_idx] / (np.max(stability[pure_idx]) + 1e-8), alpha_w)
        lda_in_tr = X_tr_s[:, pure_idx] * pure_w
        lda_in_te = X_te_s[:, pure_idx] * pure_w
    sel_time = time.perf_counter() - t_sel0

    lda = ExactPartialShrinkageLDA().fit(lda_in_tr, y_tr)
    Z_tr = lda.transform(lda_in_tr)
    Z_te = lda.transform(lda_in_te)

    z_scaler = StandardScaler()
    Z_tr_s = z_scaler.fit_transform(Z_tr)
    Z_te_s = z_scaler.transform(Z_te)
    return {
        "scaler": scaler, "X_tr_s": X_tr_s, "X_te_s": X_te_s,
        "stability": stability, "Z_tr_s": Z_tr_s, "Z_te_s": Z_te_s,
        "lda": lda, "z_scaler": z_scaler, "pure_idx": pure_idx, "pure_w": pure_w,
        "lda_in_tr": lda_in_tr, "lda_in_te": lda_in_te,
        "sel_time": sel_time,
    }


def _tune_rbf_precomputed(inner_splits, inner_states, y_tr_out, seed=42):
    """Exact RBF-SVM inner-CV grid search using precomputed pairwise distance matrices."""
    fold_dists = []
    for st in inner_states:
        Xtr_p, Xva_p = st["lda_in_tr"], st["lda_in_te"]
        Ztr, Zva = st["Z_tr_s"], st["Z_te_s"]
        DX_tr = euclidean_distances(Xtr_p, Xtr_p, squared=True)
        DX_va = euclidean_distances(Xva_p, Xtr_p, squared=True)
        DZ_tr = euclidean_distances(Ztr, Ztr, squared=True)
        DZ_va = euclidean_distances(Zva, Ztr, squared=True)
        fold_dists.append((Xtr_p, Ztr, DX_tr, DX_va, DZ_tr, DZ_va))

    best_acc, best_cfg = -1.0, (2.0, 10, "scale")
    for lw in [1.0, 2.0, 3.0]:
        gram_by_gamma = {"scale": [], 0.002: [], 0.005: []}
        for Xtr_p, Ztr, DX_tr, DX_va, DZ_tr, DZ_va in fold_dists:
            D_tr = DX_tr + (lw ** 2) * DZ_tr
            D_va = DX_va + (lw ** 2) * DZ_va
            F_tmp = np.hstack([Xtr_p, Ztr * lw])
            g_scale = 1.0 / (F_tmp.shape[1] * float(F_tmp.var()) + 1e-30)
            for g_key, g_val in [("scale", g_scale), (0.002, 0.002), (0.005, 0.005)]:
                gram_by_gamma[g_key].append((np.exp(-g_val * D_tr), np.exp(-g_val * D_va)))

        for C in [1, 5, 10, 50]:
            for g_key in ["scale", 0.002, 0.005]:
                in_oof = np.empty_like(y_tr_out)
                for (itr, iva), (K_tr, K_va) in zip(inner_splits, gram_by_gamma[g_key]):
                    in_oof[iva] = SVC(kernel="precomputed", C=C, random_state=seed).fit(K_tr, y_tr_out[itr]).predict(K_va)
                acc = accuracy_score(y_tr_out, in_oof)
                if acc > best_acc:
                    best_acc, best_cfg = acc, (lw, C, g_key)
    return best_cfg


def _fast_run_nested_cv(X, y, groups, selector="unsup_r", n_mc=30, keep_ratio=0.35, alpha_w=0.5, seed=42):
    outer_splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, groups))
    oof_preds = np.empty_like(y)
    fold_accs, sel_times, outer_models = [], [], []

    for fold_i, (tr_out, te_out) in enumerate(outer_splits, 1):
        assert len(set(groups[tr_out]) & set(groups[te_out])) == 0
        X_tr_out, y_tr_out, g_tr_out = X[tr_out], y[tr_out], groups[tr_out]
        X_te_out, y_te_out = X[te_out], y[te_out]
        inner_splits = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + fold_i).split(X_tr_out, y_tr_out, g_tr_out))

        inner_states = []
        for itr, iva in inner_splits:
            assert len(set(g_tr_out[itr]) & set(g_tr_out[iva])) == 0
            inner_states.append(
                _fast_compute_fold_state(
                    X_tr_out[itr], y_tr_out[itr], X_tr_out[iva],
                    g_tr=g_tr_out[itr], selector=selector, n_mc=n_mc,
                    keep_ratio=keep_ratio, alpha_w=alpha_w, seed=seed + fold_i
                )
            )

        best_cfg = _tune_rbf_precomputed(inner_splits, inner_states, y_tr_out, seed=seed)

        st_out = _fast_compute_fold_state(
            X_tr_out, y_tr_out, X_te_out,
            g_tr=g_tr_out, selector=selector, n_mc=n_mc,
            keep_ratio=keep_ratio, alpha_w=alpha_w, seed=seed + fold_i
        )
        sel_times.append(st_out["sel_time"])
        F_tr = np.hstack([st_out["lda_in_tr"], st_out["Z_tr_s"] * best_cfg[0]])
        F_te = np.hstack([st_out["lda_in_te"], st_out["Z_te_s"] * best_cfg[0]])
        clf = SVC(kernel="rbf", C=best_cfg[1], gamma=best_cfg[2], random_state=seed).fit(F_tr, y_tr_out)
        preds = clf.predict(F_te)
        oof_preds[te_out] = preds
        fold_accs.append(float(accuracy_score(y_te_out, preds) * 100.0))
        outer_models.append((te_out, best_cfg[0], st_out, clf))

    pellet_acc, p_corr, p_tot, p_f1 = compute_pellet_vote(y, oof_preds, groups)
    return {
        "scan_acc": round(float(accuracy_score(y, oof_preds) * 100.0), 2),
        "fold_sd": round(float(np.std(fold_accs)), 2),
        "macro_f1": round(float(f1_score(y, oof_preds, average="macro")), 4),
        "pellet_acc": round(pellet_acc, 2),
        "pellet_ratio": f"{p_corr}/{p_tot}",
        "pellet_macro_f1": round(p_f1, 4),
        "avg_sel_sec_per_fold": round(float(np.mean(sel_times)), 5),
        "oof_preds": oof_preds,
        "outer_models": outer_models,
    }


def _verify_exact_accelerators():
    """Startup unit check verifying ExactPartialShrinkageLDA & precomputed RBF equivalence."""
    d = np.load(INHOUSE_SPECS[0]["cache"], allow_pickle=True)
    ra_q, rr_q, y_q, g_q, _ = unified_physical_qc(d["raw_a"], d["raw_r"], d["y"], assign_pellet_groups(d["y"]))
    X_sub = StandardScaler().fit_transform(extract_views(ra_q, rr_q)["Strictly_TF_Fusion"][:, :500])

    lda_ref = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(X_sub, y_q)
    Z_ref = lda_ref.transform(X_sub)
    lda_fast = ExactPartialShrinkageLDA().fit(X_sub, y_q)
    Z_fast = lda_fast.transform(X_sub)
    corrs = [abs(np.corrcoef(Z_ref[:, j], Z_fast[:, j])[0, 1]) for j in range(Z_ref.shape[1])]
    assert min(corrs) > 0.999999, f"ExactPartialShrinkageLDA mismatch: {corrs}"

    DX_tr = euclidean_distances(X_sub[:300], X_sub[:300], squared=True)
    DX_va = euclidean_distances(X_sub[300:], X_sub[:300], squared=True)
    g_scale = 1.0 / (X_sub[:300].shape[1] * float(X_sub[:300].var()))
    p_rbf = SVC(kernel="rbf", C=10, gamma="scale", random_state=42).fit(X_sub[:300], y_q[:300]).predict(X_sub[300:])
    p_pre = SVC(kernel="precomputed", C=10, random_state=42).fit(np.exp(-g_scale * DX_tr), y_q[:300]).predict(np.exp(-g_scale * DX_va))
    assert np.array_equal(p_rbf, p_pre), "Precomputed RBF mismatch vs SVC(kernel='rbf')!"
    print(f"[Startup Unit Check PASS] LDA axis corrs={[round(float(c), 7) for c in corrs]} | Precomputed RBF 100% match")


# ==============================================================================
# Incremental Checkpoint Writers
# ==============================================================================
def save_json_checkpoint(section_key, section_val):
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    summary.setdefault("v23_p0_p1_p2", {})[section_key] = section_val
    tmp_path = SUMMARY_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(SUMMARY_PATH)
    print(f"  [Checkpoint Saved] JSON section '{section_key}' -> {SUMMARY_PATH.name}")


def save_npz_checkpoint(new_arrays):
    existing = dict(np.load(PLOT_NPZ_PATH, allow_pickle=True))
    existing.update(new_arrays)
    tmp_path = PLOT_NPZ_PATH.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_path, **existing)
    tmp_path.replace(PLOT_NPZ_PATH)
    print(f"  [Checkpoint Saved] Merged {len(new_arrays)} arrays -> {PLOT_NPZ_PATH.name}")


# ==============================================================================
# Raw Time-Domain Cache Loader + P0 Analysis
# ==============================================================================
def _parabolic_peak_time(t_ps, sig):
    idx = int(np.argmax(np.abs(sig)))
    if 0 < idx < len(sig) - 1:
        y0, y1, y2 = abs(sig[idx - 1]), abs(sig[idx]), abs(sig[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-18:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            return float(t_ps[idx] + delta * (t_ps[idx + 1] - t_ps[idx]))
    return float(t_ps[idx])


def load_or_build_raw_td_cache():
    if RAW_TD_CACHE_PATH.exists():
        print(f"Loading existing aligned Raw-TD cache: {RAW_TD_CACHE_PATH}")
        return dict(np.load(RAW_TD_CACHE_PATH, allow_pickle=True))

    print("Building 1-to-1 aligned Raw-TD cache from all 13 .xlsx files...")
    payload = {}
    for spec in INHOUSE_SPECS:
        ds_key = spec["key"]
        d = np.load(spec["cache"], allow_pickle=True)
        raw_a, raw_r, y, freq = d["raw_a"], d["raw_r"], d["y"], d["freq"]
        g_raw = assign_pellet_groups(y)
        ra_q, rr_q, y_q, g_q, qc_mask = unified_physical_qc(raw_a, raw_r, y, g_raw)

        folder = RAW_EXCEL_FOLDERS[ds_key]
        xfiles = sorted(glob.glob(str(folder / "*.xlsx")))
        all_t_ref, all_t_sam, all_dt_p, all_a_mean_xlsx, all_headers = [], [], [], [], []
        t_ps_ref = None

        for xf in xfiles:
            wb = openpyxl.load_workbook(xf, read_only=True, data_only=True)
            ws_t = wb["时域"]
            ws_t.reset_dimensions()
            rows_t = list(ws_t.iter_rows(values_only=True))
            hdr_t = rows_t[0]
            arr_t = np.array([[float(x) if x is not None else np.nan for x in r] for r in rows_t[1:]], dtype=np.float64)

            ws_a = wb["吸收系数"]
            ws_a.reset_dimensions()
            rows_a = list(ws_a.iter_rows(values_only=True))
            arr_a = np.array([[float(x) if x is not None else np.nan for x in r] for r in rows_a[1:]], dtype=np.float64)
            wb.close()

            t_ps = arr_t[:, 0]
            if t_ps_ref is None:
                t_ps_ref = t_ps.astype(np.float64)
            else:
                assert np.max(np.abs(t_ps - t_ps_ref)) < 1e-4

            e_ref = arr_t[:, 1].astype(np.float32)
            e_sams = arr_t[:, 2:].T.astype(np.float32)
            all_headers.extend([str(h) for h in hdr_t[2:]])

            t_peak_ref = _parabolic_peak_time(t_ps_ref, e_ref)
            for k in range(len(e_sams)):
                all_t_ref.append(e_ref)
                all_t_sam.append(e_sams[k])
                all_dt_p.append(_parabolic_peak_time(t_ps_ref, e_sams[k]) - t_peak_ref)

            fa = arr_a[:, 0]
            fmask = (fa >= freq[0] - 1e-4) & (fa <= freq[-1] + 1e-4)
            all_a_mean_xlsx.extend(np.mean(arr_a[fmask, 1:], axis=0).tolist())

        all_dt_p = np.asarray(all_dt_p, dtype=np.float64)
        all_a_mean_xlsx = np.asarray(all_a_mean_xlsx, dtype=np.float64)
        max_align_diff = float(np.max(np.abs(all_a_mean_xlsx - np.mean(raw_a, axis=1))))
        assert max_align_diff < 0.05
        hardcoded_15mm_cnt = sum("_1.5mm" in h for h in all_headers)
        assert hardcoded_15mm_cnt == len(raw_a)

        payload[f"{ds_key}__t_ps"] = t_ps_ref
        payload[f"{ds_key}__freq"] = freq.astype(np.float64)
        payload[f"{ds_key}__E_ref_q"] = np.asarray(all_t_ref, dtype=np.float32)[qc_mask]
        payload[f"{ds_key}__E_sam_q"] = np.asarray(all_t_sam, dtype=np.float32)[qc_mask]
        payload[f"{ds_key}__dt_p_q"] = all_dt_p[qc_mask]
        payload[f"{ds_key}__ra_q"] = ra_q.astype(np.float64)
        payload[f"{ds_key}__rr_q"] = rr_q.astype(np.float64)
        payload[f"{ds_key}__y_q"] = y_q
        payload[f"{ds_key}__g_q"] = g_q
        payload[f"{ds_key}__meta"] = np.array([len(raw_a), len(ra_q), max_align_diff, hardcoded_15mm_cnt], dtype=np.float64)

    np.savez_compressed(RAW_TD_CACHE_PATH, **payload)
    return payload


def _extrap_split_worker(ds_key, regime_name, X_tr, y_tr, g_tr, X_te, y_te, g_te, m_name, sel):
    inner_splits = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED + 1).split(X_tr, y_tr, g_tr))
    inner_states = [
        _fast_compute_fold_state(X_tr[itr], y_tr[itr], X_tr[iva], g_tr=g_tr[itr], selector=sel, n_mc=30, seed=SEED + 1)
        for itr, iva in inner_splits
    ]
    best_cfg = _tune_rbf_precomputed(inner_splits, inner_states, y_tr, seed=SEED)
    st_out = _fast_compute_fold_state(X_tr, y_tr, X_te, g_tr=g_tr, selector=sel, n_mc=30, seed=SEED + 1)
    F_tr = np.hstack([st_out["lda_in_tr"], st_out["Z_tr_s"] * best_cfg[0]])
    F_te = np.hstack([st_out["lda_in_te"], st_out["Z_te_s"] * best_cfg[0]])
    preds = SVC(kernel="rbf", C=best_cfg[1], gamma=best_cfg[2], random_state=SEED).fit(F_tr, y_tr).predict(F_te)
    scan_acc = float(accuracy_score(y_te, preds) * 100.0)
    pel_acc, p_corr, p_tot, _ = compute_pellet_vote(y_te, preds, g_te)
    return ds_key, regime_name, m_name, round(scan_acc, 2), round(pel_acc, 2), f"{p_corr}/{p_tot}", preds


def _cosine_taper_window(t_ps, t_peak, t_flat=12.0, t_taper=4.0):
    w = np.ones_like(t_ps, dtype=np.float64)
    m = (t_ps > t_peak + t_flat) & (t_ps < t_peak + t_flat + t_taper)
    w[m] = 0.5 * (1.0 + np.cos(np.pi * (t_ps[m] - (t_peak + t_flat)) / t_taper))
    w[t_ps >= t_peak + t_flat + t_taper] = 0.0
    return w


def invert_raw_td_batch(t_ps, E_ref_arr, E_sam_arr, freq_q, d_mm=1.50, windowed=False, n_fft=32768):
    dt_ps = float(np.median(np.diff(t_ps)))
    d_cm = d_mm / 10.0
    freqs = np.fft.rfftfreq(n_fft, d=dt_ps)
    idx_anchor = int(np.argmin(np.abs(freqs - 0.25)))
    f_pos = np.maximum(freqs, 1e-6)
    n_scans = len(E_sam_arr)
    n_out = np.empty((n_scans, len(freq_q)), dtype=np.float64)
    a_out = np.empty((n_scans, len(freq_q)), dtype=np.float64)

    for i in range(n_scans):
        er = E_ref_arr[i].astype(np.float64)
        es = E_sam_arr[i].astype(np.float64)
        tr_pk = _parabolic_peak_time(t_ps, er)
        ts_pk = _parabolic_peak_time(t_ps, es)
        dt_p = ts_pk - tr_pk
        if windowed:
            er = er * _cosine_taper_window(t_ps, tr_pk, 12.0, 4.0)
            es = es * _cosine_taper_window(t_ps, ts_pk, 12.0, 4.0)

        H = np.fft.rfft(es, n=n_fft) / (np.fft.rfft(er, n=n_fft) + 1e-30)
        H_demod = H * np.exp(1j * 2.0 * np.pi * freqs * dt_p)
        res_ang = np.unwrap(np.angle(H_demod))
        res_ang = res_ang - 2.0 * np.pi * np.round(res_ang[idx_anchor] / (2.0 * np.pi))
        delta_phi = 2.0 * np.pi * freqs * dt_p - res_ang

        n_full = 1.0 + delta_phi * C_CM_THZ / (2.0 * np.pi * f_pos * d_cm)
        fres = 4.0 * np.maximum(n_full, 1.01) / ((np.maximum(n_full, 1.01) + 1.0) ** 2)
        a_full = -(2.0 / d_cm) * np.log(np.maximum(np.abs(H) / fres, 1e-12))

        n_out[i] = np.interp(freq_q, freqs, n_full)
        a_out[i] = np.interp(freq_q, freqs, a_full)
    return a_out, n_out


def _reinversion_worker(ds_key, ra_q, rr_q, y, g, m_name, f_key, sel, inv_ds, d_sweep, d_win_sweep):
    X_clean = extract_views(ra_q, rr_q)[f_key]
    r_clean = _fast_run_nested_cv(X_clean, y, g, selector=sel, n_mc=30, seed=SEED)

    full_accs = {}
    for d_mm in d_sweep:
        X_inv = inv_ds["full"][d_mm][f_key]
        oof = np.empty_like(y)
        for te_out, lw, st_out, clf in r_clean["outer_models"]:
            if sel == "uniform":
                X_ns = st_out["scaler"].transform(X_inv[te_out])
                Z_ns = st_out["z_scaler"].transform(st_out["lda"].transform(X_ns))
                F_te = np.hstack([X_ns, Z_ns * lw])
            else:
                _, _, F_te = transform_new_with_state(st_out, X_inv[te_out], latent_w=lw)
            oof[te_out] = clf.predict(F_te)
        full_accs[str(d_mm)] = round(float(accuracy_score(y, oof) * 100.0), 2)

    win_accs = {}
    for d_mm in d_win_sweep:
        X_inv = inv_ds["win"][d_mm][f_key]
        oof = np.empty_like(y)
        for te_out, lw, st_out, clf in r_clean["outer_models"]:
            if sel == "uniform":
                X_ns = st_out["scaler"].transform(X_inv[te_out])
                Z_ns = st_out["z_scaler"].transform(st_out["lda"].transform(X_ns))
                F_te = np.hstack([X_ns, Z_ns * lw])
            else:
                _, _, F_te = transform_new_with_state(st_out, X_inv[te_out], latent_w=lw)
            oof[te_out] = clf.predict(F_te)
        win_accs[str(d_mm)] = round(float(accuracy_score(y, oof) * 100.0), 2)

    return ds_key, m_name, r_clean["scan_acc"], full_accs, win_accs


def run_module_p0(td_cache):
    print("\n" + "=" * 88)
    print("  MODULE P0: RAW TIME-DOMAIN PHYSICAL VALIDATION + RE-INVERSION STRESS TEST")
    print("=" * 88)
    t0 = time.perf_counter()
    p0_out = {
        "alignment_audit": {},
        "pellet_dispersion_262": {},
        "extrapolation_9splits": {"per_matrix_split": {}, "nine_split_avg": {}, "bootstrap_pooled_9splits": {}},
        "raw_td_reinversion": {"vendor_agreement_150mm": {}, "thickness_sweep_full_win": {}, "fp_windowing_comparison": {}},
    }
    p0_npz = {}

    for spec in INHOUSE_SPECS:
        ds_key = spec["key"]
        ra_q, rr_q = td_cache[f"{ds_key}__ra_q"], td_cache[f"{ds_key}__rr_q"]
        y_q, g_q = td_cache[f"{ds_key}__y_q"], td_cache[f"{ds_key}__g_q"]
        dt_p_q, meta = td_cache[f"{ds_key}__dt_p_q"], td_cache[f"{ds_key}__meta"]

        p0_out["alignment_audit"][ds_key] = {
            "raw_scans": int(meta[0]), "qc_scans": int(meta[1]),
            "max_alpha_mean_diff_xlsx_vs_npz": round(float(meta[2]), 6),
            "hardcoded_15mm_header_count": int(meta[3]),
        }

        rho_q = ra_q / np.maximum(rr_q - 1.0, 0.05)
        a_bar, nm1_bar, rho_bar = ra_q.mean(axis=1), (rr_q - 1.0).mean(axis=1), rho_q.mean(axis=1)
        uniq_p = np.unique(g_q)
        p0_npz[f"P0__{ds_key}__pel_alpha"] = np.array([a_bar[g_q == p].mean() for p in uniq_p])
        p0_npz[f"P0__{ds_key}__pel_nm1"] = np.array([nm1_bar[g_q == p].mean() for p in uniq_p])
        p0_npz[f"P0__{ds_key}__pel_rho"] = np.array([rho_bar[g_q == p].mean() for p in uniq_p])
        p0_npz[f"P0__{ds_key}__pel_dtp"] = np.array([dt_p_q[g_q == p].mean() for p in uniq_p])
        p0_npz[f"P0__{ds_key}__pel_y"] = np.array([y_q[g_q == p][0] for p in uniq_p])

        cls_stats = {}
        r_a_list, r_dt_list, cv_a_list, cv_n_list, cv_r_list = [], [], [], [], []
        for cls_name in spec["classes"]:
            mc = y_q == cls_name
            pellets = np.unique(g_q[mc])
            pa = np.array([a_bar[g_q == p].mean() for p in pellets])
            pn = np.array([nm1_bar[g_q == p].mean() for p in pellets])
            pr = np.array([rho_bar[g_q == p].mean() for p in pellets])
            pdt = np.array([dt_p_q[g_q == p].mean() for p in pellets])

            r_an, r_dn = float(np.corrcoef(pa, pn)[0, 1]), float(np.corrcoef(pdt, pn)[0, 1])
            cv_a, cv_n, cv_r = float(np.std(pa) / np.mean(pa) * 100.0), float(np.std(pn) / np.mean(pn) * 100.0), float(np.std(pr) / np.mean(pr) * 100.0)
            r_a_list.append(r_an); r_dt_list.append(r_dn)
            cv_a_list.append(cv_a); cv_n_list.append(cv_n); cv_r_list.append(cv_r)
            cls_stats[cls_name] = {
                "n_pellets": int(len(pellets)),
                "dt_p_min_ps": round(float(pdt.min()), 4), "dt_p_max_ps": round(float(pdt.max()), 4),
                "r_alpha_vs_n_minus_1": round(r_an, 4), "r_dt_p_vs_n_minus_1": round(r_dn, 4),
                "cv_alpha_pct": round(cv_a, 2), "cv_n_minus_1_pct": round(cv_n, 2),
                "cv_rho_tf_pct": round(cv_r, 2), "cv_rel_change_pct": round((cv_r - cv_a) / cv_a * 100.0, 1),
            }
        mcva, mcvr = float(np.mean(cv_a_list)), float(np.mean(cv_r_list))
        p0_out["pellet_dispersion_262"][ds_key] = {
            "per_class": cls_stats,
            "matrix_mean": {
                "r_alpha_vs_n_minus_1": round(float(np.mean(r_a_list)), 4),
                "r_dt_p_vs_n_minus_1": round(float(np.mean(r_dt_list)), 4),
                "cv_alpha_pct": round(mcva, 2), "cv_n_minus_1_pct": round(float(np.mean(cv_n_list)), 2),
                "cv_rho_tf_pct": round(mcvr, 2), "cv_rel_change_pct": round((mcvr - mcva) / mcva * 100.0, 1),
            },
        }
        mm = p0_out["pellet_dispersion_262"][ds_key]["matrix_mean"]
        print(f"  [Dispersion] {ds_key:23s} | r(dt_p,n-1)={mm['r_dt_p_vs_n_minus_1']:+.4f} | r(α,n-1)={mm['r_alpha_vs_n_minus_1']:+.4f} | CV: {mm['cv_alpha_pct']:.2f}% -> {mm['cv_rho_tf_pct']:.2f}% ({mm['cv_rel_change_pct']:+.1f}%)")

    # 9 Real Extrapolation Blind Tests
    regimes = ["Mid60_to_Tails40", "Thin60_to_Thick40", "Thick60_to_Thin40"]
    tasks, split_truth = [], {}
    for spec in INHOUSE_SPECS:
        ds_key = spec["key"]
        ra_q, rr_q = td_cache[f"{ds_key}__ra_q"], td_cache[f"{ds_key}__rr_q"]
        y_q, g_q, dt_p_q = td_cache[f"{ds_key}__y_q"], td_cache[f"{ds_key}__g_q"], td_cache[f"{ds_key}__dt_p_q"]
        views = extract_views(ra_q, rr_q)
        for reg in regimes:
            tr_idx, te_idx = [], []
            for cls_name in spec["classes"]:
                mc = y_q == cls_name
                pellets = np.unique(g_q[mc])
                order = pellets[np.argsort([dt_p_q[g_q == p].mean() for p in pellets])]
                n_p = len(order)
                if reg == "Mid60_to_Tails40":
                    i_lo, i_hi = max(2, int(round(0.20 * n_p))), min(n_p - 2, int(round(0.80 * n_p)))
                    tr_p, te_p = order[i_lo:i_hi], np.concatenate([order[:i_lo], order[i_hi:]])
                elif reg == "Thin60_to_Thick40":
                    n_tr = max(4, int(round(0.60 * n_p)))
                    tr_p, te_p = order[:n_tr], order[n_tr:]
                else:
                    n_te = max(3, int(round(0.40 * n_p)))
                    te_p, tr_p = order[:n_te], order[n_te:]
                tr_idx.extend(np.where(np.isin(g_q, tr_p))[0].tolist())
                te_idx.extend(np.where(np.isin(g_q, te_p))[0].tolist())
            tr_idx, te_idx = np.sort(np.asarray(tr_idx, int)), np.sort(np.asarray(te_idx, int))
            assert len(set(g_q[tr_idx]) & set(g_q[te_idx])) == 0
            split_truth[(ds_key, reg)] = (y_q[te_idx], g_q[te_idx])
            for m_name, f_key, sel in MODELS_6:
                X = views[f_key]
                tasks.append((ds_key, reg, X[tr_idx], y_q[tr_idx], g_q[tr_idx], X[te_idx], y_q[te_idx], g_q[te_idx], m_name, sel))

    res_extrap = Parallel(n_jobs=N_JOBS_V23)(delayed(_extrap_split_worker)(*t) for t in tasks)
    preds_store = {}
    for ds_key, reg, m_name, s_acc, p_acc, p_rat, preds in res_extrap:
        p0_out["extrapolation_9splits"]["per_matrix_split"].setdefault(ds_key, {}).setdefault(reg, {})[m_name] = {
            "scan_acc": s_acc, "pellet_acc": p_acc, "pellet_ratio": p_rat
        }
        preds_store[(ds_key, reg, m_name)] = preds

    for m_name, _, _ in MODELS_6:
        all_s, all_p, reg_means = [], [], {}
        for reg in regimes:
            rs = [p0_out["extrapolation_9splits"]["per_matrix_split"][s["key"]][reg][m_name]["scan_acc"] for s in INHOUSE_SPECS]
            rp = [p0_out["extrapolation_9splits"]["per_matrix_split"][s["key"]][reg][m_name]["pellet_acc"] for s in INHOUSE_SPECS]
            reg_means[reg] = {"scan_mean": round(float(np.mean(rs)), 2), "pellet_mean": round(float(np.mean(rp)), 2)}
            all_s.extend(rs); all_p.extend(rp)
        p0_out["extrapolation_9splits"]["nine_split_avg"][m_name] = {
            "scan_mean_9": round(float(np.mean(all_s)), 2),
            "pellet_mean_9": round(float(np.mean(all_p)), 2),
            "by_regime": reg_means,
        }
        print(f"  [Extrap 9-Split Avg] {m_name:24s} | Scan={np.mean(all_s):.2f}% | Pellet={np.mean(all_p):.2f}%")

    y_pool, g_pool = [], []
    pool_preds = {m[0]: [] for m in MODELS_6}
    for reg in regimes:
        for spec in INHOUSE_SPECS:
            dk = spec["key"]
            yt, gt = split_truth[(dk, reg)]
            y_pool.append(yt)
            g_pool.append(np.array([f"{dk}__{reg}__{g}" for g in gt], dtype=object))
            for m_name, _, _ in MODELS_6:
                pool_preds[m_name].append(preds_store[(dk, reg, m_name)])
    y_pool, g_pool = np.concatenate(y_pool), np.concatenate(g_pool)
    for m_name in pool_preds:
        pool_preds[m_name] = np.concatenate(pool_preds[m_name])

    for cand in ["TIRG_StrictTF_Unsup_R", "TIRG_StrictTF_Sup_MCUVE"]:
        p0_out["extrapolation_9splits"]["bootstrap_pooled_9splits"][cand] = {}
        for base in ["AmpRet_DualView_MCUVE", "SNV_Only_MCUVE", "TIRG_StrictTF_Uniform"]:
            bs = paired_pellet_bootstrap(y_pool, pool_preds[cand], pool_preds[base], g_pool, n_boot=2000, seed=SEED)
            p0_out["extrapolation_9splits"]["bootstrap_pooled_9splits"][cand][base] = bs
            print(f"  [Boot 9-Split] {cand} vs {base}: Δ={bs['delta_acc']:+.2f}% [{bs['ci95_lo']:+.2f}, {bs['ci95_hi']:+.2f}], p={bs['p_boot']}")

    # Raw Time-Domain End-to-End Waveform Re-Inversion Stress Test
    d_sweep = [1.20, 1.35, 1.50, 1.65, 1.80]
    d_win_sweep = [1.35, 1.50, 1.65]
    inv_cache = {}
    for spec in INHOUSE_SPECS:
        ds_key = spec["key"]
        t_ps, freq_q = td_cache[f"{ds_key}__t_ps"], td_cache[f"{ds_key}__freq"]
        E_ref_q, E_sam_q = td_cache[f"{ds_key}__E_ref_q"], td_cache[f"{ds_key}__E_sam_q"]
        ra_q, rr_q = td_cache[f"{ds_key}__ra_q"], td_cache[f"{ds_key}__rr_q"]
        inv_cache[ds_key] = {"full": {}, "win": {}}
        for d_mm in d_sweep:
            a_inv, n_inv = invert_raw_td_batch(t_ps, E_ref_q, E_sam_q, freq_q, d_mm=d_mm, windowed=False)
            inv_cache[ds_key]["full"][d_mm] = extract_views(a_inv, n_inv)
            if abs(d_mm - 1.50) < 1e-6:
                n_mae, a_mae = float(np.mean(np.abs(n_inv - rr_q))), float(np.mean(np.abs(a_inv - ra_q)))
                n_r, a_r = float(np.corrcoef(n_inv.ravel(), rr_q.ravel())[0, 1]), float(np.corrcoef(a_inv.ravel(), ra_q.ravel())[0, 1])
                assert n_r > 0.99 and a_r > 0.99
                p0_out["raw_td_reinversion"]["vendor_agreement_150mm"][ds_key] = {
                    "n_mae": round(n_mae, 5), "alpha_mae": round(a_mae, 4),
                    "n_corr": round(n_r, 6), "alpha_corr": round(a_r, 6),
                }
                print(f"  [Raw-TD 1.50mm vs Vendor] {ds_key:23s} | n_r={n_r:.6f} (MAE={n_mae:.5f}) | a_r={a_r:.6f} (MAE={a_mae:.4f})")
        for d_mm in d_win_sweep:
            a_w, n_w = invert_raw_td_batch(t_ps, E_ref_q, E_sam_q, freq_q, d_mm=d_mm, windowed=True)
            inv_cache[ds_key]["win"][d_mm] = extract_views(a_w, n_w)

    reinv_tasks = [
        (s["key"], td_cache[f"{s['key']}__ra_q"], td_cache[f"{s['key']}__rr_q"],
         td_cache[f"{s['key']}__y_q"], td_cache[f"{s['key']}__g_q"], m_name, f_key, sel,
         inv_cache[s["key"]], d_sweep, d_win_sweep)
        for s in INHOUSE_SPECS for m_name, f_key, sel in MODELS_6
    ]
    reinv_res = Parallel(n_jobs=N_JOBS_V23)(delayed(_reinversion_worker)(*t) for t in reinv_tasks)
    for ds_key, m_name, cl_acc, full_accs, win_accs in reinv_res:
        p0_out["raw_td_reinversion"]["thickness_sweep_full_win"].setdefault(ds_key, {})[m_name] = {"clean_vendor_150mm": cl_acc, **full_accs}
        p0_out["raw_td_reinversion"]["fp_windowing_comparison"].setdefault(ds_key, {})[m_name] = win_accs

    p0_out["raw_td_reinversion"]["cross_matrix_avg"] = {}
    for m_name, _, _ in MODELS_6:
        avg_full = {
            str(d_mm): round(float(np.mean([p0_out["raw_td_reinversion"]["thickness_sweep_full_win"][s["key"]][m_name][str(d_mm)] for s in INHOUSE_SPECS])), 2)
            for d_mm in d_sweep
        }
        avg_win = {
            str(d_mm): round(float(np.mean([p0_out["raw_td_reinversion"]["fp_windowing_comparison"][s["key"]][m_name][str(d_mm)] for s in INHOUSE_SPECS])), 2)
            for d_mm in d_win_sweep
        }
        p0_out["raw_td_reinversion"]["cross_matrix_avg"][m_name] = {"full_win": avg_full, "main_pulse_win": avg_win}
        print(f"  [Raw-TD Sweep Mean] {m_name:24s} | d=1.20:{avg_full['1.2']}% | 1.35:{avg_full['1.35']}% | 1.50:{avg_full['1.5']}% | 1.65:{avg_full['1.65']}% | 1.80:{avg_full['1.8']}% | Win1.50:{avg_win['1.5']}%")

    save_json_checkpoint("p0_raw_time_domain", p0_out)
    save_npz_checkpoint(p0_npz)
    print(f"  Module P0 completed in {time.perf_counter() - t0:.2f} s.")
    return p0_out


# ==============================================================================
# P1: Complex Bruggeman EMA + Pore Scattering 2D Thickness x Porosity Phase Diagram
# ==============================================================================
def extract_views_fast(raw_a_all, raw_r_all):
    """Vectorized exact equivalent (<1e-12) of run_chemolab_v2_master.extract_views."""
    from scipy.signal import savgol_filter
    n_pts = raw_a_all.shape[1]
    w_long, w_short = (19, 15) if n_pts >= 150 else (7, 5)

    def snv2d(X):
        return (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-8)

    snv_a = snv2d(raw_a_all)
    snv_r = snv2d(raw_r_all)
    env_a = savgol_filter(snv_a, window_length=w_long, polyorder=2, deriv=0, axis=1)
    d1_a = snv2d(savgol_filter(snv_a, window_length=w_long, polyorder=2, deriv=1, axis=1))
    d2_a = snv2d(savgol_filter(snv_a, window_length=w_short, polyorder=2, deriv=2, axis=1))
    env_r = savgol_filter(snv_r, window_length=w_long, polyorder=2, deriv=0, axis=1)
    d1_r = snv2d(savgol_filter(snv_r, window_length=w_short, polyorder=2, deriv=1, axis=1))
    v1 = np.hstack([env_a, d1_a, d2_a, env_r, d1_r])

    raw_env_a = savgol_filter(raw_a_all, window_length=w_long, polyorder=2, deriv=0, axis=1)
    raw_d2_a = savgol_filter(raw_a_all, window_length=w_short, polyorder=2, deriv=2, axis=1)
    raw_env_r = savgol_filter(raw_r_all, window_length=w_long, polyorder=2, deriv=0, axis=1)
    raw_d1_r = savgol_filter(raw_r_all, window_length=w_short, polyorder=2, deriv=1, axis=1)
    v2 = np.hstack([raw_env_a, raw_d2_a, raw_env_r, raw_d1_r])

    rho_tf = raw_a_all / np.maximum(raw_r_all - 1.0, 0.05)
    rho_d0 = savgol_filter(rho_tf, window_length=w_long, polyorder=2, deriv=0, axis=1)
    rho_d1 = savgol_filter(rho_tf, window_length=w_long, polyorder=2, deriv=1, axis=1)
    rho_d2 = savgol_filter(rho_tf, window_length=w_short, polyorder=2, deriv=2, axis=1)
    v_rho = np.hstack([rho_d0, rho_d1, rho_d2])
    return {
        "Original_DualView": np.hstack([v1, v2]),
        "SNV_Only": v1,
        "Pure_rhoTF_Only": v_rho,
        "Strictly_TF_Fusion": np.hstack([v1, v_rho]),
    }


def _bruggeman_forward_f2(ra, rr, freq, delta_d, delta_f, f0=0.20, scat_coef=40.0):
    w_over_c = 2.0 * np.pi * freq[None, :] / C_CM_THZ
    kappa0 = ra / (2.0 * w_over_c)
    eps0 = (rr - 1j * kappa0) ** 2

    R = -(f0 / (1.0 - f0)) * (1.0 - eps0) / (1.0 + 2.0 * eps0)
    eps_s = eps0 * (1.0 + 2.0 * R) / (1.0 - R)

    f = f0 + delta_f
    B = (3.0 * f - 1.0) + (2.0 - 3.0 * f) * eps_s
    eps_eff = (B + np.sqrt(B ** 2 + 8.0 * eps_s)) / 4.0
    n_tilde_eff = np.sqrt(eps_eff)
    # Signed attenuation preserves exact identity with (ra, rr) at (delta_d=0, delta_f=0)
    n_eff = np.real(n_tilde_eff)
    kappa_eff = -np.imag(n_tilde_eff)
    alpha_eff = 2.0 * w_over_c * kappa_eff + scat_coef * delta_f * (freq[None, :] ** 2)

    s_vec = np.full((len(ra), 1), 1.0 + delta_d, dtype=np.float64)
    return sim_f2_full_fp_dr(alpha_eff, n_eff, freq, s_vec, noise_db=-68.0, rng=np.random.RandomState(2026))


def _p1_phase_worker(ds_key, ra, rr, freq, y, g, m_name, f_key, sel):
    X_clean = extract_views_fast(ra, rr)[f_key]
    r_clean = _fast_run_nested_cv(X_clean, y, g, selector=sel, n_mc=30, seed=SEED)
    grid_acc = np.empty((len(DELTA_D_GRID), len(DELTA_F_GRID)), dtype=np.float64)
    for i_d, dd in enumerate(DELTA_D_GRID):
        for i_f, df in enumerate(DELTA_F_GRID):
            a_p, n_p = _bruggeman_forward_f2(ra, rr, freq, float(dd), float(df))
            Xp = extract_views_fast(a_p, n_p)[f_key]
            oof = np.empty_like(y)
            for te_out, lw, st_out, clf in r_clean["outer_models"]:
                _, _, F_te = transform_new_with_state(st_out, Xp[te_out], latent_w=lw)
                oof[te_out] = clf.predict(F_te)
            grid_acc[i_d, i_f] = accuracy_score(y, oof) * 100.0
    return ds_key, m_name, r_clean["scan_acc"], grid_acc


def run_module_p1(td_cache):
    print("\n" + "=" * 88)
    print("  MODULE P1: BRUGGEMAN EMA + SCATTERING 2D THICKNESS x POROSITY PHASE DIAGRAM")
    print("=" * 88)
    t0 = time.perf_counter()
    tasks = [
        (s["key"], td_cache[f"{s['key']}__ra_q"], td_cache[f"{s['key']}__rr_q"], td_cache[f"{s['key']}__freq"],
         td_cache[f"{s['key']}__y_q"], td_cache[f"{s['key']}__g_q"], m_name, f_key, sel)
        for s in INHOUSE_SPECS for m_name, f_key, sel in MODELS_3_P1
    ]
    res = Parallel(n_jobs=min(N_JOBS_V23, 9))(delayed(_p1_phase_worker)(*t) for t in tasks)
    p1_out = {
        "delta_d_pct": [round(float(x * 100.0), 1) for x in DELTA_D_GRID],
        "delta_f_pct": [round(float(x * 100.0), 1) for x in DELTA_F_GRID],
        "per_matrix": {},
        "cross_matrix_avg": {},
    }
    npz_arrays = {"P1_delta_d_pct": DELTA_D_GRID * 100.0, "P1_delta_f_pct": DELTA_F_GRID * 100.0}
    i_d0, i_f0 = int(np.argmin(np.abs(DELTA_D_GRID))), int(np.argmin(np.abs(DELTA_F_GRID)))

    for ds_key, m_name, cl_acc, grid in res:
        drop = cl_acc - grid
        within_2pct = float(np.mean(drop <= 2.0) * 100.0)
        within_5pct = float(np.mean(drop <= 5.0) * 100.0)
        pure_f_accs = {f"{int(round(DELTA_F_GRID[k]*100)):+d}%": round(float(grid[i_d0, k]), 2) for k in range(len(DELTA_F_GRID))}
        p1_out["per_matrix"].setdefault(ds_key, {})[m_name] = {
            "clean_acc": cl_acc,
            "grid_min": round(float(grid.min()), 2), "grid_max": round(float(grid.max()), 2),
            "grid_mean": round(float(grid.mean()), 2),
            "pct_nodes_drop_le_2pct": round(within_2pct, 1),
            "pct_nodes_drop_le_5pct": round(within_5pct, 1),
            "pure_thickness_min_acc_df0": round(float(np.min(grid[:, i_f0])), 2),
            "pure_porosity_curve_dd0": pure_f_accs,
        }
        npz_arrays[f"P1__{ds_key}__{m_name}__grid"] = grid

    for m_name, _, _ in MODELS_3_P1:
        grids = [npz_arrays[f"P1__{s['key']}__{m_name}__grid"] for s in INHOUSE_SPECS]
        avg_g = np.mean(grids, axis=0)
        avg_cl = float(np.mean([p1_out["per_matrix"][s["key"]][m_name]["clean_acc"] for s in INHOUSE_SPECS]))
        w2 = float(np.mean([p1_out["per_matrix"][s["key"]][m_name]["pct_nodes_drop_le_2pct"] for s in INHOUSE_SPECS]))
        w5 = float(np.mean([p1_out["per_matrix"][s["key"]][m_name]["pct_nodes_drop_le_5pct"] for s in INHOUSE_SPECS]))
        p1_out["cross_matrix_avg"][m_name] = {
            "clean_acc": round(avg_cl, 2), "grid_mean": round(float(avg_g.mean()), 2), "grid_min": round(float(avg_g.min()), 2),
            "mean_pct_nodes_drop_le_2pct": round(w2, 1), "mean_pct_nodes_drop_le_5pct": round(w5, 1),
            "pure_thickness_min_acc_avg": round(float(avg_g[:, i_f0].min()), 2),
            "pure_porosity_curve_avg_dd0": {f"{int(round(DELTA_F_GRID[k]*100)):+d}%": round(float(avg_g[i_d0, k]), 2) for k in range(len(DELTA_F_GRID))},
        }
        print(f"  [P1 2D Avg] {m_name:24s} | Clean={avg_cl:.2f}% | GridMean={avg_g.mean():.2f}% | ≤2% zone={w2:.1f}% | ≤5% zone={w5:.1f}% | Δf=+8%@{avg_g[i_d0,-1]:.2f}%, Δf=-8%@{avg_g[i_d0,0]:.2f}%")

    save_json_checkpoint("p1_bruggeman_2d_phase", p1_out)
    save_npz_checkpoint(npz_arrays)
    print(f"  Module P1 completed in {time.perf_counter() - t0:.2f} s.")
    return p1_out


# ==============================================================================
# P2: Hyperparameter Plateau Sensitivity + 10-Seed Repeated Pellet-Grouped CV
# ==============================================================================
def _plateau_worker(ds_key, X, y, g, keep_ratio, alpha_w):
    r = _fast_run_nested_cv(X, y, g, selector="unsup_r", n_mc=30, keep_ratio=keep_ratio, alpha_w=alpha_w, seed=SEED)
    return ds_key, keep_ratio, alpha_w, r["scan_acc"], r["pellet_acc"]


def _ten_seed_worker(ds_key, X, y, g, m_name, sel, seed):
    r = _fast_run_nested_cv(X, y, g, selector=sel, n_mc=30, seed=seed)
    return ds_key, m_name, seed, r["scan_acc"], r["pellet_acc"], r["macro_f1"]


def run_module_p2(td_cache):
    print("\n" + "=" * 88)
    print("  MODULE P2: HYPERPARAMETER PLATEAU SENSITIVITY + 10-SEED REPEATED NESTED CV")
    print("=" * 88)
    t0 = time.perf_counter()

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    v23_existing = summary.get("v23_p0_p1_p2", {})
    p2_out = v23_existing.get("p2_plateau_and_10seed", {
        "keep_ratios": KEEP_RATIOS_P2, "alpha_ws": ALPHA_WS_P2,
        "plateau_sensitivity": {"per_matrix": {}, "cross_matrix_avg": {}},
        "ten_seed_cv": {"seeds": SEEDS_10, "per_matrix": {}, "cross_matrix_avg": {}},
    })
    npz_arrays = {
        "P2_keep_ratios": np.array(KEEP_RATIOS_P2, dtype=np.float64),
        "P2_alpha_ws": np.array(ALPHA_WS_P2, dtype=np.float64),
        "P2_seeds10": np.array(SEEDS_10, dtype=int),
    }

    # --- P2.1: Hyperparameter Plateau ---
    if not p2_out.get("plateau_sensitivity", {}).get("cross_matrix_avg"):
        t_p1 = time.perf_counter()
        p_tasks = []
        for s in INHOUSE_SPECS:
            dk = s["key"]
            X_st = extract_views(td_cache[f"{dk}__ra_q"], td_cache[f"{dk}__rr_q"])["Strictly_TF_Fusion"]
            y_q, g_q = td_cache[f"{dk}__y_q"], td_cache[f"{dk}__g_q"]
            for kr in KEEP_RATIOS_P2:
                for aw in ALPHA_WS_P2:
                    p_tasks.append((dk, X_st, y_q, g_q, kr, aw))

        p_res = Parallel(n_jobs=N_JOBS_V23)(delayed(_plateau_worker)(*t) for t in p_tasks)
        kr_idx = {v: i for i, v in enumerate(KEEP_RATIOS_P2)}
        aw_idx = {v: i for i, v in enumerate(ALPHA_WS_P2)}
        grids_scan = {s["key"]: np.empty((len(KEEP_RATIOS_P2), len(ALPHA_WS_P2)), dtype=np.float64) for s in INHOUSE_SPECS}
        grids_pel = {s["key"]: np.empty((len(KEEP_RATIOS_P2), len(ALPHA_WS_P2)), dtype=np.float64) for s in INHOUSE_SPECS}
        for dk, kr, aw, s_acc, p_acc in p_res:
            grids_scan[dk][kr_idx[kr], aw_idx[aw]] = s_acc
            grids_pel[dk][kr_idx[kr], aw_idx[aw]] = p_acc

        i_nom_kr, i_nom_aw = kr_idx[0.35], aw_idx[0.5]
        for s in INHOUSE_SPECS:
            dk = s["key"]
            g_s, g_p = grids_scan[dk], grids_pel[dk]
            nom_s = float(g_s[i_nom_kr, i_nom_aw])
            n_w1 = int(np.sum(np.abs(g_s - nom_s) <= 1.0))
            p2_out["plateau_sensitivity"]["per_matrix"][dk] = {
                "nominal_35pct_05_scan": nom_s, "nominal_35pct_05_pellet": float(g_p[i_nom_kr, i_nom_aw]),
                "grid_min_scan": round(float(g_s.min()), 2), "grid_max_scan": round(float(g_s.max()), 2),
                "grid_mean_scan": round(float(g_s.mean()), 2), "grid_sd_scan": round(float(g_s.std()), 2),
                "configs_within_1pct_of_nominal": f"{n_w1}/30",
            }
            npz_arrays[f"P2__{dk}__plateau_scan"] = g_s
            npz_arrays[f"P2__{dk}__plateau_pellet"] = g_p
            print(f"  [Plateau] {dk:23s} | Nom(35%,0.5)={nom_s:.2f}% | Range=[{g_s.min():.2f}..{g_s.max():.2f}]% | SD={g_s.std():.2f}% | ±1%={n_w1}/30")

        avg_s_grid = np.mean([grids_scan[s["key"]] for s in INHOUSE_SPECS], axis=0)
        nom_avg_s = float(avg_s_grid[i_nom_kr, i_nom_aw])
        p2_out["plateau_sensitivity"]["cross_matrix_avg"] = {
            "nominal_35pct_05_scan": round(nom_avg_s, 2),
            "grid_min_scan": round(float(avg_s_grid.min()), 2), "grid_max_scan": round(float(avg_s_grid.max()), 2),
            "grid_mean_scan": round(float(avg_s_grid.mean()), 2), "grid_sd_scan": round(float(avg_s_grid.std()), 2),
            "configs_within_1pct_of_nominal": f"{int(np.sum(np.abs(avg_s_grid - nom_avg_s) <= 1.0))}/30",
        }
        save_json_checkpoint("p2_plateau_and_10seed", p2_out)
        save_npz_checkpoint(npz_arrays)
        print(f"  Module P2.1 completed in {time.perf_counter() - t_p1:.2f} s.")
    else:
        print("  [Skip] P2.1 plateau already checkpointed.")

    # --- P2.2: 10-Seed Repeated Pellet-Grouped Nested CV ---
    if not p2_out.get("ten_seed_cv", {}).get("cross_matrix_avg"):
        t_p2 = time.perf_counter()
        s_tasks = []
        views_by_ds = {
            s["key"]: extract_views(td_cache[f"{s['key']}__ra_q"], td_cache[f"{s['key']}__rr_q"])
            for s in INHOUSE_SPECS
        }
        for s in INHOUSE_SPECS:
            dk = s["key"]
            y_q, g_q = td_cache[f"{dk}__y_q"], td_cache[f"{dk}__g_q"]
            for m_name, f_key, sel in MODELS_4_10SEED:
                X = views_by_ds[dk][f_key]
                for sd in SEEDS_10:
                    s_tasks.append((dk, X, y_q, g_q, m_name, sel, sd))

        s_res = Parallel(n_jobs=N_JOBS_V23)(delayed(_ten_seed_worker)(*t) for t in s_tasks)
        seed_map = {}
        for dk, m_name, sd, s_acc, p_acc, f1v in s_res:
            seed_map.setdefault((dk, m_name), {})[sd] = (s_acc, p_acc, f1v)

        for m_name, _, _ in MODELS_4_10SEED:
            m_scans, m_pels = [], []
            for s in INHOUSE_SPECS:
                dk = s["key"]
                scans = [seed_map[(dk, m_name)][sd][0] for sd in SEEDS_10]
                pels = [seed_map[(dk, m_name)][sd][1] for sd in SEEDS_10]
                f1s = [seed_map[(dk, m_name)][sd][2] for sd in SEEDS_10]
                p2_out["ten_seed_cv"]["per_matrix"].setdefault(dk, {})[m_name] = {
                    "scan_mean": round(float(np.mean(scans)), 2), "scan_sd": round(float(np.std(scans)), 2),
                    "scan_min": round(float(np.min(scans)), 2), "scan_max": round(float(np.max(scans)), 2),
                    "pellet_mean": round(float(np.mean(pels)), 2), "pellet_sd": round(float(np.std(pels)), 2),
                    "f1_mean": round(float(np.mean(f1s)), 4),
                    "per_seed_scan": scans, "per_seed_pellet": pels,
                }
                npz_arrays[f"P2__{dk}__{m_name}__seeds10_scan"] = np.array(scans, dtype=np.float64)
                npz_arrays[f"P2__{dk}__{m_name}__seeds10_pellet"] = np.array(pels, dtype=np.float64)
                m_scans.append(scans); m_pels.append(pels)

            cm_scan_per_seed = np.mean(m_scans, axis=0)
            cm_pel_per_seed = np.mean(m_pels, axis=0)
            p2_out["ten_seed_cv"]["cross_matrix_avg"][m_name] = {
                "scan_mean": round(float(np.mean(cm_scan_per_seed)), 2), "scan_sd": round(float(np.std(cm_scan_per_seed)), 2),
                "pellet_mean": round(float(np.mean(cm_pel_per_seed)), 2), "pellet_sd": round(float(np.std(cm_pel_per_seed)), 2),
            }
            print(f"  [10-Seed Avg] {m_name:24s} | Scan={np.mean(cm_scan_per_seed):.2f}±{np.std(cm_scan_per_seed):.2f}% | Pellet={np.mean(cm_pel_per_seed):.2f}±{np.std(cm_pel_per_seed):.2f}%")

        save_json_checkpoint("p2_plateau_and_10seed", p2_out)
        save_npz_checkpoint(npz_arrays)
        print(f"  Module P2.2 completed in {time.perf_counter() - t_p2:.2f} s.")
    else:
        print("  [Skip] P2.2 10-seed CV already checkpointed.")

    print(f"  Total Module P2 elapsed: {time.perf_counter() - t0:.2f} s.")
    return p2_out


def main():
    rerun_p1 = "--rerun-p1" in sys.argv
    t0 = time.perf_counter()
    print(f"CHEMOLAB V2.3 Pipeline starting (N_JOBS_V23={N_JOBS_V23}, rerun_p1={rerun_p1})...")
    _verify_exact_accelerators()
    td_cache = load_or_build_raw_td_cache()

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    v23_existing = summary.get("v23_p0_p1_p2", {})

    if "p0_raw_time_domain" not in v23_existing:
        run_module_p0(td_cache)
    else:
        print("[Skip] P0 already checkpointed.")

    if rerun_p1 or ("p1_bruggeman_2d_phase" not in v23_existing):
        run_module_p1(td_cache)
    else:
        print("[Skip] P1 already checkpointed.")

    run_module_p2(td_cache)
    print(f"\nALL V2.3 P0+P1+P2 MODULES COMPLETE in {time.perf_counter() - t0:.2f} s!")


if __name__ == "__main__":
    main()
