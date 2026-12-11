import glob
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import savgol_filter
from sklearn.covariance import LedoitWolf
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

SEED = 42
C_CM_THZ = 0.0299792458  # speed of light in cm * THz (for dimensionless kappa = c*alpha/(4*pi*f))

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_ROOT = PROJECT_DIR / "01_原始实验数据"
OUT_RES_DIR = PROJECT_DIR / "05_实验结果" / "模型结果"
OUT_RES_DIR.mkdir(parents=True, exist_ok=True)
TD_FD_CACHE = OUT_RES_DIR / "time_freq_physics_cache.npz"
OUT_JSON = OUT_RES_DIR / "Innovation_Pilots_Report.json"

DATASETS = [
    ("Astragali Radix (Root)", DATA_ROOT / "黄芪", "huangqi_fast_cache.npz"),
    ("Ziziphi Spinosae Semen (Seed)", DATA_ROOT / "酸枣仁", "suanzaoren_fast_cache.npz"),
    ("Gastrodia elata (Tuber)", DATA_ROOT / "天麻", "tianma_fast_cache.npz"),
]


# ==============================================================================
# Common Data Loading, Pre-QC Grouping & Intra-Sample Feature Constructors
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


def sample_wise_snv(spec_1d):
    return (spec_1d - np.mean(spec_1d)) / (np.std(spec_1d) + 1e-8)


def extract_dual_view(raw_a_all, raw_r_all):
    X_dual, X_snv, X_raw = [], [], []
    for i in range(len(raw_a_all)):
        ra, rr = raw_a_all[i], raw_r_all[i]
        snv_a = sample_wise_snv(ra)
        snv_r = sample_wise_snv(rr)
        env_a = savgol_filter(snv_a, window_length=19, polyorder=2, deriv=0)
        d1_a = sample_wise_snv(savgol_filter(snv_a, window_length=19, polyorder=2, deriv=1))
        d2_a = sample_wise_snv(savgol_filter(snv_a, window_length=15, polyorder=2, deriv=2))
        env_r = savgol_filter(snv_r, window_length=19, polyorder=2, deriv=0)
        d1_r = sample_wise_snv(savgol_filter(snv_r, window_length=15, polyorder=2, deriv=1))

        raw_env_a = savgol_filter(ra, window_length=19, polyorder=2, deriv=0)
        raw_d2_a = savgol_filter(ra, window_length=15, polyorder=2, deriv=2)
        raw_env_r = savgol_filter(rr, window_length=19, polyorder=2, deriv=0)
        raw_d1_r = savgol_filter(rr, window_length=15, polyorder=2, deriv=1)

        v1 = np.hstack([env_a, d1_a, d2_a, env_r, d1_r])
        v2 = np.hstack([raw_env_a, raw_d2_a, raw_env_r, raw_d1_r])
        X_dual.append(np.hstack([v1, v2]))
        X_snv.append(v1)
        X_raw.append(np.hstack([ra, rr]))
    return np.asarray(X_dual), np.asarray(X_snv), np.asarray(X_raw)


def extract_dielectric_and_tf(raw_a_all, raw_r_all, freq):
    """
    100% intra-sample optical physics:
    - Complex permittivity eps' = n^2 - kappa^2, eps'' = 2*n*kappa, loss tangent tan_delta = eps'' / eps'
    - Algebraically thickness-invariant ratio: rho_TF = alpha / max(n - 1.0, 0.05)
      (because alpha ~ 1/d and n-1 ~ 1/d, multiplying thickness d by s cancels identically in rho_TF!)
    """
    X_tf_only, X_diel_tf = [], []
    f_arr = np.asarray(freq, dtype=float)
    for i in range(len(raw_a_all)):
        ra, rr = raw_a_all[i], raw_r_all[i]
        kappa = (C_CM_THZ * ra) / (4.0 * np.pi * f_arr)
        eps_r = rr ** 2 - kappa ** 2
        eps_i = 2.0 * rr * kappa
        tan_d = eps_i / (np.maximum(eps_r, 0.05))
        rho_tf = ra / np.maximum(rr - 1.0, 0.05)

        env_rho = savgol_filter(rho_tf, window_length=19, polyorder=2, deriv=0)
        d1_rho = savgol_filter(rho_tf, window_length=19, polyorder=2, deriv=1)
        env_tand = savgol_filter(tan_d, window_length=19, polyorder=2, deriv=0)
        d1_tand = savgol_filter(tan_d, window_length=19, polyorder=2, deriv=1)
        env_er = savgol_filter(eps_r, window_length=19, polyorder=2, deriv=0)
        env_ei = savgol_filter(eps_i, window_length=19, polyorder=2, deriv=0)

        X_tf_only.append(np.hstack([env_rho, d1_rho, env_tand, d1_tand]))
        X_diel_tf.append(np.hstack([env_rho, d1_rho, env_tand, d1_tand, env_er, env_ei]))
    return np.asarray(X_tf_only), np.asarray(X_diel_tf)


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
# Core Locked Fold Engine (Supports Standard, Unsup-R, Hybrid-R Variants)
# ==============================================================================
def compute_unsupervised_repeatability(X_tr_s, g_tr):
    """Purely unsupervised within-pellet repeatability R_j in [0.05, 1.0]. Zero access to y_tr!"""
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
    R = np.clip(1.0 - var_within / var_total, 0.05, 1.0)
    return R


def compute_fold_state(X_tr, y_tr, X_te, g_tr=None, mode="locked", n_mc=30, pure_ratio=0.35, seed=42):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    n_samples, n_features = X_tr_s.shape
    if mode == "unsup_only":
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
        if mode == "hybrid_r":
            R = compute_unsupervised_repeatability(X_tr_s, g_tr)
            stability = (stability / (np.max(stability) + 1e-8)) * np.sqrt(R)

    n_pure = min(n_features, max(30, int(n_features * pure_ratio)))
    pure_idx = np.sort(np.argsort(stability)[::-1][:n_pure])
    pure_w = np.sqrt(stability[pure_idx] / (np.max(stability[pure_idx]) + 1e-8))

    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")
    Z_tr = lda.fit_transform(X_tr_s[:, pure_idx] * pure_w, y_tr)
    Z_te = lda.transform(X_te_s[:, pure_idx] * pure_w)

    z_scaler = StandardScaler()
    Z_tr_s = z_scaler.fit_transform(Z_tr)
    Z_te_s = z_scaler.transform(Z_te)

    return X_tr_s, X_te_s, stability, Z_tr_s, Z_te_s, lda, z_scaler, pure_idx, pure_w


def build_features(X_tr_s, X_te_s, stability, Z_tr_s, Z_te_s, keep_ratio=0.35, alpha_w=0.5, latent_w=2.0):
    n_keep = min(len(stability), max(20, int(len(stability) * keep_ratio)))
    top_idx = np.sort(np.argsort(stability)[::-1][:n_keep])
    sel_stab = stability[top_idx]
    w = np.power(sel_stab / (np.max(sel_stab) + 1e-8), alpha_w)
    F_tr = X_tr_s[:, top_idx] * w
    F_te = X_te_s[:, top_idx] * w
    if latent_w > 0:
        F_tr = np.hstack([F_tr, Z_tr_s * latent_w])
        F_te = np.hstack([F_te, Z_te_s * latent_w])
    return F_tr, F_te


def eval_nested_sw_mcuve(X, y, groups, mode="locked", n_mc=30, seed=42, keep_ratio=0.35):
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_preds = np.empty_like(y)
    fold_accs = []

    for fold_i, (tr_out, te_out) in enumerate(outer_cv.split(X, y, groups), 1):
        assert len(set(groups[tr_out]) & set(groups[te_out])) == 0
        X_tr_out, y_tr_out, g_tr_out = X[tr_out], y[tr_out], groups[tr_out]
        X_te_out, y_te_out = X[te_out], y[te_out]

        inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + fold_i)
        inner_splits = list(inner_cv.split(X_tr_out, y_tr_out, g_tr_out))
        inner_states = [
            compute_fold_state(X_tr_out[itr], y_tr_out[itr], X_tr_out[iva], g_tr=g_tr_out[itr],
                               mode=mode, n_mc=n_mc, seed=seed + fold_i)[:5]
            for itr, iva in inner_splits
        ]

        best_acc, best_cfg = -1.0, None
        for lw in [1.0, 2.0, 3.0]:
            for C in [1, 5, 10, 50]:
                for gamma in ["scale", 0.002, 0.005]:
                    in_oof = np.empty_like(y_tr_out)
                    for (itr, iva), st in zip(inner_splits, inner_states):
                        F_itr, F_iva = build_features(*st, keep_ratio=keep_ratio, alpha_w=0.5, latent_w=lw)
                        clf = SVC(kernel="rbf", C=C, gamma=gamma, random_state=seed).fit(F_itr, y_tr_out[itr])
                        in_oof[iva] = clf.predict(F_iva)
                    acc = accuracy_score(y_tr_out, in_oof)
                    if acc > best_acc:
                        best_acc, best_cfg = acc, (lw, C, gamma)

        out_state = compute_fold_state(X_tr_out, y_tr_out, X_te_out, g_tr=g_tr_out,
                                       mode=mode, n_mc=n_mc, seed=seed + fold_i)[:5]
        F_tr_out, F_te_out = build_features(*out_state, keep_ratio=keep_ratio, alpha_w=0.5, latent_w=best_cfg[0])
        clf_final = SVC(kernel="rbf", C=best_cfg[1], gamma=best_cfg[2], random_state=seed).fit(F_tr_out, y_tr_out)
        preds = clf_final.predict(F_te_out)
        oof_preds[te_out] = preds
        fold_accs.append(float(accuracy_score(y_te_out, preds) * 100.0))

    scan_acc = float(accuracy_score(y, oof_preds) * 100.0)
    macro_f1 = float(f1_score(y, oof_preds, average="macro"))
    pellet_acc, p_corr, p_tot = compute_pellet_vote(y, oof_preds, groups)
    return {
        "scan_acc": round(scan_acc, 2),
        "fold_sd": round(float(np.std(fold_accs)), 2),
        "macro_f1": round(macro_f1, 4),
        "pellet_acc": round(pellet_acc, 2),
        "pellet_ratio": f"{p_corr}/{p_tot}",
    }


def eval_nested_plain_svm(X, y, groups, seed=42):
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_preds = np.empty_like(y)
    for fold_i, (tr_out, te_out) in enumerate(outer_cv.split(X, y, groups), 1):
        assert len(set(groups[tr_out]) & set(groups[te_out])) == 0
        X_tr_out, y_tr_out, g_tr_out = X[tr_out], y[tr_out], groups[tr_out]
        X_te_out = X[te_out]
        inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + fold_i)
        inner_splits = list(inner_cv.split(X_tr_out, y_tr_out, g_tr_out))
        scaled_in = []
        for itr, iva in inner_splits:
            sc = StandardScaler()
            scaled_in.append((sc.fit_transform(X_tr_out[itr]), sc.transform(X_tr_out[iva]), itr, iva))
        best_acc, best_cfg = -1.0, None
        for C in [0.5, 1, 5, 10, 50]:
            for gamma in ["scale", 0.005, 0.02, 0.1]:
                in_oof = np.empty_like(y_tr_out)
                for X_itr, X_iva, itr, iva in scaled_in:
                    in_oof[iva] = SVC(kernel="rbf", C=C, gamma=gamma, random_state=seed).fit(X_itr, y_tr_out[itr]).predict(X_iva)
                acc = accuracy_score(y_tr_out, in_oof)
                if acc > best_acc:
                    best_acc, best_cfg = acc, (C, gamma)
        sc_out = StandardScaler()
        preds = SVC(kernel="rbf", C=best_cfg[0], gamma=best_cfg[1], random_state=seed).fit(
            sc_out.fit_transform(X_tr_out), y_tr_out
        ).predict(sc_out.transform(X_te_out))
        oof_preds[te_out] = preds
    scan_acc = float(accuracy_score(y, oof_preds) * 100.0)
    macro_f1 = float(f1_score(y, oof_preds, average="macro"))
    pellet_acc, p_corr, p_tot = compute_pellet_vote(y, oof_preds, groups)
    return {
        "scan_acc": round(scan_acc, 2),
        "macro_f1": round(macro_f1, 4),
        "pellet_acc": round(pellet_acc, 2),
        "pellet_ratio": f"{p_corr}/{p_tot}",
    }


# ==============================================================================
# Pilot 2B Raw Time-Domain & Freq-Domain Workbook Extractor (Parallel & Verified)
# ==============================================================================
def _parse_single_xlsx_td_fd_clean(fpath_str, f0_target):
    """Exact 16 TD physical features (with all 4 FFT subbands) + 85 FD features."""
    fpath = Path(fpath_str)
    wb = openpyxl.load_workbook(fpath, read_only=True, data_only=True)

    ws_a = wb["吸收系数"]
    ws_a.reset_dimensions()
    rows_a = list(ws_a.iter_rows(values_only=True))
    n_samp = sum(1 for x in rows_a[0][1:] if x is not None)
    f_row_idx = next(j for j, r in enumerate(rows_a[1:], 1) if r and isinstance(r[0], (int, float)) and abs(r[0] - f0_target) < 1e-4)
    val_at_f0 = float(rows_a[f_row_idx][1])

    ws_td = wb["时域"]
    ws_td.reset_dimensions()
    rows_td = list(ws_td.iter_rows(values_only=True))
    arr_td = np.array([[float(x) if x is not None else np.nan for x in r[: 2 + n_samp]] for r in rows_td[1:]], dtype=np.float64)
    arr_td = np.nan_to_num(arr_td, nan=0.0)
    t_ps, ref_t, sam_t_all = arr_td[:, 0], arr_td[:, 1], arr_td[:, 2:]
    assert sam_t_all.shape[1] == n_samp

    ws_fd = wb["频域"]
    ws_fd.reset_dimensions()
    rows_fd = list(ws_fd.iter_rows(values_only=True))
    arr_fd = np.array([[float(x) if x is not None else np.nan for x in r[: 2 + n_samp]] for r in rows_fd[1:]], dtype=np.float64)
    arr_fd = np.nan_to_num(arr_fd, nan=-80.0)
    freq_fd, ref_db, sam_db_all = arr_fd[:, 0], arr_fd[:, 1], arr_fd[:, 2:]
    assert sam_db_all.shape[1] == n_samp
    wb.close()

    ref_abs = np.abs(ref_t)
    t_pk_ref = t_ps[int(np.argmax(ref_abs))]
    max_abs_ref = float(np.max(ref_abs)) + 1e-12
    ptp_ref = float(np.ptp(ref_t)) + 1e-12
    e_ref_arr = ref_t ** 2
    e_ref = float(np.sum(e_ref_arr)) + 1e-12
    t_mean_ref = float(np.sum(t_ps * e_ref_arr) / e_ref)
    t_var_ref = float(np.sum(((t_ps - t_mean_ref) ** 2) * e_ref_arr) / e_ref) + 1e-12

    def calc_fwhm(abs_sig):
        pk = int(np.argmax(abs_sig))
        half = 0.5 * abs_sig[pk]
        left, right = pk, pk
        while left > 0 and abs_sig[left] > half:
            left -= 1
        while right < len(abs_sig) - 1 and abs_sig[right] > half:
            right += 1
        return float((t_ps[right] - t_ps[left]) + 1e-6)

    fwhm_ref = calc_fwhm(ref_abs)
    dt = float(np.median(np.diff(t_ps)))
    fft_freqs = np.fft.rfftfreq(len(t_ps), d=dt)
    ref_fft_p = np.abs(np.fft.rfft(ref_t)) ** 2 + 1e-12
    subbands = [(0.2, 0.45), (0.45, 0.70), (0.70, 0.95), (0.95, 1.25)]
    ref_band_e = [float(np.sum(ref_fft_p[(fft_freqs >= lo) & (fft_freqs < hi)])) for lo, hi in subbands]

    m_fd_band = (freq_fd >= 0.22 - 1e-6) & (freq_fd <= 1.04 + 1e-6)
    idx_050 = int(np.argmin(np.abs(freq_fd - 0.50)))
    idx_104 = int(np.argmin(np.abs(freq_fd - 1.04)))
    nf_ref = float(np.mean(ref_db[freq_fd >= 2.5]))

    td_feats = np.zeros((n_samp, 16), dtype=np.float32)
    fd_feats = np.zeros((n_samp, int(m_fd_band.sum()) + 2), dtype=np.float32)

    for col in range(n_samp):
        s = sam_t_all[:, col]
        s_abs = np.abs(s)
        t_pk_s = t_ps[int(np.argmax(s_abs))]
        max_abs_s = float(np.max(s_abs))
        ptp_s = float(np.ptp(s))
        e_s_arr = s ** 2
        e_s = float(np.sum(e_s_arr)) + 1e-12
        t_mean_s = float(np.sum(t_ps * e_s_arr) / e_s)
        t_var_s = float(np.sum(((t_ps - t_mean_s) ** 2) * e_s_arr) / e_s)

        w_m = np.abs(t_ps - t_pk_s) <= 5.0
        sw = s[w_m]
        sw_c = sw - np.mean(sw)
        sw_sd = float(np.std(sw_c)) + 1e-12
        skew = float(np.mean((sw_c / sw_sd) ** 3))
        kurt = float(np.mean((sw_c / sw_sd) ** 4) - 3.0)
        rms = float(np.sqrt(np.mean(s ** 2))) + 1e-12
        crest = max_abs_s / rms
        zcr = float(np.sum(np.diff(np.signbit(sw)))) / max(1, len(sw))
        fwhm_s = calc_fwhm(s_abs)

        s_fft_p = np.abs(np.fft.rfft(s)) ** 2 + 1e-12
        log_band_ratios = [
            float(np.log10(np.sum(s_fft_p[(fft_freqs >= lo) & (fft_freqs < hi)]) / ref_band_e[bi]))
            for bi, (lo, hi) in enumerate(subbands)
        ]

        td_feats[col, :] = [
            float(t_pk_s - t_pk_ref),
            float(t_ps[int(np.argmax(s))] - t_pk_ref),
            float(max_abs_s / max_abs_ref),
            float(ptp_s / ptp_ref),
            float(np.log(e_s / e_ref)),
            float(t_mean_s - t_mean_ref),
            float(np.sqrt(t_var_s / t_var_ref)),
            float(fwhm_s / fwhm_ref),
            skew,
            kurt,
            crest,
            zcr,
            *log_band_ratios,  # 12 + 4 = 16 exact physical features
        ]

        fdb = sam_db_all[:, col]
        atten = (ref_db - fdb)[m_fd_band]
        snr_050 = float(fdb[idx_050] - nf_ref)
        snr_104 = float(fdb[idx_104] - nf_ref)
        fd_feats[col, :] = np.hstack([atten, snr_050, snr_104]).astype(np.float32)

    return fpath.name, n_samp, val_at_f0, td_feats, fd_feats


def load_or_build_td_fd_cache(datasets_raw):
    if TD_FD_CACHE.exists():
        c = np.load(TD_FD_CACHE, allow_pickle=True)
        print(f"  [Cache Hit] Loaded {TD_FD_CACHE.name}", flush=True)
        return {ds[0]: (c[f"{i}_td"], c[f"{i}_fd"]) for i, ds in enumerate(datasets_raw)}

    print("  [Extracting TD/FD] Parsing all 13 raw .xlsx workbooks in parallel...", flush=True)
    jobs = []
    for ds_idx, (ds_name, folder, raw_a, y, freq) in enumerate(datasets_raw):
        for fpath in sorted(glob.glob(str(folder / "*.xlsx"))):
            jobs.append((ds_idx, fpath, float(freq[0])))

    parsed = Parallel(n_jobs=min(8, len(jobs)), prefer="processes")(
        delayed(_parse_single_xlsx_td_fd_clean)(fp, f0) for _, fp, f0 in jobs
    )

    save_dict = {}
    out = {}
    cur = 0
    for ds_idx, (ds_name, folder, raw_a, y, freq) in enumerate(datasets_raw):
        n_files = len(sorted(glob.glob(str(folder / "*.xlsx"))))
        td_list, fd_list = [], []
        offset = 0
        for j in range(n_files):
            fname, n_samp, val_f0, td_f, fd_f = parsed[cur + j]
            diff = abs(val_f0 - float(raw_a[offset, 0]))
            assert diff < 1e-3, f"Alignment failed on {fname}: {val_f0} vs {raw_a[offset, 0]}"
            td_list.append(td_f)
            fd_list.append(fd_f)
            offset += n_samp
        assert offset == len(y), f"Total scan mismatch on {ds_name}: {offset} vs {len(y)}"
        td_arr = np.vstack(td_list)
        fd_arr = np.vstack(fd_list)
        save_dict[f"{ds_idx}_td"] = td_arr
        save_dict[f"{ds_idx}_fd"] = fd_arr
        out[ds_name] = (td_arr, fd_arr)
        cur += n_files
        print(f"    Verified 1-to-1 alignment on {ds_name}: TD={td_arr.shape}, FD={fd_arr.shape}", flush=True)

    np.savez(TD_FD_CACHE, **save_dict)
    return out


# ==============================================================================
# Pilot Runners
# ==============================================================================
def run_pilot_1b(X_dual, y, groups, seed=42):
    """Pellet-level bag modeling on exact same outer 5-fold pellet splits."""
    uniq_p = np.unique(groups)
    p_y = np.array([y[groups == p][0] for p in uniq_p])

    # Intra-pellet summary vectors (zero cross-pellet leakage)
    p_mean = np.vstack([X_dual[groups == p].mean(axis=0) for p in uniq_p])
    p_sd = np.vstack([
        X_dual[groups == p].std(axis=0, ddof=1) if int((groups == p).sum()) >= 2 else np.zeros(X_dual.shape[1])
        for p in uniq_p
    ])
    p_dist = np.hstack([p_mean, p_sd])

    # Mirror exact outer pellet partition from StratifiedGroupKFold on scans
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    scan_folds = list(outer_cv.split(X_dual, y, groups))
    p_to_idx = {p: i for i, p in enumerate(uniq_p)}

    res = {}
    for label, Xp in [("1B-PelletMean", p_mean), ("1B-PelletMean+WithinSD", p_dist)]:
        oof = np.empty_like(p_y)
        for fold_i, (tr_s, te_s) in enumerate(scan_folds, 1):
            tr_p = np.array(sorted({p_to_idx[g] for g in groups[tr_s]}))
            te_p = np.array(sorted({p_to_idx[g] for g in groups[te_s]}))
            assert len(set(tr_p) & set(te_p)) == 0

            X_tr_p, y_tr_p = Xp[tr_p], p_y[tr_p]
            X_te_p = Xp[te_p]

            in_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + fold_i)
            in_splits = list(in_cv.split(X_tr_p, y_tr_p))
            in_states = [
                compute_fold_state(X_tr_p[itr], y_tr_p[itr], X_tr_p[iva], mode="locked", n_mc=20, seed=seed + fold_i)[:5]
                for itr, iva in in_splits
            ]
            best_acc, best_cfg = -1.0, None
            for lw in [1.0, 2.0, 3.0]:
                for C in [1, 5, 10, 50]:
                    for gamma in ["scale", 0.002, 0.005]:
                        in_oof = np.empty_like(y_tr_p)
                        for (itr, iva), st in zip(in_splits, in_states):
                            F_itr, F_iva = build_features(*st, keep_ratio=0.35, alpha_w=0.5, latent_w=lw)
                            in_oof[iva] = SVC(kernel="rbf", C=C, gamma=gamma, random_state=seed).fit(F_itr, y_tr_p[itr]).predict(F_iva)
                        acc = accuracy_score(y_tr_p, in_oof)
                        if acc > best_acc:
                            best_acc, best_cfg = acc, (lw, C, gamma)

            out_st = compute_fold_state(X_tr_p, y_tr_p, X_te_p, mode="locked", n_mc=20, seed=seed + fold_i)[:5]
            F_tr, F_te = build_features(*out_st, keep_ratio=0.35, alpha_w=0.5, latent_w=best_cfg[0])
            oof[te_p] = SVC(kernel="rbf", C=best_cfg[1], gamma=best_cfg[2], random_state=seed).fit(F_tr, y_tr_p).predict(F_te)

        corr = int(np.sum(oof == p_y))
        tot = int(len(p_y))
        res[label] = {
            "pellet_acc": round(float(corr / tot * 100.0), 2),
            "pellet_ratio": f"{corr}/{tot}",
            "pellet_macro_f1": round(float(f1_score(p_y, oof, average="macro")), 4),
        }
    return res


def _make_stress_features(ra_arr, rr_arr, freq, kind):
    X_d, X_s, _ = extract_dual_view(ra_arr, rr_arr)
    X_tf, _ = extract_dielectric_and_tf(ra_arr, rr_arr, freq)
    if kind == "Locked_DualView":
        return X_d
    if kind == "SNV_Only_View1":
        return X_s
    if kind == "TF_Only":
        return X_tf
    raise ValueError(kind)


def _run_s2_job(raw_a, raw_r, y, groups, freq, kind, draw, seed):
    uniq_p = np.unique(groups)
    rng = np.random.RandomState(900 + draw)
    s_map = {p: float(rng.uniform(0.85, 1.15)) for p in uniq_p}
    s_vec = np.array([s_map[g] for g in groups])[:, None]
    ra_p = raw_a / s_vec
    rr_p = 1.0 + (raw_r - 1.0) / s_vec
    Xp = _make_stress_features(ra_p, rr_p, freq, kind)
    r_p = eval_nested_sw_mcuve(Xp, y, groups, mode="locked", n_mc=20, seed=seed)
    return kind, r_p["scan_acc"]


def run_thickness_stress_test(raw_a, raw_r, y, groups, freq, seed=42):
    """
    Compare accuracy drop under realistic unmeasured pellet thickness errors:
    - S1: +-10% test-only pellet thickness jitter s_p ~ U(0.90, 1.10) (5 draws)
    - S2: +-15% train+test all-pellet thickness jitter s_p ~ U(0.85, 1.15) (3 draws, parallelized)
    Under thin-slab THz inversion: (n_pert - 1) = (n - 1) / s_p, alpha_pert = alpha / s_p.
    """
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    outer_splits = list(outer_cv.split(raw_a, y, groups))
    uniq_p = np.unique(groups)

    def perturb_arrays(ra_arr, rr_arr, s_map):
        s_vec = np.array([s_map[g] for g in groups])[:, None]
        ra_p = ra_arr / s_vec
        rr_p = 1.0 + (rr_arr - 1.0) / s_vec
        return ra_p, rr_p

    kinds = ["Locked_DualView", "SNV_Only_View1", "TF_Only"]
    clean_accs = {}
    s1_accs = {k: [] for k in kinds}
    s2_accs = {k: [] for k in kinds}

    for kind in kinds:
        X_clean = _make_stress_features(raw_a, raw_r, freq, kind)
        oof_clean = np.empty_like(y)
        fold_models = []
        for fold_i, (tr_out, te_out) in enumerate(outer_splits, 1):
            X_tr_out, y_tr_out, g_tr_out = X_clean[tr_out], y[tr_out], groups[tr_out]
            in_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + fold_i)
            in_splits = list(in_cv.split(X_tr_out, y_tr_out, g_tr_out))
            in_states = [
                compute_fold_state(X_tr_out[itr], y_tr_out[itr], X_tr_out[iva], seed=seed + fold_i)[:5]
                for itr, iva in in_splits
            ]
            best_acc, best_cfg = -1.0, None
            for lw in [1.0, 2.0, 3.0]:
                for C in [1, 5, 10, 50]:
                    for gamma in ["scale", 0.002, 0.005]:
                        in_oof = np.empty_like(y_tr_out)
                        for (itr, iva), st in zip(in_splits, in_states):
                            F_itr, F_iva = build_features(*st, keep_ratio=0.35, alpha_w=0.5, latent_w=lw)
                            in_oof[iva] = SVC(kernel="rbf", C=C, gamma=gamma, random_state=seed).fit(F_itr, y_tr_out[itr]).predict(F_iva)
                        acc = accuracy_score(y_tr_out, in_oof)
                        if acc > best_acc:
                            best_acc, best_cfg = acc, (lw, C, gamma)

            scaler = StandardScaler().fit(X_tr_out)
            st = compute_fold_state(X_tr_out, y_tr_out, X_clean[te_out], seed=seed + fold_i)
            F_tr, F_te = build_features(*st[:5], keep_ratio=0.35, alpha_w=0.5, latent_w=best_cfg[0])
            clf = SVC(kernel="rbf", C=best_cfg[1], gamma=best_cfg[2], random_state=seed).fit(F_tr, y_tr_out)
            oof_clean[te_out] = clf.predict(F_te)
            fold_models.append((tr_out, te_out, best_cfg, scaler, st[2], st[5], st[6], st[7], st[8], clf))
        clean_accs[kind] = round(float(accuracy_score(y, oof_clean) * 100.0), 2)

        # S1: +-10% test-only pellet thickness perturbation (5 Monte Carlo draws)
        for draw in range(5):
            rng = np.random.RandomState(700 + draw)
            s_map = {p: float(rng.uniform(0.90, 1.10)) for p in uniq_p}
            ra_p, rr_p = perturb_arrays(raw_a, raw_r, s_map)
            X_pert = _make_stress_features(ra_p, rr_p, freq, kind)
            oof_p = np.empty_like(y)
            for (_, te_out, best_cfg, scaler, stab, lda, z_sc, pure_idx, pure_w, clf) in fold_models:
                X_te_s = scaler.transform(X_pert[te_out])
                Z_te_s = z_sc.transform(lda.transform(X_te_s[:, pure_idx] * pure_w))
                n_keep = min(len(stab), max(20, int(len(stab) * 0.35)))
                top_idx = np.sort(np.argsort(stab)[::-1][:n_keep])
                sel_stab = stab[top_idx]
                w = np.power(sel_stab / (np.max(sel_stab) + 1e-8), 0.5)
                F_te = np.hstack([X_te_s[:, top_idx] * w, Z_te_s * best_cfg[0]])
                oof_p[te_out] = clf.predict(F_te)
            s1_accs[kind].append(float(accuracy_score(y, oof_p) * 100.0))

    # S2: +-15% all-pellet thickness perturbation in both train & test (3 draws, parallelized)
    s2_jobs = [(kind, draw) for draw in range(3) for kind in kinds]
    s2_res = Parallel(n_jobs=min(9, len(s2_jobs)), prefer="processes")(
        delayed(_run_s2_job)(raw_a, raw_r, y, groups, freq, k, d, seed) for k, d in s2_jobs
    )
    for k, acc_val in s2_res:
        s2_accs[k].append(acc_val)

    summary = {}
    for kind in kinds:
        s1_m = float(np.mean(s1_accs[kind]))
        s2_m = float(np.mean(s2_accs[kind]))
        summary[kind] = {
            "clean_acc": clean_accs[kind],
            "S1_test10pct_mean": round(s1_m, 2),
            "S1_drop": round(s1_m - clean_accs[kind], 2),
            "S2_all15pct_mean": round(s2_m, 2),
            "S2_drop": round(s2_m - clean_accs[kind], 2),
        }
    return summary


def run_pilot_3a_learning_curve(X_dual, X_raw, y, groups):
    """Evaluate training with k in [4, 8, 12, 16] pellets/class over 3 random pellet draws."""
    classes = np.unique(y)
    class_pellets = {c: sorted(np.unique(groups[y == c]).tolist()) for c in classes}
    k_values = [4, 8, 12, 16]
    lc_seeds = [11, 22, 33]

    out = {}
    for k in k_values:
        per_model = {"Proposed_DualView": [], "TrackA_Raw_SVM": [], "TrackB_PLSDA": [], "TrackB_RF": []}
        for s in lc_seeds:
            rng = np.random.RandomState(s + k * 10)
            tr_pellets = set()
            for c in classes:
                chosen = rng.choice(class_pellets[c], size=k, replace=False)
                tr_pellets.update(chosen.tolist())
            tr_mask = np.array([g in tr_pellets for g in groups])
            te_mask = ~tr_mask
            assert len(set(groups[tr_mask]) & set(groups[te_mask])) == 0

            X_tr_d, X_te_d = X_dual[tr_mask], X_dual[te_mask]
            X_tr_r, X_te_r = X_raw[tr_mask], X_raw[te_mask]
            y_tr, y_te, g_tr = y[tr_mask], y[te_mask], groups[tr_mask]

            # 1. Proposed Dual-View (fixed robust config C=10, gamma='scale', lw=2.0 when k=4, else inner CV)
            in_cv = StratifiedGroupKFold(n_splits=min(3, k), shuffle=True, random_state=s)
            in_splits = list(in_cv.split(X_tr_d, y_tr, g_tr))
            in_states = [compute_fold_state(X_tr_d[itr], y_tr[itr], X_tr_d[iva], n_mc=15, seed=s)[:5] for itr, iva in in_splits]
            best_acc, best_cfg = -1.0, (2.0, 10, "scale")
            for lw in [1.0, 2.0]:
                for C in [1, 10, 50]:
                    in_oof = np.empty_like(y_tr)
                    for (itr, iva), st in zip(in_splits, in_states):
                        F_itr, F_iva = build_features(*st, keep_ratio=0.35, alpha_w=0.5, latent_w=lw)
                        in_oof[iva] = SVC(kernel="rbf", C=C, gamma="scale", random_state=s).fit(F_itr, y_tr[itr]).predict(F_iva)
                    acc = accuracy_score(y_tr, in_oof)
                    if acc > best_acc:
                        best_acc, best_cfg = acc, (lw, C, "scale")
            st_out = compute_fold_state(X_tr_d, y_tr, X_te_d, n_mc=20, seed=s)[:5]
            F_tr, F_te = build_features(*st_out, keep_ratio=0.35, alpha_w=0.5, latent_w=best_cfg[0])
            pred_prop = SVC(kernel="rbf", C=best_cfg[1], gamma="scale", random_state=s).fit(F_tr, y_tr).predict(F_te)
            per_model["Proposed_DualView"].append(float(accuracy_score(y_te, pred_prop) * 100.0))

            # 2. Track A Raw RBF-SVM
            sc_r = StandardScaler()
            Xtr_rs, Xte_rs = sc_r.fit_transform(X_tr_r), sc_r.transform(X_te_r)
            best_acc_r, best_cr = -1.0, 10
            for C in [1, 10, 50]:
                in_oof = np.empty_like(y_tr)
                for itr, iva in in_splits:
                    sc_in = StandardScaler()
                    in_oof[iva] = SVC(kernel="rbf", C=C, gamma="scale", random_state=s).fit(
                        sc_in.fit_transform(X_tr_r[itr]), y_tr[itr]
                    ).predict(sc_in.transform(X_tr_r[iva]))
                acc = accuracy_score(y_tr, in_oof)
                if acc > best_acc_r:
                    best_acc_r, best_cr = acc, C
            pred_raw = SVC(kernel="rbf", C=best_cr, gamma="scale", random_state=s).fit(Xtr_rs, y_tr).predict(Xte_rs)
            per_model["TrackA_Raw_SVM"].append(float(accuracy_score(y_te, pred_raw) * 100.0))

            # 3. Track B Dual-View PLS-DA
            sc_d = StandardScaler()
            Xtr_ds, Xte_ds = sc_d.fit_transform(X_tr_d), sc_d.transform(X_te_d)
            best_acc_p, best_nc = -1.0, 5
            for nc in [3, 5, 8, 12]:
                if nc >= len(y_tr) // 2:
                    continue
                in_oof = np.empty_like(y_tr)
                for itr, iva in in_splits:
                    sc_in = StandardScaler()
                    Yd = pd.get_dummies(y_tr[itr]).reindex(columns=classes, fill_value=0).values.astype(float)
                    pls = PLSRegression(n_components=nc, max_iter=150).fit(sc_in.fit_transform(X_tr_d[itr]), Yd)
                    in_oof[iva] = classes[np.argmax(pls.predict(sc_in.transform(X_tr_d[iva])), axis=1)]
                acc = accuracy_score(y_tr, in_oof)
                if acc > best_acc_p:
                    best_acc_p, best_nc = acc, nc
            Yd_tr = pd.get_dummies(y_tr).reindex(columns=classes, fill_value=0).values.astype(float)
            pls_f = PLSRegression(n_components=best_nc, max_iter=150).fit(Xtr_ds, Yd_tr)
            pred_pls = classes[np.argmax(pls_f.predict(Xte_ds), axis=1)]
            per_model["TrackB_PLSDA"].append(float(accuracy_score(y_te, pred_pls) * 100.0))

            # 4. Track B Dual-View RF
            pred_rf = RandomForestClassifier(n_estimators=200, random_state=s, n_jobs=-1).fit(Xtr_ds, y_tr).predict(Xte_ds)
            per_model["TrackB_RF"].append(float(accuracy_score(y_te, pred_rf) * 100.0))

        out[f"k={k}"] = {m: f"{np.mean(v):.2f}% ± {np.std(v):.2f}%" for m, v in per_model.items()}
    return out


def run_pilot_3b_conformal(X_dual, y, groups, seed=42):
    """Split-Conformal Prediction inside outer 5-fold pellet-grouped CV."""
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    classes = sorted(np.unique(y).tolist())
    c2i = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c2i[c] for c in y])

    metrics_by_alpha = {}
    # Store OOF conformal sets per alpha
    oof_probs = np.zeros((len(y), len(classes)), dtype=float)
    q_scan_per_fold = {0.10: np.zeros(len(y)), 0.05: np.zeros(len(y))}
    q_pellet_per_fold = {0.10: {}, 0.05: {}}

    for fold_i, (tr_out, te_out) in enumerate(outer_cv.split(X_dual, y_idx, groups), 1):
        assert len(set(groups[tr_out]) & set(groups[te_out])) == 0
        cal_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + fold_i)
        prop_idx, cal_idx = next(cal_cv.split(X_dual[tr_out], y_idx[tr_out], groups[tr_out]))
        prop_global, cal_global = tr_out[prop_idx], tr_out[cal_idx]
        assert len(set(groups[prop_global]) & set(groups[cal_global])) == 0

        st = compute_fold_state(X_dual[prop_global], y_idx[prop_global], X_dual[cal_global], n_mc=25, seed=seed + fold_i)
        F_prop, F_cal = build_features(*st[:5], keep_ratio=0.35, alpha_w=0.5, latent_w=2.0)

        # Also transform te_out using same fitted state
        scaler = StandardScaler().fit(X_dual[prop_global])
        X_te_s = scaler.transform(X_dual[te_out])
        lda, z_sc, pure_idx, pure_w, stab = st[5], st[6], st[7], st[8], st[2]
        Z_te_s = z_sc.transform(lda.transform(X_te_s[:, pure_idx] * pure_w))
        n_keep = min(len(stab), max(20, int(len(stab) * 0.35)))
        top_idx = np.sort(np.argsort(stab)[::-1][:n_keep])
        w = np.power(stab[top_idx] / (np.max(stab[top_idx]) + 1e-8), 0.5)
        F_te = np.hstack([X_te_s[:, top_idx] * w, Z_te_s * 2.0])

        clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=seed + fold_i).fit(F_prop, y_idx[prop_global])
        p_cal = clf.predict_proba(F_cal)
        p_te = clf.predict_proba(F_te)
        oof_probs[te_out] = p_te

        # Scan-level calibration nonconformity scores
        s_cal_scan = 1.0 - p_cal[np.arange(len(cal_global)), y_idx[cal_global]]
        n_c = len(s_cal_scan)

        # Pellet-level calibration nonconformity scores (averaged proba per calibration pellet)
        cal_g = groups[cal_global]
        uniq_cal_p = np.unique(cal_g)
        s_cal_pel = []
        for gp in uniq_cal_p:
            m = cal_g == gp
            mp = p_cal[m].mean(axis=0)
            yt = y_idx[cal_global][m][0]
            s_cal_pel.append(1.0 - mp[yt])
        s_cal_pel = np.asarray(s_cal_pel)
        n_cp = len(s_cal_pel)

        te_pellets = np.unique(groups[te_out])
        for alpha in [0.10, 0.05]:
            q_level_scan = min(1.0, np.ceil((n_c + 1) * (1.0 - alpha)) / n_c)
            q_val_scan = float(np.quantile(s_cal_scan, q_level_scan, method="higher"))
            q_scan_per_fold[alpha][te_out] = q_val_scan

            q_level_pel = min(1.0, np.ceil((n_cp + 1) * (1.0 - alpha)) / n_cp)
            q_val_pel = float(np.quantile(s_cal_pel, q_level_pel, method="higher"))
            for gp in te_pellets:
                q_pellet_per_fold[alpha][gp] = q_val_pel

    for alpha in [0.10, 0.05]:
        # Scan-level conformal stats
        sets_scan = (1.0 - oof_probs) <= q_scan_per_fold[alpha][:, None]
        cov_scan = float(np.mean(sets_scan[np.arange(len(y_idx)), y_idx]) * 100.0)
        sizes_scan = sets_scan.sum(axis=1)
        single_m = sizes_scan == 1
        single_acc = float(np.mean(np.argmax(oof_probs[single_m], axis=1) == y_idx[single_m]) * 100.0) if single_m.sum() > 0 else 0.0

        # Pellet-level conformal stats
        uniq_p = np.unique(groups)
        p_covs, p_sizes, p_single_ok, p_single_tot = [], [], 0, 0
        for gp in uniq_p:
            m = groups == gp
            mp = oof_probs[m].mean(axis=0)
            yt = y_idx[m][0]
            cset = (1.0 - mp) <= q_pellet_per_fold[alpha][gp]
            p_covs.append(bool(cset[yt]))
            p_sizes.append(int(cset.sum()))
            if cset.sum() == 1:
                p_single_tot += 1
                if int(np.argmax(mp)) == yt:
                    p_single_ok += 1

        metrics_by_alpha[f"alpha={alpha:.2f}"] = {
            "scan_coverage_pct": round(cov_scan, 2),
            "scan_avg_set_size": round(float(np.mean(sizes_scan)), 2),
            "scan_singleton_rate_pct": round(float(np.mean(single_m) * 100.0), 2),
            "scan_singleton_acc_pct": round(single_acc, 2),
            "pellet_coverage_pct": round(float(np.mean(p_covs) * 100.0), 2),
            "pellet_avg_set_size": round(float(np.mean(p_sizes)), 2),
            "pellet_singleton_rate_pct": round(float(p_single_tot / len(uniq_p) * 100.0), 2),
            "pellet_singleton_acc_pct": round(float(p_single_ok / max(1, p_single_tot) * 100.0), 2),
        }
    return metrics_by_alpha


def run_pilot_3c_ood(X_dual, y, groups, X_dual_bad, seed=42):
    """
    C1: Real QC-dropped corrupted pellet OOD AUROC vs unseen clean test scans.
    C2: Leave-One-Origin-Out Unseen-Class OOD detection AUROC (Scan & Pellet level).
    """
    # Test C1: Real Corrupted Scans OOD
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    id_scores = np.empty(len(y), dtype=float)
    bad_scores_folds = []
    for fold_i, (tr_out, te_out) in enumerate(outer_cv.split(X_dual, y, groups), 1):
        st = compute_fold_state(X_dual[tr_out], y[tr_out], X_dual[te_out], n_mc=25, seed=seed + fold_i)
        Z_tr_s, Z_te_s = st[3], st[4]
        lw_cov = LedoitWolf().fit(Z_tr_s)
        id_scores[te_out] = lw_cov.mahalanobis(Z_te_s)

        if len(X_dual_bad) > 0:
            scaler = StandardScaler().fit(X_dual[tr_out])
            X_bad_s = scaler.transform(X_dual_bad)
            lda, z_sc, pure_idx, pure_w = st[5], st[6], st[7], st[8]
            Z_bad_s = z_sc.transform(lda.transform(X_bad_s[:, pure_idx] * pure_w))
            bad_scores_folds.append(lw_cov.mahalanobis(Z_bad_s))

    c1_auroc = None
    if len(X_dual_bad) > 0:
        bad_scores = np.mean(bad_scores_folds, axis=0)
        labels_c1 = np.hstack([np.zeros(len(id_scores)), np.ones(len(bad_scores))])
        scores_c1 = np.hstack([id_scores, bad_scores])
        c1_auroc = round(float(roc_auc_score(labels_c1, scores_c1)), 4)

    # Test C2: Leave-One-Origin-Out Unseen-Class OOD
    classes = sorted(np.unique(y).tolist())
    auroc_maha_scan, auroc_prob_scan = [], []
    auroc_maha_pel, auroc_prob_pel = [], []

    for held_cls in classes:
        known_m = y != held_cls
        ood_m = y == held_cls
        Xk, yk, gk = X_dual[known_m], y[known_m], groups[known_m]
        Xo, go = X_dual[ood_m], groups[ood_m]

        in_known_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        id_maha_s = np.empty(len(yk), dtype=float)
        id_unc_s = np.empty(len(yk), dtype=float)
        ood_maha_folds, ood_unc_folds = [], []

        for fold_i, (tr_k, te_k) in enumerate(in_known_cv.split(Xk, yk, gk), 1):
            st = compute_fold_state(Xk[tr_k], yk[tr_k], Xk[te_k], n_mc=20, seed=seed + fold_i)
            F_tr, F_te = build_features(*st[:5], keep_ratio=0.35, alpha_w=0.5, latent_w=2.0)
            clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=seed + fold_i).fit(F_tr, yk[tr_k])
            lw_cov = LedoitWolf().fit(st[3])

            id_maha_s[te_k] = lw_cov.mahalanobis(st[4])
            id_unc_s[te_k] = 1.0 - np.max(clf.predict_proba(F_te), axis=1)

            scaler = StandardScaler().fit(Xk[tr_k])
            Xo_s = scaler.transform(Xo)
            lda, z_sc, pure_idx, pure_w, stab = st[5], st[6], st[7], st[8], st[2]
            Zo_s = z_sc.transform(lda.transform(Xo_s[:, pure_idx] * pure_w))
            n_keep = min(len(stab), max(20, int(len(stab) * 0.35)))
            top_idx = np.sort(np.argsort(stab)[::-1][:n_keep])
            w = np.power(stab[top_idx] / (np.max(stab[top_idx]) + 1e-8), 0.5)
            Fo = np.hstack([Xo_s[:, top_idx] * w, Zo_s * 2.0])

            ood_maha_folds.append(lw_cov.mahalanobis(Zo_s))
            ood_unc_folds.append(1.0 - np.max(clf.predict_proba(Fo), axis=1))

        ood_maha_s = np.mean(ood_maha_folds, axis=0)
        ood_unc_s = np.mean(ood_unc_folds, axis=0)

        lbl_s = np.hstack([np.zeros(len(id_maha_s)), np.ones(len(ood_maha_s))])
        auroc_maha_scan.append(float(roc_auc_score(lbl_s, np.hstack([id_maha_s, ood_maha_s]))))
        auroc_prob_scan.append(float(roc_auc_score(lbl_s, np.hstack([id_unc_s, ood_unc_s]))))

        # Aggregate OOD scores by mean per physical pellet
        id_pm = [float(id_maha_s[gk == p].mean()) for p in np.unique(gk)]
        ood_pm = [float(ood_maha_s[go == p].mean()) for p in np.unique(go)]
        id_pu = [float(id_unc_s[gk == p].mean()) for p in np.unique(gk)]
        ood_pu = [float(ood_unc_s[go == p].mean()) for p in np.unique(go)]
        lbl_p = np.hstack([np.zeros(len(id_pm)), np.ones(len(ood_pm))])
        auroc_maha_pel.append(float(roc_auc_score(lbl_p, np.hstack([id_pm, ood_pm]))))
        auroc_prob_pel.append(float(roc_auc_score(lbl_p, np.hstack([id_pu, ood_pu]))))

    return {
        "C1_real_corrupted_n": int(len(X_dual_bad)),
        "C1_real_corrupted_auroc": c1_auroc,
        "C2_unseen_origin_maha_scan_auroc": round(float(np.mean(auroc_maha_scan)), 4),
        "C2_unseen_origin_maha_pellet_auroc": round(float(np.mean(auroc_maha_pel)), 4),
        "C2_unseen_origin_prob_scan_auroc": round(float(np.mean(auroc_prob_scan)), 4),
        "C2_unseen_origin_prob_pellet_auroc": round(float(np.mean(auroc_prob_pel)), 4),
    }


def main():
    t0 = time.time()
    print("=" * 92, flush=True)
    print("  LOCAL FEASIBILITY SCREENING FOR 3 CANDIDATE INNOVATION DIRECTIONS (ZERO LEAKAGE)", flush=True)
    print("=" * 92, flush=True)

    datasets_raw = []
    datasets_qc = []
    for ds_name, folder, cache_name in DATASETS:
        d = np.load(folder / cache_name, allow_pickle=True)
        ra, rr, y, freq = d["raw_a"], d["raw_r"], d["y"], d["freq"]
        g = assign_pellet_groups(y)
        ra_q, rr_q, y_q, g_q, qc_mask = unified_physical_qc(ra, rr, y, g)
        datasets_raw.append((ds_name, folder, ra, y, freq))
        datasets_qc.append((ds_name, ra_q, rr_q, y_q, g_q, freq, ra[~qc_mask], rr[~qc_mask], qc_mask))
        print(f"  [{ds_name}] QC kept {len(y_q)}/{len(y)} scans across {len(np.unique(g_q))} pellets (dropped {int((~qc_mask).sum())})", flush=True)

    report = {"modules": {}}

    # Extract TD/FD physics cache (with 1-to-1 alignment check)
    print("\n[PRE-LOAD] Extracting & aligning raw Time-Domain and Freq-Domain physics...", flush=True)
    td_fd_raw = load_or_build_td_fd_cache(datasets_raw)

    # Pre-extract feature matrices
    pre_feats = {}
    for _, ra_q, rr_q, y_q, g_q, freq, ra_bad, rr_bad, qc_mask in datasets_qc:
        ds_name = _
        X_dual, X_snv, X_raw = extract_dual_view(ra_q, rr_q)
        X_tf_only, X_diel_tf = extract_dielectric_and_tf(ra_q, rr_q, freq)
        X_dual_bad = extract_dual_view(ra_bad, rr_bad)[0] if len(ra_bad) > 0 else np.empty((0, X_dual.shape[1]))
        td_all, fd_all = td_fd_raw[ds_name]
        td_q, fd_q = td_all[qc_mask], fd_all[qc_mask]
        pre_feats[ds_name] = {
            "X_dual": X_dual, "X_snv": X_snv, "X_raw": X_raw,
            "X_tf_only": X_tf_only, "X_diel_tf": X_diel_tf,
            "X_dual_plus_diel": np.hstack([X_dual, X_diel_tf]),
            "X_td_only": td_q,
            "X_dual_plus_tdfd": np.hstack([X_dual, td_q, fd_q]),
            "X_dual_bad": X_dual_bad,
        }

    # MODULE 0: Locked Baseline Verification
    print("\n[MODULE 0] Verifying Locked Dual-View SW-MCUVE-Manifold Baseline...", flush=True)
    m0 = {}
    for ds_name, ra_q, rr_q, y_q, g_q, freq, _, _, _ in datasets_qc:
        r = eval_nested_sw_mcuve(pre_feats[ds_name]["X_dual"], y_q, g_q, mode="locked", n_mc=30, seed=SEED)
        m0[ds_name] = r
        print(f"  [Baseline] {ds_name:32s}: Scan={r['scan_acc']}% | Pellet={r['pellet_acc']}% ({r['pellet_ratio']}) | F1={r['macro_f1']}", flush=True)
    report["modules"]["Module0_Locked_Baseline"] = m0

    # MODULE 1: Pilot 1A (Unsupervised Repeatability Prior) & 1B (Pellet Distributional Modeling)
    print("\n[MODULE 1] Running Pilot 1 (Repeatability Prior R_j & Pellet-Level Bag Mean+WithinSD)...", flush=True)
    m1a, m1b = {}, {}
    for ds_name, ra_q, rr_q, y_q, g_q, freq, _, _, _ in datasets_qc:
        Xd = pre_feats[ds_name]["X_dual"]
        r_unsup = eval_nested_sw_mcuve(Xd, y_q, g_q, mode="unsup_only", n_mc=30, seed=SEED)
        r_hyb = eval_nested_sw_mcuve(Xd, y_q, g_q, mode="hybrid_r", n_mc=30, seed=SEED)
        m1a[ds_name] = {"1A-Pure-Unsup-R": r_unsup, "1A-Hybrid-MCUVE*sqrt(R)": r_hyb}
        r_1b = run_pilot_1b(Xd, y_q, g_q, seed=SEED)
        m1b[ds_name] = r_1b
        print(f"  [1A] {ds_name:30s}: PureUnsupR={r_unsup['scan_acc']}% ({r_unsup['pellet_acc']}%) | Hybrid={r_hyb['scan_acc']}% ({r_hyb['pellet_acc']}%)", flush=True)
        print(f"  [1B] {ds_name:30s}: PelletMean={r_1b['1B-PelletMean']['pellet_acc']}% ({r_1b['1B-PelletMean']['pellet_ratio']}) | Mean+SD={r_1b['1B-PelletMean+WithinSD']['pellet_acc']}% ({r_1b['1B-PelletMean+WithinSD']['pellet_ratio']})", flush=True)
    report["modules"]["Pilot1A_Repeatability_Prior"] = m1a
    report["modules"]["Pilot1B_Pellet_Distributional"] = m1b

    # MODULE 2: Pilot 2A (Thickness-Invariant Dielectric + Stress Test) & 2B (TD+FD Waveform Physics)
    print("\n[MODULE 2] Running Pilot 2A (Complex Dielectric + Thickness Stress Test) & Pilot 2B (Raw TD/FD)...", flush=True)
    m2a, m2a_stress, m2b = {}, {}, {}
    for ds_name, ra_q, rr_q, y_q, g_q, freq, _, _, _ in datasets_qc:
        pf = pre_feats[ds_name]
        r_tf = eval_nested_sw_mcuve(pf["X_tf_only"], y_q, g_q, mode="locked", n_mc=30, seed=SEED)
        r_fusion = eval_nested_sw_mcuve(pf["X_dual_plus_diel"], y_q, g_q, mode="locked", n_mc=30, seed=SEED)
        m2a[ds_name] = {"2A-TF-Only": r_tf, "2A-DualView+DielectricTF": r_fusion}
        print(f"  [2A] {ds_name:30s}: TF-Only={r_tf['scan_acc']}% ({r_tf['pellet_acc']}%) | DualView+Diel={r_fusion['scan_acc']}% ({r_fusion['pellet_acc']}%)", flush=True)

        st_res = run_thickness_stress_test(ra_q, rr_q, y_q, g_q, freq, seed=SEED)
        m2a_stress[ds_name] = st_res
        print(f"    [Stress S1 +-10% test] DualView={st_res['Locked_DualView']['S1_test10pct_mean']}% ({st_res['Locked_DualView']['S1_drop']:+.2f}%) | "
              f"SNV-Only={st_res['SNV_Only_View1']['S1_test10pct_mean']}% ({st_res['SNV_Only_View1']['S1_drop']:+.2f}%) | "
              f"TF-Only={st_res['TF_Only']['S1_test10pct_mean']}% ({st_res['TF_Only']['S1_drop']:+.2f}%)", flush=True)
        print(f"    [Stress S2 +-15% all ] DualView={st_res['Locked_DualView']['S2_all15pct_mean']}% ({st_res['Locked_DualView']['S2_drop']:+.2f}%) | "
              f"SNV-Only={st_res['SNV_Only_View1']['S2_all15pct_mean']}% ({st_res['SNV_Only_View1']['S2_drop']:+.2f}%) | "
              f"TF-Only={st_res['TF_Only']['S2_all15pct_mean']}% ({st_res['TF_Only']['S2_drop']:+.2f}%)", flush=True)

        r_td = eval_nested_plain_svm(pf["X_td_only"], y_q, g_q, seed=SEED)
        r_tdfd = eval_nested_sw_mcuve(pf["X_dual_plus_tdfd"], y_q, g_q, mode="locked", n_mc=30, seed=SEED)
        m2b[ds_name] = {"2B-TimeDomain-Only-16d": r_td, "2B-DualView+TD+FD": r_tdfd}
        print(f"  [2B] {ds_name:30s}: TD-Only(16d)={r_td['scan_acc']}% ({r_td['pellet_acc']}%) | DualView+TD+FD={r_tdfd['scan_acc']}% ({r_tdfd['pellet_acc']}%)", flush=True)
    report["modules"]["Pilot2A_Dielectric_TF"] = m2a
    report["modules"]["Pilot2A_Thickness_Stress_Test"] = m2a_stress
    report["modules"]["Pilot2B_Raw_TD_FD_Physics"] = m2b

    # MODULE 3: Pilot 3A (Learning Curve), 3B (Split-Conformal), 3C (Real Bad & Unseen OOD)
    print("\n[MODULE 3] Running Pilot 3A (Learning Curve), 3B (Conformal), 3C (Real Bad + Unseen-Origin OOD)...", flush=True)
    m3a, m3b, m3c = {}, {}, {}
    for ds_name, ra_q, rr_q, y_q, g_q, freq, _, _, _ in datasets_qc:
        pf = pre_feats[ds_name]
        r3a = run_pilot_3a_learning_curve(pf["X_dual"], pf["X_raw"], y_q, g_q)
        m3a[ds_name] = r3a
        print(f"  [3A Learning Curve] {ds_name}:", flush=True)
        for kv, mv in r3a.items():
            print(f"    {kv}: {mv}", flush=True)

        r3b = run_pilot_3b_conformal(pf["X_dual"], y_q, g_q, seed=SEED)
        m3b[ds_name] = r3b
        print(f"  [3B Conformal] {ds_name}: a=0.10 -> {r3b['alpha=0.10']} | a=0.05 -> {r3b['alpha=0.05']}", flush=True)

        r3c = run_pilot_3c_ood(pf["X_dual"], y_q, g_q, pf["X_dual_bad"], seed=SEED)
        m3c[ds_name] = r3c
        print(f"  [3C OOD] {ds_name}: {r3c}", flush=True)

    report["modules"]["Pilot3A_Learning_Curve"] = m3a
    report["modules"]["Pilot3B_Split_Conformal"] = m3b
    report["modules"]["Pilot3C_OOD_Detection"] = m3c

    elapsed = round(time.time() - t0, 2)
    report["total_elapsed_sec"] = elapsed
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 92, flush=True)
    print(f"  [PILOTS COMPLETE] Saved to {OUT_JSON} in {elapsed}s", flush=True)
    print("=" * 92, flush=True)


if __name__ == "__main__":
    main()
