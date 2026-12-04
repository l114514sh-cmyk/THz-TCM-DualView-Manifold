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
from joblib import Parallel, delayed
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, _cov
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances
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
from run_chemolab_v23_p0_p1_p2 import invert_raw_td_batch

N_JOBS = min(12, max(1, (os.cpu_count() or 4) - 2))
SEEDS_3 = [42, 100, 2026]
SEED = 42


# ==============================================================================
# 1. Strictly Intra-Sample Multi-View Feature Bank (Zero Cross-Sample Leakage)
# ==============================================================================
def snv_rows(M: np.ndarray) -> np.ndarray:
    return (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-8)


def extract_td_waveform_descriptors(t_ps: np.ndarray, E_ref: np.ndarray, E_sam: np.ndarray) -> np.ndarray:
    """
    Strictly single-scan raw time-domain waveform descriptors (6,750 pts):
    pulse FWHM, rise/fall asymmetry, skewness, kurtosis, log-energy ratios, FP echo ratio.
    """
    dt = float(t_ps[1] - t_ps[0])
    n_scans, n_t = E_sam.shape
    feats = np.zeros((n_scans, 10), dtype=np.float64)

    ref_abs = np.abs(E_ref.astype(np.float64))
    ref_peak_idx = int(np.argmax(ref_abs))
    ref_energy = float(np.sum(E_ref.astype(np.float64) ** 2) + 1e-18)

    # Precompute FFT frequency axis for sub-band log energy ratios
    n_fft = 32768
    freqs_fft = np.fft.rfftfreq(n_fft, d=dt)
    m_ref = np.abs(np.fft.rfft(E_ref.astype(np.float64), n=n_fft)) + 1e-18
    b1 = (freqs_fft >= 0.22) & (freqs_fft < 0.45)
    b2 = (freqs_fft >= 0.45) & (freqs_fft < 0.70)
    b3 = (freqs_fft >= 0.70) & (freqs_fft <= 1.04)

    for i in range(n_scans):
        sig = E_sam[i].astype(np.float64)
        asig = np.abs(sig)
        pk_idx = int(np.argmax(asig))
        pk_val = float(asig[pk_idx] + 1e-12)

        # Normalized energy & peak ratio
        sam_energy = float(np.sum(sig ** 2) + 1e-18)
        e_ratio = np.log(sam_energy / ref_energy)
        pk_ratio = float(pk_val / (ref_abs[ref_peak_idx] + 1e-12))

        # FWHM & rise/fall asymmetry around main peak (±3 ps window)
        win = max(5, int(3.0 / dt))
        lo = max(0, pk_idx - win)
        hi = min(n_t, pk_idx + win + 1)
        half = 0.5 * pk_val
        above = np.where(asig[lo:hi] >= half)[0]
        fwhm_ps = float((above[-1] - above[0]) * dt) if len(above) > 1 else dt
        left_w = float((pk_idx - (lo + above[0])) * dt) if len(above) > 0 else 0.0
        right_w = float(((lo + above[-1]) - pk_idx) * dt) if len(above) > 0 else 0.0
        asym = (right_w - left_w) / (right_w + left_w + 1e-6)

        # Higher-order temporal moments of |E_sam|^2 envelope
        p_w = (sig ** 2) / sam_energy
        t_mu = float(np.sum(p_w * t_ps))
        t_var = float(np.sum(p_w * (t_ps - t_mu) ** 2) + 1e-12)
        t_sd = np.sqrt(t_var)
        skew = float(np.sum(p_w * ((t_ps - t_mu) / t_sd) ** 3))
        kurt = float(np.sum(p_w * ((t_ps - t_mu) / t_sd) ** 4))

        # Fabry-Perot secondary echo region (15..32 ps after main peak)
        fp_lo = min(n_t - 2, pk_idx + int(15.0 / dt))
        fp_hi = min(n_t - 1, pk_idx + int(32.0 / dt))
        if fp_hi > fp_lo + 5:
            fp_sub = asig[fp_lo:fp_hi]
            fp_rel_amp = float(np.max(fp_sub) / pk_val)
            fp_delay_ps = float((fp_lo + int(np.argmax(fp_sub)) - pk_idx) * dt)
        else:
            fp_rel_amp, fp_delay_ps = 0.0, 23.0

        # Sub-band transmission log-energy ratios (0.22-0.45 vs 0.45-0.70 vs 0.70-1.04)
        m_sam = np.abs(np.fft.rfft(sig, n=n_fft)) + 1e-18
        trans = (m_sam / m_ref) ** 2
        e1 = float(np.mean(trans[b1]))
        e2 = float(np.mean(trans[b2]))
        e3 = float(np.mean(trans[b3]))
        feats[i] = [
            e_ratio, pk_ratio, fwhm_ps, asym, t_sd, skew, kurt,
            fp_rel_amp, np.log((e2 + 1e-12) / (e1 + 1e-12)), np.log((e3 + 1e-12) / (e1 + 1e-12)),
        ]
    return feats


def build_multiview_bank(ra: np.ndarray, rr: np.ndarray, freq_thz: np.ndarray,
                         td_feats: np.ndarray = None, sg_w: int = 15) -> dict:
    """
    Build strictly intra-sample multi-view physical feature dictionary:
      - V_inv: Thickness-resilient morphology (SNV + SG + rho_TF + Physics-EMSC residual)
      - V_diel: Complex permittivity (eps', eps'', tan delta, n_g, dn/df, dalpha/df)
      - V_amp: Absolute optical amplitude & band integrals (alpha, n, and means)
      - V_td: Raw time-domain waveform descriptors (if available)
    """
    n_pts = ra.shape[1]
    w = min(sg_w, n_pts if n_pts % 2 == 1 else n_pts - 1)
    if w < 5:
        w = 3
    p_ord = min(2, w - 1)

    def sg(M, d, wl=w):
        wl2 = min(wl, n_pts if n_pts % 2 == 1 else n_pts - 1)
        return savgol_filter(M, window_length=max(3, wl2), polyorder=min(2, max(2, wl2) - 1), deriv=d, axis=1)

    a_snv = snv_rows(ra)
    r_snv = snv_rows(rr)
    rho = ra / np.maximum(rr - 1.0, 0.05)

    # Single-spectrum Physics-Informed EMSC baseline removal on alpha(f):
    # regress onto [1, f, f^2, f^4] scattering+offset basis per sample
    f = np.maximum(freq_thz, 0.05)
    fn = f / np.max(f)
    B = np.vstack([np.ones_like(fn), fn, fn ** 2, fn ** 4]).T
    pinv_B = np.linalg.pinv(B)
    coef_a = ra @ pinv_B.T
    emsc_res_a = ra - coef_a @ B.T
    coef_r = rr @ pinv_B.T
    emsc_res_n = rr - coef_r @ B.T

    v_inv = np.hstack([
        sg(a_snv, 0), snv_rows(sg(a_snv, 1)), snv_rows(sg(a_snv, 2)),
        sg(r_snv, 0), snv_rows(sg(r_snv, 1)),
        sg(rho, 0), sg(rho, 1), sg(rho, 2),
        snv_rows(emsc_res_a), snv_rows(emsc_res_n),
    ])

    # Dielectric & dispersion view
    f2d = f[None, :]
    kappa = (C_CM_THZ * ra) / (4.0 * np.pi * f2d)
    eps_r = rr ** 2 - kappa ** 2
    eps_i = 2.0 * rr * kappa
    tan_d = eps_i / np.maximum(eps_r, 0.05)
    dn_df = sg(rr, 1)
    da_df = sg(ra, 1)
    n_g = rr + f2d * dn_df
    v_diel = np.hstack([
        snv_rows(eps_r), snv_rows(eps_i), snv_rows(tan_d),
        eps_r, eps_i, tan_d, n_g, dn_df, da_df,
    ])

    # Amplitude view
    q = max(1, n_pts // 4)
    band_stats = np.hstack([
        ra[:, :q].mean(axis=1, keepdims=True),
        ra[:, q:2*q].mean(axis=1, keepdims=True),
        ra[:, 2*q:3*q].mean(axis=1, keepdims=True),
        ra[:, 3*q:].mean(axis=1, keepdims=True),
        rr[:, :q].mean(axis=1, keepdims=True),
        rr[:, 3*q:].mean(axis=1, keepdims=True),
    ])
    v_amp = np.hstack([ra, rr, band_stats])

    views = {"V_inv": v_inv, "V_diel": v_diel, "V_amp": v_amp}
    if td_feats is not None:
        views["V_td"] = td_feats
    return views


# ==============================================================================
# 2. Module 1: Shift-Aware Multi-Kernel Fusion + Stacked Ensemble (SA-MKF)
# ==============================================================================
class ShiftAwareMultiKernelSystem:
    """
    Convex Multi-Kernel SVM + Multi-Expert Stacking with Theorem-1 Deployment Amplitude Gate.
      - Maintains an Amplitude-Free Invariant Expert (fitted on V_inv [+ V_td]) and
        a Full Multi-Kernel + Stacked Expert (SA-MKF-SVM + Shrinkage-LDA + ExtraTrees + LR).
      - At deployment, measures shift energy D_amp = ||mu_amp_te||^2 / p_amp in standardized
        (V_amp, V_diel) space and computes gate g_amp = exp(-eta * max(0, D_amp - tau_clean)).
        Under clean / controlled cohorts, g_amp ~ 1 (high clean accuracy); under +/-20% FFT
        or swelling shifts, g_amp -> 0 (preserving invariant resilience).
    """
    def __init__(self, gamma_grid=(0.25, 0.5, 1.0, 2.0), C_grid=(2.0, 10.0, 30.0), eta=2.0, seed=42):
        self.gamma_grid = gamma_grid
        self.C_grid = C_grid
        self.eta = eta
        self.seed = seed

    def _prep_view_matrices(self, views_tr, g_tr=None, apply_r=True):
        scalers, weights, X_tr_norm = {}, {}, {}
        for vk, X in views_tr.items():
            sc = StandardScaler().fit(X)
            Xs = sc.transform(X)
            p = Xs.shape[1]
            if apply_r and g_tr is not None and len(np.unique(g_tr)) < len(g_tr) and p > 15:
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

    def fit(self, views_tr, y_tr, g_tr=None, inner_splits=None, candidate_weights=None):
        self.view_names = sorted(views_tr.keys())
        self.classes_ = np.unique(y_tr)
        if candidate_weights is None:
            if "V_td" in views_tr:
                candidate_weights = [
                    {"V_inv": 0.45, "V_diel": 0.20, "V_amp": 0.25, "V_td": 0.10},
                    {"V_inv": 0.25, "V_diel": 0.30, "V_amp": 0.35, "V_td": 0.10},
                    {"V_inv": 0.60, "V_diel": 0.15, "V_amp": 0.15, "V_td": 0.10},
                    {"V_inv": 0.35, "V_diel": 0.25, "V_amp": 0.20, "V_td": 0.20},
                    {"V_inv": 0.80, "V_diel": 0.05, "V_amp": 0.05, "V_td": 0.10},
                ]
            elif "V_diel" in views_tr:
                candidate_weights = [
                    {"V_inv": 0.50, "V_diel": 0.25, "V_amp": 0.25},
                    {"V_inv": 0.25, "V_diel": 0.35, "V_amp": 0.40},
                    {"V_inv": 0.15, "V_diel": 0.25, "V_amp": 0.60},
                    {"V_inv": 0.70, "V_diel": 0.15, "V_amp": 0.15},
                    {"V_inv": 0.85, "V_diel": 0.10, "V_amp": 0.05},
                ]
            else:
                candidate_weights = [
                    {"V_inv": 0.70, "V_amp": 0.30},
                    {"V_inv": 0.40, "V_amp": 0.60},
                    {"V_inv": 0.85, "V_amp": 0.15},
                    {"V_inv": 0.50, "V_amp": 0.50},
                ]

        # Inner CV tuning over multi-kernel weights (w, gamma, C) and invariant-only C
        best_cfg = (candidate_weights[0], 1.0, 10.0)
        best_inv_C = 10.0
        if inner_splits is not None and len(inner_splits) >= 2:
            inner_cache = []
            d_clean_vals = []
            for itr, iva in inner_splits:
                v_itr = {k: v[itr] for k, v in views_tr.items()}
                v_iva = {k: v[iva] for k, v in views_tr.items()}
                sc_i, w_i, Xtr_n = self._prep_view_matrices(v_itr, g_tr=g_tr[itr] if g_tr is not None else None)
                Xva_n = self._transform_views(v_iva, sc_i, w_i)
                D_tr = {k: euclidean_distances(Xtr_n[k], Xtr_n[k], squared=True) for k in self.view_names}
                D_va = {k: euclidean_distances(Xva_n[k], Xtr_n[k], squared=True) for k in self.view_names}
                inner_cache.append((itr, iva, D_tr, D_va))

                # Measure clean inner-fold shift D_amp on amplitude-sensitive views
                amp_keys = [k for k in ("V_amp", "V_diel") if k in v_itr]
                d_val = np.mean([np.mean((sc_i[k].transform(v_iva[k]).mean(axis=0)) ** 2) for k in amp_keys]) if amp_keys else 0.0
                d_clean_vals.append(float(d_val))
            self.tau_clean = float(max(0.25, np.max(d_clean_vals) * 1.5))

            best_acc = -1.0
            for cw in candidate_weights:
                for gam in self.gamma_grid:
                    for C in self.C_grid:
                        oof_i = np.empty_like(y_tr)
                        for itr, iva, D_tr, D_va in inner_cache:
                            Ktr = np.exp(-gam * sum(cw[k] * D_tr[k] for k in self.view_names))
                            Kva = np.exp(-gam * sum(cw[k] * D_va[k] for k in self.view_names))
                            oof_i[iva] = SVC(kernel="precomputed", C=C, random_state=self.seed).fit(Ktr, y_tr[itr]).predict(Kva)
                        acc = accuracy_score(y_tr, oof_i)
                        if acc > best_acc:
                            best_acc = acc
                            best_cfg = (cw, gam, C)

            best_inv_acc = -1.0
            for C in self.C_grid:
                oof_inv = np.empty_like(y_tr)
                for itr, iva, D_tr, D_va in inner_cache:
                    Ktr = np.exp(-1.0 * D_tr["V_inv"])
                    Kva = np.exp(-1.0 * D_va["V_inv"])
                    oof_inv[iva] = SVC(kernel="precomputed", C=C, random_state=self.seed).fit(Ktr, y_tr[itr]).predict(Kva)
                acc = accuracy_score(y_tr, oof_inv)
                if acc > best_inv_acc:
                    best_inv_acc = acc
                    best_inv_C = C
        else:
            self.tau_clean = 0.25

        self.best_cfg = best_cfg
        cw, gam, C = best_cfg
        self.scalers, self.weights, self.X_tr_norm = self._prep_view_matrices(views_tr, g_tr=g_tr)
        self.D_tr_views = {k: euclidean_distances(self.X_tr_norm[k], self.X_tr_norm[k], squared=True) for k in self.view_names}

        # 1. Full Multi-Kernel SVM
        K_tr_full = np.exp(-gam * sum(cw[k] * self.D_tr_views[k] for k in self.view_names))
        self.clf_mk_svm = SVC(kernel="precomputed", C=C, probability=True, random_state=self.seed).fit(K_tr_full, y_tr)

        # 2. Concatenated weighted physical representation for Shrinkage-LDA + ET + LR
        # When p > n_tr, project onto exact training-fold orthonormal SVD basis (0.999 variance, max 256 dims)
        # so Shrinkage-LDA runs in milliseconds instead of O(p^3) on p=7,534
        X_full_tr = np.hstack([np.sqrt(cw[k]) * self.X_tr_norm[k] for k in self.view_names])
        n_svd = min(256, X_full_tr.shape[0] - 2, X_full_tr.shape[1])
        self.pca_full_lda = PCA(n_components=n_svd, random_state=self.seed).fit(X_full_tr) if X_full_tr.shape[1] > 300 else None
        X_lda_in = self.pca_full_lda.transform(X_full_tr) if self.pca_full_lda is not None else X_full_tr
        self.lda_full = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(X_lda_in, y_tr)
        self.z_sc_full = StandardScaler().fit(self.lda_full.transform(X_lda_in))
        self.clf_lda_svm = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=self.seed).fit(
            np.hstack([X_full_tr, 0.5 * self.z_sc_full.transform(self.lda_full.transform(X_lda_in))]), y_tr
        )
        self.clf_et = ExtraTreesClassifier(n_estimators=300, random_state=self.seed, n_jobs=1).fit(X_full_tr, y_tr)
        self.clf_lr = LogisticRegression(max_iter=1000, C=2.0, random_state=self.seed).fit(X_full_tr, y_tr)

        # 3. Amplitude-Free Strictly Invariant Expert (for Theorem 1 gate fallback under shift)
        inv_keys = [k for k in ("V_inv", "V_td") if k in views_tr]
        X_inv_tr = np.hstack([self.X_tr_norm[k] for k in inv_keys])
        self.clf_inv_svm = SVC(kernel="rbf", C=best_inv_C, gamma="scale", probability=True, random_state=self.seed).fit(X_inv_tr, y_tr)
        n_svd_inv = min(256, X_inv_tr.shape[0] - 2, X_inv_tr.shape[1])
        self.pca_inv_lda = PCA(n_components=n_svd_inv, random_state=self.seed).fit(X_inv_tr) if X_inv_tr.shape[1] > 300 else None
        X_inv_lda_in = self.pca_inv_lda.transform(X_inv_tr) if self.pca_inv_lda is not None else X_inv_tr
        self.lda_inv = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(X_inv_lda_in, y_tr)
        self.z_sc_inv = StandardScaler().fit(self.lda_inv.transform(X_inv_lda_in))
        self.clf_inv_lda = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=self.seed).fit(
            np.hstack([X_inv_tr, self.z_sc_inv.transform(self.lda_inv.transform(X_inv_lda_in))]), y_tr
        )
        self.inv_keys = inv_keys
        return self

    def predict_with_gate(self, views_te, force_gate=None):
        cw, gam, C = self.best_cfg
        X_te_norm = self._transform_views(views_te, self.scalers, self.weights)

        # Compute Theorem-1 shift energy D_amp on unlabeled standardized amplitude-sensitive views
        amp_keys = [k for k in ("V_amp", "V_diel") if k in views_te]
        if amp_keys:
            d_amp = float(np.mean([np.mean((self.scalers[k].transform(views_te[k]).mean(axis=0)) ** 2) for k in amp_keys]))
        else:
            d_amp = 0.0
        g_amp = float(np.exp(-self.eta * max(0.0, d_amp - self.tau_clean))) if force_gate is None else float(force_gate)

        # Full MK-SVM + Ensemble probabilities
        D_te = {k: euclidean_distances(X_te_norm[k], self.X_tr_norm[k], squared=True) for k in self.view_names}
        K_te_full = np.exp(-gam * sum(cw[k] * D_te[k] for k in self.view_names))
        p_mk = self.clf_mk_svm.predict_proba(K_te_full)

        X_full_te = np.hstack([np.sqrt(cw[k]) * X_te_norm[k] for k in self.view_names])
        X_lda_te = self.pca_full_lda.transform(X_full_te) if self.pca_full_lda is not None else X_full_te
        p_lda = self.clf_lda_svm.predict_proba(np.hstack([X_full_te, 0.5 * self.z_sc_full.transform(self.lda_full.transform(X_lda_te))]))
        p_et = self.clf_et.predict_proba(X_full_te)
        p_lr = self.clf_lr.predict_proba(X_full_te)
        p_full_ens = 0.35 * p_mk + 0.30 * p_lda + 0.25 * p_et + 0.10 * p_lr

        # Amplitude-Free Invariant Expert probabilities
        X_inv_te = np.hstack([X_te_norm[k] for k in self.inv_keys])
        X_inv_lda_te = self.pca_inv_lda.transform(X_inv_te) if self.pca_inv_lda is not None else X_inv_te
        p_inv = 0.5 * self.clf_inv_svm.predict_proba(X_inv_te) + 0.5 * self.clf_inv_lda.predict_proba(
            np.hstack([X_inv_te, self.z_sc_inv.transform(self.lda_inv.transform(X_inv_lda_te))])
        )

        # Convex Gated Deployment Fusion
        p_deploy = g_amp * p_full_ens + (1.0 - g_amp) * p_inv
        return {
            "preds_mk": self.classes_[np.argmax(p_mk, axis=1)],
            "preds_full_ens": self.classes_[np.argmax(p_full_ens, axis=1)],
            "preds_inv": self.classes_[np.argmax(p_inv, axis=1)],
            "preds_gated": self.classes_[np.argmax(p_deploy, axis=1)],
            "probs_full_ens": p_full_ens,
            "probs_gated": p_deploy,
            "probs_inv": p_inv,
            "d_amp": round(d_amp, 4),
            "g_amp": round(g_amp, 4),
        }


# ==============================================================================
# 3. Module 2: OOD-Gated James-Stein Optimal-Shrinkage TTA (OS-TTA)
# ==============================================================================
def eval_james_stein_tta(X_tr, y_tr, g_tr, X_te, clf_fn_fit_pred, tta_gamma_mode="js", q_gate_thresh=None):
    """
    Evaluate Frozen vs Naive Full TTA (gamma=1) vs James-Stein Optimal-Shrinkage TTA (Theorem 2).
    """
    sc = StandardScaler().fit(X_tr)
    X_tr_s = sc.transform(X_tr)
    X_te_s = sc.transform(X_te)
    n_p = X_tr_s.shape[1]

    # PCA 95% residual OOD gate calibrated strictly on X_tr_s
    pca = PCA(n_components=min(0.95, min(X_tr_s.shape[0] - 2, n_p - 1)), random_state=SEED).fit(X_tr_s)
    Q_tr = np.sum((X_tr_s - pca.inverse_transform(pca.transform(X_tr_s))) ** 2, axis=1)
    q95_tr = max(float(np.quantile(Q_tr, 0.95)), 1e-12)
    Q_te_med = float(np.median(np.sum((X_te_s - pca.inverse_transform(pca.transform(X_te_s))) ** 2, axis=1) / q95_tr))

    # James-Stein positive-part shrinkage factor in standardized feature space
    delta_mu = X_te_s.mean(axis=0, keepdims=True)
    sq_norm = float(np.sum(delta_mu ** 2))
    n_eff = max(1, len(X_te_s))
    gamma_js = max(0.0, 1.0 - (float(n_p) / n_eff) / (sq_norm + 1e-12))

    if tta_gamma_mode == "frozen":
        gamma = 0.0
    elif tta_gamma_mode == "full":
        gamma = 1.0
    elif tta_gamma_mode == "js":
        gamma = gamma_js
    elif tta_gamma_mode == "ood_gated_js":
        thresh = q_gate_thresh if q_gate_thresh is not None else 2.5
        gamma = gamma_js if Q_te_med <= thresh else 0.0
    else:
        gamma = 0.0

    X_te_adapt = X_te_s - gamma * delta_mu
    preds = clf_fn_fit_pred(X_tr_s, y_tr, g_tr, X_te_adapt)
    return preds, gamma, Q_te_med


# ==============================================================================
# 4. Module 3: Group-CV+ / Group-Jackknife+ Conformal Prediction
# ==============================================================================
def run_group_cv_plus(X_all, y_all, groups_all, fit_predict_proba_fn, n_outer=5, alpha=0.10, seed=42):
    """
    Compare Naive Scan Split-Conformal vs Group Split-Conformal vs Barber et al. (2021) Group-CV+.
    Strictly respects group boundaries in every fold.
    """
    classes = np.unique(y_all)
    cls_to_i = {c: i for i, c in enumerate(classes)}
    outer_sp = list(StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=seed).split(X_all, y_all, groups_all))

    naive_covs, grp_split_covs, gcv_plus_covs = [], [], []
    naive_sizes, grp_split_sizes, gcv_plus_sizes = [], [], []

    for fi, (tr, te) in enumerate(outer_sp):
        assert len(set(groups_all[tr]) & set(groups_all[te])) == 0
        X_tr, y_tr, g_tr = X_all[tr], y_all[tr], groups_all[tr]
        X_te, y_te, g_te = X_all[te], y_all[te], groups_all[te]
        n_g_tr = len(np.unique(g_tr))

        # Split-Conformal baseline (disjoint inner split)
        n_split_cal = max(2, min(4, len(np.unique(y_tr))))
        sp_in = list(StratifiedGroupKFold(n_splits=n_split_cal, shuffle=True, random_state=seed + fi).split(X_tr, y_tr, g_tr))
        ptr, pcal = sp_in[0]
        pcal_pr, pte_pr = fit_predict_proba_fn(X_tr[ptr], y_tr[ptr], g_tr[ptr], X_tr[pcal], X_te, classes)

        # Naive scan quantile
        s_scan = np.array([1.0 - pcal_pr[r, cls_to_i[y_tr[pcal][r]]] for r in range(len(pcal))])
        q_scan = float(np.quantile(s_scan, min(1.0, np.ceil((len(s_scan) + 1) * (1 - alpha)) / len(s_scan)), method="higher"))

        # Group split quantile
        ug_cal = np.unique(g_tr[pcal])
        s_grp_sp = np.array([1.0 - pcal_pr[g_tr[pcal] == g].mean(axis=0)[cls_to_i[y_tr[pcal][g_tr[pcal] == g][0]]] for g in ug_cal])
        q_grp_sp = float(np.quantile(s_grp_sp, min(1.0, np.ceil((len(s_grp_sp) + 1) * (1 - alpha)) / len(s_grp_sp)), method="higher"))

        # Group-CV+ (Leave-One-Group-Out inside X_tr if <=20 groups, else 6-fold group CV)
        if n_g_tr <= 18:
            cvp_splits = list(LeaveOneGroupOut().split(X_tr, y_tr, g_tr))
        else:
            cvp_splits = list(StratifiedGroupKFold(n_splits=min(6, n_g_tr), shuffle=True, random_state=seed + 10 + fi).split(X_tr, y_tr, g_tr))

        # Store out-of-group calibration residual R_g and test-group probability matrix per subfold k(g)
        ug_te = np.unique(g_te)
        te_idx_by_g = [np.where(g_te == g)[0] for g in ug_te]
        R_list = []
        P_te_by_fold_and_g = {gi: [] for gi in range(len(ug_te))}

        for itr_c, iva_c in cvp_splits:
            p_va_c, p_te_c = fit_predict_proba_fn(X_tr[itr_c], y_tr[itr_c], g_tr[itr_c], X_tr[iva_c], X_te, classes)
            # Group means on test groups under model k
            p_te_gmeans = np.array([p_te_c[idxs].mean(axis=0) for idxs in te_idx_by_g])  # (n_te_g, K)
            for g in np.unique(g_tr[iva_c]):
                m = g_tr[iva_c] == g
                pm = p_va_c[m].mean(axis=0)
                yt = y_tr[iva_c][m][0]
                R_g = 1.0 - pm[cls_to_i[yt]]
                R_list.append(R_g)
                for gi in range(len(ug_te)):
                    P_te_by_fold_and_g[gi].append(p_te_gmeans[gi])

        R_arr = np.asarray(R_list)  # length G
        G = len(R_arr)
        crit = (1.0 - alpha) * (G + 1.0)

        for gi, g in enumerate(ug_te):
            idxs = te_idx_by_g[gi]
            yt = y_te[idxs[0]]
            pm_te = pte_pr[idxs].mean(axis=0)

            # 1) Naive scan q applied to scans
            for r in idxs:
                cset_s = [c for c, j in cls_to_i.items() if (1.0 - pte_pr[r, j]) <= q_scan] or [classes[int(np.argmax(pte_pr[r]))]]
                naive_covs.append(y_te[r] in cset_s)
                naive_sizes.append(len(cset_s))

            # 2) Group Split-Conformal
            cset_g = [c for c, j in cls_to_i.items() if (1.0 - pm_te[j]) <= q_grp_sp] or [classes[int(np.argmax(pm_te))]]
            grp_split_covs.append(yt in cset_g)
            grp_split_sizes.append(len(cset_g))

            # 3) Group-CV+ (Barber et al. 2021)
            P_mat = np.asarray(P_te_by_fold_and_g[gi])  # (G, K)
            cset_plus = []
            for j, c in enumerate(classes):
                S_new_y = 1.0 - P_mat[:, j]
                violations = float(np.sum(S_new_y > R_arr))
                if violations < crit:
                    cset_plus.append(c)
            if not cset_plus:
                cset_plus = [classes[int(np.argmax(P_mat.mean(axis=0)))]]
            gcv_plus_covs.append(yt in cset_plus)
            gcv_plus_sizes.append(len(cset_plus))

    return {
        "naive_scan_cov_pct": round(float(np.mean(naive_covs) * 100), 2),
        "naive_scan_size": round(float(np.mean(naive_sizes)), 2),
        "group_split_cov_pct": round(float(np.mean(grp_split_covs) * 100), 2),
        "group_split_size": round(float(np.mean(grp_split_sizes)), 2),
        "group_cv_plus_cov_pct": round(float(np.mean(gcv_plus_covs) * 100), 2),
        "group_cv_plus_size": round(float(np.mean(gcv_plus_sizes)), 2),
    }


# ==============================================================================
# 5. Module 4: Mathematical Bayes Error Bound & Fisher SNR Ceiling Proof
# ==============================================================================
def compute_bayes_bounds(X_feat, y, groups):
    """
    Compute rigorous group-disjoint information-theoretic bounds:
      - Group-disjoint 1-NN asymptotic Bayes bound (Cover & Hart 1967):
          acc_Bayes <= 1 - [(K-1)/K * (1 - sqrt(1 - K/(K-1) * min(e_1NN, (K-1)/K)))]
      - Regularized Bhattacharyya pairwise overlap bound on group centroids
      - Shrinkage Fisher SNR ratio tr(Sw^-1 Sb)
    """
    classes = np.unique(y)
    K = len(classes)

    # Aggregate into group centroids first (zero within-group sample duplication)
    ug = np.unique(groups)
    X_grp = np.vstack([X_feat[groups == g].mean(axis=0) for g in ug])
    y_grp = np.array([y[groups == g][0] for g in ug])

    # Out-of-group 1-NN at scan level (excluding own group) and at group centroid level (LOO)
    sc_full = StandardScaler().fit(X_feat)
    Xs = sc_full.transform(X_feat)
    D_scan = euclidean_distances(Xs, Xs, squared=True)
    nn_errs_scan = []
    for i in range(len(y)):
        m_other = groups != groups[i]
        d_i = D_scan[i].copy()
        d_i[~m_other] = np.inf
        j_nn = int(np.argmin(d_i))
        nn_errs_scan.append(y[j_nn] != y[i])
    eps_1nn_scan = float(np.mean(nn_errs_scan))

    # Group centroid LOO 1-NN in standardized + top-PCA metric space
    sc_g = StandardScaler().fit(X_grp)
    Xg_s = sc_g.transform(X_grp)
    pca_b = PCA(n_components=min(0.95, Xg_s.shape[0] - 2), random_state=SEED).fit_transform(Xg_s)
    D_g = euclidean_distances(pca_b, pca_b, squared=True)
    np.fill_diagonal(D_g, np.inf)
    j_g_nn = np.argmin(D_g, axis=1)
    eps_1nn_grp = float(np.mean(y_grp[j_g_nn] != y_grp))

    def cover_hart_ceiling(eps_1nn):
        cap = (K - 1.0) / K
        e_clip = min(float(eps_1nn), cap - 1e-9)
        eps_bayes_low = cap * (1.0 - np.sqrt(max(0.0, 1.0 - (K / (K - 1.0)) * e_clip)))
        return round((1.0 - eps_bayes_low) * 100.0, 2), round((1.0 - eps_1nn) * 100.0, 2)

    scan_ceiling, scan_1nn = cover_hart_ceiling(eps_1nn_scan)
    grp_ceiling, grp_1nn = cover_hart_ceiling(eps_1nn_grp)

    # Regularized Bhattacharyya pairwise upper error bound on group-level Shrinkage-LDA space
    lda_b = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Xg_s, y_grp)
    Z_g = StandardScaler().fit_transform(lda_b.transform(Xg_s))
    min_bhat_dist = np.inf
    hardest_pair = None
    for a_i in range(K):
        for b_i in range(a_i + 1, K):
            Za = Z_g[y_grp == classes[a_i]]
            Zb = Z_g[y_grp == classes[b_i]]
            ma, mb = Za.mean(axis=0), Zb.mean(axis=0)
            Sa = _cov(Za, shrinkage="auto") + 1e-4 * np.eye(Z_g.shape[1])
            Sb = _cov(Zb, shrinkage="auto") + 1e-4 * np.eye(Z_g.shape[1])
            Sp = 0.5 * (Sa + Sb)
            dm = ma - mb
            term1 = 0.125 * float(dm @ np.linalg.pinv(Sp) @ dm)
            _, ldp = np.linalg.slogdet(Sp)
            _, lda_d = np.linalg.slogdet(Sa)
            _, ldb_d = np.linalg.slogdet(Sb)
            term2 = 0.5 * (ldp - 0.5 * (lda_d + ldb_d))
            B_ab = max(0.0, term1 + term2)
            if B_ab < min_bhat_dist:
                min_bhat_dist = B_ab
                hardest_pair = f"{classes[a_i]} vs {classes[b_i]}"

    bhat_pair_err_upper = float(0.5 * np.exp(-min_bhat_dist))
    # Fisher trace SNR on group centroids
    mu_tot = Z_g.mean(axis=0)
    Sw = np.zeros((Z_g.shape[1], Z_g.shape[1]))
    Sb = np.zeros((Z_g.shape[1], Z_g.shape[1]))
    for c in classes:
        Zc = Z_g[y_grp == c]
        mc = Zc.mean(axis=0)
        Sw += (Zc - mc).T @ (Zc - mc)
        dm = (mc - mu_tot)[:, None]
        Sb += len(Zc) * (dm @ dm.T)
    Sw /= len(Z_g)
    Sb /= len(Z_g)
    fisher_snr = float(np.trace(np.linalg.pinv(Sw + 1e-4 * np.eye(Z_g.shape[1])) @ Sb))

    return {
        "n_groups": int(len(ug)),
        "n_classes": int(K),
        "scan_1nn_acc_pct": scan_1nn,
        "scan_cover_hart_bayes_ceiling_pct": scan_ceiling,
        "group_1nn_acc_pct": grp_1nn,
        "group_cover_hart_bayes_ceiling_pct": grp_ceiling,
        "min_bhattacharyya_dist": round(float(min_bhat_dist), 3),
        "hardest_class_pair": hardest_pair,
        "pairwise_bhat_error_upper_pct": round(bhat_pair_err_upper * 100.0, 2),
        "fisher_snr_trace": round(fisher_snr, 3),
    }


# ==============================================================================
# Cohort Loaders
# ==============================================================================
def load_inhouse_with_td():
    raw_td = np.load(RAW_TD_CACHE_PATH, allow_pickle=True)
    cohorts = {}
    for spec in INHOUSE_SPECS:
        dk = spec["key"]
        ra = raw_td[f"{dk}__ra_q"]
        rr = raw_td[f"{dk}__rr_q"]
        y = raw_td[f"{dk}__y_q"]
        g = raw_td[f"{dk}__g_q"]
        freq = raw_td[f"{dk}__freq"]
        dt_p = raw_td[f"{dk}__dt_p_q"]
        t_ps = raw_td[f"{dk}__t_ps"]
        E_ref = raw_td[f"{dk}__E_ref_q"]
        E_sam = raw_td[f"{dk}__E_sam_q"]

        td_feats = np.zeros((len(y), 10), dtype=np.float64)
        # Group by unique reference traces or compute vectorized per scan
        # Note E_ref_q has per-scan aligned reference; extract cleanly
        for i in range(len(y)):
            td_feats[i] = extract_td_waveform_descriptors(t_ps, E_ref[i], E_sam[i:i+1])[0]

        views = build_multiview_bank(ra, rr, freq, td_feats=td_feats, sg_w=19)
        cohorts[dk] = {
            "ra": ra, "rr": rr, "y": y, "g": g, "freq": freq,
            "dt_p": dt_p, "t_ps": t_ps, "E_ref": E_ref, "E_sam": E_sam,
            "td_feats": td_feats, "views": views,
        }
    return cohorts


def load_rdg_stones():
    ra_l, rr_l, y_l, st_l = [], [], [], []
    freq_out = None
    for tdir in sorted([d for d in RDG_DIR.iterdir() if d.is_dir() and d.name.startswith("Type_")]):
        for sdir in sorted([s for s in tdir.iterdir() if s.is_dir()]):
            for csvf in sorted(sdir.rglob("*.csv")):
                df = pd.read_csv(csvf)
                if freq_out is None:
                    freq_out = np.asarray(ast.literal_eval(df["frequency_THz"].iloc[0]), dtype=np.float64)
                n_arr = np.asarray([ast.literal_eval(v) for v in df["refractive_index"]], dtype=np.float64)
                a_arr = np.asarray([ast.literal_eval(v) for v in df["absorption_coefficient"]], dtype=np.float64)
                ok = np.all(np.isfinite(n_arr), axis=1) & np.all(np.isfinite(a_arr), axis=1)
                ra_l.append(a_arr[ok])
                rr_l.append(n_arr[ok])
                y_l.extend([tdir.name] * int(np.sum(ok)))
                st_l.extend([sdir.name] * int(np.sum(ok)))
    ra, rr, y, g = np.vstack(ra_l), np.vstack(rr_l), np.array(y_l), np.array(st_l)
    views = build_multiview_bank(ra, rr, freq_out, td_feats=None, sg_w=5)
    return {"ra": ra, "rr": rr, "y": y, "g": g, "freq": freq_out, "views": views}


def load_luo2026():
    idx_df = pd.read_csv(LUO_DIR / "data" / "index.csv")
    npz = np.load(LUO_DIR / "data" / "mountings_logT.npz", allow_pickle=True)
    logT = npz["logT_spectra"].astype(np.float64)
    scan_folder = npz["scan_folder"].astype(str)
    freq = npz["freq"].astype(np.float64)
    fmap = idx_df.set_index("folder").to_dict(orient="index")
    pellet = np.array([fmap[f]["pellet"] for f in scan_folder])
    species = np.array(["".join(ch for ch in p if not ch.isdigit()) for p in pellet])
    state = np.array([fmap[f]["state"] for f in scan_folder])

    # Amplitude-only view bank: V_inv (SNV + SG0/1/2 + EMSC residual), V_amp (raw logT + band means)
    sg1 = savgol_filter(logT, window_length=15, polyorder=2, deriv=1, axis=1)
    sg2 = savgol_filter(logT, window_length=19, polyorder=2, deriv=2, axis=1)
    fn = freq / np.max(freq)
    B = np.vstack([np.ones_like(fn), fn, fn ** 2, fn ** 4]).T
    emsc_res = logT - (logT @ np.linalg.pinv(B).T) @ B.T
    v_inv = np.hstack([snv_rows(logT), snv_rows(sg1), snv_rows(sg2), snv_rows(emsc_res)])
    q = max(1, logT.shape[1] // 4)
    v_amp = np.hstack([logT, logT[:, :q].mean(axis=1, keepdims=True), logT[:, 3*q:].mean(axis=1, keepdims=True)])
    return {"views": {"V_inv": v_inv, "V_amp": v_amp}, "y": species, "g": scan_folder, "state": state, "freq": freq}


def load_mendeley2026():
    # Reconstruct full 172-scan corpus with exact official 6-fold test partition IDs
    ra_l, rr_l, y_l, tid_l, fold_id_l = [], [], [], [], []
    for fidx in range(1, 7):
        n_te = pd.read_csv(GINSENG_2026_DIR / "Scheme_1" / f"data_test_{fidx}.csv").values.T.astype(float)
        a_te = pd.read_csv(GINSENG_2026_DIR / "Scheme_2" / f"data_test_{fidx}.csv").values.T.astype(float)
        lte = pd.read_csv(GINSENG_2026_DIR / "Scheme_1" / f"label_test_{fidx}.csv", header=None)
        ra_l.append(a_te)
        rr_l.append(n_te)
        tid_l.append(lte.iloc[0].values.astype(str))
        y_l.append(lte.iloc[1].values.astype(int))
        fold_id_l.extend([fidx] * len(a_te))
    ra = np.vstack(ra_l)
    rr = np.vstack(rr_l)
    y = np.concatenate(y_l)
    tid = np.concatenate(tid_l)
    fold_id = np.array(fold_id_l)
    freq = np.linspace(0.25, 1.50, ra.shape[1])
    views = build_multiview_bank(ra, rr, freq, td_feats=None, sg_w=5)
    return {"ra": ra, "rr": rr, "y": y, "g": tid, "fold_id": fold_id, "freq": freq, "views": views}


# ==============================================================================
# Workers
# ==============================================================================
def _inhouse_seed_worker(dk, views, y, g, sd):
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(views["V_inv"], y, g))
    oof_mk = np.empty_like(y)
    oof_ens = np.empty_like(y)
    oof_gat = np.empty_like(y)
    oof_inv = np.empty_like(y)
    d_amps, g_amps = [], []

    for fi, (tr, te) in enumerate(splits, 1):
        assert len(set(g[tr]) & set(g[te])) == 0
        v_tr = {k: v[tr] for k, v in views.items()}
        v_te = {k: v[te] for k, v in views.items()}
        in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=sd + fi).split(v_tr["V_inv"], y[tr], g[tr]))
        sys_mk = ShiftAwareMultiKernelSystem(seed=sd).fit(v_tr, y[tr], g_tr=g[tr], inner_splits=in_sp)
        out_p = sys_mk.predict_with_gate(v_te)
        oof_mk[te] = out_p["preds_mk"]
        oof_ens[te] = out_p["preds_full_ens"]
        oof_gat[te] = out_p["preds_gated"]
        oof_inv[te] = out_p["preds_inv"]
        d_amps.append(out_p["d_amp"])
        g_amps.append(out_p["g_amp"])

    out = {"d_amp_mean": round(float(np.mean(d_amps)), 4), "g_amp_mean": round(float(np.mean(g_amps)), 4)}
    for nm, oof in [("SA_MKF_SVM", oof_mk), ("SA_MKF_Ensemble", oof_ens), ("SA_MKF_Gated", oof_gat), ("Inv_Only", oof_inv)]:
        s_acc = round(float(accuracy_score(y, oof) * 100.0), 2)
        p_acc, pc, ptot, _ = compute_pellet_vote(y, oof, g)
        out[nm] = {"scan": s_acc, "pellet": round(p_acc, 2), "ratio": f"{pc}/{ptot}"}
    return dk, sd, out


# ==============================================================================
# Main Pipeline
# ==============================================================================
def main():
    t0 = time.time()
    print("=" * 88)
    print(f"  V3 MATH BREAKTHROUGH & OPTIMIZATION ENGINE (16-Core, n_jobs={N_JOBS})")
    print("=" * 88)

    inhouse = load_inhouse_with_td()
    rdg = load_rdg_stones()
    luo = load_luo2026()
    m26 = load_mendeley2026()

    results = {
        "module1_inhouse_3seed": {},
        "module1_inhouse_fft_20pct_gate": {},
        "module1_rdg_loso": {},
        "module1_luo2026_state_shift": {},
        "module1_mendeley2026": {},
        "module2_os_tta": {},
        "module3_group_cv_plus_conformal": {},
        "module4_mathematical_bayes_bounds": {},
    }

    # --------------------------------------------------------------------------
    # MODULE 1: SA-MKF Clean Benchmarks (3-Seed In-House + Public Cohorts)
    # --------------------------------------------------------------------------
    print("\n[MODULE 1] Shift-Aware Multi-Kernel Fusion (SA-MKF) Across All 6 Pure Cohorts...")
    jobs = [(dk, inhouse[dk]["views"], inhouse[dk]["y"], inhouse[dk]["g"], sd) for dk in inhouse for sd in SEEDS_3]
    ih_res = Parallel(n_jobs=min(len(jobs), N_JOBS), prefer="processes")(delayed(_inhouse_seed_worker)(*j) for j in jobs)

    by_dk = {}
    for dk, sd, out in ih_res:
        by_dk.setdefault(dk, {})[sd] = out

    for dk in inhouse:
        summary_dk = {"per_seed": by_dk[dk]}
        for mnm in ("SA_MKF_SVM", "SA_MKF_Ensemble", "SA_MKF_Gated", "Inv_Only"):
            scans = [by_dk[dk][s][mnm]["scan"] for s in SEEDS_3]
            pels = [by_dk[dk][s][mnm]["pellet"] for s in SEEDS_3]
            summary_dk[mnm] = {
                "scan_mean": round(float(np.mean(scans)), 2),
                "scan_sd": round(float(np.std(scans)), 2),
                "pellet_mean": round(float(np.mean(pels)), 2),
                "pellet_sd": round(float(np.std(pels)), 2),
            }
        summary_dk["clean_gate_mean"] = round(float(np.mean([by_dk[dk][s]["g_amp_mean"] for s in SEEDS_3])), 4)
        results["module1_inhouse_3seed"][dk] = summary_dk
        print(
            f"  [In-House 3-Seed {dk:22s}] SA-MKF-Ens={summary_dk['SA_MKF_Ensemble']['scan_mean']:.2f}±{summary_dk['SA_MKF_Ensemble']['scan_sd']:.2f}% "
            f"(Pellet={summary_dk['SA_MKF_Ensemble']['pellet_mean']:.2f}±{summary_dk['SA_MKF_Ensemble']['pellet_sd']:.2f}%) | "
            f"Gated={summary_dk['SA_MKF_Gated']['scan_mean']:.2f}% (Pel={summary_dk['SA_MKF_Gated']['pellet_mean']:.2f}%, gate={summary_dk['clean_gate_mean']:.3f})"
        )
    results["module1_inhouse_3seed"]["cross_matrix_avg"] = {
        mnm: {
            "scan_mean": round(float(np.mean([results["module1_inhouse_3seed"][dk][mnm]["scan_mean"] for dk in inhouse])), 2),
            "pellet_mean": round(float(np.mean([results["module1_inhouse_3seed"][dk][mnm]["pellet_mean"] for dk in inhouse])), 2),
        }
        for mnm in ("SA_MKF_SVM", "SA_MKF_Ensemble", "SA_MKF_Gated", "Inv_Only")
    }
    print("  [In-House Cross-Matrix Avg] SA-MKF-Gated:", results["module1_inhouse_3seed"]["cross_matrix_avg"]["SA_MKF_Gated"])

    # In-House +/-20% Raw-TD FFT Re-inversion Verification of Theorem-1 Shift-Aware Gate
    print("\n  [Verification] +/-20% Raw-TD FFT Re-Inversion (d_in = 1.20, 1.50, 1.80 mm)...")
    fft_res = {}
    for dk in inhouse:
        cd = inhouse[dk]
        sp5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(cd["views"]["V_inv"], cd["y"], cd["g"]))
        # Invert test sets once at d_in = 1.20, 1.50, 1.80 mm
        fft_res[dk] = {}
        d_models = []
        for fi, (tr, te) in enumerate(sp5, 1):
            v_tr = {k: v[tr] for k, v in cd["views"].items()}
            in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED + fi).split(v_tr["V_inv"], cd["y"][tr], cd["g"][tr]))
            sys_mk = ShiftAwareMultiKernelSystem(seed=SEED).fit(v_tr, cd["y"][tr], g_tr=cd["g"][tr], inner_splits=in_sp)
            d_models.append((te, sys_mk))

        for d_mm in (1.20, 1.50, 1.80):
            ra_all_re, rr_all_re = invert_raw_td_batch(cd["t_ps"], cd["E_ref"], cd["E_sam"], cd["freq"], d_mm=d_mm, windowed=False)
            v_all_re = build_multiview_bank(ra_all_re, rr_all_re, cd["freq"], td_feats=cd["td_feats"], sg_w=19)
            oof_ungated, oof_gated = np.empty_like(cd["y"]), np.empty_like(cd["y"])
            ds_amps, gs_amps = [], []
            for te, sys_mk in d_models:
                v_te_re = {k: v[te] for k, v in v_all_re.items()}
                pr = sys_mk.predict_with_gate(v_te_re)
                oof_ungated[te] = pr["preds_full_ens"]
                oof_gated[te] = pr["preds_gated"]
                ds_amps.append(pr["d_amp"])
                gs_amps.append(pr["g_amp"])
            fft_res[dk][f"{d_mm:.2f}mm"] = {
                "ungated_acc": round(float(accuracy_score(cd["y"], oof_ungated) * 100.0), 2),
                "gated_acc": round(float(accuracy_score(cd["y"], oof_gated) * 100.0), 2),
                "d_amp": round(float(np.mean(ds_amps)), 3),
                "g_amp": round(float(np.mean(gs_amps)), 4),
            }
        print(
            f"    FFT {dk:22s}: d=1.20 ungated={fft_res[dk]['1.20mm']['ungated_acc']:.2f}% -> gated={fft_res[dk]['1.20mm']['gated_acc']:.2f}% (g={fft_res[dk]['1.20mm']['g_amp']:.3f}) | "
            f"d=1.80 ungated={fft_res[dk]['1.80mm']['ungated_acc']:.2f}% -> gated={fft_res[dk]['1.80mm']['gated_acc']:.2f}% (g={fft_res[dk]['1.80mm']['g_amp']:.3f})"
        )
    results["module1_inhouse_fft_20pct_gate"] = fft_res

    # RDG Kidney Stones 4-Fold LOSO with SA-MKF
    rdg_sp = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(rdg["ra"], rdg["y"], rdg["g"]))
    oof_rdg_mk, oof_rdg_ens, oof_rdg_gat = np.empty_like(rdg["y"]), np.empty_like(rdg["y"]), np.empty_like(rdg["y"])
    for fi, (tr, te) in enumerate(rdg_sp, 1):
        assert len(set(rdg["g"][tr]) & set(rdg["g"][te])) == 0
        v_tr = {k: v[tr] for k, v in rdg["views"].items()}
        v_te = {k: v[te] for k, v in rdg["views"].items()}
        in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED + fi).split(v_tr["V_inv"], rdg["y"][tr], rdg["g"][tr]))
        sys_rdg = ShiftAwareMultiKernelSystem(seed=SEED).fit(v_tr, rdg["y"][tr], g_tr=rdg["g"][tr], inner_splits=in_sp)
        pr = sys_rdg.predict_with_gate(v_te)
        oof_rdg_mk[te] = pr["preds_mk"]
        oof_rdg_ens[te] = pr["preds_full_ens"]
        oof_rdg_gat[te] = pr["preds_gated"]

    for nm, oof in [("SA_MKF_SVM", oof_rdg_mk), ("SA_MKF_Ensemble", oof_rdg_ens), ("SA_MKF_Gated", oof_rdg_gat)]:
        px_acc = round(float(accuracy_score(rdg["y"], oof) * 100.0), 2)
        st_acc, sc, stot, _ = compute_pellet_vote(rdg["y"], oof, rdg["g"])
        results["module1_rdg_loso"][nm] = {"pixel_acc": px_acc, "stone_acc": round(st_acc, 2), "ratio": f"{sc}/{stot}"}
    print("  [RDG Kidney Stones LOSO] SA-MKF:", results["module1_rdg_loso"])

    # Luo 2026 State Shifts (pre -> pst, pre -> rdry) with SA-MKF
    pre_m = luo["state"] == "pre"
    v_pre = {k: v[pre_m] for k, v in luo["views"].items()}
    in_sp_luo = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(v_pre["V_inv"], luo["y"][pre_m], luo["g"][pre_m]))
    sys_luo = ShiftAwareMultiKernelSystem(seed=SEED).fit(v_pre, luo["y"][pre_m], g_tr=luo["g"][pre_m], inner_splits=in_sp_luo)
    for st_tgt in ("pst", "rdry"):
        tm = luo["state"] == st_tgt
        pr = sys_luo.predict_with_gate({k: v[tm] for k, v in luo["views"].items()})
        m_acc, mc, mtot, _ = compute_pellet_vote(luo["y"][tm], pr["preds_gated"], luo["g"][tm])
        results["module1_luo2026_state_shift"][f"pre_to_{st_tgt}"] = {
            "full_ens_scan": round(float(accuracy_score(luo["y"][tm], pr["preds_full_ens"]) * 100.0), 2),
            "gated_scan": round(float(accuracy_score(luo["y"][tm], pr["preds_gated"]) * 100.0), 2),
            "gated_mount": round(m_acc, 2),
            "d_amp": pr["d_amp"], "g_amp": pr["g_amp"],
        }
    print("  [Luo 2026 State Shift] SA-MKF:", results["module1_luo2026_state_shift"])

    # Mendeley 2026 (Official 6 tablet-disjoint folds) with SA-MKF
    oof_m26_gat = np.empty_like(m26["y"])
    oof_m26_inv = np.empty_like(m26["y"])
    for fidx in range(1, 7):
        tr = m26["fold_id"] != fidx
        te = m26["fold_id"] == fidx
        assert len(set(m26["g"][tr]) & set(m26["g"][te])) == 0
        v_tr = {k: v[tr] for k, v in m26["views"].items()}
        v_te = {k: v[te] for k, v in m26["views"].items()}
        in_sp = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED + fidx).split(v_tr["V_inv"], m26["y"][tr], m26["g"][tr]))
        sys_m26 = ShiftAwareMultiKernelSystem(seed=SEED).fit(v_tr, m26["y"][tr], g_tr=m26["g"][tr], inner_splits=in_sp)
        pr = sys_m26.predict_with_gate(v_te)
        oof_m26_gat[te] = pr["preds_gated"]
        oof_m26_inv[te] = pr["preds_inv"]
    tab_acc_g, tc_g, ttot_g, _ = compute_pellet_vote(m26["y"], oof_m26_gat, m26["g"])
    results["module1_mendeley2026"] = {
        "SA_MKF_Gated_scan": round(float(accuracy_score(m26["y"], oof_m26_gat) * 100.0), 2),
        "SA_MKF_Gated_tablet": round(tab_acc_g, 2),
        "Inv_Only_scan": round(float(accuracy_score(m26["y"], oof_m26_inv) * 100.0), 2),
    }
    print("  [Mendeley 2026 Tablet-Disjoint] SA-MKF:", results["module1_mendeley2026"])

    # --------------------------------------------------------------------------
    # MODULE 2: OOD-Gated James-Stein Optimal-Shrinkage TTA (OS-TTA)
    # --------------------------------------------------------------------------
    print("\n[MODULE 2] OOD-Gated James-Stein Optimal-Shrinkage TTA (OS-TTA)...")
    raw_td = np.load(RAW_TD_CACHE_PATH, allow_pickle=True)
    def lda_svm_fit_pred(X_tr_s, y_tr, g_tr, X_te_adapt):
        st_r = compute_unsupervised_repeatability(X_tr_s, g_tr)
        idx = np.sort(np.argsort(st_r)[::-1][:max(10, int(0.35 * X_tr_s.shape[1]))])
        w = (st_r[idx] / (np.max(st_r[idx]) + 1e-12)) ** 0.5
        Xp_tr, Xp_te = X_tr_s[:, idx] * w, X_te_adapt[:, idx] * w
        n_sv = min(256, Xp_tr.shape[0] - 2, Xp_tr.shape[1])
        pca_l = PCA(n_components=n_sv, random_state=SEED).fit(Xp_tr) if Xp_tr.shape[1] > 300 else None
        Xli_tr = pca_l.transform(Xp_tr) if pca_l is not None else Xp_tr
        Xli_te = pca_l.transform(Xp_te) if pca_l is not None else Xp_te
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Xli_tr, y_tr)
        zsc = StandardScaler().fit(lda.transform(Xli_tr))
        F_tr = np.hstack([Xp_tr, 2.0 * zsc.transform(lda.transform(Xli_tr))])
        F_te = np.hstack([Xp_te, 2.0 * zsc.transform(lda.transform(Xli_te))])
        return SVC(kernel="rbf", C=10, gamma="scale", random_state=SEED).fit(F_tr, y_tr).predict(F_te)

    # 2A. In-House 9 Real dt_p extrapolation splits: compare Frozen vs Full TTA vs JS OS-TTA
    tta_ih = {}
    for dk, cd in inhouse.items():
        X_tf = extract_views(cd["ra"], cd["rr"])["Strictly_TF_Fusion"]
        y, g, dt_p = cd["y"], cd["g"], cd["dt_p"]
        p_dt = {gi: float(np.mean(dt_p[g == gi])) for gi in np.unique(g)}
        p_y = {gi: y[g == gi][0] for gi in np.unique(g)}
        mode_accs = {"frozen": [], "full": [], "js": []}
        gammas = []
        for cls_mode in ("mid", "thin", "thick"):
            tr_m = np.zeros(len(y), dtype=bool)
            for cls in np.unique(y):
                cgs = sorted([gi for gi, yc in p_y.items() if yc == cls], key=lambda gi: p_dt[gi])
                n_tr = max(2, int(round(0.6 * len(cgs))))
                lo = (len(cgs) - n_tr) // 2
                keep = set(cgs[lo:lo+n_tr]) if cls_mode == "mid" else (set(cgs[:n_tr]) if cls_mode == "thin" else set(cgs[-n_tr:]))
                for i in range(len(y)):
                    if g[i] in keep:
                        tr_m[i] = True
            te_m = ~tr_m
            for md in ("frozen", "full", "js"):
                pr_t, gam_v, q_m = eval_james_stein_tta(X_tf[tr_m], y[tr_m], g[tr_m], X_tf[te_m], lda_svm_fit_pred, tta_gamma_mode=md)
                mode_accs[md].append(float(accuracy_score(y[te_m], pr_t) * 100.0))
                if md == "js":
                    gammas.append(gam_v)
        tta_ih[dk] = {
            "frozen_mean": round(float(np.mean(mode_accs["frozen"])), 2),
            "naive_full_tta_mean": round(float(np.mean(mode_accs["full"])), 2),
            "james_stein_os_tta_mean": round(float(np.mean(mode_accs["js"])), 2),
            "js_gamma_mean": round(float(np.mean(gammas)), 3),
        }
        print(f"  [OS-TTA 9-Extrap {dk:22s}] Frozen={tta_ih[dk]['frozen_mean']:.2f}% | "
              f"NaiveFull={tta_ih[dk]['naive_full_tta_mean']:.2f}% | "
              f"JS-OSTTA={tta_ih[dk]['james_stein_os_tta_mean']:.2f}% (gamma_JS={tta_ih[dk]['js_gamma_mean']:.3f})")
    results["module2_os_tta"]["inhouse_9_extrap"] = tta_ih

    # 2B. Verify OOD Gate on Real Adulterant Yunnan Dian-Zaoren & Luo 2026 Unseen Polymers
    probe_local = np.load(OUT_PILOT_DIR / "local_unused_20260521_probe.npz", allow_pickle=True)
    sz_c = inhouse["Ziziphi_Spinosae_Semen"]
    X_sz_id = extract_views(sz_c["ra"], sz_c["rr"])["Strictly_TF_Fusion"]
    u0_ok = probe_local["u0__qc_ok"].astype(bool)
    X_dian = extract_views(probe_local["u0__ra"][u0_ok], probe_local["u0__rr"][u0_ok])["Strictly_TF_Fusion"]
    sc_sz = StandardScaler().fit(X_sz_id)
    pca_sz = PCA(n_components=0.95, random_state=SEED).fit(sc_sz.transform(X_sz_id))
    Q_sz_tr = np.sum((sc_sz.transform(X_sz_id) - pca_sz.inverse_transform(pca_sz.transform(sc_sz.transform(X_sz_id)))) ** 2, axis=1)
    q95_sz = float(np.quantile(Q_sz_tr, 0.95))
    tau_sz_ood = float(np.quantile(Q_sz_tr / q95_sz, 0.99))
    Q_dian_norm = np.sum((sc_sz.transform(X_dian) - pca_sz.inverse_transform(pca_sz.transform(sc_sz.transform(X_dian)))) ** 2, axis=1) / q95_sz
    dian_blocked_pct = float(np.mean(Q_dian_norm > tau_sz_ood) * 100.0)
    results["module2_os_tta"]["dian_zaoren_ood_gate"] = {
        "tau_q99": round(tau_sz_ood, 3),
        "dian_Q_min_med": [round(float(np.min(Q_dian_norm)), 2), round(float(np.median(Q_dian_norm)), 2)],
        "dian_blocked_pct": round(dian_blocked_pct, 1),
    }
    print(f"  [OOD Gate on Real Adulterant Dian-Zaoren] tau_99={tau_sz_ood:.2f} | Dian Q_med={np.median(Q_dian_norm):.2f} | Blocked={dian_blocked_pct:.1f}%")

    # --------------------------------------------------------------------------
    # MODULE 3: Group-CV+ Conformal Prediction (Eliminating RDG <90% Under-Coverage)
    # --------------------------------------------------------------------------
    print("\n[MODULE 3] Group-CV+ (Jackknife+) vs Naive Split-Conformal Coverage (alpha=0.10, target>=90%)...")

    def mk_fit_predict_prob(Xtr, ytr, gtr, Xcal, Xte, classes):
        # Fast Shrinkage-LDA + RBF-SVM inside Group-CV+ folds (project >300 dims via SVD first)
        sc = StandardScaler().fit(Xtr)
        Xtr_s, Xcal_s, Xte_s = sc.transform(Xtr), sc.transform(Xcal), sc.transform(Xte)
        n_sv = min(180, Xtr_s.shape[0] - 2, Xtr_s.shape[1])
        pca_l = PCA(n_components=n_sv, random_state=SEED).fit(Xtr_s) if Xtr_s.shape[1] > 200 else None
        Xli_tr = pca_l.transform(Xtr_s) if pca_l is not None else Xtr_s
        Xli_cal = pca_l.transform(Xcal_s) if pca_l is not None else Xcal_s
        Xli_te = pca_l.transform(Xte_s) if pca_l is not None else Xte_s
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Xli_tr, ytr)
        zsc = StandardScaler().fit(lda.transform(Xli_tr))
        Ftr = np.hstack([Xli_tr / np.sqrt(Xli_tr.shape[1]), 0.5 * zsc.transform(lda.transform(Xli_tr))])
        Fcal = np.hstack([Xli_cal / np.sqrt(Xli_tr.shape[1]), 0.5 * zsc.transform(lda.transform(Xli_cal))])
        Fte = np.hstack([Xli_te / np.sqrt(Xli_tr.shape[1]), 0.5 * zsc.transform(lda.transform(Xli_te))])
        clf = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=SEED).fit(Ftr, ytr)
        return clf.predict_proba(Fcal), clf.predict_proba(Fte)

    # 3A. RDG Kidney Stones (16 stones, 4-fold)
    X_rdg_c = np.hstack([rdg["views"]["V_amp"], rdg["views"]["V_inv"][:, :rdg["ra"].shape[1]*2]])
    gcv_rdg = run_group_cv_plus(X_rdg_c, rdg["y"], rdg["g"], mk_fit_predict_prob, n_outer=4, alpha=0.10, seed=SEED)
    results["module3_group_cv_plus_conformal"]["RDG_KidneyStones"] = gcv_rdg
    print("  [Conformal RDG Kidney Stones]", gcv_rdg)

    # 3B. Luo 2026 Polymers (74 mountings, 5-fold)
    X_luo_c = luo["views"]["V_inv"]
    gcv_luo = run_group_cv_plus(X_luo_c, luo["y"], luo["g"], mk_fit_predict_prob, n_outer=5, alpha=0.10, seed=SEED)
    results["module3_group_cv_plus_conformal"]["Zenodo_Luo2026_Polymers"] = gcv_luo
    print("  [Conformal Luo 2026 Polymers]", gcv_luo)

    # 3C. Mendeley 2026 Ginseng (43 tablets, 6-fold)
    X_m26_c = m26["views"]["V_amp"]
    gcv_m26 = run_group_cv_plus(X_m26_c, m26["y"], m26["g"], mk_fit_predict_prob, n_outer=6, alpha=0.10, seed=SEED)
    results["module3_group_cv_plus_conformal"]["Mendeley_2026_Ginseng"] = gcv_m26
    print("  [Conformal Mendeley 2026 Ginseng]", gcv_m26)

    # 3D. 3 In-House Cohorts (262 pellets, 5-fold)
    for dk, cd in inhouse.items():
        X_ih_c = extract_views(cd["ra"], cd["rr"])["Strictly_TF_Fusion"]
        gcv_ih = run_group_cv_plus(X_ih_c, cd["y"], cd["g"], mk_fit_predict_prob, n_outer=5, alpha=0.10, seed=SEED)
        results["module3_group_cv_plus_conformal"][dk] = gcv_ih
        print(f"  [Conformal {dk:22s}]", gcv_ih)

    # --------------------------------------------------------------------------
    # MODULE 4: Mathematical Bayes Error Bound & Fisher SNR Ceiling Proof
    # --------------------------------------------------------------------------
    print("\n[MODULE 4] Mathematical Cover-Hart Bayes Ceilings & Bhattacharyya Overlap Bounds...")
    for dk, cd in inhouse.items():
        X_all = np.hstack([cd["views"][k] / np.sqrt(cd["views"][k].shape[1]) for k in sorted(cd["views"].keys())])
        b_res = compute_bayes_bounds(X_all, cd["y"], cd["g"])
        results["module4_mathematical_bayes_bounds"][dk] = b_res
        print(f"  [Bayes {dk:22s}] Scan-Bayes<={b_res['scan_cover_hart_bayes_ceiling_pct']:.2f}% (1NN={b_res['scan_1nn_acc_pct']:.2f}%) | "
              f"Grp-Bayes<={b_res['group_cover_hart_bayes_ceiling_pct']:.2f}% | Hardest={b_res['hardest_class_pair']} (B={b_res['min_bhattacharyya_dist']:.2f}, err<={b_res['pairwise_bhat_error_upper_pct']:.2f}%) | SNR={b_res['fisher_snr_trace']:.2f}")

    for pname, pdict in [("RDG_KidneyStones", rdg), ("Zenodo_Luo2026_Polymers", luo), ("Mendeley_2026_Ginseng", m26)]:
        X_all = np.hstack([pdict["views"][k] / np.sqrt(pdict["views"][k].shape[1]) for k in sorted(pdict["views"].keys())])
        b_res = compute_bayes_bounds(X_all, pdict["y"], pdict["g"])
        results["module4_mathematical_bayes_bounds"][pname] = b_res
        print(f"  [Bayes {pname:22s}] Scan-Bayes<={b_res['scan_cover_hart_bayes_ceiling_pct']:.2f}% (1NN={b_res['scan_1nn_acc_pct']:.2f}%) | "
              f"Grp-Bayes<={b_res['group_cover_hart_bayes_ceiling_pct']:.2f}% | Hardest={b_res['hardest_class_pair']} (B={b_res['min_bhattacharyya_dist']:.2f}, err<={b_res['pairwise_bhat_error_upper_pct']:.2f}%) | SNR={b_res['fisher_snr_trace']:.2f}")

    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = OUT_PILOT_DIR / "v3_math_breakthrough_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE in {results['elapsed_sec']:.1f}s] Saved mathematical breakthrough report -> {out_path}")


if __name__ == "__main__":
    main()
