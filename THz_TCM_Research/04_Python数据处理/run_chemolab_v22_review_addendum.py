import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import detrend
from scipy.stats import spearmanr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_ROOT = PROJECT_DIR / "01_原始实验数据"
GINSENG_DIR = DATA_ROOT / "External_Ginseng_Mendeley" / "Dataset"
OUT_V2_DIR = PROJECT_DIR / "05_实验结果" / "CHEMOLAB_V2"
SUMMARY_PATH = OUT_V2_DIR / "CHEMOLAB_V2_Master_Summary.json"
PLOT_NPZ_PATH = OUT_V2_DIR / "CHEMOLAB_V2_Plot_Data.npz"

sys.path.insert(0, str(SCRIPT_DIR))
from run_chemolab_v2_master import (
    INHOUSE_SPECS,
    SEED,
    SEEDS,
    assign_pellet_groups,
    compute_pellet_vote,
    extract_views,
    paired_pellet_bootstrap,
    run_nested_proposed,
    transform_new_with_state,
    unified_physical_qc,
)
from run_chemolab_v21_physics_addendum import (
    sim_f1_exact_fresnel,
    sim_f2_full_fp_dr,
)


# ==============================================================================
# 1. Equal-Weight (Uniform w_j = 1, 100% Features) Nested CV & Stress Helpers
# ==============================================================================
def _compute_uniform_fold_state(X_tr, y_tr, X_te):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    n_features = X_tr_s.shape[1]

    stability = np.ones(n_features, dtype=np.float64)
    pure_idx = np.arange(n_features)
    pure_w = np.ones(n_features, dtype=np.float64)

    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")
    Z_tr = lda.fit_transform(X_tr_s, y_tr)
    Z_te = lda.transform(X_te_s)

    z_scaler = StandardScaler()
    Z_tr_s = z_scaler.fit_transform(Z_tr)
    Z_te_s = z_scaler.transform(Z_te)

    return {
        "scaler": scaler, "X_tr_s": X_tr_s, "X_te_s": X_te_s,
        "stability": stability, "Z_tr_s": Z_tr_s, "Z_te_s": Z_te_s,
        "lda": lda, "z_scaler": z_scaler, "pure_idx": pure_idx, "pure_w": pure_w,
        "sel_time": 0.0,
    }


def run_nested_uniform(X, y, groups, seed=42):
    outer_splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, groups))
    oof_preds = np.empty_like(y)
    fold_accs, outer_models = [], []

    for fold_i, (tr_out, te_out) in enumerate(outer_splits, 1):
        assert len(set(groups[tr_out]) & set(groups[te_out])) == 0
        X_tr_out, y_tr_out, g_tr_out = X[tr_out], y[tr_out], groups[tr_out]
        X_te_out, y_te_out = X[te_out], y[te_out]
        inner_splits = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + fold_i).split(X_tr_out, y_tr_out, g_tr_out))

        inner_states = []
        for itr, iva in inner_splits:
            assert len(set(g_tr_out[itr]) & set(g_tr_out[iva])) == 0
            inner_states.append(_compute_uniform_fold_state(X_tr_out[itr], y_tr_out[itr], X_tr_out[iva]))

        best_acc, best_cfg = -1.0, None
        for lw in [1.0, 2.0, 3.0]:
            F_cache = []
            for st in inner_states:
                F_itr = np.hstack([st["X_tr_s"], st["Z_tr_s"] * lw])
                F_iva = np.hstack([st["X_te_s"], st["Z_te_s"] * lw])
                F_cache.append((F_itr, F_iva))
            for C in [1, 5, 10, 50]:
                for gamma in ["scale", 0.002, 0.005]:
                    in_oof = np.empty_like(y_tr_out)
                    for (itr, iva), (F_itr, F_iva) in zip(inner_splits, F_cache):
                        in_oof[iva] = SVC(kernel="rbf", C=C, gamma=gamma, random_state=seed).fit(F_itr, y_tr_out[itr]).predict(F_iva)
                    acc = accuracy_score(y_tr_out, in_oof)
                    if acc > best_acc:
                        best_acc, best_cfg = acc, (lw, C, gamma)

        st_out = _compute_uniform_fold_state(X_tr_out, y_tr_out, X_te_out)
        F_tr = np.hstack([st_out["X_tr_s"], st_out["Z_tr_s"] * best_cfg[0]])
        F_te = np.hstack([st_out["X_te_s"], st_out["Z_te_s"] * best_cfg[0]])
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
        "avg_sel_sec_per_fold": 0.0,
        "oof_preds": oof_preds,
        "outer_models": outer_models,
    }


def _uniform_seed_worker(ds_key, X, y, g, seed):
    r = run_nested_uniform(X, y, g, seed=seed)
    return ds_key, seed, r["scan_acc"], r["pellet_acc"], r["pellet_ratio"], r["macro_f1"], r["oof_preds"]


def _uniform_f12_worker(ds_key, ra, rr, freq, y, g):
    views_clean = extract_views(ra, rr)
    uniq_p = np.unique(g)
    r_clean = run_nested_uniform(views_clean["Strictly_TF_Fusion"], y, g, seed=SEED)

    f1_draws, f2_draws = [], []
    for dr in range(5):
        rng = np.random.RandomState(700 + dr)
        s_map = {p: float(rng.uniform(0.90, 1.10)) for p in uniq_p}
        s_vec = np.array([s_map[gi] for gi in g])[:, None]

        a1, n1 = sim_f1_exact_fresnel(ra, rr, s_vec)
        X1 = extract_views(a1, n1)["Strictly_TF_Fusion"]
        oof1 = np.empty_like(y)
        for te_out, lw, st_out, clf in r_clean["outer_models"]:
            _, _, F_te = transform_new_with_state(st_out, X1[te_out], latent_w=lw, keep_ratio=1.0, alpha_w=0.0)
            oof1[te_out] = clf.predict(F_te)
        f1_draws.append(float(accuracy_score(y, oof1) * 100.0))

        a2, n2 = sim_f2_full_fp_dr(ra, rr, freq, s_vec, noise_db=-68.0, rng=np.random.RandomState(800 + dr))
        X2 = extract_views(a2, n2)["Strictly_TF_Fusion"]
        oof2 = np.empty_like(y)
        for te_out, lw, st_out, clf in r_clean["outer_models"]:
            _, _, F_te = transform_new_with_state(st_out, X2[te_out], latent_w=lw, keep_ratio=1.0, alpha_w=0.0)
            oof2[te_out] = clf.predict(F_te)
        f2_draws.append(float(accuracy_score(y, oof2) * 100.0))

    return ds_key, r_clean["scan_acc"], float(np.mean(f1_draws)), float(np.mean(f2_draws))


def _uniform_f2s2_worker(ds_key, ra, rr, freq, y, g, draw):
    uniq_p = np.unique(g)
    rng = np.random.RandomState(900 + draw)
    s_map = {p: float(rng.uniform(0.85, 1.15)) for p in uniq_p}
    s_vec = np.array([s_map[gi] for gi in g])[:, None]
    a2, n2 = sim_f2_full_fp_dr(ra, rr, freq, s_vec, noise_db=-68.0, rng=np.random.RandomState(950 + draw))
    Xp = extract_views(a2, n2)["Strictly_TF_Fusion"]
    r_p = run_nested_uniform(Xp, y, g, seed=SEED)
    return ds_key, r_p["scan_acc"]


def _mcuve_seed42_oof_worker(ds_key, X, y, g):
    r = run_nested_proposed(X, y, g, selector="mcuve", n_mc=30, seed=SEED, grouped=True, logo=False)
    return ds_key, r["oof_preds"]


# ==============================================================================
# 2. Detrended Correlation Between R_j(omega) and Measured DR(omega)
# ==============================================================================
def compute_detrended_dr_corr(plot_npz):
    out = {}
    for spec in INHOUSE_SPECS:
        dk = spec["key"]
        freq = plot_npz[f"{dk}__freq"]
        n_f = len(freq)
        dr = plot_npz[f"{dk}__dr_interp"]
        stab = plot_npz[f"{dk}__TIRG_StrictTF_Unsup_R__stab"]
        r_prof = np.mean([stab[b * n_f:(b + 1) * n_f] for b in [0, 1, 2, 5, 6, 7]], axis=0)
        r_blk0 = stab[0:n_f]
        r_blk5 = stab[5 * n_f:6 * n_f]

        def corr_suite(vec):
            r_raw, p_raw = spearmanr(vec, dr)
            r_lin, p_lin = spearmanr(detrend(vec, type="linear"), detrend(dr, type="linear"))
            v_q2 = vec - np.polyval(np.polyfit(freq, vec, 2), freq)
            d_q2 = dr - np.polyval(np.polyfit(freq, dr, 2), freq)
            r_q2, p_q2 = spearmanr(v_q2, d_q2)
            r_d1, p_d1 = spearmanr(np.diff(vec), np.diff(dr))
            return {
                "raw_spearman": round(float(r_raw), 4),
                "linear_detrend_spearman": round(float(r_lin), 4),
                "linear_detrend_p": float(f"{p_lin:.2e}"),
                "quad_detrend_spearman": round(float(r_q2), 4),
                "quad_detrend_p": float(f"{p_q2:.2e}"),
                "first_diff_spearman": round(float(r_d1), 4),
                "first_diff_p": float(f"{p_d1:.2e}"),
            }

        out[dk] = {
            "mean_6blk": corr_suite(r_prof),
            "blk0_snv_alpha": corr_suite(r_blk0),
            "blk5_rho_tf": corr_suite(r_blk5),
        }
        print(
            f"  [Detrend DR] {dk:23s}: raw={out[dk]['mean_6blk']['raw_spearman']:+.4f} | "
            f"lin={out[dk]['mean_6blk']['linear_detrend_spearman']:+.4f} | "
            f"quad={out[dk]['mean_6blk']['quad_detrend_spearman']:+.4f} | "
            f"diff1={out[dk]['mean_6blk']['first_diff_spearman']:+.4f}",
            flush=True,
        )
    return out


# ==============================================================================
# 3. External Ginseng Mendeley V2 Protocol & Count Verification
# ==============================================================================
def compute_external_ginseng_audit(summary):
    ra_l, rr_l, y_l, g_l = [], [], [], []
    for j in range(1, 7):
        da = pd.read_csv(GINSENG_DIR / f"data_a{j}.csv")
        dn = pd.read_csv(GINSENG_DIR / f"data_n{j}.csv")
        lbl = pd.read_csv(GINSENG_DIR / f"label_{j}.csv", header=None).values.ravel().astype(int)
        ra_l.append(da.iloc[:, 1:].values.T.astype(float))
        rr_l.append(dn.iloc[:, 1:].values.T.astype(float))
        y_l.append(lbl)
        g_l.extend([j] * len(lbl))

    ra, rr, y, g = np.vstack(ra_l), np.vstack(rr_l), np.concatenate(y_l), np.array(g_l)
    rho = ra / np.maximum(rr - 1.0, 0.05)

    def snv(A):
        return (A - A.mean(axis=1, keepdims=True)) / (A.std(axis=1, keepdims=True) + 1e-8)

    X_raw = np.hstack([ra, rr])
    X_snv = np.hstack([snv(ra), snv(rr)])

    def eval_splits(X, cv_type, clf_type):
        splits = list(LeaveOneGroupOut().split(X, y, g)) if cv_type == "logo" else list(StratifiedKFold(6, shuffle=True, random_state=42).split(X, y))
        preds = np.zeros_like(y)
        for tr, te in splits:
            sc = StandardScaler()
            Xtr, Xte = sc.fit_transform(X[tr]), sc.transform(X[te])
            if clf_type == "svm":
                clf = SVC(C=10.0, gamma="scale", random_state=42).fit(Xtr, y[tr])
            elif clf_type == "lr":
                clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42).fit(Xtr, y[tr])
            else:
                clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1).fit(Xtr, y[tr])
            preds[te] = clf.predict(Xte)
        return round(float(accuracy_score(y, preds) * 100.0), 2)

    cv_grid = {}
    for clf_type in ["svm", "lr", "rf"]:
        cv_grid[clf_type] = {}
        for fn, X in [("Raw_a_n", X_raw), ("alpha_only", ra), ("n_only", rr), ("rho_TF", rho), ("SNV_a_n", X_snv)]:
            cv_grid[clf_type][fn] = {
                "logo_6group_pct": eval_splits(X, "logo", clf_type),
                "stratified_6fold_seed42_pct": eval_splits(X, "s6", clf_type),
            }

    # Exact conformal breakdown on Mendeley V2 (alpha=0.10)
    c10 = summary["deployment_reliability"]["External_Ginseng_Mendeley"]["NonEmpty_Split_Conformal"]["alpha=0.10"]
    n_tot = int(len(y))
    n_singletons = int(round(c10["sample_singleton_rate_pct"] / 100.0 * n_tot))
    n_two_label = int(n_tot - n_singletons)
    n_correct_singletons = int(round(c10["sample_singleton_acc_pct"] / 100.0 * n_singletons))
    n_covered = int(n_two_label + n_correct_singletons)

    out = {
        "n_tablets": n_tot,
        "class0_count": int(np.sum(y == 0)),
        "class1_count": int(np.sum(y == 1)),
        "n_partitions": 6,
        "n_freq_pts": int(ra.shape[1]),
        "cv_comparison": cv_grid,
        "conformal_alpha010_counts": {
            "n_total": n_tot,
            "n_two_label_sets": n_two_label,
            "n_singletons": n_singletons,
            "n_correct_singletons": n_correct_singletons,
            "n_covered": n_covered,
            "coverage_pct": round(float(n_covered / n_tot * 100.0), 2),
        },
    }
    print(
        f"  [Ginseng V2 Audit] n={n_tot} (cls0={out['class0_count']}, cls1={out['class1_count']}), "
        f"conformal={n_covered}/{n_tot} ({out['conformal_alpha010_counts']['coverage_pct']}%): "
        f"{n_two_label} two-label + {n_correct_singletons}/{n_singletons} singletons",
        flush=True,
    )
    return out


def main():
    t0 = time.time()
    n_jobs = min(10, max(1, (os.cpu_count() or 4) - 4))
    print("=" * 92, flush=True)
    print(f"  CHEMOLAB V2.2 REVIEW ADDENDUM COMPUTATION (n_jobs={n_jobs})", flush=True)
    print("=" * 92, flush=True)

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    plot_npz = np.load(PLOT_NPZ_PATH, allow_pickle=True)

    # 0. Fix swapped External_Ginseng_Mendeley class counts in summary metadata
    summary["cohorts"]["External_Ginseng_Mendeley"]["class_counts"] = {"0": 22, "1": 20}

    # Load clean datasets
    ds_loaded = {}
    for spec in INHOUSE_SPECS:
        d = np.load(spec["cache"], allow_pickle=True)
        ra_raw, rr_raw, y_raw, freq = d["raw_a"], d["raw_r"], d["y"], d["freq"]
        ra, rr, y, g, _ = unified_physical_qc(ra_raw, rr_raw, y_raw, assign_pellet_groups(y_raw))
        X_tf = extract_views(ra, rr)["Strictly_TF_Fusion"]
        ds_loaded[spec["key"]] = (ra, rr, X_tf, y, g, freq)

    # 1. Uniform-Weight (w_j = 1, 100% feats) 3-Seed Nested CV
    print("\n[1/4] Running Equal-Weight (TIRG_StrictTF_Uniform) 3-Seed Nested CV...", flush=True)
    seed_jobs = [(dk, ds_loaded[dk][2], ds_loaded[dk][3], ds_loaded[dk][4], sd) for dk in ds_loaded for sd in SEEDS]
    seed_res = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(_uniform_seed_worker)(*j) for j in seed_jobs)

    oof42_uniform = {}
    uniform_3seed = {"per_matrix": {}, "cross_matrix_avg": {}, "bootstrap_vs_uniform_seed42": {}}
    by_ds = {}
    for dk, sd, sacc, pacc, prat, mf1, oof in seed_res:
        by_ds.setdefault(dk, {})[sd] = {"scan": sacc, "pellet": pacc, "ratio": prat, "f1": mf1}
        if sd == 42:
            oof42_uniform[dk] = oof

    # Compute exact Sup_MCUVE seed42 OOF for paired bootstrap vs Uniform
    mcuve_jobs = [(dk, ds_loaded[dk][2], ds_loaded[dk][3], ds_loaded[dk][4]) for dk in ds_loaded]
    mcuve_res = Parallel(n_jobs=min(3, n_jobs), prefer="processes")(delayed(_mcuve_seed42_oof_worker)(*j) for j in mcuve_jobs)
    oof42_sup = {dk: oof for dk, oof in mcuve_res}

    for dk in ds_loaded:
        r_s = by_ds[dk]
        scans = [r_s[s]["scan"] for s in SEEDS]
        pels = [r_s[s]["pellet"] for s in SEEDS]
        f1s = [r_s[s]["f1"] for s in SEEDS]
        uniform_3seed["per_matrix"][dk] = {
            "seed42": r_s[42],
            "three_seed_scan_mean": round(float(np.mean(scans)), 2),
            "three_seed_scan_sd": round(float(np.std(scans)), 2),
            "three_seed_pellet_mean": round(float(np.mean(pels)), 2),
            "three_seed_pellet_sd": round(float(np.std(pels)), 2),
            "three_seed_f1_mean": round(float(np.mean(f1s)), 4),
            "avg_sel_sec_per_fold": 0.0,
        }
        y_q, g_q = ds_loaded[dk][3], ds_loaded[dk][4]
        oof_unsup = plot_npz[f"{dk}__tirg_unsup_oof42"]
        uniform_3seed["bootstrap_vs_uniform_seed42"][dk] = {
            "Unsup_R_minus_Uniform": paired_pellet_bootstrap(y_q, oof_unsup, oof42_uniform[dk], g_q, n_boot=2000, seed=42),
            "Sup_MCUVE_minus_Uniform": paired_pellet_bootstrap(y_q, oof42_sup[dk], oof42_uniform[dk], g_q, n_boot=2000, seed=42),
        }
        print(
            f"  [Uniform CV] {dk:23s}: s42={r_s[42]['scan']:.2f}% (Pel={r_s[42]['pellet']:.2f}%) | "
            f"3-seed={uniform_3seed['per_matrix'][dk]['three_seed_scan_mean']:.2f}+-{uniform_3seed['per_matrix'][dk]['three_seed_scan_sd']:.2f}% | "
            f"Unsup-Unif={uniform_3seed['bootstrap_vs_uniform_seed42'][dk]['Unsup_R_minus_Uniform']['delta_acc']:+.2f}% "
            f"(p={uniform_3seed['bootstrap_vs_uniform_seed42'][dk]['Unsup_R_minus_Uniform']['p_boot']:.4f})",
            flush=True,
        )

    uniform_3seed["cross_matrix_avg"] = {
        "three_seed_scan_mean": round(float(np.mean([uniform_3seed["per_matrix"][k]["three_seed_scan_mean"] for k in ds_loaded])), 2),
        "three_seed_pellet_mean": round(float(np.mean([uniform_3seed["per_matrix"][k]["three_seed_pellet_mean"] for k in ds_loaded])), 2),
        "avg_sel_sec_per_fold": 0.0,
    }
    print(
        f"  [Uniform Cross-Matrix Avg]: Scan={uniform_3seed['cross_matrix_avg']['three_seed_scan_mean']:.2f}% / "
        f"Pellet={uniform_3seed['cross_matrix_avg']['three_seed_pellet_mean']:.2f}%",
        flush=True,
    )

    # 2. Uniform-Weight Non-Circular F1 / F2 / F2-S2 Stress Tests (seed=42)
    print("\n[2/4] Running Equal-Weight (TIRG_StrictTF_Uniform) Non-Circular F1 / F2 / F2-S2 Stress Tests...", flush=True)
    f12_res = Parallel(n_jobs=min(3, n_jobs), prefer="processes")(
        delayed(_uniform_f12_worker)(dk, ds_loaded[dk][0], ds_loaded[dk][1], ds_loaded[dk][5], ds_loaded[dk][3], ds_loaded[dk][4])
        for dk in ds_loaded
    )
    f2s2_jobs = [
        (dk, ds_loaded[dk][0], ds_loaded[dk][1], ds_loaded[dk][5], ds_loaded[dk][3], ds_loaded[dk][4], dr)
        for dk in ds_loaded for dr in range(3)
    ]
    f2s2_res = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(_uniform_f2s2_worker)(*j) for j in f2s2_jobs)
    f2s2_by_ds = {}
    for dk, sc in f2s2_res:
        f2s2_by_ds.setdefault(dk, []).append(sc)

    uniform_stress = {}
    for dk, c_acc, f1_acc, f2_acc in f12_res:
        s2_acc = float(np.mean(f2s2_by_ds[dk]))
        uniform_stress[dk] = {
            "clean_acc": round(c_acc, 2),
            "F1_fresnel_10pct_mean": round(f1_acc, 2),
            "F1_drop": round(f1_acc - c_acc, 2),
            "F2_fp_dr_10pct_mean": round(f2_acc, 2),
            "F2_drop": round(f2_acc - c_acc, 2),
            "F2_S2_fp_dr_15pct_mean": round(s2_acc, 2),
            "F2_S2_drop": round(s2_acc - c_acc, 2),
        }
        print(
            f"  [Uniform Stress] {dk:23s}: Clean={c_acc:.2f}% | F1={f1_acc:.2f}% ({f1_acc-c_acc:+.2f}%) | "
            f"F2={f2_acc:.2f}% ({f2_acc-c_acc:+.2f}%) | F2-S2={s2_acc:.2f}% ({s2_acc-c_acc:+.2f}%)",
            flush=True,
        )

    uniform_stress_avg = {
        "clean_mean": round(float(np.mean([uniform_stress[k]["clean_acc"] for k in ds_loaded])), 2),
        "F1_mean": round(float(np.mean([uniform_stress[k]["F1_fresnel_10pct_mean"] for k in ds_loaded])), 2),
        "F1_drop_mean": round(float(np.mean([uniform_stress[k]["F1_drop"] for k in ds_loaded])), 2),
        "F2_mean": round(float(np.mean([uniform_stress[k]["F2_fp_dr_10pct_mean"] for k in ds_loaded])), 2),
        "F2_drop_mean": round(float(np.mean([uniform_stress[k]["F2_drop"] for k in ds_loaded])), 2),
        "F2_S2_mean": round(float(np.mean([uniform_stress[k]["F2_S2_fp_dr_15pct_mean"] for k in ds_loaded])), 2),
        "F2_S2_drop_mean": round(float(np.mean([uniform_stress[k]["F2_S2_drop"] for k in ds_loaded])), 2),
    }

    # 3. Detrended DR correlation
    print("\n[3/4] Computing Detrended R_j vs. DR(omega) Correlations...", flush=True)
    detrended_dr = compute_detrended_dr_corr(plot_npz)

    # 4. External Ginseng V2 Protocol & Conformal Counts
    print("\n[4/4] Auditing External Ginseng Mendeley V2 Protocol & Conformal Breakdown...", flush=True)
    ginseng_audit = compute_external_ginseng_audit(summary)

    summary["review_v22_addendum"] = {
        "uniform_weight_ablation": {
            **uniform_3seed,
            "physics_stress_v21": {
                "per_matrix": uniform_stress,
                "cross_matrix_avg": uniform_stress_avg,
            },
        },
        "detrended_dr_correlation": detrended_dr,
        "external_ginseng_v2_audit": ginseng_audit,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE V2.2 Addendum in {time.time() - t0:.2f}s] Updated: {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
