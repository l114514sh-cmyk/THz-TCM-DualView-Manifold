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
from scipy.fft import dct
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import manhattan_distances
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
print = functools.partial(print, flush=True)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUT_PILOT_DIR = PROJECT_DIR / "05_实验结果" / "V3_Pilot"

sys.path.insert(0, str(SCRIPT_DIR))
from run_chemolab_v2_master import compute_pellet_vote, compute_unsupervised_repeatability
from run_chemolab_v23_p0_p1_p2 import invert_raw_td_batch
from run_v3_math_breakthrough_opt import (
    LUO_DIR,
    SEED,
    SEEDS_3,
    build_multiview_bank,
    load_inhouse_with_td,
    load_luo2026,
    load_mendeley2026,
    load_rdg_stones,
    snv_rows,
)

N_JOBS = min(12, max(1, (os.cpu_count() or 4) - 2))


# ==============================================================================
# Transfer 1: Speech/Audio DCT Cepstrum + Liftering + CMVN
# ==============================================================================
def extract_cepstral_features(ra: np.ndarray, rr: np.ndarray = None, keep_start: int = 2, keep_end: int = 28) -> np.ndarray:
    """
    Type-II DCT cepstrum of log-attenuation / n / rho_TF, liftering out c0..c1 scattering DC
    and high-quefrency noise, followed by per-sample CMVN (zero cross-sample leakage).
    """
    def one_cep(M):
        n_pts = M.shape[1]
        hi = min(keep_end, max(keep_start + 3, n_pts // 2))
        C = dct(M, type=2, norm="ortho", axis=1)[:, keep_start:hi]
        return snv_rows(C)

    log_a = np.log(np.maximum(ra, 1e-2))
    blocks = [one_cep(log_a), one_cep(snv_rows(ra))]
    if rr is not None:
        rho = ra / np.maximum(rr - 1.0, 0.05)
        blocks.extend([one_cep(rr), one_cep(rho)])
    return np.hstack(blocks)


# ==============================================================================
# Transfer 2: NIR Calibration Transfer EPO (External Parameter Orthogonalization)
# ==============================================================================
class EPOProjector:
    """
    Strictly within-training-fold External Parameter Orthogonalization (Roger et al. 2003).
    Constructs within-class cross-group nuisance differences D_nuis from training groups,
    extracts top-r singular vectors V_r, and projects onto (I - V_r V_r^T).
    """
    def fit(self, X_tr, y_tr, g_tr, r=3):
        self.scaler = StandardScaler().fit(X_tr)
        Xs = self.scaler.transform(X_tr)
        diffs = []
        for c in np.unique(y_tr):
            gs = sorted(set(g_tr[y_tr == c]))
            if len(gs) < 2:
                continue
            g_means = np.vstack([Xs[(y_tr == c) & (g_tr == g)].mean(axis=0) for g in gs])
            c_mean = g_means.mean(axis=0, keepdims=True)
            diffs.append(g_means - c_mean)
        if not diffs or r <= 0:
            self.P = np.eye(Xs.shape[1], dtype=np.float64)
            return self
        D = np.vstack(diffs)
        r_eff = min(r, D.shape[0] - 1, Xs.shape[1] - 1)
        if r_eff <= 0:
            self.P = np.eye(Xs.shape[1], dtype=np.float64)
            return self
        _, _, Vt = np.linalg.svd(D, full_matrices=False)
        V = Vt[:r_eff].T  # (p, r_eff)
        self.P = np.eye(Xs.shape[1], dtype=np.float64) - V @ V.T
        return self

    def transform(self, X):
        Xs = self.scaler.transform(X)
        return Xs @ self.P


def run_epo_cv(X, y, g, splits, r_grid=(1, 2, 3, 5)):
    oof = np.empty_like(y)
    chosen_rs = []
    for fi, (tr, te) in enumerate(splits, 1):
        assert len(set(g[tr]) & set(g[te])) == 0
        in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED + fi).split(X[tr], y[tr], g[tr]))
        best_r, best_C, best_acc = r_grid[0], 10.0, -1.0
        for r in r_grid:
            ep_cache = []
            for itr, iva in in_sp:
                ep = EPOProjector().fit(X[tr][itr], y[tr][itr], g[tr][itr], r=r)
                ep_cache.append((itr, iva, ep.transform(X[tr][itr]), ep.transform(X[tr][iva])))
            for C in (2.0, 10.0, 30.0):
                in_oof = np.empty_like(y[tr])
                for itr, iva, Ztr, Zva in ep_cache:
                    in_oof[iva] = SVC(C=C, gamma="scale", random_state=SEED).fit(Ztr, y[tr][itr]).predict(Zva)
                acc = accuracy_score(y[tr], in_oof)
                if acc > best_acc:
                    best_acc, best_r, best_C = acc, r, C
        chosen_rs.append(best_r)
        ep_out = EPOProjector().fit(X[tr], y[tr], g[tr], r=best_r)
        Ztr_o, Zte_o = ep_out.transform(X[tr]), ep_out.transform(X[te])
        oof[te] = SVC(C=best_C, gamma="scale", random_state=SEED).fit(Ztr_o, y[tr]).predict(Zte_o)
    return oof, chosen_rs


# ==============================================================================
# Transfer 3 & 4: Vision Subspace Alignment (SA) & OOD-Gated SHOT Prototype TTA
# ==============================================================================
def run_subspace_alignment_and_shot(X_tr, y_tr, g_tr, X_te, d_sa=12, shot_lam=0.5, tau_ood=2.5):
    """
    Benchmark Frozen RBF-SVM vs Fernando et al. (ICCV 2013) Subspace Alignment (SA)
    vs OOD-Gated Entropy-Weighted Prototype Refinement (SHOT-lite).
    """
    sc = StandardScaler().fit(X_tr)
    Xs, Xt = sc.transform(X_tr), sc.transform(X_te)

    # PCA 95% OOD gate strictly calibrated on source training fold
    pca_q = PCA(n_components=min(0.95, min(Xs.shape[0] - 2, Xs.shape[1] - 1)), random_state=SEED).fit(Xs)
    q_tr = np.sum((Xs - pca_q.inverse_transform(pca_q.transform(Xs))) ** 2, axis=1)
    q95 = max(float(np.quantile(q_tr, 0.95)), 1e-12)
    q_te_med = float(np.median(np.sum((Xt - pca_q.inverse_transform(pca_q.transform(Xt))) ** 2, axis=1) / q95))

    clf_base = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=SEED).fit(Xs, y_tr)
    p_base = clf_base.predict_proba(Xt)
    classes = clf_base.classes_
    preds_frozen = classes[np.argmax(p_base, axis=1)]

    # Transfer 3: Fernando Subspace Alignment (unsupervised on target domain)
    d_eff = min(d_sa, Xs.shape[0] - 1, Xt.shape[0] - 1, Xs.shape[1] - 1)
    if d_eff >= 3:
        Ps = PCA(n_components=d_eff, random_state=SEED).fit(Xs).components_.T  # (p, d)
        Pt = PCA(n_components=d_eff, random_state=SEED).fit(Xt).components_.T  # (p, d)
        M = Ps.T @ Pt
        Zs_al = Xs @ Ps @ M
        Zt_al = Xt @ Pt
        preds_sa = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=SEED).fit(Zs_al, y_tr).predict(Zt_al)
    else:
        preds_sa = preds_frozen

    # Transfer 4: OOD-Gated Entropy-Weighted Prototype TTA (SHOT-lite)
    # Only refine prototypes if median target Q_res passes OOD gate
    if q_te_med <= tau_ood:
        # Cosine normalized low-dim LDA/PCA features for stable prototypes
        n_comp = min(20, Xs.shape[0] - 2, Xs.shape[1] - 1)
        pca_p = PCA(n_components=n_comp, random_state=SEED).fit(Xs)
        Zs = pca_p.transform(Xs)
        Zt = pca_p.transform(Xt)
        Zs_n = Zs / (np.linalg.norm(Zs, axis=1, keepdims=True) + 1e-8)
        Zt_n = Zt / (np.linalg.norm(Zt, axis=1, keepdims=True) + 1e-8)

        # Entropy certainty weights on target samples
        H = -np.sum(p_base * np.log(np.maximum(p_base, 1e-12)), axis=1)
        w_ent = np.maximum(0.0, 1.0 - H / np.log(len(classes))) ** 2

        mu_s = np.vstack([Zs_n[y_tr == c].mean(axis=0) for c in classes])
        mu_s /= (np.linalg.norm(mu_s, axis=1, keepdims=True) + 1e-8)
        mu_blend = []
        for ci in range(len(classes)):
            wc = w_ent * p_base[:, ci]
            if np.sum(wc) > 1e-6:
                mu_t = (wc[:, None] * Zt_n).sum(axis=0) / np.sum(wc)
                mu_t /= (np.linalg.norm(mu_t) + 1e-8)
                mb = (1.0 - shot_lam) * mu_s[ci] + shot_lam * mu_t
            else:
                mb = mu_s[ci]
            mb /= (np.linalg.norm(mb) + 1e-8)
            mu_blend.append(mb)
        mu_blend = np.vstack(mu_blend)  # (K, d)
        logits = 8.0 * (Zt_n @ mu_blend.T)
        logits -= logits.max(axis=1, keepdims=True)
        p_proto = np.exp(logits)
        p_proto /= p_proto.sum(axis=1, keepdims=True)
        p_comb = 0.5 * p_base + 0.5 * p_proto
        preds_shot = classes[np.argmax(p_comb, axis=1)]
    else:
        preds_shot = preds_frozen

    return preds_frozen, preds_sa, preds_shot, q_te_med


# ==============================================================================
# Transfer 5: Diverse Cross-Paradigm Stacker (LaplacianSVM + RBF-SVM + LDA + MLP + ET + HGB)
# ==============================================================================
def fit_predict_diverse_stacker(X_tr, y_tr, g_tr, X_te, in_splits, seed=42):
    sc = StandardScaler().fit(X_tr)
    Xs_tr, Xs_te = sc.transform(X_tr), sc.transform(X_te)
    p = Xs_tr.shape[1]

    # Repeatability weighting when replicates exist
    if g_tr is not None and len(np.unique(g_tr)) < len(g_tr) and p > 20:
        r_vec = compute_unsupervised_repeatability(Xs_tr, g_tr)
        w = (r_vec / (np.max(r_vec) + 1e-12)) ** 0.5
    else:
        w = np.ones(p, dtype=np.float64)
    Xw_tr = (Xs_tr * w) / np.sqrt(max(1.0, float(np.sum(w ** 2))))
    Xw_te = (Xs_te * w) / np.sqrt(max(1.0, float(np.sum(w ** 2))))

    def run_6_experts(Ztr, ytr, Zte):
        n_c = Ztr.shape[1]
        # Project to exact orthonormal PCA subspace when dim > 256 for fast Shrinkage-LDA + MLP + HistGB
        n_pc = min(128, Ztr.shape[0] - 2, n_c)
        pca = PCA(n_components=n_pc, random_state=seed).fit(Ztr)
        p_sc = StandardScaler().fit(pca.transform(Ztr))
        P_tr = p_sc.transform(pca.transform(Ztr))
        P_te = p_sc.transform(pca.transform(Zte))
        # 1. RBF-SVM
        p1 = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=seed).fit(Ztr, ytr).predict_proba(Zte)
        # 2. Laplacian Kernel SVM (L1 distance metric — very strong on spectroscopic shapes)
        D_tr_l1 = manhattan_distances(Ztr, Ztr)
        D_te_l1 = manhattan_distances(Zte, Ztr)
        gam_l1 = 1.0 / max(1e-6, float(np.median(D_tr_l1)))
        p2 = SVC(kernel="precomputed", C=10.0, probability=True, random_state=seed).fit(np.exp(-gam_l1 * D_tr_l1), ytr).predict_proba(np.exp(-gam_l1 * D_te_l1))
        # 3. Shrinkage-LDA + RBF-SVM (on PCA subspace when high-dim)
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(P_tr, ytr)
        zsc = StandardScaler().fit(lda.transform(P_tr))
        Ftr = np.hstack([Ztr, 0.5 * zsc.transform(lda.transform(P_tr))])
        Fte = np.hstack([Zte, 0.5 * zsc.transform(lda.transform(P_te))])
        p3 = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=seed).fit(Ftr, ytr).predict_proba(Fte)
        # 4. Calibrated Regularized MLP (L2 alpha=2.0) on PCA-reduced subspace
        p4 = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=2.0, max_iter=500, random_state=seed).fit(P_tr, ytr).predict_proba(P_te)
        # 5. ExtraTrees (n_jobs=1 to avoid nested oversubscription)
        p5 = ExtraTreesClassifier(n_estimators=300, random_state=seed, n_jobs=1).fit(Ztr, ytr).predict_proba(Zte)
        # 6. HistGradientBoosting on PCA summary
        p6 = HistGradientBoostingClassifier(max_iter=150, max_depth=4, l2_regularization=2.0, random_state=seed).fit(P_tr, ytr).predict_proba(P_te)
        return [p1, p2, p3, p4, p5, p6]

    classes = np.unique(y_tr)
    # Inner group-CV OOF stacking weight search
    oof_experts = [np.zeros((len(y_tr), len(classes)), dtype=np.float64) for _ in range(6)]
    for itr, iva in in_splits:
        sc_i = StandardScaler().fit(X_tr[itr])
        Xi_tr, Xi_va = sc_i.transform(X_tr[itr]), sc_i.transform(X_tr[iva])
        if g_tr is not None and len(np.unique(g_tr[itr])) < len(g_tr[itr]) and p > 20:
            ri = compute_unsupervised_repeatability(Xi_tr, g_tr[itr])
            wi = (ri / (np.max(ri) + 1e-12)) ** 0.5
        else:
            wi = np.ones(p, dtype=np.float64)
        Zi_tr = (Xi_tr * wi) / np.sqrt(max(1.0, float(np.sum(wi ** 2))))
        Zi_va = (Xi_va * wi) / np.sqrt(max(1.0, float(np.sum(wi ** 2))))
        ps = run_6_experts(Zi_tr, y_tr[itr], Zi_va)
        for ei in range(6):
            oof_experts[ei][iva] = ps[ei]

    # Fit regularized logistic stacker on inner OOF logits + search convex weights cleanly
    cand_blends = [
        [0.25, 0.25, 0.25, 0.10, 0.10, 0.05],
        [0.20, 0.30, 0.20, 0.15, 0.10, 0.05],
        [0.15, 0.15, 0.20, 0.20, 0.20, 0.10],
        [0.30, 0.20, 0.30, 0.10, 0.05, 0.05],
        [0.10, 0.40, 0.15, 0.15, 0.15, 0.05],
        [0.20, 0.20, 0.20, 0.25, 0.10, 0.05],
        [1/6] * 6,
    ]
    best_bw = cand_blends[0]
    best_oof_acc = -1.0
    for bw in cand_blends:
        p_b = sum(bw[ei] * oof_experts[ei] for ei in range(6))
        acc = accuracy_score(y_tr, classes[np.argmax(p_b, axis=1)])
        if acc > best_oof_acc:
            best_oof_acc, best_bw = acc, bw

    # Outer test predictions
    te_experts = run_6_experts(Xw_tr, y_tr, Xw_te)
    p_stack = sum(best_bw[ei] * te_experts[ei] for ei in range(6))
    return {
        "preds_stack": classes[np.argmax(p_stack, axis=1)],
        "preds_laplacian": classes[np.argmax(te_experts[1], axis=1)],
        "preds_mlp": classes[np.argmax(te_experts[3], axis=1)],
        "preds_hgb": classes[np.argmax(te_experts[5], axis=1)],
        "inner_oof_expert_accs": [round(float(accuracy_score(y_tr, classes[np.argmax(oof_experts[ei], axis=1)]) * 100), 2) for ei in range(6)],
    }


# ==============================================================================
# Transfer 7: BCI Set/Distribution-Level Group Representation
# ==============================================================================
def run_bci_group_distribution_clf(views_dict, y, groups, n_splits=5, seed=42):
    """
    Represent each physical object (pellet/stone/mounting/tablet) strictly internally
    by its [mean, std, q25, q75] distribution across scans/pixels, then evaluate object-level CV.
    """
    X_concat = np.hstack([views_dict[k] / np.sqrt(views_dict[k].shape[1]) for k in sorted(views_dict.keys())])
    ug = np.unique(groups)
    X_obj, y_obj = [], []
    for g in ug:
        M = X_concat[groups == g]
        mu = M.mean(axis=0)
        sd = M.std(axis=0) if len(M) > 1 else np.zeros_like(mu)
        q25 = np.percentile(M, 25, axis=0)
        q75 = np.percentile(M, 75, axis=0)
        # Keep compact summary when feature count is large
        X_obj.append(np.hstack([mu, sd]))
        y_obj.append(y[groups == g][0])
    X_obj = np.vstack(X_obj)
    y_obj = np.array(y_obj)

    splits = list(StratifiedKFold(n_splits=min(n_splits, int(np.min(np.bincount(np.unique(y_obj, return_inverse=True)[1])))), shuffle=True, random_state=seed).split(X_obj, y_obj))
    oof_svm, oof_et = np.empty_like(y_obj), np.empty_like(y_obj)
    for tr, te in splits:
        sc = StandardScaler().fit(X_obj[tr])
        Ztr, Zte = sc.transform(X_obj[tr]), sc.transform(X_obj[te])
        # Laplacian + RBF + ExtraTrees
        oof_svm[te] = SVC(C=10.0, gamma="scale", random_state=seed).fit(Ztr, y_obj[tr]).predict(Zte)
        oof_et[te] = ExtraTreesClassifier(n_estimators=400, random_state=seed, n_jobs=4).fit(Ztr, y_obj[tr]).predict(Zte)
    return {
        "n_objects": int(len(ug)),
        "obj_RBF_SVM_acc": round(float(accuracy_score(y_obj, oof_svm) * 100), 2),
        "obj_ExtraTrees_acc": round(float(accuracy_score(y_obj, oof_et) * 100), 2),
    }


def _inhouse_stacker_worker(dk, cd, sd):
    X_cep = extract_cepstral_features(cd["ra"], cd["rr"])
    X_full = np.hstack([
        cd["views"]["V_inv"] / np.sqrt(cd["views"]["V_inv"].shape[1]),
        cd["views"]["V_diel"] / np.sqrt(cd["views"]["V_diel"].shape[1]),
        cd["views"]["V_amp"] / np.sqrt(cd["views"]["V_amp"].shape[1]),
        cd["views"]["V_td"] / np.sqrt(cd["views"]["V_td"].shape[1]),
        X_cep / np.sqrt(X_cep.shape[1]),
    ])
    y, g = cd["y"], cd["g"]
    sp5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(X_full, y, g))
    oof_st, oof_lap, oof_mlp, oof_hgb = np.empty_like(y), np.empty_like(y), np.empty_like(y), np.empty_like(y)
    for fi, (tr, te) in enumerate(sp5, 1):
        assert len(set(g[tr]) & set(g[te])) == 0
        in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=sd + fi).split(X_full[tr], y[tr], g[tr]))
        res = fit_predict_diverse_stacker(X_full[tr], y[tr], g[tr], X_full[te], in_sp, seed=sd)
        oof_st[te] = res["preds_stack"]
        oof_lap[te] = res["preds_laplacian"]
        oof_mlp[te] = res["preds_mlp"]
        oof_hgb[te] = res["preds_hgb"]

    out = {}
    for nm, oof in [("Stacker_6Exp", oof_st), ("Laplacian_SVM", oof_lap), ("Calibrated_MLP", oof_mlp), ("HistGB", oof_hgb)]:
        s_acc = round(float(accuracy_score(y, oof) * 100), 2)
        p_acc, pc, ptot, _ = compute_pellet_vote(y, oof, g)
        out[nm] = {"scan": s_acc, "pellet": round(p_acc, 2), "ratio": f"{pc}/{ptot}"}
    return dk, sd, out


def main():
    t0 = time.time()
    print("=" * 88)
    print(f"  CROSS-DOMAIN METHOD TRANSFER ARENA (7 Transferred Paradigms, n_jobs={N_JOBS})")
    print("=" * 88)

    inhouse = load_inhouse_with_td()
    rdg = load_rdg_stones()
    luo = load_luo2026()
    m26 = load_mendeley2026()

    results = {
        "transfer1_cepstral_cmvn": {},
        "transfer2_epo_calibration": {},
        "transfer3_4_sa_and_shot_tta": {},
        "transfer5_diverse_stacker_3seed": {},
        "transfer6_subband_pruning": {},
        "transfer7_bci_distribution": {},
    }

    # --------------------------------------------------------------------------
    # TRANSFER 1: Audio/Speech DCT Cepstrum + CMVN
    # --------------------------------------------------------------------------
    print("\n[TRANSFER 1] Audio/Speech DCT Cepstrum + Liftering + CMVN...")
    for dk, cd in inhouse.items():
        X_c = extract_cepstral_features(cd["ra"], cd["rr"])
        sp5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_c, cd["y"], cd["g"]))
        oof_c = np.empty_like(cd["y"])
        for tr, te in sp5:
            sc = StandardScaler().fit(X_c[tr])
            oof_c[te] = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sc.transform(X_c[tr]), cd["y"][tr]).predict(sc.transform(X_c[te]))
        p_c, _, _, _ = compute_pellet_vote(cd["y"], oof_c, cd["g"])
        results["transfer1_cepstral_cmvn"][dk] = {"scan": round(float(accuracy_score(cd["y"], oof_c)*100), 2), "pellet": round(p_c, 2)}
        print(f"  [Cepstrum {dk:22s}] {results['transfer1_cepstral_cmvn'][dk]}")

    # Also test Cepstrum on RDG, Mendeley 2026, Luo 2026
    X_cep_rdg = extract_cepstral_features(rdg["ra"], rdg["rr"], keep_start=1, keep_end=15)
    sp_rdg = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(X_cep_rdg, rdg["y"], rdg["g"]))
    oof_rc = np.empty_like(rdg["y"])
    for tr, te in sp_rdg:
        sc = StandardScaler().fit(X_cep_rdg[tr])
        oof_rc[te] = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sc.transform(X_cep_rdg[tr]), rdg["y"][tr]).predict(sc.transform(X_cep_rdg[te]))
    st_rc, _, _, _ = compute_pellet_vote(rdg["y"], oof_rc, rdg["g"])
    results["transfer1_cepstral_cmvn"]["RDG_KidneyStones"] = {"pixel": round(float(accuracy_score(rdg["y"], oof_rc)*100), 2), "stone": round(st_rc, 2)}

    # Luo 2026 Cepstrum pre->pst & pre->rdry
    luo_raw_logT = np.load(EXT_PUBLIC_DIR_LUO_NPZ := LUO_DIR / "data" / "mountings_logT.npz", allow_pickle=True)["logT_spectra"].astype(np.float64)
    X_cep_luo = extract_cepstral_features(np.abs(luo_raw_logT) + 1e-2, rr=None, keep_start=2, keep_end=32)
    pre_m = luo["state"] == "pre"
    sc_cl = StandardScaler().fit(X_cep_luo[pre_m])
    clf_cl = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sc_cl.transform(X_cep_luo[pre_m]), luo["y"][pre_m])
    results["transfer1_cepstral_cmvn"]["Luo2026_pre_to_pst"] = round(float(accuracy_score(luo["y"][luo["state"] == "pst"], clf_cl.predict(sc_cl.transform(X_cep_luo[luo["state"] == "pst"]))) * 100), 2)
    results["transfer1_cepstral_cmvn"]["Luo2026_pre_to_rdry"] = round(float(accuracy_score(luo["y"][luo["state"] == "rdry"], clf_cl.predict(sc_cl.transform(X_cep_luo[luo["state"] == "rdry"]))) * 100), 2)
    print("  [Cepstrum RDG & Luo2026]", results["transfer1_cepstral_cmvn"]["RDG_KidneyStones"], "pst=", results["transfer1_cepstral_cmvn"]["Luo2026_pre_to_pst"], "rdry=", results["transfer1_cepstral_cmvn"]["Luo2026_pre_to_rdry"])

    # --------------------------------------------------------------------------
    # TRANSFER 2: NIR Calibration Transfer EPO
    # --------------------------------------------------------------------------
    print("\n[TRANSFER 2] NIR Calibration Transfer EPO (External Parameter Orthogonalization)...")
    for dk, cd in inhouse.items():
        X_e = np.hstack([cd["views"]["V_amp"] / np.sqrt(cd["views"]["V_amp"].shape[1]), cd["views"]["V_inv"] / np.sqrt(cd["views"]["V_inv"].shape[1])])
        sp5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_e, cd["y"], cd["g"]))
        oof_ep, rs = run_epo_cv(X_e, cd["y"], cd["g"], sp5)
        pe_acc, _, _, _ = compute_pellet_vote(cd["y"], oof_ep, cd["g"])
        results["transfer2_epo_calibration"][dk] = {"scan": round(float(accuracy_score(cd["y"], oof_ep)*100), 2), "pellet": round(pe_acc, 2), "chosen_r": rs}
        print(f"  [EPO {dk:22s}] {results['transfer2_epo_calibration'][dk]}")

    X_rdg_ep = np.hstack([rdg["views"]["V_amp"] / np.sqrt(rdg["views"]["V_amp"].shape[1]), rdg["views"]["V_inv"] / np.sqrt(rdg["views"]["V_inv"].shape[1])])
    oof_rdg_ep, rs_rdg = run_epo_cv(X_rdg_ep, rdg["y"], rdg["g"], sp_rdg)
    st_ep, _, _, _ = compute_pellet_vote(rdg["y"], oof_rdg_ep, rdg["g"])
    results["transfer2_epo_calibration"]["RDG_KidneyStones"] = {"pixel": round(float(accuracy_score(rdg["y"], oof_rdg_ep)*100), 2), "stone": round(st_ep, 2), "chosen_r": rs_rdg}

    # EPO on Luo 2026 pre -> pst / rdry
    X_luo_ep = np.hstack([luo["views"]["V_amp"] / np.sqrt(luo["views"]["V_amp"].shape[1]), luo["views"]["V_inv"] / np.sqrt(luo["views"]["V_inv"].shape[1])])
    luo_epo_res = {}
    for r_ep in (1, 2, 3, 5):
        ep_l = EPOProjector().fit(X_luo_ep[pre_m], luo["y"][pre_m], luo["g"][pre_m], r=r_ep)
        clf_el = SVC(C=10.0, gamma="scale", random_state=SEED).fit(ep_l.transform(X_luo_ep[pre_m]), luo["y"][pre_m])
        luo_epo_res[f"r={r_ep}"] = {
            "pre_to_pst": round(float(accuracy_score(luo["y"][luo["state"] == "pst"], clf_el.predict(ep_l.transform(X_luo_ep[luo["state"] == "pst"]))) * 100), 2),
            "pre_to_rdry": round(float(accuracy_score(luo["y"][luo["state"] == "rdry"], clf_el.predict(ep_l.transform(X_luo_ep[luo["state"] == "rdry"]))) * 100), 2),
        }
    results["transfer2_epo_calibration"]["Luo2026_state_shift"] = luo_epo_res
    print("  [EPO RDG & Luo2026]", results["transfer2_epo_calibration"]["RDG_KidneyStones"], luo_epo_res)

    # --------------------------------------------------------------------------
    # TRANSFER 3 & 4: Vision Subspace Alignment (SA) & OOD-Gated SHOT-lite TTA
    # --------------------------------------------------------------------------
    print("\n[TRANSFER 3 & 4] Vision Subspace Alignment (SA) & OOD-Gated SHOT Prototype TTA...")
    for st_tgt in ("pst", "rdry"):
        tm = luo["state"] == st_tgt
        pf, psa, psh, qm = run_subspace_alignment_and_shot(luo["views"]["V_inv"][pre_m], luo["y"][pre_m], luo["g"][pre_m], luo["views"]["V_inv"][tm], d_sa=12)
        results["transfer3_4_sa_and_shot_tta"][f"Luo2026_pre_to_{st_tgt}"] = {
            "Frozen_SVM": round(float(accuracy_score(luo["y"][tm], pf)*100), 2),
            "SubspaceAlignment_SA": round(float(accuracy_score(luo["y"][tm], psa)*100), 2),
            "SHOT_ProtoTTA": round(float(accuracy_score(luo["y"][tm], psh)*100), 2),
            "Q_med": round(qm, 3),
        }
        print(f"  [Luo pre->{st_tgt}]", results["transfer3_4_sa_and_shot_tta"][f"Luo2026_pre_to_{st_tgt}"])

    # Test SA & SHOT on In-house 9 real dt_p extrapolation splits
    for dk, cd in inhouse.items():
        X_tf = cd["views"]["V_inv"]
        y, g, dt_p = cd["y"], cd["g"], cd["dt_p"]
        p_dt = {gi: float(np.mean(dt_p[g == gi])) for gi in np.unique(g)}
        p_y = {gi: y[g == gi][0] for gi in np.unique(g)}
        accs_f, accs_sa, accs_sh = [], [], []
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
            pf, psa, psh, _ = run_subspace_alignment_and_shot(X_tf[tr_m], y[tr_m], g[tr_m], X_tf[te_m], d_sa=16)
            accs_f.append(accuracy_score(y[te_m], pf)*100)
            accs_sa.append(accuracy_score(y[te_m], psa)*100)
            accs_sh.append(accuracy_score(y[te_m], psh)*100)
        results["transfer3_4_sa_and_shot_tta"][f"Extrap9_{dk}"] = {
            "Frozen_mean": round(float(np.mean(accs_f)), 2),
            "SubspaceAlignment_SA_mean": round(float(np.mean(accs_sa)), 2),
            "SHOT_ProtoTTA_mean": round(float(np.mean(accs_sh)), 2),
        }
        print(f"  [Extrap9 {dk:22s}]", results["transfer3_4_sa_and_shot_tta"][f"Extrap9_{dk}"])

    # --------------------------------------------------------------------------
    # TRANSFER 5: Diverse Cross-Paradigm 6-Expert Stacker Across All 6 Cohorts
    # --------------------------------------------------------------------------
    print("\n[TRANSFER 5] Diverse Cross-Paradigm 6-Expert Stacker (Laplacian + RBF + LDA + MLP + ET + HGB)...")
    st_jobs = [(dk, inhouse[dk], sd) for dk in inhouse for sd in SEEDS_3]
    st_res = Parallel(n_jobs=min(len(st_jobs), N_JOBS), prefer="processes")(delayed(_inhouse_stacker_worker)(*j) for j in st_jobs)
    by_dk_st = {}
    for dk, sd, out in st_res:
        by_dk_st.setdefault(dk, {})[sd] = out

    for dk in inhouse:
        d_sum = {"per_seed": by_dk_st[dk]}
        for mnm in ("Stacker_6Exp", "Laplacian_SVM", "Calibrated_MLP", "HistGB"):
            sc_m = [by_dk_st[dk][s][mnm]["scan"] for s in SEEDS_3]
            pl_m = [by_dk_st[dk][s][mnm]["pellet"] for s in SEEDS_3]
            d_sum[mnm] = {
                "scan_mean": round(float(np.mean(sc_m)), 2), "scan_sd": round(float(np.std(sc_m)), 2),
                "pellet_mean": round(float(np.mean(pl_m)), 2), "pellet_sd": round(float(np.std(pl_m)), 2),
            }
        results["transfer5_diverse_stacker_3seed"][dk] = d_sum
        print(f"  [Stacker 3-Seed {dk:22s}] Stack6={d_sum['Stacker_6Exp']['scan_mean']:.2f}±{d_sum['Stacker_6Exp']['scan_sd']:.2f}% "
              f"(Pel={d_sum['Stacker_6Exp']['pellet_mean']:.2f}%) | LapSVM={d_sum['Laplacian_SVM']['scan_mean']:.2f}% | MLP={d_sum['Calibrated_MLP']['scan_mean']:.2f}%")

    results["transfer5_diverse_stacker_3seed"]["inhouse_cross_matrix_avg"] = {
        mnm: {
            "scan_mean": round(float(np.mean([results["transfer5_diverse_stacker_3seed"][dk][mnm]["scan_mean"] for dk in inhouse])), 2),
            "pellet_mean": round(float(np.mean([results["transfer5_diverse_stacker_3seed"][dk][mnm]["pellet_mean"] for dk in inhouse])), 2),
        }
        for mnm in ("Stacker_6Exp", "Laplacian_SVM", "Calibrated_MLP", "HistGB")
    }
    print("  [In-House Cross-Matrix Avg Stacker6]:", results["transfer5_diverse_stacker_3seed"]["inhouse_cross_matrix_avg"]["Stacker_6Exp"])

    # Stacker on RDG LOSO, Mendeley 2026, and Luo 2026
    X_rdg_st = np.hstack([rdg["views"][k] / np.sqrt(rdg["views"][k].shape[1]) for k in ("V_amp", "V_diel", "V_inv")] + [X_cep_rdg / np.sqrt(X_cep_rdg.shape[1])])
    oof_rdg_st, oof_rdg_lap = np.empty_like(rdg["y"]), np.empty_like(rdg["y"])
    for fi, (tr, te) in enumerate(sp_rdg, 1):
        in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED + fi).split(X_rdg_st[tr], rdg["y"][tr], rdg["g"][tr]))
        res = fit_predict_diverse_stacker(X_rdg_st[tr], rdg["y"][tr], rdg["g"][tr], X_rdg_st[te], in_sp, seed=SEED)
        oof_rdg_st[te] = res["preds_stack"]
        oof_rdg_lap[te] = res["preds_laplacian"]
    st_rs, _, _, _ = compute_pellet_vote(rdg["y"], oof_rdg_st, rdg["g"])
    st_rl, _, _, _ = compute_pellet_vote(rdg["y"], oof_rdg_lap, rdg["g"])
    results["transfer5_diverse_stacker_3seed"]["RDG_KidneyStones"] = {
        "Stacker_6Exp_pixel": round(float(accuracy_score(rdg["y"], oof_rdg_st)*100), 2), "Stacker_6Exp_stone": round(st_rs, 2),
        "Laplacian_pixel": round(float(accuracy_score(rdg["y"], oof_rdg_lap)*100), 2), "Laplacian_stone": round(st_rl, 2),
    }

    X_cep_m26 = extract_cepstral_features(m26["ra"], m26["rr"], keep_start=1, keep_end=20)
    X_m26_st = np.hstack([m26["views"][k] / np.sqrt(m26["views"][k].shape[1]) for k in ("V_amp", "V_diel", "V_inv")] + [X_cep_m26 / np.sqrt(X_cep_m26.shape[1])])
    oof_m26_st, oof_m26_lap = np.empty_like(m26["y"]), np.empty_like(m26["y"])
    for fidx in range(1, 7):
        tr, te = m26["fold_id"] != fidx, m26["fold_id"] == fidx
        in_sp = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED + fidx).split(X_m26_st[tr], m26["y"][tr], m26["g"][tr]))
        res = fit_predict_diverse_stacker(X_m26_st[tr], m26["y"][tr], m26["g"][tr], X_m26_st[te], in_sp, seed=SEED)
        oof_m26_st[te] = res["preds_stack"]
        oof_m26_lap[te] = res["preds_laplacian"]
    tb_ms, _, _, _ = compute_pellet_vote(m26["y"], oof_m26_st, m26["g"])
    results["transfer5_diverse_stacker_3seed"]["Mendeley_2026"] = {
        "Stacker_6Exp_scan": round(float(accuracy_score(m26["y"], oof_m26_st)*100), 2), "Stacker_6Exp_tablet": round(tb_ms, 2),
        "Laplacian_scan": round(float(accuracy_score(m26["y"], oof_m26_lap)*100), 2),
    }

    X_luo_st = np.hstack([luo["views"]["V_inv"] / np.sqrt(luo["views"]["V_inv"].shape[1]), X_cep_luo / np.sqrt(X_cep_luo.shape[1])])
    in_sp_luo = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(X_luo_st[pre_m], luo["y"][pre_m], luo["g"][pre_m]))
    results["transfer5_diverse_stacker_3seed"]["Luo2026_state_shift"] = {}
    for st_tgt in ("pst", "rdry"):
        tm = luo["state"] == st_tgt
        res_l = fit_predict_diverse_stacker(X_luo_st[pre_m], luo["y"][pre_m], luo["g"][pre_m], X_luo_st[tm], in_sp_luo, seed=SEED)
        ml, _, _, _ = compute_pellet_vote(luo["y"][tm], res_l["preds_stack"], luo["g"][tm])
        results["transfer5_diverse_stacker_3seed"]["Luo2026_state_shift"][f"pre_to_{st_tgt}"] = {
            "Stacker_6Exp_scan": round(float(accuracy_score(luo["y"][tm], res_l["preds_stack"])*100), 2),
            "Stacker_6Exp_mount": round(ml, 2),
            "Laplacian_scan": round(float(accuracy_score(luo["y"][tm], res_l["preds_laplacian"])*100), 2),
        }
    print("  [Stacker6 RDG / M26 / Luo2026]", results["transfer5_diverse_stacker_3seed"]["RDG_KidneyStones"], results["transfer5_diverse_stacker_3seed"]["Mendeley_2026"], results["transfer5_diverse_stacker_3seed"]["Luo2026_state_shift"])

    # --------------------------------------------------------------------------
    # TRANSFER 6: Hyperspectral / EEG Optimal Sub-Band Selection (Astragali & RDG)
    # --------------------------------------------------------------------------
    print("\n[TRANSFER 6] Hyperspectral/EEG Sub-Band Noise-Tail Pruning...")
    hq = inhouse["Astragali_Radix"]
    hq_sp = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(hq["ra"], hq["y"], hq["g"]))
    band_res_hq = {}
    for b_lbl, f_lo, f_hi in [("0.22-1.04", 0.22, 1.04), ("0.22-0.85", 0.22, 0.85), ("0.22-0.75", 0.22, 0.75), ("0.25-0.80", 0.25, 0.80)]:
        fm = (hq["freq"] >= f_lo - 1e-4) & (hq["freq"] <= f_hi + 1e-4)
        vb = build_multiview_bank(hq["ra"][:, fm], hq["rr"][:, fm], hq["freq"][fm], td_feats=hq["td_feats"], sg_w=15)
        Xb = np.hstack([vb[k] / np.sqrt(vb[k].shape[1]) for k in sorted(vb.keys())])
        oof_b = np.empty_like(hq["y"])
        for fi, (tr, te) in enumerate(hq_sp, 1):
            in_sp = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED + fi).split(Xb[tr], hq["y"][tr], hq["g"][tr]))
            oof_b[te] = fit_predict_diverse_stacker(Xb[tr], hq["y"][tr], hq["g"][tr], Xb[te], in_sp, seed=SEED)["preds_stack"]
        pb, _, _, _ = compute_pellet_vote(hq["y"], oof_b, hq["g"])
        band_res_hq[b_lbl] = {"scan": round(float(accuracy_score(hq["y"], oof_b)*100), 2), "pellet": round(pb, 2)}
    results["transfer6_subband_pruning"]["Astragali_Radix"] = band_res_hq

    rdg_bands = {}
    for b_lbl, f_lo, f_hi in [("0.2-2.2", 0.2, 2.2), ("0.2-1.6", 0.2, 1.6), ("0.2-1.2", 0.2, 1.2)]:
        fm = (rdg["freq"] >= f_lo - 1e-4) & (rdg["freq"] <= f_hi + 1e-4)
        vb = build_multiview_bank(rdg["ra"][:, fm], rdg["rr"][:, fm], rdg["freq"][fm], sg_w=5)
        Xb = np.hstack([vb[k] / np.sqrt(vb[k].shape[1]) for k in ("V_amp", "V_diel", "V_inv")])
        oof_b = np.empty_like(rdg["y"])
        for tr, te in sp_rdg:
            sc = StandardScaler().fit(Xb[tr])
            oof_b[te] = SVC(C=10.0, gamma="scale", random_state=SEED).fit(sc.transform(Xb[tr]), rdg["y"][tr]).predict(sc.transform(Xb[te]))
        sr, _, _, _ = compute_pellet_vote(rdg["y"], oof_b, rdg["g"])
        rdg_bands[b_lbl] = {"pixel": round(float(accuracy_score(rdg["y"], oof_b)*100), 2), "stone": round(sr, 2)}
    results["transfer6_subband_pruning"]["RDG_KidneyStones"] = rdg_bands
    print("  [Sub-Band Pruning]", results["transfer6_subband_pruning"])

    # --------------------------------------------------------------------------
    # TRANSFER 7: BCI Set/Distribution-Level Object Classification
    # --------------------------------------------------------------------------
    print("\n[TRANSFER 7] BCI Set/Distribution-Level Object Representation (Mean + Std per Object)...")
    for dk, cd in inhouse.items():
        results["transfer7_bci_distribution"][dk] = run_bci_group_distribution_clf(cd["views"], cd["y"], cd["g"], n_splits=5)
        print(f"  [BCI Dist {dk:22s}]", results["transfer7_bci_distribution"][dk])
    results["transfer7_bci_distribution"]["RDG_KidneyStones"] = run_bci_group_distribution_clf(rdg["views"], rdg["y"], rdg["g"], n_splits=4)
    results["transfer7_bci_distribution"]["Mendeley_2026"] = run_bci_group_distribution_clf(m26["views"], m26["y"], m26["g"], n_splits=6)
    # Strict pre->pst and pre->rdry mounting-level evaluation for Zenodo_Luo2026 (no pellet leakage across CV folds)
    X_luo_cat = np.hstack([luo["views"][k] / np.sqrt(luo["views"][k].shape[1]) for k in sorted(luo["views"].keys())])
    ug_luo = np.unique(luo["g"])
    X_obj_luo, y_obj_luo, st_obj_luo = [], [], []
    for g_val in ug_luo:
        m = luo["g"] == g_val
        M = X_luo_cat[m]
        mu = M.mean(axis=0)
        sd = M.std(axis=0) if len(M) > 1 else np.zeros_like(mu)
        X_obj_luo.append(np.hstack([mu, sd]))
        y_obj_luo.append(luo["y"][m][0])
        st_obj_luo.append(luo["state"][m][0])
    X_obj_luo, y_obj_luo, st_obj_luo = np.vstack(X_obj_luo), np.array(y_obj_luo), np.array(st_obj_luo)
    m_pre_obj = st_obj_luo == "pre"
    sc_luo_obj = StandardScaler().fit(X_obj_luo[m_pre_obj])
    Ztr_luo_obj = sc_luo_obj.transform(X_obj_luo[m_pre_obj])
    svm_luo_obj = SVC(C=10.0, gamma="scale", random_state=SEED).fit(Ztr_luo_obj, y_obj_luo[m_pre_obj])
    et_luo_obj = ExtraTreesClassifier(n_estimators=400, random_state=SEED, n_jobs=1).fit(Ztr_luo_obj, y_obj_luo[m_pre_obj])
    luo_obj_res = {"n_pre_mounts": int(np.sum(m_pre_obj))}
    for tgt_s in ("pst", "rdry"):
        m_tgt_obj = st_obj_luo == tgt_s
        Zte_luo_obj = sc_luo_obj.transform(X_obj_luo[m_tgt_obj])
        luo_obj_res[f"n_{tgt_s}_mounts"] = int(np.sum(m_tgt_obj))
        luo_obj_res[f"pre_to_{tgt_s}_SVM_acc"] = round(float(accuracy_score(y_obj_luo[m_tgt_obj], svm_luo_obj.predict(Zte_luo_obj)) * 100), 2)
        luo_obj_res[f"pre_to_{tgt_s}_ExtraTrees_acc"] = round(float(accuracy_score(y_obj_luo[m_tgt_obj], et_luo_obj.predict(Zte_luo_obj)) * 100), 2)
    results["transfer7_bci_distribution"]["Zenodo_Luo2026"] = luo_obj_res
    print("  [BCI Dist Public]", {k: results["transfer7_bci_distribution"][k] for k in ("RDG_KidneyStones", "Mendeley_2026", "Zenodo_Luo2026")})

    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = OUT_PILOT_DIR / "v3_cross_domain_transfer_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE in {results['elapsed_sec']:.1f}s] Saved cross-domain transfer results -> {out_path}")


if __name__ == "__main__":
    main()
