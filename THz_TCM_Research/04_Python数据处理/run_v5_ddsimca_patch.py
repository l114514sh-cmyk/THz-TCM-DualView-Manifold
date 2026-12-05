# -*- coding: utf-8 -*-
"""
Compute true per-class DD-SIMCA (Pomerantsev 2008; Pomerantsev & Rodionova 2014)
across the exact same 21 within-laboratory Leave-One-Class-Out OOD tasks,
updating V41_Upgrades_Summary.json cleanly while preserving DD_SIMCA_GlobalPCA.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
V41_JSON = PROJECT_DIR / "05_实验结果" / "V4_Master" / "V41_Upgrades_Summary.json"

sys.path.insert(0, str(SCRIPT_DIR))
from run_chemolab_v2_master import extract_views
from run_v3_math_breakthrough_opt import SEED, load_inhouse_with_td, load_luo2026, load_rdg_stones


def eval_per_class_ddsimca(X_feat, y, groups):
    classes = np.unique(y)
    aucs = []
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

        # Per-class independent centering & PCA modeling (standard DD-SIMCA)
        d_id_list, d_ood_list = [], []
        for c in np.unique(y[tr_mask]):
            Xc_tr = X_feat[tr_mask & (y == c)]
            Xc_id = X_feat[te_id_mask]
            Xc_ood = X_feat[ood_m]

            sc_c = StandardScaler().fit(Xc_tr)
            Ztr_c = sc_c.transform(Xc_tr)
            Zid_c = sc_c.transform(Xc_id)
            Zood_c = sc_c.transform(Xc_ood)

            max_nc = max(1, min(Ztr_c.shape[0] - 2, Ztr_c.shape[1] - 1))
            n_comp = min(0.95, max_nc) if max_nc >= 2 else 1
            pca_c = PCA(n_components=n_comp, random_state=SEED).fit(Ztr_c)
            T_tr = pca_c.transform(Ztr_c)
            T_id = pca_c.transform(Zid_c)
            T_ood = pca_c.transform(Zood_c)

            lam = np.maximum(pca_c.explained_variance_, 1e-12)
            h_tr = np.sum((T_tr ** 2) / lam, axis=1)
            h_id = np.sum((T_id ** 2) / lam, axis=1)
            h_ood = np.sum((T_ood ** 2) / lam, axis=1)

            v_tr = np.sum((Ztr_c - pca_c.inverse_transform(T_tr)) ** 2, axis=1)
            v_id = np.sum((Zid_c - pca_c.inverse_transform(T_id)) ** 2, axis=1)
            v_ood = np.sum((Zood_c - pca_c.inverse_transform(T_ood)) ** 2, axis=1)

            # Robust moments normalization (h0, v0) per Pomerantsev & Rodionova (2014)
            h0 = max(float(np.mean(h_tr)), 1e-12)
            v0 = max(float(np.mean(v_tr)), 1e-12)
            d_id_list.append(h_id / h0 + v_id / v0)
            d_ood_list.append(h_ood / h0 + v_ood / v0)

        # Minimum normalized total distance to any accepted class model
        s_id = np.min(np.vstack(d_id_list), axis=0)
        s_ood = np.min(np.vstack(d_ood_list), axis=0)

        o_id = [float(np.mean(s_id[groups[te_id_mask] == g])) for g in np.unique(groups[te_id_mask])]
        o_ood = [float(np.mean(s_ood[groups[ood_m] == g])) for g in np.unique(groups[ood_m])]
        auc = round(float(roc_auc_score(np.r_[np.zeros(len(o_id)), np.ones(len(o_ood))], np.r_[o_id, o_ood])), 4)
        aucs.append(auc)
        per_cls[str(ood_cls)] = auc
    return round(float(np.mean(aucs)), 4), per_cls


def main():
    up = json.loads(V41_JSON.read_text(encoding="utf-8"))
    ih = load_inhouse_with_td()
    rdg = load_rdg_stones()
    luo = load_luo2026()

    tasks = [
        ("Astragali_Radix", extract_views(ih["Astragali_Radix"]["ra"], ih["Astragali_Radix"]["rr"])["Strictly_TF_Fusion"], ih["Astragali_Radix"]["y"], ih["Astragali_Radix"]["g"]),
        ("Ziziphi_Spinosae_Semen", extract_views(ih["Ziziphi_Spinosae_Semen"]["ra"], ih["Ziziphi_Spinosae_Semen"]["rr"])["Strictly_TF_Fusion"], ih["Ziziphi_Spinosae_Semen"]["y"], ih["Ziziphi_Spinosae_Semen"]["g"]),
        ("Gastrodia_elata", extract_views(ih["Gastrodia_elata"]["ra"], ih["Gastrodia_elata"]["rr"])["Strictly_TF_Fusion"], ih["Gastrodia_elata"]["y"], ih["Gastrodia_elata"]["g"]),
        ("RDG_KidneyStones", np.hstack([rdg["views"]["V_amp"], rdg["views"]["V_inv"]]), rdg["y"], rdg["g"]),
        ("Zenodo_Luo2026", luo["views"]["V_inv"], luo["y"], luo["g"]),
    ]
    for name, X, y, g in tasks:
        mean_pc, per_c = eval_per_class_ddsimca(X, y, g)
        ood_d = up["expanded_within_lab_ood_21"][name]
        old_g = ood_d["mean_AUROC"].get("DD_SIMCA_GlobalPCA", ood_d["mean_AUROC"]["DD_SIMCA"])
        ood_d["mean_AUROC"]["DD_SIMCA_GlobalPCA"] = old_g
        ood_d["mean_AUROC"]["DD_SIMCA"] = mean_pc
        for ck, av in per_c.items():
            ood_d["per_class"][ck]["DD_SIMCA_GlobalPCA"] = ood_d["per_class"][ck].get("DD_SIMCA_GlobalPCA", ood_d["per_class"][ck]["DD_SIMCA"])
            ood_d["per_class"][ck]["DD_SIMCA"] = av
        print(f"  [Per-Class DD-SIMCA {name:22s}] GlobalPCA={old_g:.4f} -> PerClass={mean_pc:.4f} | U_prob={ood_d['mean_AUROC']['U_prob']:.4f}")

    V41_JSON.write_text(json.dumps(up, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[DONE] Updated V41_Upgrades_Summary.json with true per-class DD-SIMCA.")


if __name__ == "__main__":
    main()
