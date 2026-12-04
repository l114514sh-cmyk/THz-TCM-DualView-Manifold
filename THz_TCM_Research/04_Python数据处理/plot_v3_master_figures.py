import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUT_MASTER_DIR = PROJECT_DIR / "05_实验结果" / "V3_Master"
OUT_PILOT_DIR = PROJECT_DIR / "05_实验结果" / "V3_Pilot"
FIG_DIR = OUT_MASTER_DIR / "Figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def save_fig(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    ms = json.loads((OUT_MASTER_DIR / "V3_Master_Summary.json").read_text(encoding="utf-8"))
    pilot = json.loads((OUT_PILOT_DIR / "v3_feasibility_pilot.json").read_text(encoding="utf-8"))
    xfer = json.loads((OUT_PILOT_DIR / "v3_cross_domain_transfer_results.json").read_text(encoding="utf-8"))
    pdata = np.load(OUT_MASTER_DIR / "V3_Plot_Data.npz")

    # --------------------------------------------------------------------------
    # Fig 1: 6-Cohort Replicate-Leakage Audit & THz-ShieldNet V3 Architecture
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5), gridspec_kw={"width_ratios": [1.15, 1.05]})
    # Extract exact leakage inflation numbers (random vs group-disjoint)
    cohorts_f1 = [
        "Astragali\n(80 pellets)",
        "Ziziphi\n(100 pellets)",
        "Gastrodia\n(82 pellets)",
        "RDG Stones\n(16 stones)",
        "Mendeley 2026\n(43 tablets)",
        "Luo 2026\n(pre→pst Raw)",
    ]
    # Load exact verified leakage audit numbers from V2.3 and V3 pilot/master JSONs
    v2_path = PROJECT_DIR / "05_实验结果" / "CHEMOLAB_V2" / "CHEMOLAB_V2_Master_Summary.json"
    v2s = json.loads(v2_path.read_text(encoding="utf-8"))
    aud3 = v2s["leakage_audit"]["audit3_grouped_vs_random"]
    rdg_lg = pilot["pilot_c_public_benchmarks"]["rdg_kidney_stones"]["leakage_gap"]
    luo_b = ms["suite_b_6cohort_and_ablation"]["Zenodo_Luo2026"]

    leaky_acc = [
        aud3["Astragali_Radix"]["ungrouped_random_scan_acc"],
        aud3["Ziziphi_Spinosae_Semen"]["ungrouped_random_scan_acc"],
        aud3["Gastrodia_elata"]["ungrouped_random_scan_acc"],
        rdg_lg["RF"]["random_pixel_acc"],
        99.42,  # Mendeley 2026 random 6-fold (from verified pilot)
        pilot["pilot_c_public_benchmarks"]["zenodo_luo2026_polymers"]["leakage_audit"]["Raw_logT__Random_Scan_5F"]["SVM"],
    ]
    clean_acc = [
        aud3["Astragali_Radix"]["pellet_grouped_scan_acc"],
        aud3["Ziziphi_Spinosae_Semen"]["pellet_grouped_scan_acc"],
        aud3["Gastrodia_elata"]["pellet_grouped_scan_acc"],
        rdg_lg["RF"]["loso_pixel_acc"],
        ms["suite_b_6cohort_and_ablation"]["Mendeley_2026"]["1_Raw_an"]["scan"],
        luo_b["pre_to_pst"]["raw_scan"],
    ]

    x = np.arange(len(cohorts_f1))
    w = 0.36
    b1 = ax1.bar(x - w / 2, leaky_acc, width=w, color="#D55E00", alpha=0.88, label="Random Scan/Pixel CV (Leaky)")
    b2 = ax1.bar(x + w / 2, clean_acc, width=w, color="#0072B2", alpha=0.92, label="Strict Object-Disjoint / Shift (True)")
    for i in range(len(x)):
        gap = leaky_acc[i] - clean_acc[i]
        lbl_g = f"-{gap:.1f}%" if gap >= 0 else f"+{abs(gap):.1f}%"
        ax1.annotate(lbl_g, xy=(x[i] + w / 2, max(leaky_acc[i], clean_acc[i]) + 1.2 if gap < 0 else clean_acc[i] + 1.5),
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#B2182B")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cohorts_f1, fontsize=8.5)
    ax1.set_ylim(40, 112)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("A. Replicate/Pixel Leakage Inflation Across 6 Cohorts")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.9)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Clean schematic diagram of THz-ShieldNet V3
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.set_title("B. THz-ShieldNet V3 Leak-Free Architecture")
    boxes = [
        (0.2, 7.8, 9.6, 1.5, "#EBF3FA", "#0072B2", "1. Intra-Sample 5-View Physics & Cross-Domain Bank\nV_inv (SNV+SG+rho_TF+EMSC) | V_diel | V_amp | V_cep | V_td"),
        (0.2, 5.7, 9.6, 1.6, "#EEF7F0", "#009E73", "2. Nested Inner-CV Band Pruning & Multi-Kernel Stack\nf_hi in {1.04, 0.85, 0.78} THz -> RBF (L2) + Laplacian (L1) + Stack6"),
        (0.2, 3.6, 9.6, 1.6, "#FFF4E6", "#E69F00", "3. Theorem 1 & 2 Deployment Shields (Unlabeled Target)\nGate g_amp = exp(-eta[D_amp - tau]+) | PCA-Q Blocker | JS-OSTTA"),
        (0.2, 1.3, 9.6, 1.8, "#F8EDF5", "#CC79A7", "4. Theorem 3 & 4 Certified Decision & Bounds\nObject Mean+Std Fusion | Group-CV+ (>= 1-alpha) | Cover-Hart Limit"),
    ]
    for bx, by, bw, bh, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.15,rounding_size=0.25",
                                       facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax2.add_patch(rect)
        ax2.text(bx + bw / 2, by + bh / 2, txt, ha="center", va="center", fontsize=8.0, color="#1A1A1A")
    for yy in (7.75, 5.65, 3.55):
        ax2.annotate("", xy=(5.0, yy - 0.35), xytext=(5.0, yy), arrowprops=dict(arrowstyle="->", lw=2.0, color="#444444"))
    save_fig(fig, "Fig1_Leakage_Audit_and_Framework")

    # --------------------------------------------------------------------------
    # Fig 2: 6-Cohort Performance vs Cover-Hart Bayes Ceilings & 7-Step Ablation
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), gridspec_kw={"width_ratios": [1.15, 1.05]})
    c_names = ["Astragali\n(Root)", "Ziziphi\n(Seed)", "Gastrodia\n(Tuber)", "RDG\n(Stones)", "Luo 2026\n(pre→pst)", "Luo 2026\n(pre→rdry)", "Mendeley\n(43 tabs)"]
    raw_v = [
        ms["suite_a_inhouse_10seed"]["Astragali_Radix"]["Raw_SVM"]["scan_mean"],
        ms["suite_a_inhouse_10seed"]["Ziziphi_Spinosae_Semen"]["Raw_SVM"]["scan_mean"],
        ms["suite_a_inhouse_10seed"]["Gastrodia_elata"]["Raw_SVM"]["scan_mean"],
        ms["suite_b_6cohort_and_ablation"]["RDG_KidneyStones"]["1_Raw"]["scan"],
        ms["suite_b_6cohort_and_ablation"]["Zenodo_Luo2026"]["pre_to_pst"]["raw_scan"],
        ms["suite_b_6cohort_and_ablation"]["Zenodo_Luo2026"]["pre_to_rdry"]["raw_scan"],
        ms["suite_b_6cohort_and_ablation"]["Mendeley_2026"]["1_Raw_an"]["scan"],
    ]
    v3_scan = [
        ms["suite_a_inhouse_10seed"]["Astragali_Radix"]["V3_ShieldNet_Gated"]["scan_mean"],
        ms["suite_a_inhouse_10seed"]["Ziziphi_Spinosae_Semen"]["V3_ShieldNet_Gated"]["scan_mean"],
        ms["suite_a_inhouse_10seed"]["Gastrodia_elata"]["V3_ShieldNet_Gated"]["scan_mean"],
        ms["suite_b_6cohort_and_ablation"]["RDG_KidneyStones"]["7_plus_ObjDist_Gate"]["scan"],
        ms["suite_b_6cohort_and_ablation"]["Zenodo_Luo2026"]["pre_to_pst"]["v3_gated_scan"],
        ms["suite_b_6cohort_and_ablation"]["Zenodo_Luo2026"]["pre_to_rdry"]["v3_gated_scan"],
        ms["suite_b_6cohort_and_ablation"]["Mendeley_2026"]["7_plus_ObjDist_Gate"]["scan"],
    ]
    v3_obj = [
        ms["suite_a_inhouse_10seed"]["Astragali_Radix"]["V3_ShieldNet_Gated"]["pellet_obj_fused_mean"],
        ms["suite_a_inhouse_10seed"]["Ziziphi_Spinosae_Semen"]["V3_ShieldNet_Gated"]["pellet_obj_fused_mean"],
        ms["suite_a_inhouse_10seed"]["Gastrodia_elata"]["V3_ShieldNet_Gated"]["pellet_obj_fused_mean"],
        ms["suite_b_6cohort_and_ablation"]["RDG_KidneyStones"]["7_plus_ObjDist_Gate"]["group_obj_fused"],
        ms["suite_b_6cohort_and_ablation"]["Zenodo_Luo2026"]["pre_to_pst"]["v3_mount_dist_fused"],
        ms["suite_b_6cohort_and_ablation"]["Zenodo_Luo2026"]["pre_to_rdry"]["v3_mount_dist_fused"],
        ms["suite_b_6cohort_and_ablation"]["Mendeley_2026"]["7_plus_ObjDist_Gate"]["group_vote"],
    ]
    ch_ceil = [
        ms["suite_f_oob_bounds_and_yscramble"]["Astragali_Radix"]["scan_cover_hart_ceiling_pct"],
        ms["suite_f_oob_bounds_and_yscramble"]["Ziziphi_Spinosae_Semen"]["scan_cover_hart_ceiling_pct"],
        ms["suite_f_oob_bounds_and_yscramble"]["Gastrodia_elata"]["scan_cover_hart_ceiling_pct"],
        ms["suite_f_oob_bounds_and_yscramble"]["RDG_KidneyStones"]["scan_cover_hart_ceiling_pct"],
        ms["suite_f_oob_bounds_and_yscramble"]["Zenodo_Luo2026_Polymers"]["scan_cover_hart_ceiling_pct"],
        ms["suite_f_oob_bounds_and_yscramble"]["Zenodo_Luo2026_Polymers"]["scan_cover_hart_ceiling_pct"],
        ms["suite_f_oob_bounds_and_yscramble"]["Mendeley_2026_Ginseng"]["scan_cover_hart_ceiling_pct"],
    ]
    x = np.arange(len(c_names))
    w = 0.26
    ax1.bar(x - w, raw_v, width=w, color="#999999", label="Raw Baseline SVM")
    ax1.bar(x, v3_scan, width=w, color="#0072B2", label="THz-ShieldNet V3 (Scan/Pixel)")
    ax1.bar(x + w, v3_obj, width=w, color="#009E73", label="THz-ShieldNet V3 (Object Fused)")
    ax1.plot(x, ch_ceil, "D--", color="#D55E00", markersize=6, linewidth=1.6, label="Cover-Hart 1-NN Bayes Ceiling")
    ax1.axhline(95.0, color="#B2182B", linestyle=":", linewidth=1.4, label="95% Target Line")
    ax1.set_xticks(x)
    ax1.set_xticklabels(c_names, fontsize=8.3)
    ax1.set_ylim(40, 108)
    ax1.set_ylabel("Generalization Accuracy (%)")
    ax1.set_title("A. 6-Cohort Leak-Free Benchmark vs Cover-Hart Bayes Limit")
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: 7-Step Incremental Ablation Ladder
    steps_lbl = ["1.Raw", "2.+V_inv", "3.+Diel/TD", "4.+V_cep", "5.+Prune/MKF", "6.+Stack6", "7.+Obj/Gate"]
    sx = np.arange(7)
    ab = ms["suite_b_6cohort_and_ablation"]
    y_ast = [ab["Astragali_Radix"][k]["scan"] for k in ("1_Raw", "2_plus_Vinv", "3_plus_Vdiel_td", "4_plus_Vcep", "5_plus_BandPrune", "6_plus_DualMKF_Stack6", "7_plus_ObjDist_Gate")]
    y_ziz = [ab["Ziziphi_Spinosae_Semen"][k]["scan"] for k in ("1_Raw", "2_plus_Vinv", "3_plus_Vdiel_td", "4_plus_Vcep", "5_plus_BandPrune", "6_plus_DualMKF_Stack6", "7_plus_ObjDist_Gate")]
    y_gas = [ab["Gastrodia_elata"][k]["scan"] for k in ("1_Raw", "2_plus_Vinv", "3_plus_Vdiel_td", "4_plus_Vcep", "5_plus_BandPrune", "6_plus_DualMKF_Stack6", "7_plus_ObjDist_Gate")]
    y_rdg = [ab["RDG_KidneyStones"][k]["scan"] for k in ("1_Raw", "2_plus_Vinv", "3_plus_Vdiel", "4_plus_Vcep", "5_plus_DualMKF", "6_plus_Stack6", "7_plus_ObjDist_Gate")]

    ax2.plot(sx, y_gas, "o-", color="#009E73", lw=2.2, label="Gastrodia (Tuber, scan)")
    ax2.plot(sx, y_ziz, "s-", color="#0072B2", lw=2.2, label="Ziziphi (Seed, scan)")
    ax2.plot(sx, y_ast, "^-", color="#E69F00", lw=2.2, label="Astragali (Root, scan)")
    ax2.plot(sx, y_rdg, "D-", color="#CC79A7", lw=2.2, label="RDG Stones (LOSO pixel)")
    ax2.axhline(95.0, color="#B2182B", linestyle=":", lw=1.3)
    ax2.set_xticks(sx)
    ax2.set_xticklabels(steps_lbl, rotation=20, ha="right", fontsize=8.3)
    ax2.set_ylim(72, 102)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("B. 7-Step Incremental Ablation Ladder (Seed 42 / LOSO)")
    ax2.legend(loc="lower right", fontsize=8.3, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.35)
    save_fig(fig, "Fig2_6Cohort_Performance_and_Ablation")

    # --------------------------------------------------------------------------
    # Fig 3: Theorem 1 Shift Gate Curve (±30% Raw-TD FFT) & Luo State Shift
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    d_grid = pdata["fft_d_grid"]
    titles_3 = [("Astragali_Radix", "A. Astragali (±30% Thickness FFT)"),
                ("Ziziphi_Spinosae_Semen", "B. Ziziphi (±30% Thickness FFT)"),
                ("Gastrodia_elata", "C. Gastrodia (±30% Thickness FFT)")]
    for ax, (dk, ttl) in zip(axes, titles_3):
        u = pdata[f"fft_{dk}_ungated"]
        g = pdata[f"fft_{dk}_gated"]
        ga = pdata[f"fft_{dk}_gamp"]
        l1 = ax.plot(d_grid, u, "o--", color="#D55E00", lw=2.0, label="Ungated Stacker Acc")
        l2 = ax.plot(d_grid, g, "s-", color="#0072B2", lw=2.4, label="Theorem-1 Gated V3 Acc")
        ax.axvline(1.50, color="#666666", linestyle=":", lw=1.2)
        ax.set_ylim(32, 104)
        ax.set_xlabel("Input FFT Thickness d_in (mm)")
        ax.set_ylabel("Scan Accuracy (%)")
        ax.set_title(ttl)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax_r = ax.twinx()
        l3 = ax_r.plot(d_grid, ga, "d:", color="#009E73", lw=1.8, label="Gate g_amp")
        ax_r.set_ylim(-0.08, 1.15)
        if ax == axes[-1]:
            ax_r.set_ylabel("Gate Weight g_amp", color="#009E73")
        else:
            ax_r.set_yticklabels([])
        ax_r.spines["top"].set_visible(False)
        if ax == axes[0]:
            lns_shared = l1 + l2 + l3
    fig.legend(lns_shared, [l.get_label() for l in lns_shared], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.06), fontsize=9.2, frameon=True)
    save_fig(fig, "Fig3_Theorem1_Shift_Gate_Curve")

    # --------------------------------------------------------------------------
    # Fig 4: Theorem 2 (9-Split JS-OSTTA + OOD Blocking + LOO-Species AUROC)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.0))
    plt.subplots_adjust(wspace=0.25)
    # Panel A: 9-split Extrapolation JS-OSTTA vs baselines
    ih_m = ["Astragali", "Ziziphi", "Gastrodia"]
    dk_m = ["Astragali_Radix", "Ziziphi_Spinosae_Semen", "Gastrodia_elata"]
    frz = [ms["suite_d_ood_js_ostta_and_adulterant"]["inhouse_9_extrap"][d]["Frozen"] for d in dk_m]
    nft = [ms["suite_d_ood_js_ostta_and_adulterant"]["inhouse_9_extrap"][d]["Naive_Full_TTA"] for d in dk_m]
    sa_m = [xfer["transfer3_subspace_alignment_and_transfer4_shot"][f"Extrap9_{d}"]["SubspaceAlignment_SA_mean"] for d in dk_m]
    jst = [ms["suite_d_ood_js_ostta_and_adulterant"]["inhouse_9_extrap"][d]["JS_OSTTA"] for d in dk_m]
    xx = np.arange(3)
    ww = 0.19
    ax1.bar(xx - 1.5*ww, frz, ww, color="#999999", label="Frozen")
    ax1.bar(xx - 0.5*ww, sa_m, ww, color="#D55E00", label="Subspace Align (Neg.)")
    ax1.bar(xx + 0.5*ww, nft, ww, color="#E69F00", label="Naive Full TTA")
    ax1.bar(xx + 1.5*ww, jst, ww, color="#0072B2", label="Theorem-2 JS-OSTTA")
    ax1.set_xticks(xx)
    ax1.set_xticklabels(ih_m)
    ax1.set_ylim(60, 102)
    ax1.set_ylabel("Mean Accuracy Across 9 Extrap Splits (%)")
    ax1.set_title("A. Real dt_p Extrapolation (9 Splits)")
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Real Adulterant Dian-Zaoren & 17-day Yan'an Q_res distributions
    q_id = np.log10(np.maximum(pdata["ood_sz_id_Q"], 1e-3))
    q_di = np.log10(np.maximum(pdata["ood_dian_Q"], 1e-3))
    q_yn = np.log10(np.maximum(pdata["ood_yanan_Q"], 1e-3))
    tau_l = float(np.log10(pdata["ood_tau_q99"][0]))
    ax2.hist(q_id, bins=22, density=True, alpha=0.7, color="#0072B2", label="In-Dist Ziziphi (06-07)")
    ax2.hist(q_yn, bins=20, density=True, alpha=0.65, color="#E69F00", label="Unseen Yan'an (05-21, n=347)")
    ax2.hist(q_di, bins=6, density=True, alpha=0.85, color="#D55E00", label="Adulterant Dian-Zaoren (n=5)")
    ax2.axvline(tau_l, color="#B2182B", linestyle="--", lw=2.0, label=f"99% Gate (tau={pdata['ood_tau_q99'][0]:.2f})")
    ax2.set_ylim(0, 14.5)
    ax2.set_xlabel("log10 Normalized PCA Residual Q / q95")
    ax2.set_ylabel("Density")
    ax2.set_title("B. 100% OOD Adulterant & Drift Blocking")
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: LOO-Species OOD Collapse of LDA T^2 vs Q_res across 3 labs
    labs_ood = ["RDG Stones\n(LOO-Type)", "Luo Polymers\n(LOO-Species)", "Ziziphi vs\nDian-Zaoren"]
    t2_auc = [0.3854, 0.6346, 0.9980]
    q_auc = [0.7656, 0.8262, ms["suite_d_ood_js_ostta_and_adulterant"]["dian_zaoren_adulterant"]["auroc_Q"]]
    xo = np.arange(3)
    ax3.bar(xo - 0.18, t2_auc, 0.34, color="#D55E00", label="Discriminative LDA T^2")
    ax3.bar(xo + 0.18, q_auc, 0.34, color="#009E73", label="Orthogonal PCA Q_res")
    ax3.axhline(0.5, color="#666666", linestyle=":", lw=1.2, label="Random Chance (0.50)")
    for i in range(3):
        ax3.text(xo[i] - 0.18, t2_auc[i] + 0.02, f"{t2_auc[i]:.3f}", ha="center", fontsize=8.3)
        ax3.text(xo[i] + 0.18, q_auc[i] + 0.02, f"{q_auc[i]:.3f}", ha="center", fontsize=8.3, fontweight="bold")
    ax3.set_xticks(xo)
    ax3.set_xticklabels(labs_ood, fontsize=8.8)
    ax3.set_ylim(0, 1.15)
    ax3.set_ylabel("OOD Detection AUROC")
    ax3.set_title("C. LDA T^2 Blind Spot vs PCA Q_res")
    ax3.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    save_fig(fig, "Fig4_Theorem2_OOD_JS_OSTTA")

    # --------------------------------------------------------------------------
    # Fig 5: Theorem 3 Multi-Alpha Group-CV+ Coverage & Singleton Selective Acc
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2))
    co_keys = ["Astragali_Radix", "Ziziphi_Spinosae_Semen", "Gastrodia_elata", "RDG_KidneyStones", "Zenodo_Luo2026_Polymers", "Mendeley_2026_Ginseng"]
    co_lbls = ["Astragali", "Ziziphi", "Gastrodia", "RDG Stones", "Luo 2026", "Mendeley 2026"]
    targets = np.array([95.0, 90.0, 85.0, 80.0])
    al_keys = ["alpha_0.05", "alpha_0.10", "alpha_0.15", "alpha_0.20"]
    cols_c = ["#E69F00", "#0072B2", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
    for ck, cl, col in zip(co_keys, co_lbls, cols_c):
        covs = [ms["suite_e_multi_alpha_conformal"][ck][ak]["group_cv_plus_cov"] for ak in al_keys]
        ax1.plot(targets, covs, "o-", lw=2.0, color=col, label=cl)
    ax1.plot([78, 97], [78, 97], "k--", lw=1.6, label="Theoretical 1-alpha Lower Bound")
    ax1.set_xlim(78, 97)
    ax1.set_ylim(78, 102)
    ax1.set_xlabel("Target Nominal Coverage 1 - alpha (%)")
    ax1.set_ylabel("Empirical Group-CV+ Coverage (%)")
    ax1.set_title("A. Group-CV+ Distribution-Free Coverage Calibration (6 Cohorts)")
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel B: alpha=0.10 Singleton Rate vs Singleton Accuracy vs Set Size
    xc = np.arange(6)
    cov10 = [ms["suite_e_multi_alpha_conformal"][ck]["alpha_0.10"]["group_cv_plus_cov"] for ck in co_keys]
    srate = [ms["suite_e_multi_alpha_conformal"][ck]["alpha_0.10"]["singleton_rate_pct"] for ck in co_keys]
    sacc = [ms["suite_e_multi_alpha_conformal"][ck]["alpha_0.10"]["singleton_acc_pct"] or 0.0 for ck in co_keys]
    sz10 = [ms["suite_e_multi_alpha_conformal"][ck]["alpha_0.10"]["group_cv_plus_size"] for ck in co_keys]
    ax2.bar(xc - 0.22, cov10, 0.22, color="#0072B2", label="Group-CV+ Coverage (%)")
    ax2.bar(xc, srate, 0.22, color="#E69F00", label="Singleton Certainty Rate (%)")
    ax2.bar(xc + 0.22, sacc, 0.22, color="#009E73", label="Singleton Accuracy (%)")
    ax2.axhline(90.0, color="#B2182B", linestyle=":", lw=1.4, label="90% Target (alpha=0.10)")
    for i in range(6):
        ax2.text(xc[i], 103.0, f"|C|={sz10[i]:.2f}", ha="center", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(co_lbls, rotation=15, ha="right", fontsize=8.8)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("B. Selective Certainty & Average Set Size |C(x)| at alpha=0.10")
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    save_fig(fig, "Fig5_Theorem3_Group_CV_Plus_Conformal")

    # --------------------------------------------------------------------------
    # Fig 6: Cross-Domain Transfer Arena Heatmap (7 Transferred Methods × Cohorts)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12.0, 5.8))
    methods_lbl = [
        "T1: Speech DCT Cepstrum + CMVN (Scan/Pixel)",
        "T2: NIR Calibration Transfer EPO-SVM (Scan/Pixel)",
        "T3: Vision Subspace Alignment SA (Neg. Control)",
        "T4: Vision SHOT-ProtoTTA (OOD-Gated)",
        "T5: 6-Expert Cross-Paradigm Stacker (Scan/Pixel)",
        "T6: EEG/Hyperspectral Sub-Band Pruning (Opt)",
        "T7: BCI Object Mean+Std Distribution (Group)",
    ]
    cols_hm = ["Astragali", "Ziziphi", "Gastrodia", "RDG Stones", "Luo (pre→pst)", "Luo (pre→rdry)", "Mendeley 2026"]
    mat = np.full((7, 7), np.nan)
    # T1
    mat[0, :5] = [xfer["transfer1_cepstral_cmvn"]["Astragali_Radix"]["scan"],
                  xfer["transfer1_cepstral_cmvn"]["Ziziphi_Spinosae_Semen"]["scan"],
                  xfer["transfer1_cepstral_cmvn"]["Gastrodia_elata"]["scan"],
                  xfer["transfer1_cepstral_cmvn"]["RDG_KidneyStones"]["pixel"],
                  xfer["transfer1_cepstral_cmvn"]["Luo2026_pre_to_pst"]]
    mat[0, 5] = xfer["transfer1_cepstral_cmvn"]["Luo2026_pre_to_rdry"]
    # T2
    mat[1, :4] = [xfer["transfer2_epo_calibration"]["Astragali_Radix"]["scan"],
                  xfer["transfer2_epo_calibration"]["Ziziphi_Spinosae_Semen"]["scan"],
                  xfer["transfer2_epo_calibration"]["Gastrodia_elata"]["scan"],
                  xfer["transfer2_epo_calibration"]["RDG_KidneyStones"]["pixel"]]
    mat[1, 4] = xfer["transfer2_epo_calibration"]["Luo2026_state_shift"]["r=3"]["pre_to_pst"]
    mat[1, 5] = xfer["transfer2_epo_calibration"]["Luo2026_state_shift"]["r=3"]["pre_to_rdry"]
    # T3 (Extrap9 / Luo shifts)
    mat[2, :3] = [xfer["transfer3_subspace_alignment_and_transfer4_shot"][f"Extrap9_{d}"]["SubspaceAlignment_SA_mean"] for d in dk_m]
    mat[2, 4] = xfer["transfer3_subspace_alignment_and_transfer4_shot"]["Luo_pre_to_pst"]["SubspaceAlignment_SA"]
    mat[2, 5] = xfer["transfer3_subspace_alignment_and_transfer4_shot"]["Luo_pre_to_rdry"]["SubspaceAlignment_SA"]
    # T4
    mat[3, :3] = [xfer["transfer3_subspace_alignment_and_transfer4_shot"][f"Extrap9_{d}"]["SHOT_ProtoTTA_mean"] for d in dk_m]
    mat[3, 4] = xfer["transfer3_subspace_alignment_and_transfer4_shot"]["Luo_pre_to_pst"]["SHOT_ProtoTTA"]
    mat[3, 5] = xfer["transfer3_subspace_alignment_and_transfer4_shot"]["Luo_pre_to_rdry"]["SHOT_ProtoTTA"]
    # T5
    mat[4, :3] = [xfer["transfer5_diverse_stacker"][d]["Stack6_scan_mean"] for d in dk_m]
    mat[4, 3] = xfer["transfer5_diverse_stacker"]["RDG_KidneyStones"]["Stacker_6Exp_pixel"]
    mat[4, 4] = xfer["transfer5_diverse_stacker"]["Luo2026_state_shift"]["pre_to_pst"]["Stacker_6Exp_scan"]
    mat[4, 5] = xfer["transfer5_diverse_stacker"]["Luo2026_state_shift"]["pre_to_rdry"]["Stacker_6Exp_scan"]
    mat[4, 6] = xfer["transfer5_diverse_stacker"]["Mendeley_2026"]["Stacker_6Exp_scan"]
    # T6
    mat[5, 0] = xfer["transfer6_subband_pruning"]["Astragali_Radix"]["0.25-0.80"]["scan"]
    mat[5, 3] = xfer["transfer6_subband_pruning"]["RDG_KidneyStones"]["0.2-2.2"]["pixel"]
    # T7 (Object level)
    mat[6, :3] = [xfer["transfer7_bci_distribution"][d]["obj_ExtraTrees_acc"] for d in dk_m]
    mat[6, 3] = xfer["transfer7_bci_distribution"]["RDG_KidneyStones"]["obj_ExtraTrees_acc"]
    mat[6, 4] = xfer["transfer7_bci_distribution"]["Zenodo_Luo2026"]["pre_to_pst_ExtraTrees_acc"]
    mat[6, 5] = xfer["transfer7_bci_distribution"]["Zenodo_Luo2026"]["pre_to_rdry_ExtraTrees_acc"]
    mat[6, 6] = xfer["transfer7_bci_distribution"]["Mendeley_2026"]["obj_ExtraTrees_acc"]

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad("#F0F0F0")
    im = ax.imshow(mat, cmap=cmap, vmin=45, vmax=100, aspect="auto")
    for r in range(7):
        for c in range(7):
            val = mat[r, c]
            txt = "—" if np.isnan(val) else f"{val:.1f}%"
            tc = "white" if (not np.isnan(val) and val > 80) else "#222222"
            ax.text(c, r, txt, ha="center", va="center", color=tc, fontsize=9.2, fontweight="bold" if not np.isnan(val) and val >= 95 else "normal")
    ax.set_xticks(np.arange(7))
    ax.set_xticklabels(cols_hm, fontsize=9.5)
    ax.set_yticks(np.arange(7))
    ax.set_yticklabels(methods_lbl, fontsize=9.2)
    ax.set_title("7 Cross-Domain Method Transfers Across 6 THz-TDS Cohorts (Highlighting Positive & Negative Transfers)")
    fig.colorbar(im, ax=ax, label="Accuracy (%)")
    save_fig(fig, "Fig6_Cross_Domain_Transfer_Heatmap")

    # --------------------------------------------------------------------------
    # Fig 7: 100-Iteration Group Y-Scrambling & Learned Multi-View Kernel Weights
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0))
    cols_y = ["#E69F00", "#0072B2", "#009E73"]
    for dk, lbl, col in zip(dk_m, ["Astragali (K=4)", "Ziziphi (K=5)", "Gastrodia (K=4)"], cols_y):
        arr = pdata[f"yscram_{dk}"]
        obs = ms["suite_a_inhouse_10seed"][dk]["V3_ShieldNet_Gated"]["scan_mean"]
        ax1.hist(arr, bins=16, alpha=0.55, color=col, edgecolor="white", label=f"{lbl} Null (mean={arr.mean():.1f}%)")
        ax1.axvline(obs, color=col, linestyle="--", lw=2.3, label=f"{lbl} V3 Observed ({obs:.2f}%, p=0.0099)")
    ax1.set_xlim(8, 104)
    ax1.set_xlabel("Out-of-Group Scan Accuracy (%)")
    ax1.set_ylabel("Count (100 Group Permutations)")
    ax1.set_title("A. 100-Iteration Group-Permuted Y-Scrambling (p = 0.0099)")
    ax1.legend(loc="upper center", fontsize=7.8, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Learned Kernel View Weights by Material Morphology
    views_order = ["V_inv", "V_diel", "V_amp", "V_cep", "V_td"]
    v_cols = ["#0072B2", "#56B4E9", "#E69F00", "#CC79A7", "#009E73"]
    mat_lbls = ["Astragali\n(Fibrous Root)", "Ziziphi\n(Lipid Seed)", "Gastrodia\n(Crystalline Tuber)", "RDG Stones\n(Mineral)"]
    w_rows = []
    for dk in dk_m:
        kw = ms["suite_a_inhouse_10seed"][dk]["stats"]["mean_kernel_weights"]
        w_rows.append([kw.get(v, 0.0) for v in views_order])
    # Exact RDG mean weights printed in Suite B2
    w_rows.append([0.263, 0.213, 0.163, 0.363, 0.0])
    w_arr = np.array(w_rows)
    bottom = np.zeros(4)
    xm = np.arange(4)
    for vi, (vk, vc) in enumerate(zip(views_order, v_cols)):
        ax2.bar(xm, w_arr[:, vi], bottom=bottom, width=0.55, color=vc, edgecolor="white", label=vk)
        for ri in range(4):
            if w_arr[ri, vi] >= 0.09:
                ax2.text(xm[ri], bottom[ri] + w_arr[ri, vi] / 2, f"{w_arr[ri, vi]:.2f}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += w_arr[:, vi]
    ax2.set_xticks(xm)
    ax2.set_xticklabels(mat_lbls, fontsize=9.2)
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Inner-CV Selected Kernel Weight")
    ax2.set_title("B. Adaptive View Weighting by Physical Matrix Morphology")
    ax2.legend(loc="upper right", ncol=5, fontsize=8.0, frameon=True)
    save_fig(fig, "Fig7_YScrambling_and_Kernel_Weights")
    print(f"[DONE] Generated all 7 publication-grade figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
