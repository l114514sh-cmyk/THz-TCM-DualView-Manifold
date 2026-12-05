# -*- coding: utf-8 -*-
"""Generate all 7 publication-grade 300-DPI figures (PNG + PDF) for ISG-MKF V4.1."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
V4_DIR = PROJECT_DIR / "05_实验结果" / "V4_Master"
FIG_DIR = V4_DIR / "Figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.2,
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
    ms = json.loads((V4_DIR / "V4_Master_Summary.json").read_text(encoding="utf-8"))
    up = json.loads((V4_DIR / "V41_Upgrades_Summary.json").read_text(encoding="utf-8"))
    pdata = np.load(V4_DIR / "V4_Plot_Data.npz")
    phys = np.load(V4_DIR / "V41_Physics_Plot_Data.npz")

    s1 = ms["suite1_main_benchmark_and_yscramble"]
    s2 = ms["suite2_fft_and_mixed_contamination"]
    s4 = ms["suite4_group_cv_plus_conformal"]

    dk_list = ["Astragali_Radix", "Ziziphi_Spinosae_Semen", "Gastrodia_elata"]
    dk_short = ["Astragali (Root)", "Ziziphi (Seed)", "Gastrodia (Tuber)"]
    dk_cols = ["#E69F00", "#0072B2", "#009E73"]

    # --------------------------------------------------------------------------
    # Fig 1: Physical THz-TDS Spectra, Dynamic Range, and ±30% Thickness Distortion
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.6))
    plt.subplots_adjust(hspace=0.33, wspace=0.22)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    for dk, lbl, col in zip(dk_list, dk_short, dk_cols):
        f = phys[f"{dk}_freq"]
        am, asd = phys[f"{dk}_alpha_mean"], phys[f"{dk}_alpha_sd"]
        nm, nsd = phys[f"{dk}_n_mean"], phys[f"{dk}_n_sd"]
        ax_a.plot(f, am, lw=2.0, color=col, label=lbl)
        ax_a.fill_between(f, am - asd, am + asd, color=col, alpha=0.14)
        ax_b.plot(f, nm, lw=2.0, color=col, label=lbl)
        ax_b.fill_between(f, nm - nsd, nm + nsd, color=col, alpha=0.14)
        ax_c.plot(f, phys[f"{dk}_dr_sam_mean"], lw=2.0, color=col, label=f"{lbl} Pellet DR")

    ax_c.plot(phys["Astragali_Radix_freq"], phys["Astragali_Radix_dr_ref_mean"], "k--", lw=1.6, label="Empty N2 Reference DR")
    for fh, col, lbl in [(0.798, "#0072B2", "Ziziphi f_hi=0.80"), (0.840, "#E69F00", "Astragali f_hi=0.84"), (0.944, "#009E73", "Gastrodia f_hi=0.94")]:
        ax_c.axvline(fh, color=col, linestyle=":", lw=1.6, label=lbl)

    ax_a.set_title("A. Absorption Coefficient α(f) Across Matrices (Mean ± SD)")
    ax_a.set_xlabel("Frequency (THz)"); ax_a.set_ylabel("Absorption Coefficient α (cm⁻¹)")
    ax_a.set_xlim(0.22, 1.04); ax_a.grid(True, linestyle="--", alpha=0.35); ax_a.legend(loc="upper left", frameon=True)

    ax_b.set_title("B. Refractive Index Dispersion n(f) (Mean ± SD)")
    ax_b.set_xlabel("Frequency (THz)"); ax_b.set_ylabel("Refractive Index n(f)")
    ax_b.set_xlim(0.22, 1.04); ax_b.grid(True, linestyle="--", alpha=0.35); ax_b.legend(loc="upper right", frameon=True)

    ax_c.set_title("C. Jepsen Dynamic Range Roll-Off & Pruned Cutoffs")
    ax_c.set_xlabel("Frequency (THz)"); ax_c.set_ylabel("Dynamic Range DR (dB)")
    ax_c.set_xlim(0.22, 1.04); ax_c.set_ylim(18, 92); ax_c.grid(True, linestyle="--", alpha=0.35)
    ax_c.legend(loc="lower left", ncol=2, fontsize=7.6, frameon=True)

    # Panel D: Single Astragali pellet raw alpha(f) vs thickness-invariant rho_TF(f) across d_in in {1.05, 1.50, 1.95} mm
    f_rep = phys["Astragali_Radix_freq"]
    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    for dm, ls, col in [("1.05", "--", "#D55E00"), ("1.50", "-", "#1F2937"), ("1.95", ":", "#0072B2")]:
        ax_d.plot(f_rep, phys[f"rep_alpha_{dm}"], linestyle=ls, lw=1.9, color=col, label=f"Raw α(f), d_in={dm} mm")
    for dm, ls in [("1.05", "--"), ("1.50", "-"), ("1.95", ":")]:
        ax_d2.plot(f_rep, phys[f"rep_rho_{dm}"], linestyle=ls, lw=2.0, color="#009E73", alpha=0.90,
                   label="ρ_TF(f) (collapsed)" if dm == "1.50" else None)
    ax_d.set_title("D. ±30% FFT Mismatch on Raw α(f) vs Invariant ρ_TF(f)")
    ax_d.set_xlabel("Frequency (THz)"); ax_d.set_ylabel("Raw Absorption α (cm⁻¹)", color="#1F2937")
    ax_d2.set_ylabel("Ratio ρ_TF = α / max(n−1, 0.05) (cm⁻¹)", color="#009E73")
    ax_d.set_xlim(0.22, 1.04); ax_d.grid(True, linestyle="--", alpha=0.35)
    h1, l1 = ax_d.get_legend_handles_labels(); h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.9, frameon=True)
    save_fig(fig, "Fig1_Physical_THz_Spectra_DR_and_Thickness_Distortion")

    # --------------------------------------------------------------------------
    # Fig 2: Clean Apples-to-Apples Leakage Audit (Uniform RBF-SVM) + ISG-MKF Architecture
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    lk = up["clean_leakage_audit"]
    lk_keys = ["Astragali_Radix", "Ziziphi_Spinosae_Semen", "Gastrodia_elata", "RDG_KidneyStones", "Luo_2026_PreStateOnly", "Mendeley_2026"]
    cohorts_f2 = ["Astragali\n(80 pellets)", "Ziziphi\n(100 pellets)", "Gastrodia\n(82 pellets)",
                  "RDG Stones\n(16 stones)", "Luo 2026 pre\n(26 mounts)", "Mendeley 2026\n(43 tablets)"]
    leaky_acc = [lk[k]["random_scan_acc"] for k in lk_keys]
    clean_acc = [lk[k]["grouped_scan_acc"] for k in lk_keys]
    x = np.arange(6)
    w = 0.36
    ax1.bar(x - w / 2, leaky_acc, w, color="#D55E00", alpha=0.88, label="Random Scan/Pixel CV (Leaky)")
    ax1.bar(x + w / 2, clean_acc, w, color="#0072B2", alpha=0.92, label="Object-Grouped CV (Leak-Free)")
    for i in range(6):
        gap = lk[lk_keys[i]]["inflation_pct"]
        lbl = f"−{gap:.1f}%" if gap > 0 else "0.0%"
        ax1.text(x[i] + w / 2, clean_acc[i] + 1.4, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#B2182B")
    ax1.set_xticks(x); ax1.set_xticklabels(cohorts_f2, fontsize=8.4)
    ax1.set_ylim(45, 112); ax1.set_ylabel("RBF-SVM Accuracy (%)")
    ax1.set_title("A. Same-Classifier Replicate/Pixel Leakage Inflation Across 6 Cohorts")
    ax1.legend(loc="lower left", frameon=True); ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2.axis("off"); ax2.set_xlim(0, 10); ax2.set_ylim(0, 10)
    ax2.set_title("B. Lean 3-Pillar ISG-MKF Pipeline")
    boxes = [
        (0.2, 7.6, 9.6, 1.7, "#EBF3FA", "#0072B2", "1. Leakage-Audited Protocol & Matrix Diagnostics\nObject-Disjoint Nested CV | OOF Fisher SNR | 100-Perm Group Y-Scramble"),
        (0.2, 5.1, 9.6, 2.0, "#EEF7F0", "#009E73", "2A. 3 Intra-Sample Views + Inner-CV Bandwidth Pruning\nV_inv (SNV+SG+rho_TF+Detrend) | V_diel | V_amp -> Dual-Metric SVM (L2+L1)"),
        (0.2, 2.7, 9.6, 1.9, "#FFF4E6", "#E69F00", "2B. Per-Specimen Inductive Gate (batch_size = 1 & Mixed Lots)\nD_amp(x) vs Training Centroids -> g_ind(x) * p_MKF + (1 - g_ind(x)) * p_inv"),
        (0.2, 0.4, 9.6, 1.8, "#F8EDF5", "#CC79A7", "3. Nullspace-Aware OOD Filtering & Conformal Sets\nPCA-Q + U_prob Screening | Filtered JS-TTA (dt_p) | Group-CV+ Coverage"),
    ]
    for bx, by, bw, bh, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.14,rounding_size=0.25", facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax2.add_patch(rect)
        ax2.text(bx + bw / 2, by + bh / 2, txt, ha="center", va="center", fontsize=8.0, color="#1A1A1A")
    for yy in (7.55, 5.05, 2.65):
        ax2.annotate("", xy=(5.0, yy - 0.35), xytext=(5.0, yy), arrowprops=dict(arrowstyle="->", lw=1.8, color="#444444"))
    save_fig(fig, "Fig2_Leakage_Audit_and_ISG_MKF_Architecture")

    # --------------------------------------------------------------------------
    # Fig 3: 6-Cohort Benchmark (with External Baselines) + Aligned 10-Seed 4-Step Ablation + OOF SNR
    # --------------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.0), gridspec_kw={"width_ratios": [1.45, 1.0, 0.78]})
    ih = s1["inhouse_10seed"]
    pub = s1["public_cohorts"]
    ext_in = up["external_baselines_inhouse_10seed"]
    ext_pub = up["external_baselines_public_and_fills"]

    c_lbls = ["Astragali", "Ziziphi", "Gastrodia", "RDG Stones", "Luo (pst)", "Luo (rdry)", "Mendeley"]
    raw_v = [ih[d]["Raw_SVM"]["scan_mean"] for d in dk_list] + [pub["RDG_KidneyStones"]["Raw_pixel"], pub["Zenodo_Luo2026"]["pre_to_pst"]["Raw_SVM_scan"], pub["Zenodo_Luo2026"]["pre_to_rdry"]["Raw_SVM_scan"], pub["Mendeley_2026"]["Raw_scan"]]
    pls_v = [ext_in[d]["PLS_DA"]["scan_mean"] for d in dk_list] + [ext_pub["RDG_KidneyStones"]["PLS_DA_pixel"], ext_pub["Zenodo_Luo2026"]["pre_to_pst"]["PLS_DA_scan"], ext_pub["Zenodo_Luo2026"]["pre_to_rdry"]["PLS_DA_scan"], ext_pub["Mendeley_2026"]["PLS_DA_scan"]]
    rf_v = [ext_in[d]["Random_Forest"]["scan_mean"] for d in dk_list] + [ext_pub["RDG_KidneyStones"]["RF_pixel"], ext_pub["Zenodo_Luo2026"]["pre_to_pst"]["RF_scan"], ext_pub["Zenodo_Luo2026"]["pre_to_rdry"]["RF_scan"], ext_pub["Mendeley_2026"]["RF_scan"]]
    mlp_v = [ext_in[d]["Reg_MLP"]["scan_mean"] for d in dk_list] + [ext_pub["RDG_KidneyStones"]["MLP_pixel"], ext_pub["Zenodo_Luo2026"]["pre_to_pst"]["MLP_scan"], ext_pub["Zenodo_Luo2026"]["pre_to_rdry"]["MLP_scan"], ext_pub["Mendeley_2026"]["MLP_scan"]]
    inv_v = [ih[d]["V_inv_Only"]["scan_mean"] for d in dk_list] + [pub["RDG_KidneyStones"]["V_inv_pixel"], pub["Zenodo_Luo2026"]["pre_to_pst"]["V_inv_scan"], pub["Zenodo_Luo2026"]["pre_to_rdry"]["V_inv_scan"], pub["Mendeley_2026"]["V_inv_scan"]]
    v4_v = [ih[d]["ISG_MKF"]["scan_mean"] for d in dk_list] + [pub["RDG_KidneyStones"]["ISG_MKF_pixel"], pub["Zenodo_Luo2026"]["pre_to_pst"]["ISG_MKF_scan"], pub["Zenodo_Luo2026"]["pre_to_rdry"]["ISG_MKF_scan"], pub["Mendeley_2026"]["ISG_MKF_scan"]]

    xc = np.arange(7)
    ww = 0.13
    ax1.bar(xc - 2.5*ww, raw_v, ww, color="#999999", label="Raw SVM")
    ax1.bar(xc - 1.5*ww, pls_v, ww, color="#56B4E9", label="PLS-DA")
    ax1.bar(xc - 0.5*ww, rf_v, ww, color="#CC79A7", label="Random Forest")
    ax1.bar(xc + 0.5*ww, mlp_v, ww, color="#009E73", label="Reg-MLP")
    ax1.bar(xc + 1.5*ww, inv_v, ww, color="#E69F00", label="Single V_inv")
    ax1.bar(xc + 2.5*ww, v4_v, ww, color="#0072B2", label="ISG-MKF (Ours)")
    ax1.set_xticks(xc); ax1.set_xticklabels(c_lbls, rotation=20, ha="right", fontsize=8.4)
    ax1.set_ylim(40, 106); ax1.set_ylabel("Scan / Pixel Accuracy (%)")
    ax1.set_title("A. 6-Cohort Benchmark vs External Baselines")
    ax1.legend(loc="lower left", ncol=2, fontsize=7.4, frameon=True); ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Aligned 10-Seed 4-Step Ablation
    ab10 = up["aligned_10seed_4step_ablation"]
    sx = np.arange(4)
    steps_k = ("1_Vamp", "2_Vamp_plus_Vinv", "3_3View_plus_Prune", "4_ISG_MKF")
    for dk, lbl, mk, col in [
        ("Gastrodia_elata", "Gastrodia (10-seed)", "o-", "#009E73"),
        ("Ziziphi_Spinosae_Semen", "Ziziphi (10-seed)", "s-", "#0072B2"),
        ("Astragali_Radix", "Astragali (10-seed)", "^-", "#E69F00"),
        ("RDG_KidneyStones", "RDG Stones (4-fold)", "D-", "#CC79A7"),
    ]:
        ax2.plot(sx, [ab10[dk][sk]["scan_mean"] for sk in steps_k], mk, color=col, lw=2.2, label=lbl)
    ax2.set_xticks(sx); ax2.set_xticklabels(["1.V_amp", "2.+V_inv", "3.+Diel/Prune", "4.ISG-MKF"], fontsize=8.3)
    ax2.set_ylim(72, 102); ax2.set_ylabel("Scan / Pixel Accuracy (%)")
    ax2.set_title("B. Aligned 10-Seed 4-Step Ablation")
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True); ax2.grid(True, linestyle="--", alpha=0.35)

    # Panel C: OOF Fisher SNR
    snr_keys = ["Mendeley_2026", "Astragali_Radix", "RDG_KidneyStones", "Zenodo_Luo2026", "Ziziphi_Spinosae_Semen", "Gastrodia_elata"]
    snr_lbls = ["Mendeley", "Astragali", "RDG", "Luo 2026", "Ziziphi", "Gastrodia"]
    snr_vals = [s1["oof_fisher_snr"][k] for k in snr_keys]
    ys = np.arange(6)
    ax3.barh(ys, np.log10(np.maximum(snr_vals, 1e-3) + 1.0), color=["#D55E00", "#E69F00", "#CC79A7", "#56B4E9", "#0072B2", "#009E73"])
    for yi, sv in enumerate(snr_vals):
        ax3.text(np.log10(sv + 1.0) + 0.04, yi, f"{sv:.2f}", va="center", fontsize=8.3, fontweight="bold")
    ax3.set_yticks(ys); ax3.set_yticklabels(snr_lbls, fontsize=8.5)
    ax3.set_xlim(0, 2.20); ax3.set_xlabel("log10(OOF Fisher SNR + 1)")
    ax3.set_title("C. Out-of-Fold SNR"); ax3.grid(axis="x", linestyle="--", alpha=0.35)
    save_fig(fig, "Fig3_6Cohort_Benchmark_and_4Step_Ablation")

    # --------------------------------------------------------------------------
    # Fig 4: Inductive Gate (±30% FFT + Mixed Contamination + eta/tau Sensitivity)
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(3, 3, figsize=(16.0, 11.4))
    plt.subplots_adjust(hspace=0.38, wspace=0.25)
    d_grid = pdata["fft_d_grid"]
    etas = [2, 4, 6, 10, 15]
    gs_sw = up["gate_sensitivity_sweep"]

    for ci, (dk, tn) in enumerate(zip(dk_list, dk_short)):
        # Row 0: ±30% FFT Mismatch
        ax = axes[0, ci]
        ax.plot(d_grid, pdata[f"fft_{dk}_u"], "o--", color="#D55E00", lw=1.8, label="Ungated MKF")
        ax.plot(d_grid, pdata[f"fft_{dk}_i"], "s-", color="#0072B2", lw=2.2, label="ISG-MKF (Per-Obj Gate)")
        ax.plot(d_grid, pdata[f"fft_{dk}_s1"], "^:", color="#009E73", lw=1.8, label="ISG-MKF (batch_size=1)")
        ax.axvline(1.50, color="#666666", linestyle=":", lw=1.1)
        ax.set_ylim(30, 104); ax.set_xlabel("Assumed FFT Thickness d_in (mm)")
        if ci == 0:
            ax.set_ylabel("Scan Accuracy (%)")
            ax.legend(loc="lower center", fontsize=7.6, frameon=True)
        ax.set_title(f"{chr(65+ci)}. {tn}: ±30% FFT Mismatch"); ax.grid(True, linestyle="--", alpha=0.35)

        # Row 1: Mixed-Batch Contamination (5%..100%)
        axm = axes[1, ci]
        mix_k = ["5pct", "10pct", "20pct", "50pct", "100pct"]
        mx = np.arange(5)
        abn_u = [s2["mixed_batch_contamination"][dk][k]["abn_ungated"] for k in mix_k]
        abn_b = [s2["mixed_batch_contamination"][dk][k]["abn_batch_gate"] for k in mix_k]
        abn_i = [s2["mixed_batch_contamination"][dk][k]["abn_ind_gate"] for k in mix_k]
        axm.plot(mx, abn_u, "o--", color="#999999", lw=1.7, label="Abnormal Acc: Ungated")
        axm.plot(mx, abn_b, "d--", color="#D55E00", lw=2.0, label="Abnormal Acc: Batch-Mean Gate")
        axm.plot(mx, abn_i, "s-", color="#0072B2", lw=2.4, label="Abnormal Acc: Inductive Gate")
        axm.set_xticks(mx); axm.set_xticklabels(["5%", "10%", "20%", "50%", "100%"])
        axm.set_ylim(30, 104); axm.set_xlabel("Abnormal Pellet Contamination Ratio")
        if ci == 0:
            axm.set_ylabel("Abnormal-Pellet Accuracy (%)")
            axm.legend(loc="lower right", fontsize=7.6, frameon=True)
        axm.set_title(f"{chr(68+ci)}. {tn}: Mixed-Batch Isolation"); axm.grid(True, linestyle="--", alpha=0.35)

        # Row 2: Gate Slope eta & Threshold tm Sensitivity on Transition Point (1.80 mm)
        axs = axes[2, ci]
        cln_150 = [gs_sw[dk][f"eta_{e}_tm_1.00"]["acc_150_clean"] for e in etas]
        obj_tm10 = [gs_sw[dk][f"eta_{e}_tm_1.00"]["acc_180_obj"] for e in etas]
        bs1_tm10 = [gs_sw[dk][f"eta_{e}_tm_1.00"]["acc_180_bs1"] for e in etas]
        bs1_tm125 = [gs_sw[dk][f"eta_{e}_tm_1.25"]["acc_180_bs1"] for e in etas]
        axs.plot(etas, cln_150, "k--", lw=1.6, label="Clean 1.50 mm (tm=1.00)")
        axs.plot(etas, obj_tm10, "s-", color="#0072B2", lw=2.1, label="1.80 mm Per-Obj (tm=1.00)")
        axs.plot(etas, bs1_tm10, "^-", color="#009E73", lw=2.0, label="1.80 mm bs=1 (tm=1.00)")
        axs.plot(etas, bs1_tm125, "o:", color="#D55E00", lw=1.8, label="1.80 mm bs=1 (tm=1.25, def.)")
        axs.set_xticks(etas); axs.set_ylim(45, 103); axs.set_xlabel("Gate Slope η")
        if ci == 0:
            axs.set_ylabel("Scan Accuracy (%)")
            axs.legend(loc="lower right", ncol=2, fontsize=6.9, frameon=True)
        axs.set_title(f"{chr(71+ci)}. {tn}: η & τ Sensitivity at 1.80 mm"); axs.grid(True, linestyle="--", alpha=0.35)
    save_fig(fig, "Fig4_Inductive_Gate_FFT_Mixed_and_Sensitivity")

    # --------------------------------------------------------------------------
    # Fig 5: 21-Class Within-Lab OOD (incl. DD-SIMCA & PLS-DA) + Joint Q+U JS-TTA
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.2), gridspec_kw={"width_ratios": [1.22, 1.0]})
    ood21 = up["expanded_within_lab_ood_21"]
    labs_k = ["Astragali_Radix", "Ziziphi_Spinosae_Semen", "Gastrodia_elata", "RDG_KidneyStones", "Zenodo_Luo2026"]
    labs_l = ["Astragali\n(4 lots)", "Ziziphi\n(5 lots)", "Gastrodia\n(4 lots)", "RDG Stones\n(4 types)", "Luo 2026\n(4 polymers)"]
    xo = np.arange(5); wo = 0.16
    for idx, (m_k, lbl, col) in enumerate([
        ("LDA_T2", "LDA T²", "#D55E00"),
        ("PLS_T2Q", "PLS-DA (T²+Q)", "#CC79A7"),
        ("DD_SIMCA", "DD-SIMCA", "#E69F00"),
        ("PCA_Q", "PCA Q_res", "#009E73"),
        ("U_prob", "Kernel U_prob", "#0072B2"),
    ]):
        vals = [ood21[k]["mean_AUROC"][m_k] for k in labs_k]
        ax1.bar(xo + (idx - 2) * wo, vals, wo, color=col, label=lbl)
    ax1.axhline(0.5, color="#555555", linestyle=":", lw=1.2, label="Chance (0.50)")
    ax1.set_xticks(xo); ax1.set_xticklabels(labs_l, fontsize=8.6)
    ax1.set_ylim(0, 1.12); ax1.set_ylabel("Object-Level OOD AUROC")
    ax1.set_title("A. Within-Lab Leave-One-Class-Out OOD (21 Classes, Zero Drift)")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.7, frameon=True); ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: 20% OOD Contaminated Real Physical Thin<->Thick Adaptation
    s3b = up["suite3b_joint_qu_tta"]
    xt = np.arange(3); wt = 0.155
    t_lbl = ["Astragali\n(Δt_p shift, 20% OOD)", "Ziziphi\n(Δt_p shift, 20% OOD)", "Gastrodia\n(Δt_p shift, 20% OOD)"]
    for idx, (m_k, lbl, col) in enumerate([
        ("ID_Frozen", "Frozen Baseline", "#999999"),
        ("ID_Naive_Full_TTA", "Naive Full TTA", "#D55E00"),
        ("ID_BatchMedian_TTA", "Batch-Median TTA", "#E69F00"),
        ("ID_PCAQ_JSTTA", "PCA-Q JS-TTA", "#009E73"),
        ("ID_Joint_QU_JSTTA", "Joint (Q+U) JS-TTA", "#0072B2"),
    ]):
        vals = [s3b[k]["ood_20pct"][m_k] for k in dk_list]
        ax2.bar(xt + (idx - 2) * wt, vals, wt, color=col, label=lbl)
    for i, k in enumerate(dk_list):
        r_q = s3b[k]["ood_20pct"]["OOD_Reject_Q_pct"]
        r_qu = s3b[k]["ood_20pct"]["OOD_Reject_QU_pct"]
        top_y = max(s3b[k]["ood_20pct"]["ID_Joint_QU_JSTTA"], s3b[k]["ood_20pct"]["ID_PCAQ_JSTTA"]) + 0.5
        ax2.text(xt[i] + wt * 1.4, top_y, f"Rej:\nQ={r_q:.0f}%\nQU={r_qu:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0B3C5D")
    ax2.set_xticks(xt); ax2.set_xticklabels(t_lbl, fontsize=8.6)
    ax2.set_ylim(75, 102.5); ax2.set_ylabel("In-Distribution Accuracy (%)")
    ax2.set_title("B. Physical Δt_p Adaptation Under 20% OOD Contamination")
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True); ax2.grid(axis="y", linestyle="--", alpha=0.35)
    save_fig(fig, "Fig5_WithinLab_OOD_T2_DDSIMCA_and_Filtered_JSTTA")

    # --------------------------------------------------------------------------
    # Fig 6: Multi-Alpha Group-CV+ Calibration Across 6 Cohorts
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0))
    co_keys = ["Astragali_Radix", "Ziziphi_Spinosae_Semen", "Gastrodia_elata", "RDG_KidneyStones", "Zenodo_Luo2026_Polymers", "Mendeley_2026_Ginseng"]
    co_lbls = ["Astragali", "Ziziphi", "Gastrodia", "RDG Stones", "Luo 2026", "Mendeley 2026"]
    targets = np.array([95.0, 90.0, 85.0, 80.0])
    al_keys = ["alpha_0.05", "alpha_0.10", "alpha_0.15", "alpha_0.20"]
    cols_c = ["#E69F00", "#0072B2", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
    for ck, cl, col in zip(co_keys, co_lbls, cols_c):
        ax1.plot(targets, [s4[ck][ak]["group_cv_plus_cov"] for ak in al_keys], "o-", lw=2.0, color=col, label=cl)
    ax1.plot([78, 97], [78, 97], "k--", lw=1.6, label="Nominal 1 − α")
    ax1.set_xlim(78, 97); ax1.set_ylim(78, 102)
    ax1.set_xlabel("Nominal Coverage 1 − α (%)"); ax1.set_ylabel("Empirical Group-CV+ Coverage (%)")
    ax1.set_title("A. Group-CV+ Calibration Across 6 Cohorts"); ax1.legend(loc="lower right", fontsize=8.3, frameon=True); ax1.grid(True, linestyle="--", alpha=0.35)

    xg = np.arange(6)
    cov10 = [s4[ck]["alpha_0.10"]["group_cv_plus_cov"] for ck in co_keys]
    srate = [s4[ck]["alpha_0.10"]["singleton_rate_pct"] for ck in co_keys]
    sacc = [s4[ck]["alpha_0.10"]["singleton_acc_pct"] or 0.0 for ck in co_keys]
    sz10 = [s4[ck]["alpha_0.10"]["group_cv_plus_size"] for ck in co_keys]
    ax2.bar(xg - 0.22, cov10, 0.22, color="#0072B2", label="Group-CV+ Coverage (%)")
    ax2.bar(xg, srate, 0.22, color="#E69F00", label="Singleton Rate (%)")
    ax2.bar(xg + 0.22, sacc, 0.22, color="#009E73", label="Singleton Accuracy (%)")
    ax2.axhline(90.0, color="#B2182B", linestyle=":", lw=1.3, label="90% Target")
    for i in range(6):
        ax2.text(xg[i], 103.0, f"|C|={sz10[i]:.2f}", ha="center", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(xg); ax2.set_xticklabels(co_lbls, rotation=15, ha="right", fontsize=8.6)
    ax2.set_ylim(0, 112); ax2.set_ylabel("Percentage (%)")
    ax2.set_title("B. Selective Certainty & Set Size |C(x)| (α=0.10)")
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True); ax2.grid(axis="y", linestyle="--", alpha=0.35)
    save_fig(fig, "Fig6_Group_CV_Plus_Conformal_Calibration")

    # --------------------------------------------------------------------------
    # Fig 7: 100-Iteration Group Y-Scrambling & Adaptive 3-View Kernel Weights
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.9))
    for dk, lbl, col in zip(dk_list, ["Astragali (K=4)", "Ziziphi (K=5)", "Gastrodia (K=4)"], dk_cols):
        arr = pdata[f"yscram_{dk}"]
        obs = s1["inhouse_10seed"][dk]["ISG_MKF"]["scan_mean"]
        ax1.hist(arr, bins=16, alpha=0.55, color=col, edgecolor="white", label=f"{lbl} Null (mean={arr.mean():.1f}%)")
        ax1.axvline(obs, color=col, linestyle="--", lw=2.2, label=f"{lbl} ISG-MKF ({obs:.2f}%, p=0.0099)")
    ax1.set_xlim(8, 104); ax1.set_xlabel("Out-of-Group Scan Accuracy (%)"); ax1.set_ylabel("Count (100 Permutations)")
    ax1.set_title("A. 100-Iteration Group Y-Scrambling (p = 0.0099)")
    ax1.legend(loc="upper center", fontsize=7.8, frameon=True); ax1.grid(axis="y", linestyle="--", alpha=0.35)

    v_order = ["V_inv", "V_diel", "V_amp"]
    v_cols = ["#0072B2", "#56B4E9", "#E69F00"]
    m_lbls = ["Astragali\n(mean f_hi=0.84)", "Ziziphi\n(mean f_hi=0.80)", "Gastrodia\n(mean f_hi=0.94)", "RDG Stones\n(Full Band)"]
    w_rows = [[s1["inhouse_10seed"][dk]["stats"]["mean_kernel_weights"][v] for v in v_order] for dk in dk_list]
    rw = s1["public_cohorts"]["RDG_KidneyStones"]["mean_weights"]
    w_rows.append([rw[v] for v in v_order])
    w_arr = np.array(w_rows)
    bot = np.zeros(4); xm = np.arange(4)
    for vk, vc, vi in zip(v_order, v_cols, range(3)):
        ax2.bar(xm, w_arr[:, vi], bottom=bot, width=0.52, color=vc, edgecolor="white", label=vk)
        for ri in range(4):
            ax2.text(xm[ri], bot[ri] + w_arr[ri, vi] / 2, f"{w_arr[ri, vi]:.2f}", ha="center", va="center", color="white", fontsize=9.0, fontweight="bold")
        bot += w_arr[:, vi]
    ax2.set_xticks(xm); ax2.set_xticklabels(m_lbls, fontsize=9.0)
    ax2.set_ylim(0, 1.12); ax2.set_ylabel("Inner-CV Selected View Weight")
    ax2.set_title("B. Adaptive View Weights & 50-Fold Mean Cutoffs")
    ax2.legend(loc="upper right", ncol=3, fontsize=8.5, frameon=True)
    save_fig(fig, "Fig7_YScrambling_and_Adaptive_View_Weights")
    print(f"[DONE] Generated 7 V4.1 figures (PNG + PDF) in {FIG_DIR}")


if __name__ == "__main__":
    main()
