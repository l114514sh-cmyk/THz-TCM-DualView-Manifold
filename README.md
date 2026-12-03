# Thickness-Resilient, Repeatability-Guided Terahertz Chemometrics with Conformal and Out-of-Distribution Reliability Across Botanical Matrices (`TIRG-THz`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://www.python.org/)
[![Validation: Pellet-Grouped Nested CV](https://img.shields.io/badge/Validation-Pellet--Grouped%20Nested%20CV-brightgreen.svg)](#reproducibility--verification)

This repository contains the reproducible chemometric analysis pipeline, cached dual-channel Terahertz Time-Domain Spectroscopy (THz-TDS) datasets (0.22–1.04 THz), zero-simulation raw time-domain optical-path audits, forward optical physics & 2D Bruggeman EMA stress tests, pellet-grouped 10-seed double-nested cross-validation scripts, 500-permutation leakage audits, out-of-distribution (OOD) / conformal reliability evaluations, and 300 DPI publication figures accompanying our manuscript:

> **Thickness-Resilient, Repeatability-Guided Terahertz Chemometrics with Conformal and Out-of-Distribution Reliability Across Botanical Matrices**  
> Sihao Liu<sup>a</sup> (`liu3100853087@gmail.com`), Ziyuan Zhu<sup>a</sup>, Hongjun Xiang<sup>a</sup>, Wenjing Li<sup>a</sup>, Yin Shen<sup>a,\*</sup> (`shenyin285819016@126.com`, ORCID: `0000-0002-3221-7875`)  
> *<sup>a</sup>Chongqing Medical University, Chongqing 400016, China*

---

## Key Highlights (CHEMOLAB V2.3)

- **Thickness-Invariant Dielectric Ratio $\rho_{\text{TF}}(\omega)$ & Zero-Simulation Raw Time-Domain Validation**: Ratios single-sample absorption coefficient $\alpha(\omega)$ against excess refractivity $(n(\omega)-1)$ (`ρ_TF(ω) = α(ω)/max(n(ω)−1, 0.05)`) to cancel first-order thickness $d$ dependence (building on Fitzgerald et al., 2002):
  - **262-Pellet Real Dispersion & 9-Split `Δt_p` Extrapolation (Zero Simulation)**: Using parabolic main-pulse arrival delays ($\Delta t_p = t_{\text{sam}} - t_{\text{ref}}$) directly from raw 6,750-point `TERA K15` time-domain waveforms (`r(Δt_p, n−1) = 0.9988–0.9998`), $\rho_{\text{TF}}$ reduces real intra-lot CV on dense seeds by `27.2%` (`4.10% → 2.98%`, up to `−43.5%` on `Bulk-50g`) while exposing pore-scattering decoupling on fibrous roots (`r(α, n−1) = +0.050`). Across 9 real optical-path extrapolation splits (`Mid60→Tails40`, `Thin60→Thick40`, `Thick60→Thin40`), `TIRG-THz (Unsup R_j)` reaches `87.74%` scan / `90.97%` pellet accuracy vs. `81.54% / 84.17%` for `Amp-Retaining Dual-View` (`Δ = +6.55%`, 2,000-resample cluster bootstrap `p = 0.0005`).
  - **End-to-End Raw-Waveform FFT Re-Inversion (`d_in = 1.20–1.80 mm`, `±20%`)**: Direct `1.50 mm` FFT inversion matches vendor exports (`r(n) = 1.000000`, `r(α) = 0.99968–0.99982`). Under `±20%` thickness mis-entry, `Amp-Retaining Dual-View` collapses from `94.32%` down to `33.72%` (`1.20 mm`) / `44.95%` (`1.80 mm`), whereas `TIRG-THz (Unsup R_j)` holds `93.53%–93.83%` and `TIRG-THz (Sup MC-UVE)` holds `93.73%–94.47%`.
  - **Non-Circular Forward Optical Simulations (F1 Fresnel & F2 Full Complex FP + `-68 dB` Noise Floor, `±10%`)**: `Amp-Retaining Dual-View` drops `-7.82%` (F1) and `-10.30%` (F2), and `Uniform Weights (w=1)` drops `-6.58%` (collapsing `-16.03%` on tubers), whereas `TIRG-THz` limits drops to `-0.02% / -0.08%` (F1) and `-1.17% / -1.78%` (F2).
  - **2D Bruggeman EMA + Scattering Phase Diagram (`Δd ∈ [−20%, +20%] × Δf_air ∈ [−8%, +8%]`)**: Expands the `≤2%`-loss operating zone 14.8-fold from `3.7%` (`Amp-Retaining`, grid mean `61.97%`) to `54.7%` (`TIRG-THz Unsup R_j`, grid mean `91.16%`; `80.7%` within `≤5%` loss; `100.0%` on tubers).
- **Label-Free Repeatability Prior $R_j(\omega)$, `88.2×` Weighting Speedup & 10-Seed Stability**:
  - Exploit fold-isolated within-pellet variance without class labels to track shared broadband `TERA K15` dynamic-range roll-off (`Spearman ρ = 0.849–0.896`; detrended `diff-1 ρ = −0.120 to −0.046`) and accelerate feature weighting `88.2×` (`0.0154 s/fold` vs. `1.3597 s/fold`).
  - Sits on a flat hyperparameter plateau (`26/30` `keep_ratio × α_w` settings within `±1.0%` of nominal `(35%, 0.5)`, `SD = 0.61%`) and achieves the highest **10-seed** (`10 × 5`-fold pellet-grouped nested CV) accuracy and lowest variance: **`94.27 ± 0.32%`** scan / **`96.59 ± 0.53%`** pellet (`Unsup R_j`), outperforming `TIRG (Sup MC-UVE)` (`93.87 ± 0.47%`), `Amp-Retaining Dual-View` (`93.21 ± 0.55%`), `Uniform Weights (w=1)` (`92.77 ± 0.42%`), classical baselines, and four zero-leakage PyTorch 1D deep learning models.
- **Pellet-Grouped Auditing, Separate OOD Diagnostics & Split-Conformal Coverage**:
  - 500-permutation pellet Y-scrambling (`p = 0.0020`, `0/500 >= obs`); differential blind-test probe (`0.00e+00`, `0/79 flips`); ungrouped replicate splitting optimism (`+7.30%` on fibrous roots).
  - Withheld commercial-lot OOD detection (`C2`) shows LDA `T²` collapse (`AUROC 0.321–0.470`), recovered when reporting SVM uncertainty `U_prob` (`0.821–0.948`), orthogonal `Q_res` (`0.681–0.877`), and `Q + 2U_prob` (`0.760–0.882`) separately.
  - Non-empty split-conformal calibration (`α = 0.10`) guarantees `≥95.0%` in-house pellet coverage (`100%` accurate singletons on seeds/tubers) and issues dual-class hedging `{0, 1}` on `33/42` tablets (`92.86%` coverage) on the external 42-tablet Mendeley V2 ginseng dataset (`DOI: 10.17632/hvbp5mdtxx.2`, explicitly reconciled against the 43-tablet companion benchmark of Mai et al., 2026).

---

## Repository Structure

```text
.
├── requirements.txt                                   # Exact tested core Python dependencies
├── draw_pipeline.py                                   # Archived V1 Scheme 1 generator
└── THz_TCM_Research/
    ├── 01_原始实验数据/                                 # Cached .npz dual-channel spectra (0.22–1.04 THz)
    │   ├── 黄芪/huangqi_fast_cache.npz
    │   ├── 酸枣仁/suanzaoren_fast_cache.npz
    │   └── 天麻/tianma_fast_cache.npz
    ├── 04_Python数据处理/
    │   ├── run_chemolab_v2_master.py                  # CHEMOLAB V2.1 master pipeline (3-seed CV, 500-perm, DL, OOD, Conformal)
    │   ├── run_chemolab_v21_physics_addendum.py       # Non-circular F1/F2/F2-S2 optical physics & measured DR(ω) correlation
    │   ├── run_chemolab_v22_review_addendum.py        # Equal-weight (w=1) ablation, detrended DR, External V2 ginseng reconciliation
    │   ├── run_chemolab_v23_p0_p1_p2.py               # V2.3 raw-TD Δt_p extrapolation & FFT re-inversion, Bruggeman 2D grid, 10-seed & plateau
    │   ├── plot_chemolab_v2_figures.py                # Generates all 12 300 DPI CHEMOLAB V2.3 figures (Scheme 1, Fig 1–8, S1–S3)
    │   ├── run_unified_double_nested_all.py           # Archived V1 pipeline (retained for traceability)
    │   └── run_strict_leakage_audit.py                # Archived V1 leakage audit (retained for traceability)
    ├── 05_实验结果/
    │   ├── CHEMOLAB_V2/
    │   │   ├── CHEMOLAB_V2_Master_Summary.json        # Machine-readable V2.1/V2.2/V2.3 benchmarks, audits & physics results
    │   │   └── CHEMOLAB_V2_Plot_Data.npz              # Cached plot arrays, Bruggeman grids, 10-seed traces & DR curves
    │   └── 模型结果/                                   # Archived V1 result summaries
    └── 06_论文写作/
        └── CHEMOLAB_V2_Figures/                       # All 12 300 DPI V2.3 figures (Scheme 1, Fig 1–8, S1–S3)
```

---

## Reproducibility & Verification

All public analysis scripts use **project-relative paths** (`Path(__file__).resolve()`) and run directly from the repository root with zero local path modifications:

```bash
# 1. Install core dependencies (Python 3.12+) plus PyTorch for deep-learning baselines
pip install -r requirements.txt
pip install torch openpyxl

# 2. (Optional) External Mendeley V2 Ginseng dataset:
# Download the NTHU THz Ginseng dataset from https://doi.org/10.17632/hvbp5mdtxx.2
# and extract the CSV files into:
# THz_TCM_Research/01_原始实验数据/External_Ginseng_Mendeley/Dataset/

# 3. Run V2.1–V2.3 computational pipelines sequentially
python THz_TCM_Research/04_Python数据处理/run_chemolab_v2_master.py
python THz_TCM_Research/04_Python数据处理/run_chemolab_v21_physics_addendum.py
python THz_TCM_Research/04_Python数据处理/run_chemolab_v22_review_addendum.py
# Note: run_chemolab_v23_p0_p1_p2.py requires raw time-domain .xlsx exports (available upon request)
# python THz_TCM_Research/04_Python数据处理/run_chemolab_v23_p0_p1_p2.py

# 4. Regenerate all 12 300 DPI figures into THz_TCM_Research/06_论文写作/CHEMOLAB_V2_Figures/
python THz_TCM_Research/04_Python数据处理/plot_chemolab_v2_figures.py
```

---

## Data Availability & Citation

The cached dual-channel THz-TDS spectra (`.npz`), `TIRG-THz` analysis scripts, V2.3 summary JSON/NPZ outputs, and all 12 300 DPI figures are publicly provided in this repository. External benchmark tablets are cited via their public Mendeley Data DOI (`https://doi.org/10.17632/hvbp5mdtxx.2`). Raw instrument `.xlsx` files were acquired by previous students in Yin Shen's research group and provided by Yin Shen (Chongqing Medical University) as part of a shared research resource; raw time-domain exports are available from the corresponding author upon reasonable request (**Yin Shen**, `shenyin285819016@126.com`).
