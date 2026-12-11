# ISG-MKF: Batch-Free Single-Specimen Shift-Gated Multi-View Fusion for THz-TDS (IPT Submission + Archived CHEMOLAB V2–V5)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-green.svg)](https://www.python.org/)
[![Validation: Object-Disjoint Group CV](https://img.shields.io/badge/Validation-Object--Disjoint%20Group%20CV-brightgreen.svg)](#reproducibility--verification)

This repository archives the final ***Infrared Physics & Technology* (IPT) submitted manuscript package**, alongside the full **ISG-MKF (V4/V5)** reproducible pipelines, verified JSON/NPZ outputs, 300-DPI figures, and earlier archived **CHEMOLAB V4/V3/V2.3** releases:

> **Submitted Manuscript (*Infrared Physics & Technology*, Dec 7, 2026): Batch-Free Single-Specimen Shift-Gated Multi-View Fusion for Thickness-Resilient Terahertz Time-Domain Spectral Classification Across Matrices**  
> **中文题名（IPT 终稿）：面向太赫兹时域光谱单件在线检测的抗厚度失配多物理视图融合与分布外拒识方法**  
> **Archived CHEMOLAB V4/V5 Draft:** Single-Specimen Shift-Gated Multi-Kernel Fusion for Robust Terahertz Time-Domain Spectral Classification Across Matrices  
> **Archived THz-ShieldNet V3 / TIRG-THz V2.3 Releases:** Included under `THz_TCM_Research/06_论文写作/` and `04_Python数据处理/` for full traceability  
> Sihao Liu<sup>a</sup> (`liu3100853087@gmail.com`, ORCID: `0009-0001-2758-1488`), Ziyuan Zhu<sup>a</sup> (`zzy2630816871@gmail.com`, ORCID: `0009-0005-1153-4926`), Hongjun Xiang<sup>a</sup> (`xhj2164618758@gmail.com`), Wenjing Li<sup>a</sup> (`2712950900@qq.com`), Yin Shen<sup>a,\*</sup> (`shenyin285819016@126.com`, ORCID: `0000-0002-3221-7875`)  
> *<sup>a</sup>College of Artificial Intelligence Medicine, Chongqing Medical University, Chongqing 400016, China*

---

## Key Highlights (IPT Submitted Manuscript / ISG-MKF)

- **Multi-Laboratory Leakage Audit (6,984 Spectra, 395 Objects, 4 Independent Laboratories)**: Same-classifier (`RBF-SVM`) object-grouped auditing across `Astragali Radix`, `Ziziphi Spinosae Semen`, `Gastrodia elata`, RDG kidney stones (`DOI: 10.57745/4YV9ZZ`), Zenodo Luo 2026 polymers (`DOI: 10.5281/zenodo.23941282`), and Mendeley 2026 ginseng (`DOI: 10.17632/k4pjjjmgnr`) removes up to `42.4%` scan-level inflation while 100-iteration group Y-scrambling (`p = 0.0099`) confirms true chemical signal.
- **Minimax Cross-Matrix Three-View Fusion (`V_inv` + `V_diel` + `V_amp`)**: Combines first-order thickness-insensitive ratio `ρ_TF`, dielectric loss tangent / group index, and amplitude spectra (`3,580` `V_inv` channels evaluated safely in dual kernel space with specimen-level unsupervised ICC weighting):
  - **10-Seed Herbal Benchmark**: Averages **`94.68%`** scan / **`96.64%`** pellet accuracy, outperforming `Reg-MLP` (`91.49%`), `PLS-DA` (`90.81%`), and `Random Forest` (`90.27%`), with statistically significant gain over standalone `V_inv` on `Gastrodia elata` (`p = 0.0253`).
  - **Cross-Matrix Safety**: Reaches **`100.0%`** on `Zenodo Luo 2026` `pre→pst` (`83.33%` on `pre→rdry`, errors isolated to re-dried `PPO156_rdry`) and **`88.04%`** pixel (`87.50%` stone) on RDG kidney stones—avoiding the `−9.09%` drop incurred by standalone `V_inv`.
- **Online Single-Specimen Inductive Gate (`batch_size = 1`)**: Isolates `10–20%` thickness-mismatched minority lots (**`81.44%–98.95%`** abnormal accuracy vs. `43.55%–79.10%` batch-mean gating) with zero dependence on test batches, and explains the `+20%` (`1.80 mm`) transition dip via the `1/d_in` (`0.25^2 / 0.167^2 ≈ 2.25`) squared-energy asymmetry.
- **Nullspace OOD Detection & Stratified Offline JS-TTA / Group-CV+**: Across 21 drift-free within-lab OOD tasks, kernel `U_prob` (`0.8281–1.0000` AUROC) beats collapsed `LDA T²` (`0.1488–0.5269`) and per-class `DD-SIMCA` (`0.5625–1.0000`) on `Astragali`, `Ziziphi`, and `RDG Stones`. Joint `Q + U` filtering lifts 20% OOD rejection to **`22.5%–71.7%`** under physical `Δt_p` shifts (strictly stratified as an optional offline batch post-processor), and `Group-CV+` delivers **`93.75%–100.0%`** object coverage at `α = 0.10`.

---

## Key Highlights (THz-ShieldNet V3 — Multi-Lab 6-Cohort Audit)

- **Multi-Laboratory Replicate & Pixel Leakage Audit**: Evaluates strict object-disjoint splits across 6 independent cohorts from 4 laboratories (`Astragali_Radix`, `Ziziphi_Spinosae_Semen`, `Gastrodia_elata`, RDG human kidney stones `DOI: 10.57745/4YV9ZZ`, Zenodo Luo 2026 polymers `DOI: 10.5281/zenodo.23941282`, and Mendeley 2026 ginseng `DOI: 10.17632/k4pjjjmgnr`). Exposes random-CV inflation from `+7.30%` (herbal pellets) up to `+24.11%` (kidney stones), `+33.90%` (polymer state shifts), and `+41.86%` (ginseng tablets).
- **10-Seed & Cross-Cohort Generalization**: Unifies 5 strictly intra-sample physical and speech-cepstral views (`V_inv`, `V_diel`, `V_amp`, `V_cep`, `V_td`) with nested inner-CV band pruning, dual-metric (`L2-RBF` + `L1-Laplacian`) multi-kernel stacking (`6` diverse experts), and object-distribution fusion:
  - **In-House 10-Seed Cross-Matrix Avg** (`50` folds/matrix): **`95.02%`** single-scan / **`97.05%`** pellet vote / **`97.57%`** object-fused (`p ≤ 2.5e-5` vs. V2.3 `Inv-Only`, clean gate `1.0000`).
  - **Zenodo Luo 2026 Polymer Shifts**: `pre→pst` reaches **`100.0%`** scan & mounting; `pre→rdry` reaches **`95.17%`** scan and **`100.0%`** mounting.
  - **RDG Kidney Stones (4-fold LOSO)**: **`90.96%`** pixel (`92.81%` Stack6) and **`93.75%`** (`15/16`) stone (`100.0%` stone via transferred Speech DCT Cepstrum + CMVN).
- **Theorems 1–4 Stress Tests**:
  - **Theorem 1 (`±30%` Raw-TD FFT Mismatch, `1.05–1.95 mm`)**: Unlabeled shift gate holds **`87.41%–98.51%`** scan (`90.0%–100.0%` pellet) where ungated models drop to `39.08%–53.65%`.
  - **Theorem 2 (`PCA-Q` + James–Stein OS-TTA)**: Blocks **`100.0%`** of real adulterant Yunnan Dian-Zaoren scans (`AUROC = 0.998`) and cross-date Yan'an probes where discriminative `LDA T²` collapses (`0.3854` RDG / `0.6346` Luo).
  - **Theorem 3 (`Group-CV+` Conformal)**: Achieves **`93.75%–100.0%`** finite-sample object coverage across all `6/6` cohorts at `α = 0.10`.
  - **Theorem 4 (Cover–Hart Bounds & 100-Iter Group Y-Scrambling)**: Establishes out-of-group Cover–Hart Bayes limits + out-of-fold Fisher SNR, and confirms `p = 0.0099` across all 3 in-house matrices.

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
├── REUSABLE_RESEARCH_METHODOLOGY.md                   # Distilled 7-stage experimental & leakage-proof workflow guide
├── NEXT_PAPER_STARTER.md                              # Starter checklist for follow-on spectroscopy studies
├── draw_pipeline.py                                   # Archived V1 Scheme 1 generator
└── THz_TCM_Research/
    ├── 01_原始实验数据/                                 # Cached .npz dual-channel spectra (0.22–1.04 THz)
    │   ├── 黄芪/huangqi_fast_cache.npz
    │   ├── 酸枣仁/suanzaoren_fast_cache.npz
    │   └── 天麻/tianma_fast_cache.npz
    ├── 04_Python数据处理/
    │   ├── build_ipt_submission_docx.py               # Builds final IPT EN/ZH/Bilingual DOCX, Supp, Cover Letter, Highlights & Title Page
    │   ├── run_v4_lean_master.py                      # ISG-MKF (V4/V5) lean 6-cohort 10-seed benchmark, FFT ±30%, OOD & Group-CV+
    │   ├── run_v41_audit_upgrades.py                  # Exact 6,984-spectrum audit, PLS-DA/RF/MLP baselines, aligned ablation & Joint Q+U TTA
    │   ├── run_v5_ddsimca_patch.py                    # Per-class DD-SIMCA 21-class OOD benchmark update
    │   ├── plot_v4_figures.py                         # Generates all 7 300 DPI ISG-MKF figures (.png + .pdf) in V4_Master/Figures/
    │   ├── build_v4_submission_docx.py                # Archived CHEMOLAB V4/V5 DOCX submission builder
    │   ├── run_v3_master_engine.py                    # Archived THz-ShieldNet V3 master engine
    │   ├── plot_v3_master_figures.py                  # Generates all 7 300 DPI V3 figures (.png + .pdf) in V3_Master/Figures/
    │   ├── run_v3_cross_domain_transfer_arena.py      # 7 cross-domain method transfers (Speech DCT, NIR EPO, Vision SA/SHOT, Stack6, EEG, BCI)
    │   ├── run_v3_math_breakthrough_opt.py            # V3 Theorems 1-4 prototype & FFT +/-20% verification
    │   ├── run_v3_feasibility_pilot.py                # Multi-lab leakage audit & OOD/conformal pilot across 6 cohorts
    │   ├── probe_public_and_local_datasets.py         # External public benchmark & local probe metadata audit
    │   ├── build_v3_submission_docx.py                # Archived CHEMOLAB V3 DOCX builder
    │   ├── run_chemolab_v2_master.py                  # CHEMOLAB V2.1 master pipeline (3-seed CV, 500-perm, DL, OOD, Conformal)
    │   ├── run_chemolab_v21_physics_addendum.py       # Non-circular F1/F2/F2-S2 optical physics & measured DR(ω) correlation
    │   ├── run_chemolab_v22_review_addendum.py        # Equal-weight (w=1) ablation, detrended DR, External V2 ginseng reconciliation
    │   ├── run_chemolab_v23_p0_p1_p2.py               # V2.3 raw-TD Δt_p extrapolation & FFT re-inversion, Bruggeman 2D grid, 10-seed & plateau
    │   ├── plot_chemolab_v2_figures.py                # Generates all 12 300 DPI CHEMOLAB V2.3 figures (Scheme 1, Fig 1–8, S1–S3)
    │   ├── build_chemolab_v2_docx.py                  # Archived CHEMOLAB V2.3 DOCX builder
    │   ├── run_unified_double_nested_all.py           # Archived V1 pipeline (retained for traceability)
    │   └── run_strict_leakage_audit.py                # Archived V1 leakage audit (retained for traceability)
    ├── 05_实验结果/
    │   ├── V4_Master/                                 # V4_Master_Summary.json, V41_Upgrades_Summary.json, V41_Physics_Plot_Data.npz, Figures/ (Fig 1-7)
    │   ├── V3_Master/                                 # V3_Master_Summary.json, V3_Plot_Data.npz, V3_Master_Report.md, Figures/ (Fig 1-7)
    │   ├── V3_Pilot/                                  # Multi-lab probe, feasibility pilot, math opt & cross-domain transfer JSONs
    │   ├── CHEMOLAB_V2/                               # V2.1/V2.2/V2.3 JSON summaries, plot caches & aligned raw-TD cache
    │   └── 模型结果/                                   # Archived V1 & innovation pilot result summaries
    └── 06_论文写作/
        ├── IPT_Submission/                            # Final submitted Infrared Physics & Technology EN/ZH/Bilingual DOCX, MD, Supp, Cover Letter & Highlights
        ├── CHEMOLAB_V4_Submission/                    # Archived CHEMOLAB V4/V5 submission package
        ├── CHEMOLAB_V3_Submission/                    # Archived CHEMOLAB V3 submission package
        ├── CHEMOLAB_V2_Submission/                    # Archived CHEMOLAB V2.3 submission package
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

# 3. Run ISG-MKF reproducible suite, figures, and final IPT manuscript builder
python THz_TCM_Research/04_Python数据处理/run_v4_lean_master.py
python THz_TCM_Research/04_Python数据处理/run_v41_audit_upgrades.py
python THz_TCM_Research/04_Python数据处理/run_v5_ddsimca_patch.py
python THz_TCM_Research/04_Python数据处理/plot_v4_figures.py
python THz_TCM_Research/04_Python数据处理/build_ipt_submission_docx.py

# 4. (Archived) Run V2.1–V2.3 computational pipelines sequentially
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

Public external benchmarks are openly available via **Recherche Data Gouv** (`https://doi.org/10.57745/4YV9ZZ`), **Zenodo** (`https://doi.org/10.5281/zenodo.23941282`), and **Mendeley Data** (`https://doi.org/10.17632/k4pjjjmgnr` and `https://doi.org/10.17632/hvbp5mdtxx.2`). The cached dual-channel THz-TDS spectra (`.npz`), ISG-MKF analysis scripts, verified JSON/NPZ outputs, all 300 DPI figures, and the complete *Infrared Physics & Technology* (IPT) submission package are archived at `https://github.com/l114514sh-cmyk/THz-TCM-DualView-Manifold`. All in-house THz-TDS spectral data (including the raw instrument `.xlsx` exports) were provided by **Yin Shen** (Chongqing Medical University); raw time-domain exports are available from the corresponding author upon reasonable request (`shenyin285819016@126.com`).
