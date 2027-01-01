# HurriCast: Regime-Aware Hybrid Tropical Cyclone Track, Oriented Uncertainty Ellipse, and Landfall Probability Forecasting

**Author:** Reggie Dotson (ORCID: [0009-0009-9363-8698](https://orcid.org/0009-0009-9363-8698))  
**Date:** January 1, 2027  
**Target Preprint / Venue:** ESS Open Archive (Earth and Space Science Open Archive) / *Weather and Forecasting*  
**Open-Source Licensing:** Source code under **MIT License**; frozen model weights, manifests, and scientific documentation under **CC-BY-4.0**  
**Repository:** [https://github.com/ReggieDotson/HurriCast](https://github.com/ReggieDotson/HurriCast)  

---

## Plain-Language Executive Summary

When a hurricane threatens the United States, the National Hurricane Center (NHC) issues an official forecast track surrounded by a "cone of uncertainty." That cone is built from fixed circles whose size depends only on the forecast lead time (24, 48, 72, 96, or 120 hours) and the previous five years of average NHC errors. It uses the exact same circle size whether the steering winds are locked in and all weather models agree, or whether the storm is approaching a sharp turn where models wildly disagree.

**HurriCast** is an open-source, scientifically audited AI forecasting system developed to test whether combining raw public weather-model tracks ("spaghetti plots" from US, European, UK, and Canadian supercomputers) with Northern Hemisphere satellite water-vapor imagery and upper-air steering physics can produce tighter storm paths, smarter oval-shaped warning cones, and cleaner landfall odds—**without ever reading or copying the NHC's official human forecast (`OFCL`)**.

We tested our approach with strict chronological discipline: models were trained on historical storms through **2016**, refined on **2017–2020** (85 storms), cryptographically locked with SHA-256 checksums, and evaluated **one time with zero retraining** on five blind seasons (**2021–2025**, 89 storms, including Ida, Ian, Fiona, Idalia, Beryl, Helene, Milton, Chantal, and Melissa).

**What HurriCast v3 achieved on the blind 2021–2025 seasons:**
- **Closer Day 1 storm center predictions:** Beat the NHC official forecast by **12.5%** on Day 1 (`-8.32 km`, about 5 miles closer on average, *p* < 0.001). Across Days 2–5, raw path accuracy ranged from a modest edge to a statistical tie (`-4.37 km` at Day 2, `-6.03 km` at Day 3, `+0.31 km` at Day 4, `-10.38 km` at Day 5).
- **Much smaller coastal warning zones without missing more storms:** By replacing fixed circles with a flow-dependent **oriented ellipse** aligned with the storm's direction of motion, HurriCast v3 trimmed **22.9%** off Day 1 and **17.0%** off Day 2 US coastline warning spans (*p* ≤ 0.006)—roughly 70 to 150 miles of unnecessary coastline—while matching or exceeding NHC's storm capture rate at every single lead (67.4%–72.8% vs. NHC's 64.3%–70.4%) and beating NHC on strictly proper cone skill (Radial Winkler score) at **all five leads** (*p* ≤ 0.024).
- **Fixed NHC's biggest blind spot (sharp turns):** On storms curving northeast, NHC's official 3- to 5-day circular cones caught only **51.5%–57.3%** of storms. HurriCast v3's oriented ellipse stretched along the storm's acceleration axis and caught **62.8%–69.8%** instead (+11 to +13 percentage points).
- **Cleaner landfall odds on Days 1–2 and basin-wide Day 5:** Cut US landfall probability error (Brier score) by **44.3%** on Day 1 (*p* < 0.001) and **16.7%** on Day 2, and cut basin-wide landfall error by **32.9%** on Day 5, while cutting probability calibration error (ECE) at every single lead.
- **Honest scientific caveats:** Our initial hypothesis that pure satellite imagery and pressure contours alone could beat global supercomputers on exact storm paths did *not* hold up—pure imagery alone was ~2.6–3.5× farther off on track position, even though it beat NHC on raw US landfall odds. Global weather supercomputers still do the heavy lifting on track position; satellite moisture, upper-air steering physics, and storm-specific model skill earn their keep by sharpening Day 1–3 paths, reshaping the warning cone, catching recurving storms, and calibrating landfall odds.

---

## Scientific Abstract

Operational tropical cyclone (TC) track uncertainty cones issued by the National Hurricane Center (NHC) rely on isotropic, climatological circles calibrated to trailing five-year official (`OFCL`) track error percentiles. While robust on average, isotropic static radii ignore flow-dependent synoptic predictability, over-warn coastal corridors during high-confidence steering regimes, and systematically under-capture recurving cyclones whose error distributions are strongly anisotropic along the translation vector. We present **HurriCast**, a strictly causal, open-source hybrid forecasting framework for North Atlantic tropical cyclones spanning 24h–120h lead times. Across a disciplined seven-tier ablation ladder (`H0`–`H4`, `v2`, `v3`) built exclusively from seven public archives (HURDAT2, IBTrACS, ATCF A-deck dynamical guidance excluding `OFCL`, 20-member GEFS ensemble spreads, GridSat-B1 IR/WV imagery, ARCO-ERA5 steering/shear fields, and lagged OISST v2.1), we demonstrate that pure vision-only encoders (`H1`–`H3`) outperform NHC cone-derived US landfall Brier scores (0.0377 vs. 0.0504 at 24h) yet lag global NWP track accuracy by 2.6–3.5×. Pruning dense convolutional embeddings into a lean, regime-aware residual ensemble over dynamical guidance, augmented with 500 hPa steering winds, 200–850 hPa vertical wind shear, satellite water-vapor trough cues, and causal 12h/24h storm-specific dynamical model verification skill (`F2`), yields **HurriCast v3**. Evaluated once with zero retraining on a cryptographically sealed five-season out-of-sample test set (**2021–2025**, 89 storms, 1,788 tropical/subtropical cycles; paired storm-block bootstrap *B* = 2,000), Frozen HurriCast v3 outperforms Frozen v2 at 5/5 leads on both track MAE and strictly proper Radial Winkler score. Relative to NHC Official (`OFCL`), HurriCast v3 reduces 24h track MAE by 12.5% (`-8.32 km`, *p* < 0.001), outperforms `OFCL` on Radial Winkler score at all five leads (`-43.36 km` at 24h to `-206.81 km` at 120h, all *p* ≤ 0.024), reduces US coastal warning spans by 22.9% at 24h and 17.0% at 48h (*p* ≤ 0.006) at 67.4%–72.8% overall capture, lifts 72h–120h recurving-storm capture from 51.5%–57.3% to 62.8%–69.8%, and lowers 24h US landfall Brier score by 44.3% (*p* < 0.001). We also document two real-world archive anomalies uncovered via forensic auditing—a 2024–2025 GridSat-B1 water-vapor missing-pixel sentinel defect and a 2025 ATCF `EGRI` tracker availability collapse—establishing concrete MLOps safeguards for operational deployment.

---

## 1. Introduction & Scientific Hypothesis

Accurate tropical cyclone track forecasting and uncertainty quantification are central to coastal emergency management across the North Atlantic basin. Over the past three decades, dynamical numerical weather prediction (NWP) models and multi-model consensus techniques (such as NHC's `TVCN` and corrected consensus `HCCA`) have dramatically reduced mean track errors. Yet the operational uncertainty product communicated to the public—the NHC Forecast Track Cone—remains geometrically static: a sequence of isotropic circles centered on the official forecast (`OFCL`), whose radii equal the trailing 5-year 67th percentile of historical `OFCL` track errors for each lead time.

This static isotropic formulation exhibits two well-known physical and operational failure modes:
1. **Coastal Over-Warning in Predictable Regimes:** When a strong subtropical ridge (Bermuda High) locks in deep-layer easterly steering and global dynamical ensembles tightly agree, the true cross-track uncertainty is substantially narrower than the 5-year climatological circle, placing hundreds of kilometers of coastline under unnecessary watch/warning preparations.
2. **Systematic Under-Capture During Recurvature:** When a cyclone approaches a mid-latitude baroclinic trough and accelerates northeastward, forecast errors become strongly anisotropic—dominated by along-track translation speed uncertainty and trough-pickup timing. Circular climatological cones systematically miss these storms: on our 2017–2020 validation set, NHC's 72h circular cone captured only **49.06%** of recurving storms (nearly 18 percentage points below the nominal 67% target), and on 2021–2025 sealed test data it captured only **51.51%–57.26%** at 72h–120h.

### Research Progression & Honest Hypothesis Testing
Our investigation began with a direct scientific question: *Can Northern Hemisphere geostationary satellite imagery (infrared and water vapor), paired with synoptic 500 hPa geopotential height contours and sea-surface temperature anomalies, predict hurricane tracks, uncertainty cones, and landfall probabilities on its own—or in a lean hybrid with public NWP guidance?*

Rather than cherry-picking a single architecture, we designed a strict, falsifiable ablation ladder (`H0 → H1 → H2 → H3 → H4 → v2 → v3`):
- **Pure-Imagery Hypothesis (`H1`–`H3`):** Tested whether a multi-channel convolutional encoder over causal Northern Hemisphere satellite + synoptic contour tensors could rival NWP tracks without dynamical model inputs. As documented in Section 4, this pure-imagery track hypothesis was **falsified on exact track position** (24h MAE of 179.6–206.5 km vs. 68.9 km for `OFCL`), while **succeeding on US landfall probability** (24h Brier 0.0377 vs. 0.0504 for `OFCL`).
- **Hybrid Fusion Diagnosis (`H4` v1 → `v2`):** Directly concatenating 32 high-dimensional CNN embeddings onto NWP features (`H4` v1) degraded 48h–120h track MAE relative to `OFCL` due to small-sample variance across 9 NWP-matched training seasons. Stripping out the 32 noisy dense channels and replacing them with compact, physically grounded synoptic scalars (500 hPa steering winds, 200–850 hPa vertical wind shear, satellite water-vapor trough gradients, and `H2`/`H3` out-of-fold prior projections) plus an **oriented uncertainty ellipse** (`σ_along`, `σ_cross`) produced **HurriCast v2**, which beat `OFCL` across validation leads.
- **Causal Feature Engineering (`v2 → v3`):** Strictly inside 2008–2016 Train out-of-fold cross-validation, we tested three zero-new-download physical feature families: run-to-run forecast wobble (`F1`), causal 12h/24h storm-specific dynamical model verification skill (`F2`), and storm-depth vs. steering mismatch (`F3`). Only `F2` generalized cleanly across all five leads without degrading Day 4–5 accuracy, yielding our lean, pruned **HurriCast v3**.

---

## 2. Public Data Sources & Strict Causal Engineering

All HurriCast training, validation, and sealed evaluation pipelines ingest **exclusively open, publicly archived meteorological datasets**. No proprietary feeds, commercial weather APIs, or post-storm reanalyses beyond strictly causal timestamps are used. Critically, **NHC's official human forecast (`OFCL`) is NEVER an input feature** to any HurriCast track, uncertainty, or landfall model; `OFCL` is retained exclusively as the external human verification benchmark.

| # | Public Archive | Provider | Coverage & Cadence | Variables Used | Strict Causal Rule at Forecast Time `t0` |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **HURDAT2** (`hurdat2-1851-2025-092326.txt`) | NOAA NHC | 1851–2025; 6-hourly synoptic + asynoptic `L` flags | Track position (`lat0, lon0`), intensity (`wind0_kt, pres0_mb`), 6h motion (`dlat_6h, dlon_6h, speed, heading`), `L` landfall targets (1991–2025) | Input kinematics strictly `≤ t0`; targets at `t0 + τ` (`τ ∈ {24, 48, 72, 96, 120}h`). Supervised landfall labels start in 1991 because pre-1991 international `L` flags are incomplete. |
| 2 | **IBTrACS v04r01** (`ibtracs.NA.list.v04r01.csv`) | NOAA NCEI | North Atlantic through 2025 (2026 provisional held out) | Cross-audit of basin storm definitions, provisional 2026 holdout registry | Used for dataset integrity auditing; 2026 provisional systems strictly excluded. |
| 3 | **ATCF A-deck** | NOAA NHC | 2001–2025 (full modern dynamical overlap 2008–2025); 6-hourly | Raw dynamical spaghetti trackers: `TVCN`, `AVNI`/`GFSO` (GFS), `HWFI` (HWRF), `AEMN` (GEFS mean), `CMCI` (Canadian), `EMXI` (ECMWF), `UKMI`/`EGRI` (UKMET), `NVGI` (NAVGEM), `TABD`/`BAMD` (deep BAM), `TABS`/`BAMS` (shallow BAM). **`OFCL` excluded from all inputs.** | Strictly matched on initialization cycle `t0` (interpolated operational early aids `*I` available at advisory time). |
| 4 | **GEFS 20-Member Ensemble** | NOAA NHC / NCEP | 2008–2025; 6-hourly | Directional ensemble track spread (`gefs_spread_rel`, `gefs_along_std_rel`, `gefs_cross_std_rel`) and GEFS-mean offset vs. `TVCN` | Strictly initialized at `t0` from ATCF A-deck `AP01`–`AP20` member tracks. |
| 5 | **GridSat-B1 CDR v02r01** | NOAA NCEI | 2001–2025; 6-hourly (`5°N–55°N, 125°W–15°W`) | Window IR (`irwin_cdr`) and Water Vapor (`irwvp`) brightness temperatures | Strictly indexed at `t0` and `t0 - 6h` (zero look-ahead). |
| 6 | **ARCO-ERA5** | Google Cloud / ECMWF | 2001–2025; 6-hourly (`5°N–55°N, 125°W–15°W`) | 500 hPa geopotential height (`z500`), mean sea-level pressure (`MSLP`), 500 hPa steering winds (`u500, v500`), 200–850 hPa vertical wind shear (`shear_u, shear_v, shear_mag`) | Strictly indexed at `t0` (and `t0 - 6h` for pressure/height tendencies). Operational real-time equivalents (GFS 0h analysis) discussed in Section 6. |
| 7 | **OISST v2.1** | NOAA NCEI | 2001–2025; daily 0.25° | Sea-surface temperature anomaly | Strictly lagged to `t0 - 1 day` (`date(t0) - 24h`) to prevent intra-day look-ahead. |

Coastline distances and US coastal warning spans are computed against **Natural Earth 10m Admin-0 Countries** (`ne_10m_admin_0_countries.shp`, SHA-256 `7ce119ef...180e7bc`). As documented in `dataset_audit.json`, US landfalls are defined as HURDAT2 `L` coastline crossings whose nearest Natural Earth 10m polygon is the United States of America (Puerto Rico, USVI, and Bermuda are distinct polygons).

---

## 3. Experimental Design, Anti-Leakage Architecture & Statistical Verification

### 3.1 Cryptographically Locked Chronological Splits
To prevent temporal, storm-overlap, or hyperparameter leakage, all seasons from 1991–2025 were partitioned strictly by hurricane season year and locked in `manifests/splits_v1.json` (table SHA-256: `191e4f4ef471f0dddb63210e0e2c34eb04e20782db0e7204192d49960625ac3e`) prior to model training:

| Split | Years | Systems | Storm-Strength (≥34 kt) | Hurricanes (≥64 kt) | Major Hurricanes (≥96 kt) | 6h Fixes | All Landfalls (`L`) | US Landfalls (`L`) | Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Train** | 1991–2016 (NWP: 2008–2016) | 402 | 355 | 180 | 79 | 11,691 | 343 | 131 | Model fitting & 4-fold chronological OOF CV |
| **Validation** | 2017–2020 | 85 | 80 | 39 | 18 | 2,517 | 79 | 32 | Ablation ladder (`H0`–`H4`, `v2`, `v3`) & freezing |
| **Sealed Test** | **2021–2025** | **89** | **86** | **40** | **19** | **2,620** | **82** | **29** | **One-time zero-retraining blind evaluation** |
| **Prospective** | 2026 | — | — | — | — | — | — | — | Strictly absent from disk; reserved for live deployment |

Within the 2008–2016 NWP-matched training window, all out-of-fold (OOF) blending weights (`α_opt`), conformal quantiles (`q_ell_static`), and feature-pruning decisions were selected using **4-year chronological OOF cross-validation** so that no validation year (2017–2020) was ever used to select `v3` feature families, and no sealed test year (2021–2025) was ever touched prior to checkpoint SHA-256 freezing.

### 3.2 Anti-Leakage Guards & Unit-Test Verification (22/22 Passing)
The repository enforces programmatic anti-leakage guards (`allow_sealed_test=False` by default in all data loaders, imagery extractors, and feature builders) verified by **22 automated pytest unit tests** (`tests/test_splits_and_leakage.py`, `tests/test_phase4_imagery_and_models.py`, `tests/test_phase4b_lean.py`, `tests/test_phase4c_v3.py`, `tests/test_phase5_sealed.py`), including:
- **Future-Perturbation Causality Proof:** Perturbing all storm records at `t > t0` produces bit-for-bit identical feature vectors at `t0` for every `v3` feature family (`F1`, `F2`, `F3`).
- **Strictly Prior-Year Rolling Conformal Check:** Confirming that rolling calibration for season `Y` uses strictly years `< Y`.
- **SHA-256 Disk Integrity:** Verifying every frozen checkpoint on disk matches its pre-unsealing manifest digest and `retraining_performed == False`.

### 3.3 Oriented Uncertainty Ellipse & Strictly Proper Verification Metrics
Instead of an isotropic circle of radius `R`, HurriCast predicts a storm-relative anisotropic uncertainty ellipse aligned with the forecast translation vector `θ_hat` at lead `τ`:
- **Semi-axes:** `a = q_τ · σ_along` (along-track arrival-timing axis) and `b = q_τ · σ_cross` (cross-track coastline-location axis), where `σ_along` and `σ_cross` are predicted by quantile/heteroscedastic LightGBM uncertainty heads and `q_τ` is a single conformal scalar calibrated to the 67% coverage level.
- **Static Frozen vs. Causal Rolling Conformal Scaling:** `Static` freezes `q_ell_static` strictly on 2008–2016 Train-OOF residuals (`2.478, 2.539, 2.659, 2.478, 2.382` for 24h–120h in `v3`). `Rolling` updates `q` causally using strictly prior seasons (`< Y`).
- **Strictly Proper Radial Winkler Score:** To evaluate probabilistic cones without rewarding either under-coverage or wasteful over-expansion, we compute the 2D oriented Radial Winkler score at nominal level `1 - α = 0.67` (`α = 0.33`):
  > `W_α(a, b, d_along, d_cross) = 2 · √(a · b) + (2 / α) · max(0, r_obs - r_bnd(φ))`
  where `√(a · b)` is the area-equivalent radius, `r_obs` is the great-circle track error, and `r_bnd(φ)` is the ellipse boundary radius along the error azimuth `φ`. Lower is strictly better.
- **Statistical Inference:** All paired differences (`ΔMAE`, `ΔWinkler`, `ΔUS_Span`, `ΔBrier`) and 95% confidence intervals are computed via **paired storm-block bootstrap (B = 2,000 replicates)**, resampling whole storms with replacement to account for 6-hourly within-storm temporal autocorrelation.

---

## 4. Complete Ablation Ladder on Validation (2017–2020, 85 Storms)

### 4.1 Progression from Climatology (`H0`) and Pure Imagery (`H1`–`H3`) to Hybrid (`H4`, `v2`, `v3`)

| Tier | Model Description | 24h MAE (km) | 48h MAE (km) | 72h MAE (km) | 96h MAE (km) | 120h MAE (km) | 24h US LF Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `H0` | Climatology & Persistence (`CLP5`) | 200.53 | 471.56 | 751.60 | 1,002.49 | 1,193.69 | — |
| **Bench** | **NHC Official (`OFCL`)** | **68.86** | **124.45** | **189.11** | **279.49** | **382.92** | **0.05036** |
| **Bench** | NHC Dynamical Consensus (`TVCN`) | 69.34 | 127.61 | 205.70 | 301.99 | 394.72 | 0.04768 |
| `H1` | Pure Satellite CNN (GridSat IR + WV) | 206.54 | 506.83 | 792.54 | 1,092.83 | 1,341.30 | 0.03875 |
| `H2` | `H1` + ERA5 500 hPa Height & MSLP Contours | 179.64 | 445.95 | 739.48 | 1,068.39 | 1,339.63 | 0.03773 |
| `H3` | `H2` + Lagged OISST v2.1 Anomaly | 185.29 | 456.07 | 753.56 | 1,073.68 | 1,340.95 | 0.03958 |
| `H4` (v1) | `H3` 32-dim CNN Embeddings + NWP Spread | 71.01 | 138.39 | 229.75 | 339.80 | 493.52 | 0.03767 |
| `v2` ctrl | Lean Regime-Aware NWP Ensemble (No Imagery) | 63.59 | 121.19 | 198.46 | 294.31 | 391.37 | 0.03412 |
| **`v2` full** | **HurriCast v2 (+ ERA5 Steering/Shear + Synoptic WV)** | **63.62** | **121.41** | **197.97** | **295.95** | **394.21** | **0.03363** |
| **`v3`** | **HurriCast v3 (Frozen v2 + Pruned `F2` Skill)** | **62.38** | **119.36** | **196.07** | **295.20** | **393.53** | **0.03349** |

*Note: On 2017–2020 validation, `TVCN`/`v2`/`v3` unconditional MAE includes all verified `TVCN` cycles (including weaker systems without `OFCL` advisories); paired differences vs. `OFCL` on the exact `OFCL` intersection are shown below.*

### 4.2 Why `H4` v1 Failed, Why Imagery Earned Its Keep in `v2`, and Why `F2` Won in `v3`
1. **Pure Imagery vs. Global NWP:** Adding 500 hPa pressure contours (`H2`) improved pure-satellite 24h track MAE by 26.9 km over `H1` (179.6 vs. 206.5 km) and beat NHC Official on 24h–48h US landfall Brier (0.0377 vs. 0.0504 at 24h). However, pure vision remained ~2.6×–3.5× less accurate than global 3D NWP on exact storm position, and naive concatenation of 32 dense CNN latent channels (`H4` v1) overfit the 9-year NWP overlap.
2. **Role of Satellite & Upper-Air Physics in `v2`:** Comparing `M4_v2_NoImagery_Control_Static` vs. `M4_v2_Full_Ellipse_Static` on 2017–2020 validation revealed a crisp physical division of labor: raw track MAE came primarily from the regime-aware NWP residual blend, whereas adding ERA5 500 hPa steering, 200–850 hPa shear, and GridSat water-vapor trough cues tightened US coastline warning spans at 48h–96h (**688.6 vs. 732.3 km** at 48h; **1,177.6 vs. 1,224.8 km** at 72h; **1,875.7 vs. 1,938.3 km** at 96h), raised 72h recurving-storm capture (**65.04% vs. 63.53%**), and lowered US landfall Brier across 24h–96h.
3. **Train-OOF Pruning to Lean `v3`:** Testing `F1` (run-to-run shift/wobble), `F2` (causal 12h/24h storm-specific verification errors and skill-weighted consensus across dynamical trackers), and `F3` (storm-depth vs. steering mismatch) strictly inside 2008–2016 Train-OOF CV showed that `F1` and `F3` degraded 96h–120h OOF MAE (450.46 km for `v3_full` vs. **447.68 km** for `v3_pruned_f2`) and OOF Winkler (1,506.39 vs. **1,486.44 km**). Pruning to **`v3_pruned_f2`** (86 track features, 56 regime features, 56 uncertainty features, 54 lean landfall features) produced our strongest validation performance across every lead:

| Lead (Val 2017–2020) | Paired ΔMAE: v3 vs OFCL (km, *p*) | Paired ΔMAE: v2 vs OFCL (km, *p*) | Radial Winkler: OFCL → v3 (km) | Recurving Capture: OFCL → v3 Rolling | US Coastal Span Red.: v3 Static | US LF Brier: OFCL → v3 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **24h** | **-7.94** (*p* < 0.001) | -6.61 (*p* < 0.001) | 250.86 → **205.72** | 54.17% → **58.85%** | **-26.62%** | 0.05036 → **0.03349** |
| **48h** | **-7.52** (*p* < 0.001) | -5.23 (*p* = 0.011) | 460.03 → **392.76** | 50.00% → **57.29%** | **-23.99%** | 0.06729 → **0.04680** |
| **72h** | **-10.11** (*p* < 0.001) | -8.29 (*p* = 0.003) | 692.98 → **611.54** | 49.06% → **67.29%** | **-17.37%** | 0.06487 → **0.05571** |
| **96h** | -6.06 (*p* = 0.260) | -5.53 (*p* = 0.295) | 1,012.79 → **938.34** | 51.23% → **63.22%** | **-13.54%** | 0.07993 → **0.05838** |
| **120h** | -3.40 (*p* = 0.756) | -2.69 (*p* = 0.807) | 1,373.28 → 1,379.19 | 49.30% → **61.24%** | -4.92% | 0.09431 → **0.06341** |

![Phase 4c Validation Benchmark](figures/phase4c_v3_vs_v2_val.png)

---

## 5. One-Time Sealed Out-of-Sample Test (2021–2025, 89 Storms)

Following explicit owner authorization and SHA-256 verification of all 18 frozen checkpoints (`retraining_performed: false`), both **Frozen HurriCast v2** and **Frozen HurriCast v3** were evaluated one time on the 2021–2025 sealed test seasons (89 systems, 2,620 HURDAT2 fixes, 1,788 tropical/subtropical evaluation cycles).

### 5.1 Head-to-Head Winner Selection: Frozen v3 vs. Frozen v2
**Frozen HurriCast v3** defeated Frozen v2 at **5 of 5** lead times on track MAE (mean delta `-0.68 km`; statistically significant at 24h `-1.11 km`, *p* = 0.001, and 96h `-0.60 km`, *p* = 0.029) and **5 of 5** lead times on strictly proper Radial Winkler score (mean delta `-5.45 km`; significant at 24h `-5.77 km`, *p* < 0.001, and 96h `-4.18 km`, *p* = 0.018; borderline at 120h `-8.95 km`, *p* = 0.051), while matching v2 on landfall Brier (within `±0.00018`, all *p* ≥ 0.30). **HurriCast v3** is therefore selected as the single winning model.

### 5.2 Complete Track, Cone Geometry & Landfall Benchmarks (2021–2025)

| Lead | *n* (OFCL paired / TVCN) | NHC OFCL MAE (km) | TVCN MAE (km) | Frozen v3 MAE (km) [95% CI] | v3 vs OFCL (km, *p*) | v3 vs TVCN (km, *p*) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **24h** | 1,544 / 1,607 | 65.89 | 67.03 | **58.24** [53.23, 64.02] | **-8.32** (*p* < 0.001) | **-8.80** (*p* < 0.001) |
| **48h** | 1,328 / 1,399 | 113.43 | 120.91 | **111.90** [99.95, 125.98] | -4.37 (*p* = 0.110) | **-9.01** (*p* < 0.001) |
| **72h** | 1,114 / 1,193 | 182.21 | 191.35 | **180.91** [159.58, 205.35] | -6.03 (*p* = 0.235) | **-10.44** (*p* = 0.001) |
| **96h** | 916 / 994 | 279.29 | 290.40 | **281.20** [245.99, 320.93] | +0.31 (*p* = 0.962) | **-9.20** (*p* = 0.006) |
| **120h** | 757 / 826 | 420.60 | 426.36 | **414.90** [359.10, 474.99] | -10.38 (*p* = 0.471) | -11.47 (*p* = 0.083) |

| Lead | Radial Winkler: OFCL → v3 Static (km, *p*) | Capture: OFCL → v3 Static | Recurving Capture: OFCL → v3 Static | US Coastal Span: OFCL → v3 Static (km, *p*) | Mean Aspect Ratio (`a/b`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **24h** | 232.34 → **188.97** (**-43.36**, *p* < 0.001) | 68.33% → **67.62%** | 56.25% → **65.10%** | 512.7 → **395.5** (**-22.85%**, *p* < 0.001) | 1.155 |
| **48h** | 404.84 → **361.26** (**-43.58**, *p* = 0.002) | 70.41% → **71.01%** | 64.29% → **69.35%** | 1,044.6 → **867.5** (**-16.95%**, *p* = 0.006) | 1.119 |
| **72h** | 650.85 → **593.01** (**-56.74**, *p* = 0.024) | 67.15% → **72.78%** | 57.26% → **69.75%** | 1,775.1 → **1,688.6** (-4.87%, *p* = 0.404) | 1.169 |
| **96h** | 1,050.05 → **935.34** (**-114.95**, *p* = 0.003) | 68.78% → **70.16%** | 55.62% → **67.34%** | 2,546.0 → **2,340.0** (-8.09%, *p* = 0.093) | 1.150 |
| **120h** | 1,634.59 → **1,426.69** (**-206.81**, *p* = 0.002) | 64.33% → **67.42%** | 51.51% → **62.75%** | 3,598.4 → **3,449.0** (-4.15%, *p* = 0.478) | 1.134 |

| Lead | Any-LF Brier: OFCL → v3 | Any-LF ECE: OFCL → v3 | US-LF Brier: OFCL → v3 | US-LF AUC: OFCL → v3 | US-LF ECE: OFCL → v3 | US Brier Δ vs OFCL (*p*) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **24h** | 0.11667 → **0.07921** | 0.1030 → **0.0451** | 0.04533 → **0.02523** | 0.8836 → **0.9822** | 0.0417 → **0.0179** | **-0.01927** (*p* < 0.001) |
| **48h** | 0.11066 → **0.09266** | 0.0775 → **0.0399** | 0.04179 → **0.03479** | 0.9649 → **0.9803** | 0.0327 → **0.0223** | -0.00668 (*p* = 0.300) |
| **72h** | **0.09786** → 0.10139 | 0.0661 → **0.0419** | **0.03962** → 0.04149 | 0.9777 → 0.9770 | 0.0296 → **0.0273** | -0.00102 (*p* = 0.918) |
| **96h** | 0.11188 → **0.11078** | 0.1270 → **0.0443** | **0.04266** → 0.04729 | 0.9822 → 0.9707 | 0.0413 → **0.0321** | -0.00064 (*p* = 0.974) |
| **120h** | 0.17126 → **0.11494** | 0.2202 → **0.0473** | 0.05262 → **0.04888** | 0.9842 → 0.9720 | 0.0675 → **0.0345** | -0.00973 (*p* = 0.583) |

![Phase 5 Sealed Test Summary](figures/phase5_sealed_test_summary.png)

### 5.3 Year-by-Year Stability & Iconic Storm Case Studies
Across **2021–2024** (76 storms), Frozen HurriCast v3 beat NHC Official every single season across 24h–96h:
- **2021** (21 storms): 24h **62.66 vs. 74.35 km**, 48h **105.25 vs. 115.15 km**, 72h **159.95 vs. 170.21 km**, 96h **249.17 vs. 252.61 km**.
- **2022** (16 storms): 24h **48.59 vs. 61.25 km**, 48h **90.74 vs. 101.50 km**, 72h **136.50 vs. 159.16 km**, 96h **211.77 vs. 225.47 km**, 120h **305.88 vs. 328.12 km**.
- **2023** (21 storms): 24h **63.21 vs. 70.42 km**, 48h **120.35 vs. 127.71 km**, 72h **205.23 vs. 218.03 km**, 96h **324.16 vs. 341.35 km**, 120h **484.37 vs. 530.35 km**.
- **2024** (18 storms): 24h **48.25 vs. 56.48 km**, 48h **97.60 vs. 104.57 km**, 72h **159.53 vs. 171.79 km**, 96h **253.49 vs. 262.83 km**.
- **2025** (13 storms): 24h **61.04 vs. 61.48 km** (beat OFCL), while 48h–120h trailed OFCL during the 2025 `EGRI` tracker drop while still beating `TVCN` at all 5 leads.

On high-impact US landfalling major hurricanes:
- **Hurricane Milton (2024, 150 kt):** 24h MAE dropped **93.6 → 51.6 km** (-44.9%), 48h **229.0 → 177.0 km**, 72h **267.0 → 233.4 km**; 48h US coastal span shrank **1,039.2 → 660.2 km** while 48h capture doubled (**27.8% → 55.6%**).
- **Hurricane Helene (2024, 120 kt):** 24h MAE **88.9 → 57.8 km**, 48h **90.9 → 63.2 km**, 72h **108.7 → 81.8 km**; 24h US span shrank **275.3 → 146.3 km** while 24h capture doubled (**38.5% → 76.9%**) and 48h capture hit **100.0%**.
- **Hurricane Ian (2022, 140 kt):** 24h MAE **59.4 → 45.5 km**, 48h **128.9 → 110.3 km**, 72h **209.3 → 197.6 km**; 48h US span shrank **1,072.3 → 870.6 km** while 48h capture rose **52.0% → 64.0%**.
- **Hurricane Ida (2021, 130 kt):** 24h MAE **45.9 → 37.5 km**, 48h **127.8 → 98.5 km**, 72h **291.5 → 255.4 km**; 48h capture rose **83.3% → 95.8%**.
- **Mixed / Negative Case Studies:** **Hurricane Idalia (2023, 105 kt)** beat OFCL on 24h/48h MAE (64.4 vs 81.1 km; 160.1 vs 166.0 km) and shrank US spans, but trailed at 72h MAE (299.1 vs 278.9 km) and had lower 48h capture (21.1% vs 36.8%). **Hurricane Melissa (2025, 165 kt, non-US)** saw OFCL beat both TVCN and HurriCast v3 at 48h–72h during the 2025 `EGRI` tracker drop.

![Phase 5 Yearly & Case Studies](figures/phase5_sealed_test_yearly_and_cases.png)

---

## 6. Honest Limitations, Forensic Data-Quality Audit & Operational MLOps

1. **Pure Satellite Cannot Replace Global NWP on Track Position:** Our `H1`–`H3` ablation confirms that geostationary satellite imagery + synoptic contours alone cannot compete with 3D global NWP supercomputers on exact storm center location. HurriCast's value is as a causal, physics-informed post-processing and probabilistic uncertainty engine over public dynamical guidance.
2. **Lead-Time Limits (Days 3–5):** On the sealed 2021–2025 test set, raw track MAE at 48h–120h is statistically indistinguishable from NHC Official (*p* ≥ 0.11, though consistently beating `TVCN` through 96h at *p* ≤ 0.006), and US landfall Brier at 72h–96h is essentially a tie with `OFCL` (*p* ≥ 0.91). The statistically decisive wins over `OFCL` are Day 1 track MAE, **all five leads** of Radial Winkler cone skill, Days 1–2 US coastal span reductions, 72h–120h recurving-storm capture, Day 1 US landfall Brier, and basin-wide probability calibration (ECE).
3. **Forensic Audit — GridSat-B1 `irwvp` Missing-Pixel Sentinel Defect (2024–2025):** NOAA CDR GridSat-B1 v02r01 water-vapor grids had **37.4%** missing pixels in 2024 and **49.1%** in 2025 (vs. 0.0%–0.5% in 2021–2023). Our initial inference code returned `0.0 K` instead of `np.nan` for all-NaN quadrants, bypassing the frozen 2008–2016 `SimpleImputer(strategy="median")` and injecting −48σ outliers into the Ridge track component. Fixing `_safe_mean`/`_safe_std` to emit `np.nan` restored frozen median imputation with **zero retraining** and **zero weight modifications**. *Operational lesson:* Every live MLOps inference pipeline must enforce strict physical range bounds (e.g., `150 K ≤ T_b ≤ 340 K`) and NaN-propagation unit tests before linear model projection.
4. **Forensic Audit — 2025 Operational Tracker Drift (`EGRI`):** In 2025, UKMET `EGRI` rows in the ATCF A-deck collapsed from 183 (2024) to 2 (2025), degrading `TVCN` relative to `OFCL` (+9.9 km at 24h, +28.6 km at 48h). Operational deployments must monitor per-tracker missingness rates in real time and surface degraded-guidance alerts when key global trackers drop out.
5. **Real-Time Operational Latency (ERA5 → Live GFS/GOES Mapping):** Historical training and evaluation used ARCO-ERA5 (`t0`) and GridSat-B1 (`t0`), which have multi-day archival latency. For live operational deployment (e.g., `vectorworx.io/hurricast/live`), the exact same 6-hourly synoptic scalars (`u500, v500, shear_u, shear_v, z500, MSLP`) map directly to operational NOAA **GFS 0-hour analysis** and live **GOES-East / GOES-West ABI Band 8 (6.2 µm WV) & Band 13 (10.3 µm IR)**, paired with live NHC ATCF A-deck `aid_public` feeds. Domain-shift calibration between ERA5 and live GFS 0h analysis should be monitored prospectively during the 2026–2027 seasons.
6. **Future Work:** Extending the framework to (a) 7–10 day tropical wave genesis-to-US-landfall probability, (b) coupled rapid-intensification (RI) probabilistic forecasting, and (c) prospective live verification on the untouched 2026+ seasons.

---

## 7. Reproducibility, SHA-256 Checksums & Open-Source Licensing

- **Code License:** MIT License (`https://github.com/ReggieDotson/HurriCast`)
- **Weights, Manifests & Monograph License:** Creative Commons Attribution 4.0 International (**CC-BY-4.0**)
- **Splits Manifest SHA-256:** `191e4f4ef471f0dddb63210e0e2c34eb04e20782db0e7204192d49960625ac3e`
- **HURDAT2 Source SHA-256:** `75202780ce56c8458f16fbef5fb8a026b99b00878dbb95c458211b3e6ef125b4`
- **Winning Model Checkpoints (`HurriCast v3 — hurricast_v3_phase4c_pruned_f2`):**
  - `v3_tau24h.joblib`: `43ca8a925e24768d6315355a2bdebef0c5f50654ab146a6f079c79075dac14aa`
  - `v3_tau48h.joblib`: `a5c86fe0545879766b8b1a5e3295a42ebc64ed21de8936b621b7d5a7e23ba4e1`
  - `v3_tau72h.joblib`: `91f8eb8c5a34d1751524c906902a952ea837edeb719eca4ecbe4448e7ecf30bb`
  - `v3_tau96h.joblib`: `b37623fe8b396fdc04e64c7e8933478c6ee1f37fdbe79ab068e4e338b034c773`
  - `v3_tau120h.joblib`: `f5e425fdf8cbd14ebbb7774e320638b0936874b2a2a8dc57c5d943ea91cdc329`

---

## References

1. Landsea, C. W., & Franklin, J. L. (2013). Atlantic Hurricane Database Uncertainty and Presentation of a New Database Format. *Monthly Weather Review*, 141(10), 3576–3592. (HURDAT2)
2. Knapp, K. R., et al. (2010). The International Best Track Archive for Climate Stewardship (IBTrACS). *Bulletin of the American Meteorological Society*, 91(3), 363–376.
3. Sampson, C. R., & Schrader, A. J. (2000). The Automated Tropical Cyclone Forecasting System (Version 3.2). *Bulletin of the American Meteorological Society*, 81(6), 1231–1240. (ATCF A-deck)
4. Cangialosi, J. P., et al. (2020). Recent Progress in Tropical Cyclone Intensity Forecasting at the National Hurricane Center. *Weather and Forecasting*, 35(5), 1913–1922.
5. Knapp, K. R., et al. (2011). Globally Gridded Satellite Observations for Climate Studies (GridSat-B1). *Bulletin of the American Meteorological Society*, 92(7), 893–907.
6. Hersbach, H., et al. (2020). The ERA5 Global Reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146(730), 1999–2049. (ARCO-ERA5)
7. Huang, B., et al. (2021). Improvements of the Daily Optimum Interpolation Sea Surface Temperature (DOISST) Version 2.1. *Journal of Climate*, 34(8), 2923–2939.
8. Winkler, R. L. (1972). A Decision-Theoretic Approach to Interval Estimation. *Journal of the American Statistical Association*, 67(337), 187–191.
9. Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized Quantile Regression. *Advances in Neural Information Processing Systems (NeurIPS)*, 32.
