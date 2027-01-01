# HurriCast: Operationally Causal Tropical Cyclone Track, Oriented Uncertainty Ellipse, and Monotonic Landfall Probability Forecasting

**Author:** Reggie Dotson (ORCID: [0009-0009-9363-8698](https://orcid.org/0009-0009-9363-8698))  
**Date:** January 1, 2027 (Revised Post-Peer-Review Edition — Operational `v4-Live` Release)  
**Target Preprint / Venue:** ESS Open Archive (Earth and Space Science Open Archive) / *Weather and Forecasting*  
**Open-Source Licensing:** Source code under **MIT License** (`LICENSE`); frozen model weights, manifests, and scientific documentation under **CC-BY-4.0** (`LICENSE-DATA-DOCS`)  
**Repository:** [https://github.com/ReggieDotson/HurriCast](https://github.com/ReggieDotson/HurriCast)  
**Operational Status Disclosure:** **Experimental Research Beta.** Not an official forecast. For life-safety decisions and official warnings, always consult the National Hurricane Center at [https://www.nhc.noaa.gov/](https://www.nhc.noaa.gov/).

---

## Plain-Language Executive Summary

When a hurricane threatens the United States, the National Hurricane Center (NHC) issues an official 5-day forecast track (`OFCL`) surrounded by a "cone of uncertainty." That cone is constructed from fixed circles whose radii depend only on forecast lead time (24, 48, 72, 96, or 120 hours) and the trailing 5-year average NHC track error—using the exact same circle size whether the steering flow is crystal clear and all dynamical models agree, or whether the storm is approaching a sharp recurvature where models strongly diverge.

**HurriCast** is an open-source, scientifically audited AI forecasting system designed to test whether statistical post-processing of raw public dynamical guidance ("spaghetti tracks" from US, European, UK, Canadian, and Navy supercomputers plus the 20-member GEFS ensemble) and storm-specific recent model accuracy can produce tighter storm paths, sharper oriented oval warning cones, and cleaner cumulative landfall probabilities—**without ever reading or copying NHC's official human forecast (`OFCL`)**.

Following an independent scientific and operational peer review (OpenAI Astra, January 1, 2027), we explicitly separated our **retrospective research benchmark (`HurriCast v3`)**—which used post-season `HURDAT2` initial positions and `ERA5` reanalysis winds—from a newly built, **100% operationally causal live system (`HurriCast v4-Live`)** that uses **ZERO `ERA5` reanalysis, ZERO `OISST`, ZERO `HURDAT2` inputs, and ZERO `OFCL`/`HCCA` inputs**. Every single input to `v4-Live` comes exclusively from real-time 6-hourly NHC ATCF A-deck files (`CARQ` operational storm state, early/interpolated dynamical tracks, GEFS 20-member spread, and `CARQ`-verified 12h/24h recent model skill).

Trained strictly on **2008–2016** (140 storms), selected via validation ablation on **2017–2020** (85 storms), cryptographically locked with SHA-256 checksums (`manifests/frozen_model_v4_live.json`), and evaluated out-of-sample with zero retraining on **2021–2025** (89 Atlantic storms; *B* = 5,000 paired storm-block bootstrap), **HurriCast v4-Live** proves that our core operational gains survive intact under live 6-hourly NHC data constraints:

- **Beats NHC's multi-model consensus (`TVCN`) with statistical significance at every single lead from Day 1 through Day 5** (`-8.49 km` to `-11.21 km`, all *p* <= 0.0264 on the three-way homogeneous sample).
- **Beats NHC Official (`OFCL`) on Day 1 and Day 2 track accuracy with statistical significance:** **57.94 vs 65.89 km** at 24h (`-7.95 km`, **-12.1%**, *p* < 0.0001) and **107.92 vs 113.44 km** at 48h (`-5.52 km`, **-4.9%**, *p* = 0.0336), with a modest edge to statistical tie on Days 3–5 (`-6.12 km` at 72h, `+2.03 km` at 96h, `-8.54 km` at 120h).
- **Sharper warning cones at all 5 leads, trimming US coastal warning zones:** Oriented Ellipse Radial Winkler beats `OFCL` with statistical significance at **every lead from 24h to 120h** (`-17.1%` to `-8.1%`, all *p* <= 0.0052) while maintaining 68.8%–72.3% capture (above the 67% target) and trimming **19.7%** (24h) and **16.0%** (48h) of US coastal warning span.
- **Recurving-storm capture breakthrough survives 100% operationally:** On storms curving northeast, NHC's official 72h–120h circular cones captured only **48.4%–52.6%** of storms; `v4-Live`'s oriented ellipse captured **62.5%–71.0%** (+13.3 to +20.9 percentage points).
- **Cleaner, 100% physically coherent landfall odds:** Reduces US landfall Brier error vs the reproducible `OFCL` circular-cone Gaussian comparator by **-29.0%** (24h, *p* < 0.0001), **-12.9%** (48h), **-14.7%** (72h), **-28.1%** (96h), and **-43.5%** (120h), with **100.0%** temporal monotonicity (`P(24h) <= ... <= P(120h)`) and **100.0%** subset coherence (`P(US) <= P(Any)`).

---

## 1. Scientific Motivation, Operational Causality Contract, and Data Provenance

### 1.1 Validity Time vs. Operational Availability Time (P0.1, P0.2, P0.9)

A forecasting system is **operationally causal** only if every input feature $X_j$ satisfies $A(X_j) leq T_{mathrm{cutoff}}$, where $A(X_j)$ is the real-time availability timestamp of that exact data version at the 6-hourly NHC advisory cycle ($00, 06, 12, 18$ UTC). In our earlier retrospective experiments (`HurriCast v1–v3`), two inputs violated strict operational availability even though they were temporally aligned to $t_0$:

1. **ARCO-ERA5 Reanalysis (`v2`/`v3`):** ERA5 assimilates observations across a 12-hour 4D-Var window (extending beyond $t_0$) and is released with a multi-day latency. While valid at $t_0$, ERA5 500 hPa steering winds and 200–850 hPa vertical shear are **not** available in real time.
2. **Post-Season `HURDAT2` Best Track (`v1–v3`):** `HURDAT2` positions and intensities are finalized months after hurricane season using post-storm reanalysis. Across 2008–2025, real-time NHC `CARQ` operational positions differ from post-season `HURDAT2` by a median of **11.1 km** (mean **13.3–17.5 km**, 90th percentile **33.4–43.1 km**). Using `HURDAT2` as an input or as the verification truth for recent 12h/24h model errors (`F2`) therefore confers a retrospective information advantage.

To resolve both issues completely, we distinguish two explicitly labeled system classes:

| Dimension | Retrospective Benchmark (`HurriCast v3`) | **Operational Live System (`HurriCast v4-Live`)** |
| :--- | :--- | :--- |
| **Initial storm position, wind, MSLP, motion** | Post-season `HURDAT2` (retrospective) | **Real-time ATCF `CARQ` (`tau in {0, -6, -12, -24}`)** |
| **F2 recent 12h/24h model error truth** | Post-season `HURDAT2` (retrospective) | **Real-time ATCF `CARQ(t0)` (100% operational)** |
| **Upper-air reanalysis (`ERA5`)** | Yes (500 hPa winds, 200–850 hPa shear, z500/MSLP) | **ZERO (`uses_era5 = False`)** |
| **Sea-surface temperature (`OISST`)** | Yes (via H3 CNN) | **ZERO (`uses_oisst = False`)** |
| **Satellite imagery (`GridSat-B1`)** | Yes (IR & WV synoptic scalars + H2/H3) | **Ablated on Val; excluded after `ATCF+CARQ` won** |
| **Dynamical guidance inputs** | ATCF early/interpolated + GEFS 20-member | **ATCF early/interpolated + GEFS 20-member** |
| **NHC Official (`OFCL`) / `HCCA` as input** | **NEVER** | **NEVER** |
| **Verification ground truth ($y$)** | Post-season `HURDAT2` (NHC standard) | **Post-season `HURDAT2` (NHC standard)** |

### 1.2 Real-Time Operational Data Sources and Availability Audit

All inputs to `HurriCast v4-Live` come from a single public operational feed published every 6 hours by NOAA/NHC:
- **NHC ATCF A-Deck Archive (`aal*.dat.gz`, 2001–2025):** Parsed via `src/hurricast/data/carq.py` and `src/hurricast/data/atcf_extended.py`.
  - **`CARQ` operational analysis:** 13,415 operational cycles across 445 storms (2001–2025), 100.0% complete for `lat0`, `lon0`, `wind0_kt`, `mslp0_mb`, and `-6h/-12h/-24h` track history. Across all tropical/subtropical cycles with an `OFCL` 24h forecast, `CARQ` is present on **99.7%** (Train 2008–2016), **100.0%** (Val 2017–2020), and **100.0%** (Test 2021–2025).
  - **Early/interpolated dynamical guidance:** `TVCN` (anchor), `AVNI`, `HWFI`, `AEMN`, `CMCI`, `UKMI`/`EGRI`, `EMXI`, `NVGI`, `GFSO`, `CLP5`, and vertical Beta-and-Advection steering divergence (`TABD`/`BAMD` minus `TABS`/`BAMS`).
  - **GEFS 20-member ensemble (`AC00`, `AP01`–`AP20`):** Directional along-track and cross-track standard deviations projected onto the forecast heading vector.
  - **Causal trailing-5-year NHC cone radius (`nhc_cone_r_km`):** Computed strictly from prior completed seasons `[Y-5, Y-1]` (< Y), matching NHC's annual pre-season cone radius publication.
  - **`OFCL` and `HCCA`:** Strictly excluded from all model inputs (enforced programmatically by `assert_operational_feature_names()` and unit-tested in `tests/test_v4_live_operational.py`).

### 1.3 Holdout Terminology and Evaluation Status (P0.10)

- **Training Set (2008–2016):** 2,839 operational `CARQ` tropical/subtropical cycles across 140 storms (4-year chronological out-of-fold cross-validation inside Train: `{2008–2009, 2010–2011, 2012–2013, 2014–2016}`).
- **Validation Set (2017–2020):** 1,792 cycles across 85 storms — used strictly for architecture selection and the `v4-Live` satellite ablation.
- **Evaluated Out-of-Sample Test Set (2021–2025):** 1,755 cycles across 89 storms — evaluated with zero retraining after cryptographic freezing (`manifests/frozen_model_v4_live.json`). Because `v4-Live` was constructed after inspecting retrospective `v3` performance on 2021–2025, 2021–2025 is accurately classified as an **evaluated out-of-sample retrospective-live replay**, NOT a pristine untouched blind test.
- **Reserved Future Independent Live Evaluation (2026+):** The 2026 Atlantic hurricane season (and subsequent seasons) remains completely unseen and is designated as the next true prospective independent live evaluation under frozen `HurriCast v4-Live` checkpoints.

---

## 2. Mathematical Definitions and Verification Methodology (P0.4, P0.5, P0.7)

### 2.1 Track Error and Storm-Relative Decomposition

For cycle $i$ at forecast lead $	au in {24, 48, 72, 96, 120}$ h, track error is the great-circle Haversine distance $e_i(	au) = d_{mathrm{hav}}((hat{phi}_i, hat{lambda}_i), (phi_i^{mathrm{true}}, lambda_i^{mathrm{true}}))$ in km against post-season `HURDAT2`. Defining the forecast unit heading vector $mathbf{u} = (u_x, u_y)$ in local tangent-plane kilometers (east, north) along the predicted track segment, the error vector $mathbf{e} = (e_x, e_y)$ decomposes into along-track error $e_a = e_x u_x + e_y u_y$ and cross-track error $e_c = -e_x u_y + e_y u_x$.

### 2.2 Oriented Uncertainty Ellipse and Radial Winkler Score (P0.4)

HurriCast predicts an oriented 67% uncertainty ellipse centered at $(hat{phi}_i, hat{lambda}_i)$ with along-track semi-axis $a_i > 0$ and cross-track semi-axis $b_i > 0$ aligned to $mathbf{u}$. Define the area-equivalent effective radius $r_{mathrm{eff}} = sqrt{a_i b_i}$ and the normalized Mahalanobis distance:

$$d_{mathrm{norm}} = sqrt{left(rac{e_a}{a_i}ight)^2 + left(rac{e_c}{b_i}ight)^2}$$

The forecast ellipse captures the verifying storm center if and only if $d_{mathrm{norm}} leq 1$. For nominal coverage $1 - alpha = 0.67$ ($alpha = 0.33$), our **Radial Winkler Score** (in km; lower is better) is defined as:

$$W_alpha(e_a, e_c; a_i, b_i) = 2 r_{mathrm{eff}} + rac{2}{alpha} maxBig(0, (d_{mathrm{norm}} - 1) cdot r_{mathrm{eff}}Big)$$

**Properties and mathematical limitations:** When $a_i = b_i = R$ (an isotropic circle, such as NHC's official cone), $r_{mathrm{eff}} = R$ and $d_{mathrm{norm}} cdot r_{mathrm{eff}} = |mathbf{e}|$, reducing identically to the standard 1D radial interval Winkler score $2R + rac{2}{alpha}max(0, |mathbf{e}| - R)$. We explicitly note that for general 2D anisotropic distributions, $W_alpha$ is a **storm-relative geometric skill score** combining area-equivalent width ($2sqrt{ab}$) with a linear miss penalty, rather than a strictly proper multivariate scoring rule for arbitrary bivariate densities. Accordingly, we report $W_alpha$ alongside empirical 67% capture rate, US coastal warning span (km of intersected US coastline), recurving-storm capture, and an explicit Oriented Ellipse vs. Isotropic Circle geometry ablation.

### 2.3 Reproducible OFCL Landfall Probability Comparator (P0.5)

Because NHC does not publish a numeric 24h–120h cumulative landfall probability product in the ATCF A-deck, we construct a fully reproducible, deterministic **OFCL circular-cone Gaussian-tail comparator** $P_{mathrm{OFCL}}(i, k)$:
1. For forecast cycle $i$ and lead index $k in {0, dots, 4}$, compute the minimum geodesic distance $d_{min}(i, k)$ (km) from the official `OFCL` track points $j in {0, dots, k}$ to the Atlantic basin coastline (Any-Landfall) or US coastline (US-Landfall).
2. Map the causal trailing-5-year NHC 67% circular cone radius $R_k$ to an isotropic 2D Gaussian standard deviation $sigma_k = R_k / sqrt{-2 ln(1 - 0.67)} = R_k / 1.4891$.
3. Evaluate $P_{mathrm{OFCL}}(i, k) = exp!left(-rac{1}{2}(d_{min}(i, k) / sigma_k)^2ight)$. This yields $P = 1.0$ when the official track crosses land ($d_{min} = 0$) and $P = 0.33$ at the exact 67% cone boundary ($d_{min} = R_k$).

### 2.4 Paired Storm-Block Bootstrap and Multiplicity (P0.7, P1.5)

Because 6-hourly cycles within the same hurricane are strongly autocorrelated, all significance tests use a **paired storm-block bootstrap with *B* = 5,000 replicates**, resampling whole storms with replacement. For each paired metric $Delta = ar{m}_A - ar{m}_B$, we report exact paired means ($ar{m}_A$, $ar{m}_B$ on the identical cycle intersection so $ar{m}_A - ar{m}_B = Delta$ identically), percentile 95% confidence intervals, two-sided bootstrap p-values ($p = 2 min(Pr(Delta^* leq 0), Pr(Delta^* geq 0))$), cycle count $n$, and unique eligible storm count $S$. Across our 5 primary forecast leads, a conservative Bonferroni threshold is $alpha_{mathrm{Bonf}} = 0.01$; we flag both nominal ($p < 0.05$) and multiplicity-adjusted ($p < 0.01$) significance transparently.

---

## 3. Model Progression, Validation Ablation, and Retrospective Sentinel Audit

### 3.1 Pure-Imagery Ablation and Hybrid Architecture (P0.8)

In Phase 4 (`2017–2020` validation), standalone convolutional vision models without dynamical NWP tracks (`H1` satellite-only, `H2` + ERA5 z500/MSLP, `H3` + OISST) achieved 24h track MAE of **180–186 km** versus **72.8 km** for NHC `OFCL`—a **2.47× to 2.55×** error multiplier at 24h (and **2.2× to 3.1×** across 24h–120h; correcting an earlier overstated multiplier). Pure imagery therefore cannot replace global NWP supercomputers for center location, motivating our lean hybrid statistical post-processing design.

### 3.2 Operational `v4-Live` Validation Ablation (`2017–2020`, 85 Storms)

Training strictly on `2008–2016` with 100% operational `CARQ` + ATCF + GEFS + `CARQ`-verified `F2` features, we tested adding causal satellite-only IR & Water Vapor features (GridSat-B1 channels 0–5 with explicit missingness flags, zero ERA5/OISST) on `2017–2020` validation:

| Validation Candidate (`2017–2020`, 85 Storms) | Equal-Lead Mean Track MAE (km) | Equal-Lead Mean Ellipse Winkler (km) | Selection Decision |
| :--- | :---: | :---: | :--- |
| **`v4_Live_ATCF_CARQ_Only` (Zero Satellite)** | **201.14** | **704.88** | **Selected & Frozen as `v4-Live`** |
| `v4_Live_Full` (+ Causal Satellite IR/WV) | 206.62 | 734.31 | Rejected (adds variance, degrades MAE & Winkler) |

**Key operational finding:** Once real-time `CARQ`, dynamical consensus spreads, GEFS 20-member directional spread, BAM vertical steering divergence, and `CARQ`-verified recent storm skill (`F2`) are included, adding compact GridSat-B1 IR/WV scalars degraded validation performance. Selecting `v4_Live_ATCF_CARQ_Only` makes `HurriCast v4-Live` both more accurate and **completely immune to GridSat-B1-to-GOES-ABI sensor shift and 2024–2025 `irwvp` satellite outages**.

### 3.3 Post-Unseal Sentinel Correction Disclosure for Retrospective `v3` (P0.3, P0.8, P1.6)

During the initial unsealed evaluation of retrospective `HurriCast v3` on 2021–2025, GridSat-B1 `v02r01` water-vapor (`irwvp`) missing-pixel rates jumped from **0.0%–0.5%** (2021–2023) to **37.4%** (2024) and **49.1%** (2025). Our synoptic scalar extractor initially returned `0.0 K` instead of `np.nan` for all-NaN quadrants, bypassing the frozen 2008–2016 median imputer and injecting $-48sigma$ outliers into Ridge regression:
- **Before sentinel fix (retrospective `v3`, 2024–2025):** 24h Track MAE inflated to **96–103 km** (catastrophic failure on affected cycles).
- **After sentinel fix (`0.0 K -> np.nan`, zero retraining, unchanged SHA-256 checkpoints):** 24h Track MAE across 2021–2025 returned to **58.4 km** (`-8.32 km` vs `OFCL`).
- **Corrected `v3` vs `v2` equal-lead Winkler mean (P0.8):** Across 24h–120h on 2021–2025, retrospective `v3` improved Radial Winkler over `v2` by a true equal-lead mean of **-5.27 km** (correcting an earlier typographical summary).

Because inspecting 2024–2025 MAE preceded this preprocessing fix, we **withdraw any "pristine single-pass sealed test" claim for retrospective `v3`**. Crucially, operational **`HurriCast v4-Live` uses zero GridSat-B1 inputs** and is therefore structurally unaffected by this anomaly.

---

## 4. Operational `HurriCast v4-Live` Evaluation on 2021–2025 (*B* = 5,000)

![HurriCast v4-Live 2021-2025 Operational Performance Summary](figures/phase6_v4_live_summary.png)

### 4.1 Three-Way Homogeneous Track Verification: `v4-Live` vs. `OFCL` vs. `TVCN` (P0.6, P1.1, P1.2)

Every row below is evaluated on the **exact three-way cycle intersection** where `HurriCast v4-Live`, NHC `OFCL`, and `TVCN` are all present and verify against `HURDAT2`. Displayed means reproduce every reported $Delta$ by exact subtraction:

| Lead | Cycles ($n$) | Storms ($S$) | `v4-Live` MAE (km) | `OFCL` MAE (km) | `TVCN` MAE (km) | $Delta$ vs `OFCL` [95% CI] | *p* (vs `OFCL`) | $Delta$ vs `TVCN` | *p* (vs `TVCN`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **24h** | 1,544 | 84 | **57.94** | 65.89 | 66.43 | **-7.95** [-10.08, -5.89] | **< 0.0001**** | **-8.49** | **< 0.0001**** |
| **48h** | 1,328 | 73 | **107.92** | 113.44 | 117.90 | **-5.52** [-10.15, -0.56] | **0.0336*** | **-9.98** | **< 0.0001**** |
| **72h** | 1,113 | 64 | **175.85** | 181.97 | 186.75 | -6.12 [-13.50, +2.23] | 0.1364 | **-10.89** | **< 0.0001**** |
| **96h** | 915 | 52 | 281.24 | **279.21** | 289.45 | +2.03 [-13.77, +18.86] | 0.7892 | **-8.20** | **0.0008**** |
| **120h** | 755 | 41 | **411.50** | 420.04 | 422.71 | -8.54 [-36.15, +17.67] | 0.5460 | **-11.21** | **0.0264*** |

**Nominal two-sided $p < 0.05$; **survives Bonferroni multiplicity correction across 5 leads ($p < 0.01$).*

**Side-by-side Retrospective `v3` vs Operational `v4-Live` (P0.1, P0.2):** Removing `ERA5` reanalysis and `HURDAT2` best-track inputs cost almost nothing at 24h (`-8.32 km` in retrospective `v3` vs `-7.95 km` in operational `v4-Live`) and **improved** 48h track accuracy (`-4.37 km` in `v3` vs `-5.52 km`, *p* = 0.0336 in `v4-Live`)! This demonstrates that the short-lead track advantage comes primarily from regime-aware dynamical post-processing and `CARQ`-verified recent storm skill (`F2`), not retrospective ERA5 leakage.

### 4.2 Equal-Storm-Weight Sensitivity (P1.3)

Weighting every eligible storm equally (averaging within each storm first, then across $S$ storms, *B* = 5,000) confirms the strong Day 1 operational advantage while transparently showing that longer-lead gains are concentrated in longer-lived storms:
- **24h ($S = 84$):** `v4-Live` **62.71** vs `OFCL` 71.23 km ($Delta = mathbf{-8.52	ext{ km}}$, **-12.0%**, 95% CI `[-11.70, -5.55]`, ***p* < 0.0001**).
- **48h ($S = 73$):** `v4-Live` **120.05** vs `OFCL` 125.48 km ($Delta = -5.43	ext{ km}$, -4.3%, 95% CI `[-13.47, +2.39]`, *p* = 0.1724).
- **72h–120h ($S = 64, 52, 41$):** Statistical ties (`+2.78 km`, `+2.51 km`, `+6.47 km`, all *p* >= 0.58).

### 4.3 Oriented Uncertainty Ellipse, Geometry Ablation, and Recurving Storms (P0.4, P1.8)

| Lead | Storms ($S$) | `v4-Live` Cap (%) | `OFCL` Cap (%) | `v4-Live` Winkler (km) | `OFCL` Winkler (km) | $Delta$ Winkler (%) | *p* | US Coastal Span $Delta$ | Recurving Cap (`v4` vs `OFCL`) | Ellipse vs Circle $Delta$ Wink |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **24h** | 84 | **68.8%** | 68.3% | **192.5** | 232.3 | **-39.8 (-17.1%)** | **< 0.0001**** | **-19.7%** | **65.1%** vs 55.3% | +0.65 km (*p* = 0.71) |
| **48h** | 73 | **71.1%** | 70.4% | **359.5** | 404.9 | **-45.4 (-11.2%)** | **0.0008**** | **-16.0%** | **69.2%** vs 61.1% | **-9.21 km** (*p* = 0.0056) |
| **72h** | 64 | **72.3%** | 67.2% | **598.4** | 650.9 | **-52.5 (-8.1%)** | **0.0052**** | **-5.2%** | **69.3%** vs 48.4% | -10.20 km (*p* = 0.18) |
| **96h** | 52 | **71.1%** | 68.8% | **962.5** | 1,050.1 | **-87.6 (-8.3%)** | **0.0044**** | **-4.0%** | **62.5%** vs 49.2% | -22.34 km (*p* = 0.0504) |
| **120h** | 41 | **70.0%** | 64.3% | **1,422.8** | 1,634.6 | **-211.8 (-13.0%)** | **0.0024**** | +2.7% | **71.0%** vs 52.6% | -0.97 km (*p* = 0.96) |

**Geometry ablation verdict (P1.8):** At 24h, isotropic dynamic scaling accounts for virtually all of the `-17.1%` Winkler gain over `OFCL`. From 48h to 96h, anisotropic **oriented ellipse geometry** adds an additional `-9.2` to `-22.3 km` Winkler reduction over an isotropic dynamic circle while driving the dramatic recurving-storm capture recovery (+13.3 to +20.9 percentage points at 72h–120h).

### 4.4 Leave-One-Season-Out (2021–2025) Stability Analysis (P1.4, P1.7)

![Leave-One-Season-Out Stability and Operational Replay Cones](figures/phase6_v4_live_stability_and_cases.png)

Dropping each individual season (2021, 2022, 2023, 2024, 2025) in turn proves that `v4-Live`'s gains are **not** driven by any single season:
- **Radial Winkler vs `OFCL`:** Negative (favorable) in **25 out of 25** (lead × dropped-season) combinations (24h range: `-32.3` to `-46.8 km`; 48h: `-34.9` to `-63.1 km`; 72h: `-41.7` to `-71.2 km`).
- **Track MAE vs `OFCL`:** Negative in **15 out of 15** (24h–72h × dropped-season) combinations (24h range: `-6.8` to `-9.3 km`; 48h: `-4.0` to `-9.1 km`; 72h: `-3.3` to `-13.1 km`).
- **Note on 2025 tracker availability (P1.7):** In 2025, `EGRI` row counts in the ATCF A-deck dropped from 183 (2024) to 2 (2025) concurrently with wider `TVCN`-`OFCL` divergence. We record this strictly as a **concurrent diagnostic observation**—not a demonstrated causal explanation—and note that `v4-Live` still beat `OFCL` on 24h track MAE and all-5-lead Winkler even with 2025 included.

### 4.5 Monotonic Landfall Probability Verification, Calibration, and Coherence (P0.5, P1.9)

| Lead | Cycles ($n$) | Storms ($S$) | US Landfall Rate | `v4-Live` US Brier | `OFCL` US Brier | $Delta$ Brier (%) | *p* | US AUC (`v4` / `OFCL`) | US ECE (`v4` / `OFCL`) | Any-LF Brier $Delta$ (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **24h** | 1,641 | 87 | 5.2% | **0.0321** | 0.0453 | **-0.0132 (-29.0%)** | **< 0.0001**** | **0.975** / 0.959 | **0.0204** / 0.0419 | **-30.0%** (*p* < 0.0001) |
| **48h** | 1,498 | 78 | 8.9% | **0.0364** | 0.0418 | -0.0054 (-12.9%) | 0.2396 | **0.984** / 0.973 | **0.0299** / 0.0340 | -16.8% (*p* = 0.072) |
| **72h** | 1,318 | 69 | 10.9% | **0.0338** | 0.0396 | -0.0058 (-14.7%) | 0.5280 | **0.986** / 0.978 | **0.0301** / 0.0313 | -5.0% (*p* = 0.753) |
| **96h** | 1,183 | 64 | 12.8% | **0.0307** | 0.0427 | -0.0120 (-28.1%) | 0.2076 | **0.989** / 0.982 | **0.0305** / 0.0413 | -18.6% (*p* = 0.335) |
| **120h** | 1,035 | 56 | 13.3% | **0.0297** | 0.0526 | -0.0229 (-43.5%) | 0.1104 | **0.989** / 0.984 | **0.0267** / 0.0675 | **-43.4%** (*p* = 0.0044) |

**Physical coherence audit (P1.9):** Across all 2021–2025 operational forecasts, `v4-Live` achieves **100.0%** temporal monotonicity (`P(<= 24h) <= P(<= 48h) <= P(<= 72h) <= P(<= 96h) <= P(<= 120h)`) for both US and Any-Basin landfall probabilities, and **100.0%** subset coherence (`P(US <= tau) <= P(Any <= tau)`).

---

## 5. Limitations, Operational Readiness, and Reproducibility (P1.10, P1.12)

1. **Scope of Operational Validation:** While `v4-Live` eliminates all retrospective `ERA5` and `HURDAT2` input dependencies, the 2021–2025 test was executed on archived ATCF A-deck files after retrospective `v3` inspection. True prospective operational validation requires running frozen `v4-Live` in real time during the **2026 Atlantic hurricane season** with immutable pre-verification logging.
2. **Track Accuracy Beyond Day 2:** On Days 3–5, `v4-Live` reliably beats raw `TVCN` consensus (`-8.2` to `-11.2 km`, *p* <= 0.026), but is statistically indistinguishable from human NHC `OFCL` forecasters on raw center MAE. Its Day 3–5 operational value lies in **oriented uncertainty ellipse calibration** and **recurving-storm capture**, not claiming superior 5-day center accuracy over NHC.
3. **Production Safety Controls (`src/hurricast/live/infer_v4_live.py`):** The live inference engine verifies SHA-256 checkpoint integrity on startup, enforces strict `<= t0_utc` causality filtering, and **hard-suppresses forecast output** if `CARQ` is missing/out-of-bounds or anchor dynamical guidance is absent. All public web displays carry prominent experimental research-beta disclosures and direct links to [https://www.nhc.noaa.gov/](https://www.nhc.noaa.gov/).
4. **Machine-Readable Manifests & Reproducibility:** Complete feature inventories, SHA-256 checkpoint hashes, and *B* = 5,000 bootstrap statistics are published in `manifests/frozen_model_v4_live.json`, `manifests/phase6_v4_live_results.json`, and `manifests/replay_examples_2021_2025.json`, verified by automated unit tests in `tests/test_v4_live_operational.py`.
