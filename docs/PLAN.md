# HurriCast Phase 1 Plan

**Status:** Planning and live dataset verification only. No model training has been started. No GitHub push has been made; Reggie has not yet shared the repository.

**Goal (Reggie):** Predict whether an Atlantic tropical cyclone will make landfall, and narrow the coastal landfall / impact corridor earlier and tighter than the standard NHC cone and global models, at 24, 48, 72, 96, and 120 hours before landfall.

**Hypothesis:** A minimal-variable, hemisphere-scale imagery model — time-lapse infrared and water-vapor satellite fields, plus clean synoptic contour layers, and optionally ocean heat — can narrow the landfall corridor without hundreds of hand-built predictors.

**Rigor:** Zero overfitting and zero data leakage. Storm- and season-isolated train / validation / sealed test splits. SHA-256 frozen manifests before any test scoring. Paired storm-block bootstrap against archived NHC official forecasts and consensus. Final product is a PhD-level, peer-review-defendable monograph.

---

## 1. Verified public data inventory

All sources below were accessed live on 31 Dec 2026 (America/Chicago) with no API key. Details, hashes, and yearly counts are in `dataset_audit.json`.

| Source | Access | Verified coverage | Role |
|---|---|---|---|
| NOAA NHC HURDAT2 Atlantic | `https://www.nhc.noaa.gov/data/hurdat/hurdat2-1851-2025-092326.txt` (HTTP 200, 7.1 MB) | 1851–2025 | Ground-truth track and landfall flag `L` |
| IBTrACS v04r01 North Atlantic | `https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.NA.list.v04r01.csv` (HTTP 200, 55 MB) | Main tracks through 2025; 2026 is **PROVISIONAL** through 2026-10-22 18:00 UTC | Cross-check; 2026 prospective holdout only |
| NHC ATCF a-decks | `https://ftp.nhc.noaa.gov/atcf/archive/` | Archive directories 1850–2025. 2026 archive directory is 404; 2026 decks are in `https://ftp.nhc.noaa.gov/atcf/aid_public/` | Operational baselines: OFCL, TVCN, AVNI, EMXI, CLP5, CARQ |
| GridSat-B1 | `s3://noaa-cdr-gridsat-b1-pds` anonymous | 1980-01-01 through **2026-11-30 21 UTC**, 3-hourly, 0.07° | Primary IR + water vapor |
| GOES-16 ABI L2 CMIPF | `s3://noaa-goes16` | 2017 through 2025 day 097 | High-res modern validation |
| GOES-19 ABI L2 CMIPF | `s3://noaa-goes19` | 2024 day 284 through 2026 day 365 | High-res modern validation |
| ARCO-ERA5 | Google anonymous HTTPS zarr | 0.25°, hourly. MSLP chunk present for 2026-11-30; missing for 2026-12-30 | 500 hPa height, MSLP, winds, SST |
| NCAR ERA5 | `s3://nsf-ncar-era5` anonymous | 1940-01 through 2026-09 | Backup synoptic source; files are large |
| ERA5 PDS | `s3://era5-pds` | Anonymous list returned **403** | Do not use |
| NOAA OISST v2.1 | `s3://noaa-cdr-sea-surface-temp-optimum-interpolation-pds` | 1981-09 through 2026-12-21 preliminary | SST for H3, not subsurface heat |
| GFS on AWS | `s3://noaa-gfs-bdp-pds` | Present from 2021-01-01 | Operational parity from 2021 only |

### GridSat-B1 sample

File `data/2026/GRIDSAT-B1.2026.09.01.00.v02r01.nc`, 42,002,202 bytes.

- `irwin_cdr`: intercalibrated IR window near 11 µm
- `irwvp`: water vapor near 6.7 µm
- `vschn`: visible, daytime only; not part of the core night-capable stack
- Grid: 2000 × 5143, 0.07°, lat −70 to 69.93, lon −180 to 179.94
- Packed int16: physical Kelvin = stored × 0.01 + 200; fill = −31999

Download strategy: do **not** store the global archive. Crop each frame to the study domain and keep only hurricane-season windows plus the preceding 12 h. Full global files are typically 20–65 MB; a cropped two-channel domain is a few MB.

### GOES

Bands confirmed on both satellites: C08, C09, C10 (water vapor) and C13 (clean IR). Full-disk files are about 18–24 MB per band per scan, at 10-minute cadence. Use GOES only for modern case studies and a resolution check, not as the training archive. GridSat is the common imagery source across train, validation, and test, so a sensor change cannot masquerade as skill.

### ATCF baseline availability

Downloaded Atlantic a-decks for 1980–2025 from the archive, plus 2026 public aids.

- **OFCL** (NHC official) is present from 1980. Through 2000 the longest lead is **72 h**. **96 h and 120 h begin in 2001.** Later years extend to 168 h.
- **CARQ** (operational working best track at advisory time) is present from 1980. This is the real-time initial position.
- **CLP5** (CLIPER5) is present from 2001 through 120 h.
- **TVCN** (consensus) is present from **2008** through 2026.
- **GFSI was not found.** GFS tracks are stored as **AVNI** (interpolated) from 1994, and **GFSO** in years checked from 2015 onward.
- **EMXI** is intermittent in the public decks: present for many storms in 2005–2011 and again in 2020–2025, **absent 2012–2019**, and absent from the 2026 public aids checked. Do not make EMXI the primary consensus baseline.
- **HWRF** from 2007. **HAFS** (`HFSA`, `HFAI`, `HFBI`) from 2023.
- 2026 public aid directory also lists invests 90–99 and a misfiled `aal102023.dat.gz`. Exclude invests and that stray file.

**NHC cone radii, 2026 Atlantic, verified on** `https://www.nhc.noaa.gov/aboutcone.shtml` (based on 2021–2025 errors), nautical miles for the two-thirds circle: 12 h 25, 24 h 39, 36 h 49, 48 h 62, 60 h 77, 72 h 95, 96 h 134, 120 h 200. Cone size changes by year. Score each forecast against the radii that were operational that year.

### Synoptic and ocean caveats

ARCO-ERA5 is the cleanest zero-key synoptic source, but a pressure-level chunk stores all 37 levels for one global hour (one geopotential chunk was about 80 MB). MSLP chunks are about 2 MB. Read only the hours needed, then crop the domain and keep 500, 850, and 200 hPa.

ERA5 is a delayed reanalysis. It is acceptable for a diagnostic experiment only if every field is valid at or before forecast time `t0`. It is **not** real-time. The operational-parity track must use fields that existed at `t0`: ATCF CARQ plus, from 2021, GFS. Report diagnostic and operational results separately.

OISST is sea-surface temperature. Subsurface ocean heat content was **not** verified: the PSL GODAS download timed out and the NCEI GODAS path returned 404. H3 may start with SST and a simple anomaly; subsurface heat stays optional until a zero-key archive is confirmed.

---

## 2. Verified HURDAT2 counts

Definitions used in the parse:

- **Systems:** every Atlantic HURDAT2 entry that season, including depressions that never reached 34 kt.
- **Storm-strength cyclones:** season maximum wind ≥ 34 kt. This includes unnamed subtropical storms. For 2005 the count is 29, because of one unnamed subtropical storm, versus NHC’s 28 named storms. 2020 matches the familiar 30 / 14 / 7.
- **Hurricanes:** any record with status HU or wind ≥ 64 kt.
- **Major hurricanes:** any record with wind ≥ 96 kt.
- **Track records:** all rows, including asynoptic landfall and peak-intensity rows.
- **6-hour fixes:** rows at 00, 06, 12, or 18 UTC.
- **Landfall events:** record identifier `L` (center crossing a coastline).
- **US landfalls:** `L` points whose nearest Natural Earth 10 m country polygon is the United States. Puerto Rico, the U.S. Virgin Islands, and Bermuda are separate. This is a planning attribution, not the official NHC U.S. landfall table.

### Landfall-flag gap

The HURDAT2 format notes say continental U.S. landfalls are marked for 1851–1970 and **1991 onward**, and international landfalls are marked only for 1951–1970 and **1991 onward**. The file agrees: **zero `L` records in 1980, 1981, and 1982**, and incomplete flags through 1990. **Do not train or score landfall labels on 1980–1990 from the `L` flag.**

### Per year, 1980–2025

| Year | Systems | Storm-strength | Hurricanes | Major | All records | 6-h fixes | L events | Storms with L | L at hurricane intensity | L in United States | US L at hurricane intensity |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1980 | 18 | 11 | 9 | 2 | 459 | 459 | 0 | 0 | 0 | 0 | 0 |
| 1981 | 22 | 12 | 7 | 3 | 475 | 475 | 0 | 0 | 0 | 0 | 0 |
| 1982 | 8 | 6 | 2 | 1 | 153 | 153 | 0 | 0 | 0 | 0 | 0 |
| 1983 | 6 | 4 | 3 | 1 | 135 | 132 | 3 | 2 | 2 | 2 | 1 |
| 1984 | 20 | 13 | 5 | 1 | 436 | 435 | 1 | 1 | 1 | 1 | 1 |
| 1985 | 14 | 11 | 7 | 3 | 373 | 364 | 10 | 8 | 7 | 10 | 7 |
| 1986 | 10 | 6 | 4 | 0 | 232 | 230 | 2 | 2 | 2 | 2 | 2 |
| 1987 | 14 | 7 | 3 | 1 | 370 | 367 | 4 | 3 | 3 | 2 | 1 |
| 1988 | 19 | 12 | 6 | 3 | 430 | 420 | 11 | 6 | 6 | 3 | 1 |
| 1989 | 15 | 11 | 7 | 2 | 452 | 443 | 9 | 5 | 7 | 4 | 3 |
| 1990 | 16 | 14 | 8 | 1 | 503 | 501 | 2 | 1 | 1 | 0 | 0 |
| 1991 | 12 | 8 | 4 | 2 | 242 | 234 | 7 | 4 | 2 | 3 | 2 |
| 1992 | 10 | 7 | 4 | 1 | 273 | 267 | 6 | 2 | 5 | 4 | 3 |
| 1993 | 10 | 9 | 4 | 1 | 224 | 216 | 10 | 4 | 1 | 1 | 0 |
| 1994 | 12 | 7 | 3 | 0 | 234 | 225 | 12 | 7 | 0 | 6 | 0 |
| 1995 | 21 | 19 | 11 | 5 | 762 | 744 | 15 | 11 | 5 | 7 | 3 |
| 1996 | 13 | 13 | 9 | 6 | 544 | 536 | 11 | 9 | 8 | 4 | 2 |
| 1997 | 9 | 8 | 3 | 1 | 206 | 203 | 3 | 1 | 3 | 3 | 3 |
| 1998 | 14 | 14 | 10 | 3 | 539 | 527 | 15 | 7 | 10 | 8 | 4 |
| 1999 | 16 | 12 | 8 | 5 | 457 | 444 | 21 | 10 | 12 | 6 | 4 |
| 2000 | 19 | 15 | 8 | 3 | 469 | 459 | 9 | 5 | 5 | 3 | 0 |
| 2001 | 17 | 15 | 9 | 4 | 489 | 481 | 12 | 8 | 5 | 4 | 0 |
| 2002 | 14 | 12 | 4 | 2 | 400 | 380 | 18 | 9 | 8 | 10 | 1 |
| 2003 | 21 | 16 | 7 | 3 | 593 | 583 | 11 | 10 | 4 | 6 | 2 |
| 2004 | 16 | 15 | 9 | 6 | 612 | 585 | 22 | 8 | 15 | 13 | 8 |
| 2005 | 31 | 29 | 15 | 7 | 935 | 908 | 29 | 16 | 16 | 10 | 7 |
| 2006 | 10 | 10 | 5 | 2 | 370 | 364 | 6 | 3 | 0 | 5 | 0 |
| 2007 | 17 | 16 | 7 | 2 | 404 | 391 | 16 | 10 | 5 | 5 | 1 |
| 2008 | 17 | 16 | 9 | 5 | 556 | 531 | 30 | 11 | 13 | 10 | 4 |
| 2009 | 11 | 9 | 3 | 2 | 265 | 258 | 4 | 4 | 1 | 1 | 0 |
| 2010 | 21 | 19 | 12 | 5 | 663 | 640 | 20 | 11 | 6 | 2 | 0 |
| 2011 | 20 | 19 | 7 | 4 | 557 | 541 | 17 | 8 | 5 | 5 | 1 |
| 2012 | 19 | 19 | 10 | 2 | 654 | 638 | 14 | 7 | 8 | 5 | 3 |
| 2013 | 15 | 14 | 2 | 0 | 346 | 340 | 6 | 5 | 0 | 1 | 0 |
| 2014 | 9 | 8 | 6 | 2 | 300 | 289 | 10 | 6 | 7 | 2 | 2 |
| 2015 | 12 | 11 | 4 | 2 | 339 | 335 | 5 | 3 | 3 | 2 | 0 |
| 2016 | 16 | 15 | 7 | 4 | 586 | 572 | 14 | 9 | 8 | 5 | 2 |
| 2017 | 18 | 17 | 10 | 6 | 610 | 586 | 26 | 11 | 16 | 9 | 6 |
| 2018 | 16 | 15 | 8 | 2 | 608 | 600 | 7 | 5 | 2 | 6 | 2 |
| 2019 | 20 | 18 | 7 | 3 | 493 | 479 | 12 | 5 | 6 | 3 | 2 |
| 2020 | 31 | 30 | 14 | 7 | 883 | 852 | 34 | 17 | 16 | 14 | 7 |
| 2021 | 21 | 21 | 7 | 4 | 602 | 583 | 20 | 10 | 7 | 11 | 2 |
| 2022 | 16 | 14 | 9 | 3 | 471 | 449 | 23 | 7 | 13 | 8 | 5 |
| 2023 | 21 | 20 | 7 | 3 | 773 | 762 | 11 | 10 | 2 | 3 | 1 |
| 2024 | 18 | 18 | 11 | 5 | 483 | 457 | 20 | 12 | 11 | 6 | 5 |
| 2025 | 13 | 13 | 6 | 4 | 375 | 369 | 8 | 5 | 4 | 1 | 0 |

### Decades

| Period | Systems | Storm-strength | Hurricanes | Major | 6-h fixes | L events | Storms with L | US L events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1980–1989 | 146 | 93 | 53 | 17 | 3,478 | 40 | 27 | 24 |
| 1990–1999 | 133 | 111 | 64 | 25 | 3,897 | 102 | 56 | 42 |
| 2000–2009 | 173 | 153 | 76 | 36 | 4,940 | 157 | 84 | 67 |
| 2010–2019 | 166 | 155 | 73 | 30 | 5,020 | 131 | 70 | 40 |
| 2020–2025 | 120 | 116 | 54 | 26 | 3,472 | 116 | 61 | 43 |
| 1980–2025 | 738 | 628 | 320 | 134 | 20,807 | 546 | 298 | 216 |

1980–1989 landfall counts are not comparable with later decades because the `L` flag is incomplete.

### 2026 provisional

IBTrACS lists 10 provisional 2026 systems: Arthur, Bertha, Cristobal, Dolly, Edouard, Fay, Gonzalo, Hanna, Isaias, Josephine. Ten reached storm strength, one became a hurricane, one major. No `USA_RECORD = L` flags. Last provisional time is 2026-10-22 18:00 UTC. **Hold 2026 out entirely** until the post-season best track is final.

---

## 3. Splits: temporal and storm-isolated

The split unit is the **season / storm ID year**. An entire storm stays in one split. If a track crosses 31 December, it stays with its ATCF season year.

| Split | Years | Systems | Storm-strength | Hurricanes | Major | L events | Storms with L | US L events | US L at hurricane intensity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train** | **1991–2016** | 402 | 355 | 180 | 79 | 343 | 188 | 131 | 52 |
| **Validation** | **2017–2020** | 85 | 80 | 39 | 18 | 79 | 38 | 32 | 17 |
| **Sealed test** | **2021–2025** | 89 | 86 | 40 | 19 | 82 | 44 | 29 | 13 |
| Excluded, incomplete L | 1980–1990 | 162 | 107 | 61 | 18 | 42 | 28 | 24 | 16 |
| Prospective holdout | 2026 provisional | 10 | 10 | 1 | 1 | not usable | — | — | — |

Why these years, rather than starting training in 1982:

1. Landfall labels from `L` are complete only from 1991.
2. The sealed window 2021–2025 is the requested future holdout and has OFCL, TVCN, AVNI, and EMXI.
3. Validation 2017–2020 is later than training and earlier than the sealed test, and it includes the active 2017 and 2020 seasons for threshold and corridor calibration.

Baseline overlap, so model-versus-NHC comparisons stay apples-to-apples:

| Comparison | Years where the baseline exists | Inside the proposed splits |
|---|---|---|
| OFCL at 24 / 48 / 72 h | 1980–2025 | All of train, validation, and sealed test |
| OFCL at 96 / 120 h | 2001–2025 | Train subset 2001–2016: 243 storm-strength cyclones, 234 L events. Full validation and sealed test. |
| TVCN | 2008–2025 | Train subset 2008–2016: 130 storm-strength cyclones, 120 L events. Full validation and sealed test. |
| CLP5 | 2001–2025 | Same as OFCL 120 h |
| EMXI public | Not continuous | Available in sealed test 2021–2025, missing from public decks 2012–2019 |

Primary published comparison at 96 and 120 h is therefore restricted to forecast cycles from 2001 onward for OFCL, and from 2008 onward for TVCN. A 24–72 h comparison may use 1991–2000, labeled as the shorter-lead era.

### Anti-leakage guardrails

1. **Storm and season isolation.** No storm, and no season, appears in more than one of train, validation, and sealed test. Normalization statistics, channel scaling, and climatology are fit on training years only.
2. **Causal inputs only.** At forecast time `t0`, use satellite frames and synoptic fields valid at or before `t0`. Do not use future best-track position or intensity as an input. The operational initial position is the ATCF **CARQ** fix at `t0`, not the later reanalyzed HURDAT2 position. If a diagnostic experiment uses HURDAT2 or ERA5, label it diagnostic and do not mix it into the operational comparison.
3. **No test peeking.** Validation may be used for architecture choice, early stopping, and corridor calibration. The sealed 2021–2025 set is opened once, after the model, thresholds, and corridor radii are frozen and a SHA-256 manifest of code, weights, splits, and input file hashes is written. 2026 stays closed after that.
4. **No label leakage through preprocessing.** Landfall labels are computed from HURDAT2 after the forecast sample is defined. Coastline geometry is static and allowed. Future cone radii from later years are not used to size an earlier forecast’s baseline cone.
5. **Sample definition is fixed before scoring.** A forecast case is an ATCF cycle for a storm that is at least a tropical or subtropical depression at `t0`, with a CARQ position, and with the verifying best track available. Lead time is measured to the verifying landfall or to the end of the track, using rules written down before the sealed test.

---

## 4. Minimal-variable imagery architecture and ablation ladder

### Domain

- Basin view: **5°N–55°N, 125°W–15°W**, covering the tropical Atlantic, Caribbean, Gulf, western North Atlantic, and eastern North America. This is the steering neighborhood, not the whole Southern Hemisphere.
- Storm-centered view: a smaller window around the CARQ position, about 20° on a side, so the inner core is not lost when the basin view is downsampled.
- Time-lapse: frames at `t0`, `t0−3 h`, `t0−6 h`, `t0−9 h`, and `t0−12 h` from GridSat-B1. Optionally extend to 24 h only if validation shows a gain.
- Channels: `irwin_cdr` and `irwvp`. Visible is excluded from the core model because it is daytime only.

### Targets

Two targets, scored separately:

1. **Landfall versus no landfall** within the lead window, for the Atlantic basin, and secondarily for United States landfall.
2. **Coastal landfall corridor:** where the center crosses the coast, expressed as a segment of coastline, plus a predicted probability along that coast.

A storm that stays offshore is a negative landfall case, not a missing track case.

### Ablation ladder

| ID | Inputs | Question |
|---|---|---|
| **H0** | NHC official OFCL plus the year-specific 67% cone; TVCN consensus; CLP5 climatology/persistence | What is the operational bar? |
| **H1** | Time-lapse GridSat IR + water vapor only, plus the CARQ position and time so the image can be geolocated | Can imagery alone call landfall and place the corridor? |
| **H2** | H1 + 500 hPa geopotential height and MSLP contours | Do troughs, ridges, and fronts add skill beyond the satellite picture? |
| **H3** | H2 + SST / SST anomaly | Does ocean surface heat help, especially for storms that intensify and then turn? |
| **H4** | H3 fused with real-time operational consensus track and spread | Does imagery shrink the 48–120 h landfall corridor beyond the supercomputer consensus? |

H4 is the only rung allowed to see operational model tracks. H1–H3 must stand without them, so any imagery skill is not borrowed from the baseline.

Each rung uses the same splits, the same cases, and the same frozen preprocessing. A rung is kept only if it improves validation skill without a test-set look.

---

## 5. Metrics and statistical rigor

### Landfall / no landfall

- Brier score and **Brier skill score** against CLP5 and against the training-period climatological landfall rate.
- ROC-AUC and PR-AUC, because landfall is the minority outcome for many early cycles.
- Reliability diagrams on validation, with calibration fixed before the sealed test.
- Early-call lead time: the earliest lead at which the model’s landfall probability crosses a threshold chosen on validation, compared with when OFCL / the cone first covers the eventual landfall coast.

### Coastal corridor

- Cross-track and along-track error (km) of the predicted landfall point versus the verifying `L` position.
- **Corridor size at matched capture:** coastline span and map area of the predicted corridor, compared with the NHC 67% cone’s intersection with the coast, at the same empirical capture rate. Also report a 90% capture corridor.
- CRPS for the landfall-location distribution along the coast.
- A corridor that is smaller but misses more often is not a win. Size is compared only at matched capture.

### Significance

- **Paired storm-block bootstrap**, *B* = 5,000. Resample storms, not individual 6-hour cycles, because cycles from one storm are dependent.
- Report 95% confidence intervals and two-sided p-values for differences versus OFCL and versus TVCN, separately at 24, 48, 72, 96, and 120 h.
- Pre-declare the primary endpoint before opening the sealed test: corridor coastline span at matched 67% capture, at 72 h and 120 h, versus the operational NHC cone.
- Multiple leads and multiple rungs are secondary. Report them with the primary endpoint, and do not promote a secondary win to the headline.

---

## 6. Phase roadmap and monograph outline

| Phase | Work | Exit criterion |
|---|---|---|
| **1. Plan** | This document and `dataset_audit.json` | Sources verified; splits and ladder written |
| **2. Data pipeline and frozen split manifest** | Crop GridSat, parse ATCF, build case tables, write SHA-256 manifest | Manifest locked; no sealed-test labels used for fitting |
| **3. Baseline audit** | OFCL, cone, TVCN, CLP5 errors and corridor sizes by lead and year | Baseline table reproduced from archived decks |
| **4. Model ladder and ablations** | H1 → H4 on train/validation only | Chosen rung and thresholds frozen |
| **5. Sealed test and statistical proof** | One evaluation of 2021–2025, paired storm-block bootstrap | Primary endpoint reported with CI |
| **6. Monograph and deployment** | PhD-level report; optional later live page | Defendable methods, leakage audit, and limitations |

### Monograph outline

1. Abstract and plain-language summary
2. Scientific question and pre-declared endpoints
3. Data sources, versions, hashes, and known gaps (including the pre-1991 `L` gap and intermittent EMXI)
4. Label definitions: landfall, US landfall, no-landfall
5. Split design and leakage controls
6. Operational baselines and year-specific cone construction
7. Imagery representation and ablation ladder
8. Metrics
9. Validation results and model selection
10. Sealed out-of-sample results
11. Bootstrap uncertainty and paired tests
12. Case studies, including failures and recurving storms
13. Limitations: sample size, reanalysis latency, SST versus subsurface heat, provisional 2026
14. Conclusions and what would falsify the hypothesis
15. Appendix: manifests, yearly counts, cone radii by year, software environment

---

## 7. Compute notes

- Box: 8 CPU cores, 15 GB RAM, no GPU, about 26 GB free on `/workspace`.
- System Python 3.13 has numpy and pandas, but not torch, xarray, or netCDF4.
- `/workspace/tornado-research/venv` has CPU torch, LightGBM, XGBoost, xarray, scipy, scikit-learn, h5py, cfgrib, and eccodes.
- `/workspace/hurricast/.venv` has zarr, numcodecs, xarray, netCDF4, pyshp, and shapely.
- CPU is enough for the audit, baselines, and small models. Hemisphere time-lapse CNN or ViT training will be much faster on a GPU. If Runpod is used later, use prepaid credit with auto-pay off.
- The OpenAI Astra API was not needed for this planning pass and was not called.

## 8. Ready state

`/workspace/hurricast/PLAN.md` and `/workspace/hurricast/dataset_audit.json` are written. They can be copied into the HurriCast repository when Reggie shares it. Nothing has been committed or pushed.
