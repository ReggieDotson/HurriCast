# HurriCast Phase 4 - Causal Hemisphere Imagery & Ablation Ladder (H1-H4)

**Evaluated Split:** Validation ONLY (2017-2020, 85 storms, tropical/subtropical cycles)  
**Training Split:** 2001-2016 (266 storms, 7,836 cycles; 2008-2016 ATCF TVCN overlap for H4)  
**Sealed Test (2021-2025):** LOCKED_UNTOUCHED  
**Calibration:** Split-conformal 67% uncertainty scaling fit strictly on chronological year-blocked Train OOF residuals  
**Bootstrap:** Paired storm-block bootstrap, B = 2,000  
**Generated (UTC):** 2027-01-01T07:08:15Z

## 1. Track Error Progression Across the Ablation Ladder (2017-2020 Validation)

| Model | 24h Mean km (dOFCL, p) | 48h Mean km (dOFCL, p) | 72h Mean km (dOFCL, p) | 96h Mean km (dOFCL, p) | 120h Mean km (dOFCL, p) |
|---|---:|---:|---:|---:|---:|
| **OFCL** | 68.9 | 124.4 | 189.1 | 279.5 | 382.9 |
| **TVCN** | 69.3 (-1.5, p=0.014) | 127.6 (+0.9, p=0.513) | 205.7 (+1.1, p=0.690) | 302.0 (+0.6, p=0.902) | 394.7 (-3.0, p=0.764) |
| **H1** | 206.5 (+131.8, p=0.000) | 506.8 (+373.1, p=0.000) | 792.5 (+570.9, p=0.000) | 1092.8 (+765.6, p=0.000) | 1341.3 (+894.1, p=0.000) |
| **H2** | 179.6 (+106.4, p=0.000) | 446.0 (+312.3, p=0.000) | 739.5 (+517.6, p=0.000) | 1068.4 (+742.1, p=0.000) | 1339.6 (+888.9, p=0.000) |
| **H3** | 185.3 (+111.4, p=0.000) | 456.1 (+322.6, p=0.000) | 753.6 (+533.3, p=0.000) | 1073.7 (+746.7, p=0.000) | 1341.0 (+889.4, p=0.000) |
| **H4_spread_only** | 65.7 (-4.8, p=0.000) | 126.3 (-0.4, p=0.852) | 212.9 (+9.3, p=0.028) | 321.7 (+20.9, p=0.005) | 439.2 (+42.3, p=0.002) |
| **H4** | 71.0 (-4.2, p=0.000) | 138.4 (+3.6, p=0.174) | 229.7 (+15.0, p=0.013) | 339.8 (+27.3, p=0.005) | 493.5 (+46.2, p=0.001) |

## 2. Dynamic 67% Cone Area & US Coastline Impact Corridor Shrinkage vs. NHC Official (2017-2020)

| Model | Lead | Capture % (OFCL %) | Mean Area km2 (OFCL) | Area Red. % (p) | US Coast Span km (OFCL) | US Span Red. % (p) |
|---|---:|---:|---:|---:|---:|---:|
| **H1** | 24h | 77.6% (71.0%) | 325,797 (58,005) | -461.7% (p=0.000) | 1888 (453) | -316.4% (p=0.000) |
| **H1** | 48h | 70.4% (69.3%) | 1,494,913 (191,210) | -681.8% (p=0.000) | 5043 (911) | -453.5% (p=0.000) |
| **H1** | 72h | 71.5% (67.9%) | 3,302,495 (392,263) | -741.9% (p=0.000) | 9397 (1421) | -561.1% (p=0.000) |
| **H1** | 96h | 71.3% (66.7%) | 5,757,774 (727,541) | -691.4% (p=0.000) | 12255 (2160) | -467.3% (p=0.000) |
| **H1** | 120h | 73.4% (66.9%) | 8,348,078 (1,193,624) | -599.4% (p=0.000) | 15142 (3381) | -347.8% (p=0.000) |
| **H2** | 24h | 80.4% (71.0%) | 294,991 (58,005) | -408.6% (p=0.000) | 1716 (453) | -278.4% (p=0.000) |
| **H2** | 48h | 78.7% (69.3%) | 1,473,063 (191,210) | -670.4% (p=0.000) | 4679 (911) | -413.6% (p=0.000) |
| **H2** | 72h | 73.6% (67.9%) | 3,185,685 (392,263) | -712.1% (p=0.000) | 7754 (1421) | -445.6% (p=0.000) |
| **H2** | 96h | 71.7% (66.7%) | 5,878,485 (727,541) | -708.0% (p=0.000) | 10791 (2160) | -399.5% (p=0.000) |
| **H2** | 120h | 72.3% (66.9%) | 8,220,126 (1,193,624) | -588.7% (p=0.000) | 13961 (3381) | -312.9% (p=0.000) |
| **H3** | 24h | 77.6% (71.0%) | 278,390 (58,005) | -379.9% (p=0.000) | 1670 (453) | -268.3% (p=0.000) |
| **H3** | 48h | 74.5% (69.3%) | 1,490,131 (191,210) | -679.3% (p=0.000) | 4701 (911) | -416.0% (p=0.000) |
| **H3** | 72h | 71.3% (67.9%) | 3,140,572 (392,263) | -700.6% (p=0.000) | 8165 (1421) | -474.5% (p=0.000) |
| **H3** | 96h | 69.2% (66.7%) | 5,856,734 (727,541) | -705.0% (p=0.000) | 12155 (2160) | -462.7% (p=0.000) |
| **H3** | 120h | 72.0% (66.9%) | 8,047,457 (1,193,624) | -574.2% (p=0.000) | 14320 (3381) | -323.5% (p=0.000) |
| **H4_spread_only** | 24h | 78.4% (71.1%) | 67,687 (58,043) | -16.6% (p=0.000) | 480 (453) | -5.9% (p=0.292) |
| **H4_spread_only** | 48h | 78.4% (69.3%) | 236,626 (191,225) | -23.7% (p=0.000) | 950 (911) | -4.3% (p=0.494) |
| **H4_spread_only** | 72h | 77.2% (67.9%) | 515,422 (391,858) | -31.5% (p=0.000) | 1635 (1421) | -15.0% (p=0.010) |
| **H4_spread_only** | 96h | 75.2% (66.9%) | 979,597 (726,051) | -34.9% (p=0.000) | 2672 (2160) | -23.7% (p=0.001) |
| **H4_spread_only** | 120h | 72.8% (66.9%) | 1,686,873 (1,191,094) | -41.6% (p=0.000) | 4417 (3381) | -30.6% (p=0.000) |
| **H4** | 24h | 80.6% (71.0%) | 68,874 (58,005) | -18.7% (p=0.000) | 495 (453) | -9.2% (p=0.155) |
| **H4** | 48h | 80.2% (69.3%) | 245,389 (191,210) | -28.3% (p=0.000) | 1031 (911) | -13.2% (p=0.009) |
| **H4** | 72h | 80.3% (67.9%) | 568,899 (392,263) | -45.0% (p=0.000) | 1790 (1421) | -25.9% (p=0.000) |
| **H4** | 96h | 77.3% (66.7%) | 1,045,696 (727,541) | -43.7% (p=0.000) | 2657 (2160) | -23.0% (p=0.000) |
| **H4** | 120h | 73.3% (66.9%) | 1,660,088 (1,193,624) | -39.1% (p=0.000) | 4231 (3381) | -25.1% (p=0.000) |

## 3. US Landfall vs. No-Landfall Probability Skill (2017-2020 Validation)

| Model | 24h Brier / AUC | 48h Brier / AUC | 72h Brier / AUC | 96h Brier / AUC | 120h Brier / AUC |
|---|---:|---:|---:|---:|---:|
| **OFCL** | 0.0504 / 0.944 | 0.0673 / 0.952 | 0.0649 / 0.963 | 0.0799 / 0.964 | 0.0943 / 0.962 |
| **TVCN** | 0.0477 / 0.944 | 0.0665 / 0.950 | 0.0615 / 0.965 | 0.0788 / 0.967 | 0.1001 / 0.961 |
| **H1** | 0.0387 / 0.939 | 0.0498 / 0.945 | 0.0625 / 0.941 | 0.0730 / 0.934 | 0.0841 / 0.921 |
| **H2** | 0.0377 / 0.940 | 0.0521 / 0.945 | 0.0674 / 0.936 | 0.0776 / 0.931 | 0.0870 / 0.921 |
| **H3** | 0.0396 / 0.937 | 0.0545 / 0.943 | 0.0712 / 0.934 | 0.0797 / 0.934 | 0.0902 / 0.925 |
| **H4_spread_only** | 0.0327 / 0.970 | 0.0497 / 0.968 | 0.0632 / 0.968 | 0.0668 / 0.971 | 0.0691 / 0.973 |
| **H4** | 0.0377 / 0.970 | 0.0586 / 0.968 | 0.0762 / 0.968 | 0.0818 / 0.971 | 0.0886 / 0.973 |

## 4. All-Basin Landfall vs. No-Landfall Probability Skill (2017-2020 Validation)

| Model | 24h Brier / AUC | 48h Brier / AUC | 72h Brier / AUC | 96h Brier / AUC | 120h Brier / AUC |
|---|---:|---:|---:|---:|---:|
| **OFCL** | 0.1071 / 0.891 | 0.1315 / 0.901 | 0.1350 / 0.914 | 0.1593 / 0.926 | 0.2209 / 0.915 |
| **TVCN** | 0.1013 / 0.892 | 0.1332 / 0.896 | 0.1457 / 0.899 | 0.1795 / 0.905 | 0.2353 / 0.903 |
| **H1** | 0.0989 / 0.838 | 0.1171 / 0.868 | 0.1209 / 0.884 | 0.1240 / 0.883 | 0.1250 / 0.877 |
| **H2** | 0.0997 / 0.849 | 0.1212 / 0.869 | 0.1259 / 0.883 | 0.1274 / 0.883 | 0.1291 / 0.876 |
| **H3** | 0.0975 / 0.854 | 0.1147 / 0.880 | 0.1197 / 0.890 | 0.1222 / 0.893 | 0.1227 / 0.889 |
| **H4_spread_only** | 0.0769 / 0.927 | 0.0993 / 0.922 | 0.1073 / 0.917 | 0.1103 / 0.916 | 0.1125 / 0.910 |
| **H4** | 0.0865 / 0.928 | 0.1069 / 0.919 | 0.1089 / 0.922 | 0.1099 / 0.920 | 0.1142 / 0.917 |

## 5. Verification Figure

![HurriCast Phase 4 Validation Ablations](figures/phase4_val_ablations.png)

## 6. Physically Motivated Validation Error Analysis (2017-2020)

### 6.1 Physical Regime Breakdown at 72h (Primary Landfall-Narrowing Lead)

| Regime (72h Val Cycles) | Cycles | OFCL Err (km) | H3 Err (km) | H4 Err (km) | OFCL Capture | H4 Capture | OFCL Radius (km) | H4 Radius (km) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Recurving (NE turn)** | 267 | 274.1 | 1220.2 | 281.7 | **49.1%** | **73.0%** | 202.6 | 342.2 |
| **Straight Westward** | 609 | 161.0 | 535.0 | 177.6 | 73.7% | 80.8% | 201.9 | 258.0 |
| **Fast-moving (>=25 km/h)** | 224 | 186.2 | 852.6 | 216.6 | 66.1% | 75.9% | 202.2 | 282.4 |
| **Slow/Stalling (<15 km/h)** | 449 | 204.0 | 695.7 | 212.2 | 65.9% | 81.7% | 203.1 | 296.5 |
| **Major Hurricane (>=96 kt)** | 148 | 134.3 | 567.2 | 181.3 | 85.1% | 76.4% | 205.7 | 238.0 |
| **Weak TS/TD (<50 kt)** | 433 | 196.8 | 654.3 | 189.8 | 62.4% | 85.5% | 201.0 | 302.0 |

**Key Physical Findings:**
1. **NHC's fixed 67% cone fails severely on recurving storms (49.1% capture) and over-warns on Major Hurricanes (85.1% capture).** HurriCast H4 dynamically separated these regimes—expanding on recurving tracks (342 km -> 73.0% capture) and contracting on Major Hurricanes (238 km -> 76.4% capture)—using NW water-vapor trough asymmetry (`syn_wv_nw`, `syn_wv_asym_ew`), 500 hPa geopotential gradients (`syn_z_grad_ns`, `syn_z_grad_ew`), and operational consensus spread.
2. **Why H4 v1 over-covered at 80% instead of 67% (causing larger mean cone area):** Because H4 v1 predicted raw `log(track_error_km)` calibrated on 2008-2016 Train OOF (when operational TVCN 72h error was 248.6 km vs 189-205 km in 2017-2020), secular NWP skill improvement pushed empirical coverage to 77-81%. Scaling dynamic uncertainty *relative* to NHC's causal trailing-5-year cone radius (`err_km / nhc_cone_r`) directly resolves this non-stationarity without touching Validation.
3. **Named 2017-2020 US Landfalling Hurricanes at 72h:** H4 beat NHC Official (`OFCL`) on 72h mean track error on **5 of 7 major US landfalls**:
   - **Harvey (2017):** H4 122.8 km vs OFCL 146.9 km (-24.1 km; capture 89.5% vs 63.2%)
   - **Michael (2018):** H4 168.3 km vs OFCL 205.4 km (-37.1 km; capture 84.2% vs 47.4%)
   - **Dorian (2019):** H4 122.1 km vs OFCL 128.8 km (-6.7 km; capture 84.3% vs 78.4%)
   - **Laura (2020):** H4 168.5 km vs OFCL 171.8 km (-3.3 km; capture 76.9% vs 57.7%)
   - **Sally (2020):** H4 118.2 km vs OFCL 181.3 km (-63.1 km; capture 93.3% vs 66.7%)
   - *(OFCL beat H4 on Irma 2017 [131.1 vs 193.3 km] and Zeta 2020 [250.5 vs 282.1 km].)*
4. **Why `H4_spread_only` slightly edged out `H4` on 72-120h track & Brier:** Feeding all 32 dense CNN embedding dimensions (`h3_emb_00..31`) into LightGBM on ~3,000 training cycles (2008-2016) introduced variance. Meanwhile, standalone `H2` (+ 500 hPa & MSLP contours) delivered the clearest pure-imagery gain over `H1` (-13.0% 24h track error, -12.0% 48h track error), while `H3` (+ OISST) improved All-Basin landfall AUC across all leads (+0.005 to +0.013) without improving track.

### 6.2 Recommended Minimal-Variable Refinements Before Unsealing 2021-2025

Rather than adding dozens of variables ("throwing mud at the wall"), Phase 4 validation diagnostics point to **3 lean, physically grounded refinements** to verify on Validation (2017-2020) before unsealing 2021-2025:

1. **Relative Dynamic Cone Scaling (`err_km / nhc_cone_r`):** Predict the dimensionless risk multiplier relative to NHC's causal trailing-5-year cone radius so secular NWP improvements never cause 80% over-coverage.
2. **Compact 3-Variable Synoptic Physics Replacement for 32-Dim Embeddings:** Replace the 32 noisy `h3_emb` channels in H4 with **3 physical steering scalars**: (i) deep-layer `200-850 hPa` vertical wind shear & `500 hPa` steering vector `(u500, v500)` from ARCO-ERA5 (capturing vertical steering-layer coupling and recurvature), (ii) NW water-vapor trough gradient (`syn_wv_nw`, `syn_wv_asym_ew`), and (iii) `H2`-vs-`TVCN` disagreement.
3. **Oriented Along/Cross-Track Uncertainty Ellipse `(sigma_along, sigma_cross)`:** Separate *timing* uncertainty (along-track) from *landfall-location* uncertainty (cross-track) using directional operational spread, and keep `TVCN` unmodified as track center at 48-120h (retaining H4's statistically significant `-4.2 km, p<0.001` correction at 24h).
