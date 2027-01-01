# HurriCast

**Open-source research model testing whether hemisphere satellite imagery and synoptic pressure contours can predict Atlantic hurricane landfall and narrow the coastal impact corridor earlier than NHC cones and global models.**

> **Experimental Research Notice:** HurriCast is an independent scientific research project, not an official National Hurricane Center (NHC) or NOAA warning product. Never use experimental research outputs for life-safety or evacuation decisions.

---

## Research Hypothesis

Global numerical weather prediction models (ECMWF, GFS) and the NHC official forecast cone provide strong 1–5 day guidance, yet the official 67% cone uses a fixed five-year climatological radius per lead time rather than adapting to synoptic steering regimes.

HurriCast tests whether a **minimal-variable, hemisphere-scale synoptic vision model**—consuming time-lapse infrared and water-vapor satellite imagery (`GridSat-B1`) plus clean synoptic pressure contours (`500 hPa geopotential height`, `MSLP`) and lagged sea-surface temperature (`OISST`)—can:

1. **Call landfall vs. no-landfall** across the Atlantic basin (and U.S. coastline) at **24, 48, 72, 96, and 120 hours** ahead.
2. **Narrow the coastal landfall / impact corridor** at **matched empirical capture** (67% and 90%) relative to the operational year-specific NHC cone and multi-model consensus (`TVCN`).

---

## Zero-Leakage Protocol & Frozen Splits

To prevent overfitting and data leakage, HurriCast enforces strict temporal and storm-ID isolation starting in **1991** (when HURDAT2 `L` landfall flags become complete):

| Split | Seasons | Systems | Storm-Strength | Hurricanes | Major | All-Basin Landfalls (`L`) | US Landfalls (`L`) | Role |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Train** | 1991–2016 | 402 | 355 | 180 | 79 | 343 | 131 | Model fitting, normalization, climatology |
| **Validation** | 2017–2020 | 85 | 80 | 39 | 18 | 79 | 32 | Architecture selection, calibration, corridor sizing |
| **Sealed Test** | 2021–2025 | 89 | 86 | 40 | 19 | 82 | 29 | **Locked until final model freeze** (one-shot evaluation) |
| **Prospective Holdout** | 2026 (provisional) | 10 | 10 | 1 | 1 | — | — | Excluded until post-season best track is final |

- Every split assignment and source file digest is cryptographically locked in [`manifests/splits_v1.json`](manifests/splits_v1.json).
- All inputs at forecast cycle `t0` are strictly causal (`<= t0` for satellite and synoptic fields; `t0 - 1 day` for daily OISST; operational `CARQ` initial fixes rather than post-season reanalyzed positions).
- Significance is evaluated via **paired storm-block bootstrap** (*B* = 2,000–5,000) resampling whole storms rather than correlated 6-hour cycles.

---

## Ablation Ladder

| Rung | Inputs | Scientific Question |
|---|---|---|
| **H0** | Operational baselines: `OFCL` + year-specific 67% cone, `TVCN`, `AVNI`/`GFSO`, `CLP5` | What is the true operational bar on Validation (2017–2020)? |
| **H1** | Time-lapse `GridSat-B1` IR window (`11 µm`) + Water Vapor (`6.7 µm`) + `CARQ` geolocation | Can hemisphere satellite imagery alone call landfall and place the corridor? |
| **H2** | H1 + causal `500 hPa` geopotential height & `MSLP` contours (troughs, ridges, fronts) | Do explicit synoptic pressure contours add skill beyond satellite imagery? |
| **H3** | H2 + causal lagged `OISST` anomaly (`t0 - 1 day`) | Does surface ocean thermal state improve landfall/intensification steering? |
| **H4** | H3 fused with real-time operational consensus (`TVCN`) track & spread | Does synoptic vision narrow the 48–120 h corridor beyond supercomputer consensus? |

---

## Repository Structure

```
HurriCast/
├── docs/
│   └── PLAN.md                      # Phase 1 research plan & verified source inventory
├── manifests/
│   ├── dataset_audit.json           # Live source verification & yearly storm audit
│   ├── splits_v1.json               # SHA-256 frozen Train / Val / Sealed Test manifest
│   └── phase3_val_baselines.json    # H0 operational baseline metrics (Validation 2017–2020 only)
├── reports/
│   └── phase3_val_baselines.md      # Phase 3 operational baseline audit report
├── scripts/
│   └── generate_splits_manifest.py  # Reproducible SHA-256 split manifest generator
├── src/hurricast/
│   ├── data/                        # HURDAT2, ATCF A-deck, and causal imagery extractors
│   └── eval/                        # Track, cone, landfall, and storm-block bootstrap metrics
└── tests/
    └── test_splits_and_leakage.py   # Zero-leakage, causality, and manifest integrity tests
```

---

## License

- **Code:** MIT License
- **Documentation, Manifests, and Research Artifacts:** CC-BY-4.0
