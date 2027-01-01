# HurriCast — Operationally Causal Tropical Cyclone Track, Oriented Ellipse & Landfall Forecasting

[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Weights%20%26%20Docs-CC--BY--4.0-lightgrey.svg)](LICENSE-DATA-DOCS)

> **EXPERIMENTAL RESEARCH BETA:** HurriCast `v4-Live` is an open-source scientific research system under live beta evaluation. It is **NOT** an official forecast. For life-safety decisions and official hurricane warnings, always consult the National Hurricane Center at [https://www.nhc.noaa.gov/](https://www.nhc.noaa.gov/).

## What HurriCast `v4-Live` Does

HurriCast `v4-Live` is a **100% operationally causal** 6-hourly Atlantic tropical cyclone forecasting system built strictly on live public NHC ATCF A-deck data (**ZERO `ERA5` reanalysis, ZERO `OISST`, ZERO `HURDAT2` inputs, and ZERO `OFCL`/`HCCA` inputs**):

1. **Real-Time `CARQ` Initial State & Motion:** Storm position, intensity, MSLP, and 6h/12h/24h motion/turn trends parsed directly from live ATCF `CARQ` records.
2. **Regime-Aware Dynamical Post-Processing:** Combines early/interpolated global/regional model guidance (`TVCN`, `AVNI`, `HWFI`, `AEMN`, `CMCI`, `UKMI`/`EGRI`, `EMXI`, `NVGI`, `GFSO`, `CLP5`, BAM deep/shallow divergence) with 20-member `GEFS` directional spread and **`CARQ`-verified 12h/24h recent storm-specific model accuracy (`F2`)**.
3. **Oriented 67% Uncertainty Ellipses:** Replaces NHC's fixed one-size-fits-all circular cone with a dynamic storm-relative ellipse separating along-track timing uncertainty from cross-track coastal location uncertainty.
4. **100% Physically Coherent Cumulative Landfall Probabilities:** Calibrated 24h–120h US and All-Basin landfall probabilities with guaranteed temporal monotonicity (`P(24h) <= ... <= P(120h)`) and subset coherence (`P(US) <= P(Any)`).

## Out-of-Sample Operational Verification (`2021–2025`, 89 Storms, *B* = 5,000 Bootstrap)

Trained strictly on `2008–2016`, ablated on `2017–2020`, and frozen with SHA-256 checksums (`manifests/frozen_model_v4_live.json`):

| Lead | Storms ($S$) | `v4-Live` MAE | `OFCL` MAE | $Delta$ vs `OFCL` | $Delta$ vs `TVCN` | Ellipse Winkler $Delta$ vs `OFCL` | US Coastal Span $Delta$ | Recurving Capture (`v4` vs `OFCL`) | US Landfall Brier $Delta$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **24h** | 84 | **57.94 km** | 65.89 km | **-7.95 km (-12.1%, *p* < 0.0001)** | **-8.49 km (*p* < 0.0001)** | **-17.1% (*p* < 0.0001)** | **-19.7%** | **65.1%** vs 55.3% | **-29.0% (*p* < 0.0001)** |
| **48h** | 73 | **107.92 km** | 113.44 km | **-5.52 km (-4.9%, *p* = 0.034)** | **-9.98 km (*p* < 0.0001)** | **-11.2% (*p* = 0.0008)** | **-16.0%** | **69.2%** vs 61.1% | -12.9% |
| **72h** | 64 | **175.85 km** | 181.97 km | -6.12 km (-3.4%, *p* = 0.136) | **-10.89 km (*p* < 0.0001)** | **-8.1% (*p* = 0.0052)** | **-5.2%** | **69.3%** vs 48.4% | -14.7% |
| **96h** | 52 | 281.24 km | 279.21 km | +2.03 km (+0.7%, tie) | **-8.20 km (*p* = 0.0008)** | **-8.3% (*p* = 0.0044)** | **-4.0%** | **62.5%** vs 49.2% | -28.1% |
| **120h** | 41 | **411.50 km** | 420.04 km | -8.54 km (-2.0%, tie) | **-11.21 km (*p* = 0.026)** | **-13.0% (*p* = 0.0024)** | +2.7% | **71.0%** vs 52.6% | -43.5% |

## Scientific Monograph & Live Inference

- **Full Scientific Monograph:** [`reports/hurricast_monograph.md`](reports/hurricast_monograph.md) | [`reports/hurricast_monograph.pdf`](reports/hurricast_monograph.pdf)
- **Live 6-Hourly Inference Engine:** `src/hurricast/live/infer_v4_live.py` (includes SHA-256 checkpoint verification and hard invalid-input suppression).
- **Operational Replay Examples:** `manifests/replay_examples_2021_2025.json` (Hurricane Ida 2021, Ian 2022, Helene 2024, Milton 2024).

```python
from hurricast.live import HurriCastV4LiveEngine

engine = HurriCastV4LiveEngine()  # verifies SHA-256 checksums on load
result = engine.forecast_from_atcf_lines(atcf_lines, storm_id="AL142024", storm_name="Milton")
```

## Author & Licensing

- **Author:** Reggie Dotson (ORCID: [0009-0009-9363-8698](https://orcid.org/0009-0009-9363-8698))
- **Code:** MIT License ([`LICENSE`](LICENSE))
- **Frozen Weights, Manifests & Documentation:** CC-BY-4.0 ([`LICENSE-DATA-DOCS`](LICENSE-DATA-DOCS))
