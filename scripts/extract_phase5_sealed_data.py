"""Phase 5: Strictly Causal Data Extraction for One-Time Sealed Test (2021-2025).

Extracts ONLY strictly causal (<= t0_utc) inputs for 2021-2025 storm cycles:
  1. ATCF operational baselines (atcf_forecasts_2021_2025.parquet)
  2. Extended ATCF dynamical models + GEFS 20-member spread (atcf_extended_2021_2025.parquet, gefs_spread_2021_2025.parquet)
  3. Causal Northern Hemisphere synoptic-vision tensors (imagery_v1/hemi_2021..2025.npy)
  4. Causal ARCO-ERA5 500 hPa steering & 200-850 hPa shear (era5_steering_2021_2025.parquet)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from hurricast.data.atcf import parse_atcf_decks
from hurricast.data.atcf_extended import parse_atcf_extended_and_gefs
from hurricast.data.era5_steering import extract_era5_steering_for_samples
from hurricast.data.imagery import CausalImageryExtractor

PROC = Path("/workspace/hurricast/processed")
RAW_ATCF = Path("/workspace/hurricast/raw/atcf")


def main() -> None:
    t_all = time.time()
    df_all = pd.read_parquet(PROC / "hurdat2_samples.parquet")
    df_test = df_all[df_all["year"].between(2021, 2025)].copy().reset_index(drop=True)
    print(f"Loaded HURDAT2 sealed_test (2021-2025): {len(df_test)} cycles, {df_test['storm_id'].nunique()} storms", flush=True)

    # 1. ATCF operational baselines
    t0 = time.time()
    atcf_base_path = PROC / "atcf_forecasts_2021_2025.parquet"
    if not atcf_base_path.exists():
        df_base = parse_atcf_decks(
            RAW_ATCF,
            years=range(2021, 2026),
            allow_sealed_test=True,
            out_path=atcf_base_path,
        )
        print(f"[1/4] Parsed atcf_forecasts_2021_2025: {len(df_base)} rows in {time.time()-t0:.1f}s", flush=True)
    else:
        print(f"[1/4] Cached {atcf_base_path}", flush=True)

    # 2. Extended ATCF + GEFS spread
    t0 = time.time()
    ext_path = PROC / "atcf_extended_2021_2025.parquet"
    gefs_path = PROC / "gefs_spread_2021_2025.parquet"
    if not (ext_path.exists() and gefs_path.exists()):
        df_ext, df_gefs = parse_atcf_extended_and_gefs(
            atcf_root=RAW_ATCF,
            years=range(2021, 2026),
            allow_sealed_test=True,
            out_models_path=ext_path,
            out_gefs_path=gefs_path,
        )
        print(
            f"[2/4] Parsed extended ATCF ({len(df_ext)} rows) & GEFS ({len(df_gefs)} rows) in {time.time()-t0:.1f}s",
            flush=True,
        )
        print("      Extended techs:", df_ext["tech"].value_counts().head(15).to_dict(), flush=True)
    else:
        print(f"[2/4] Cached {ext_path} & {gefs_path}", flush=True)

    # 3. Causal imagery_v1 (GridSat-B1 IR+WV, ARCO-ERA5 z500/MSLP, OISST t0-1d)
    t0 = time.time()
    ext = CausalImageryExtractor()
    img_summary = ext.build_yearly_archives(
        samples_df=df_test,
        out_dir=PROC / "imagery_v1",
        years=range(2021, 2026),
        allow_sealed_test=True,
        max_workers=20,
    )
    print(f"[3/4] Built imagery_v1 for 2021-2025 in {time.time()-t0:.1f}s", flush=True)
    for yr, info in sorted(img_summary.items()):
        n_err = len(info.get("errors", [])) if isinstance(info, dict) else 0
        print(f"      Year {yr}: {info if not isinstance(info, dict) else {k: v for k, v in info.items() if k != 'errors'}} errors={n_err}", flush=True)

    # 4. Causal ARCO-ERA5 steering & 200-850 hPa shear
    t0 = time.time()
    era5_path = PROC / "era5_steering_2021_2025.parquet"
    df_era5 = extract_era5_steering_for_samples(
        df_test,
        out_path=era5_path,
        allow_sealed_test=True,
        batch_size=24,
        max_workers=12,
    )
    print(f"[4/4] Extracted ERA5 steering & shear ({len(df_era5)} rows) in {time.time()-t0:.1f}s", flush=True)
    print("      ERA5 NaN rates:", df_era5[["era5_u500", "era5_v500", "era5_shear_mag"]].isna().mean().round(4).to_dict(), flush=True)
    print(f"=== ALL PHASE 5 DATA EXTRACTION COMPLETE in {time.time()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
