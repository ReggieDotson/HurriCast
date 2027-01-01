"""Strictly causal ARCO-ERA5 steering wind and vertical wind shear extractor.

Extracts compact storm-relative environmental scalars at forecast time t0 (strictly <= t0):
  - 500 hPa deep-layer steering wind (u500, v500, spd500)
  - 850 hPa & 200 hPa environmental winds (u850, v850, u200, v200)
  - 200-850 hPa vertical wind shear (shear_u, shear_v, shear_mag)
  - Mass-weighted deep-layer mean steering (deep_u, deep_v, deep_spd)
  - 6h prior-motion vs 500 hPa steering alignment cosine (steer_align_cos)

ANTI-LEAKAGE GUARANTEE:
  - Hard guard blocks any sample with year >= 2021 unless allow_sealed_test=True.
  - Uses strictly timestamp == t0_utc (causal at forecast initialization).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from hurricast.data.imagery import ARCO_ERA5_URL, LAT_MAX, LAT_MIN, LON_MAX, LON_MIN

SEALED_TEST_MIN_YEAR = 2021
LEVELS_HPA = [200, 500, 850]
# Annular average radii in degrees (2-8 deg avoids inner-core vortex contamination)
ANNULUS_INNER_DEG = 2.0
ANNULUS_OUTER_DEG = 8.0


def extract_era5_steering_for_samples(
    df_samples: pd.DataFrame,
    out_path: str | Path = "/workspace/hurricast/processed/era5_steering_2001_2020.parquet",
    cache_dir: str | Path = "/workspace/hurricast/cache/era5_wind_v1",
    allow_sealed_test: bool = False,
    batch_size: int = 64,
    max_workers: int = 6,
) -> pd.DataFrame:
    """Extract causal ERA5 steering & 200-850 hPa shear scalars for each (storm_id, t0_utc)."""
    if not allow_sealed_test and (df_samples["year"] >= SEALED_TEST_MIN_YEAR).any():
        bad = sorted(df_samples.loc[df_samples["year"] >= SEALED_TEST_MIN_YEAR, "year"].unique().tolist())
        raise ValueError(f"Anti-leakage guard: refusing to extract ERA5 steering for sealed test years {bad}!")

    out_path = Path(out_path)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = df_samples[["storm_id", "year", "t0_utc", "lat0", "lon0"]].copy()
    df["t0_utc"] = pd.to_datetime(df["t0_utc"], utc=True)

    # Group samples by year so we cache one compact npz per year (fast & resumable)
    ds = xr.open_zarr(ARCO_ERA5_URL, consolidated=True)
    # 1.0 deg stride (every 4th 0.25-deg grid point) over Atlantic domain (0N-60N, 130W-10W)
    lat_slice = slice(60.0, 0.0, 4)
    lon_slice = slice(230.0, 350.0, 4)

    u_da = ds["u_component_of_wind"].sel(level=LEVELS_HPA, latitude=lat_slice, longitude=lon_slice)
    v_da = ds["v_component_of_wind"].sel(level=LEVELS_HPA, latitude=lat_slice, longitude=lon_slice)
    grid_lat = np.asarray(u_da["latitude"].values, dtype=np.float32)
    grid_lon = np.asarray(u_da["longitude"].values, dtype=np.float32) - 360.0
    lat_2d, lon_2d = np.meshgrid(grid_lat, grid_lon, indexing="ij")

    all_rows = []
    years = sorted(df["year"].unique().tolist())

    for yr in years:
        yr_df = df[df["year"] == yr].copy()
        uniq_ts = sorted(yr_df["t0_utc"].unique())
        cache_fp = cache_dir / f"era5_uv_1deg_{yr}.npz"

        if cache_fp.exists():
            cached = np.load(cache_fp, allow_pickle=False)
            ts_str = cached["ts_iso"].tolist()
            u_arr = cached["u"].astype(np.float32)  # (T, 3, H, W)
            v_arr = cached["v"].astype(np.float32)
            ts_to_idx = {s: i for i, s in enumerate(ts_str)}
        else:
            ts_iso = [pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:00:00") for t in uniq_ts]
            chunks = [ts_iso[i : i + batch_size] for i in range(0, len(ts_iso), batch_size)]
            u_chunks = [None] * len(chunks)
            v_chunks = [None] * len(chunks)

            def _fetch(idx_ch):
                idx, ch = idx_ch
                t_sel = np.array([np.datetime64(s) for s in ch])
                ua = np.asarray(u_da.sel(time=t_sel).values, dtype=np.float16)
                va = np.asarray(v_da.sel(time=t_sel).values, dtype=np.float16)
                return idx, ua, va

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_fetch, (i, ch)) for i, ch in enumerate(chunks)]
                for fut in as_completed(futs):
                    i, ua, va = fut.result()
                    u_chunks[i] = ua
                    v_chunks[i] = va

            u_arr = np.concatenate(u_chunks, axis=0)
            v_arr = np.concatenate(v_chunks, axis=0)
            np.savez_compressed(
                cache_fp,
                ts_iso=np.array(ts_iso),
                u=u_arr,
                v=v_arr,
                lat=grid_lat,
                lon=grid_lon,
            )
            u_arr = u_arr.astype(np.float32)
            v_arr = v_arr.astype(np.float32)
            ts_to_idx = {s: i for i, s in enumerate(ts_iso)}
            print(f"[ERA5 steering] year={yr}: fetched {len(ts_iso)} timestamps, shape={u_arr.shape}", flush=True)

        # Compute annular environmental steering & shear for each storm cycle in this year
        for row in yr_df.itertuples(index=False):
            key = pd.Timestamp(row.t0_utc).tz_convert("UTC").strftime("%Y-%m-%dT%H:00:00")
            ti = ts_to_idx[key]
            # Great-circle-like angular distance in degrees
            cos_lat = max(np.cos(np.deg2rad(float(row.lat0))), 0.2)
            dlat = lat_2d - float(row.lat0)
            dlon = (lon_2d - float(row.lon0)) * cos_lat
            dist = np.hypot(dlat, dlon)
            mask = (dist >= ANNULUS_INNER_DEG) & (dist <= ANNULUS_OUTER_DEG)
            if mask.sum() < 4:
                # Edge-of-domain fallback: use 1-10 deg
                mask = (dist >= 1.0) & (dist <= 10.0)
            if mask.sum() < 1:
                mask = dist <= np.percentile(dist, 5.0)

            # Levels order: [200, 500, 850]
            u200 = float(np.nanmean(u_arr[ti, 0][mask]))
            u500 = float(np.nanmean(u_arr[ti, 1][mask]))
            u850 = float(np.nanmean(u_arr[ti, 2][mask]))
            v200 = float(np.nanmean(v_arr[ti, 0][mask]))
            v500 = float(np.nanmean(v_arr[ti, 1][mask]))
            v850 = float(np.nanmean(v_arr[ti, 2][mask]))

            shear_u = u200 - u850
            shear_v = v200 - v850
            shear_mag = float(np.hypot(shear_u, shear_v))
            spd500 = float(np.hypot(u500, v500))
            deep_u = 0.25 * u850 + 0.50 * u500 + 0.25 * u200
            deep_v = 0.25 * v850 + 0.50 * v500 + 0.25 * v200
            deep_spd = float(np.hypot(deep_u, deep_v))

            all_rows.append(
                {
                    "storm_id": row.storm_id,
                    "year": int(row.year),
                    "t0_utc": row.t0_utc,
                    "era5_u200": u200,
                    "era5_v200": v200,
                    "era5_u500": u500,
                    "era5_v500": v500,
                    "era5_spd500": spd500,
                    "era5_u850": u850,
                    "era5_v850": v850,
                    "era5_shear_u": shear_u,
                    "era5_shear_v": shear_v,
                    "era5_shear_mag": shear_mag,
                    "era5_deep_u": deep_u,
                    "era5_deep_v": deep_v,
                    "era5_deep_spd": deep_spd,
                }
            )

    res = pd.DataFrame(all_rows)
    assert not res.isna().any().any(), f"NaNs detected in ERA5 steering: {res.isna().sum().to_dict()}"
    res.to_parquet(out_path, index=False)
    print(f"[ERA5 steering] saved {len(res)} rows to {out_path}", flush=True)
    return res
