"""Causal Northern Hemisphere synoptic-vision tensor extractor for HurriCast.

Builds compact multi-channel (11, 64, 128) float16 tensors over the Atlantic/North America
steering domain (5N-55N, 125W-15W) strictly causally at forecast time t0:

  Channels (11 total):
    0:  GridSat-B1 IR window (irwin_cdr, K) at t0
    1:  GridSat-B1 IR window (irwin_cdr, K) at t0 - 6h
    2:  GridSat-B1 6h IR tendency: irwin(t0) - irwin(t0 - 6h) (K)
    3:  GridSat-B1 Water Vapor (irwvp, K) at t0
    4:  GridSat-B1 Water Vapor (irwvp, K) at t0 - 6h
    5:  GridSat-B1 6h WV tendency: irwvp(t0) - irwvp(t0 - 6h) (K)
    6:  ARCO-ERA5 500 hPa geopotential height (z500, m) at t0
    7:  ARCO-ERA5 6h z500 tendency: z500(t0) - z500(t0 - 6h) (m)
    8:  ARCO-ERA5 MSLP (hPa) at t0
    9:  ARCO-ERA5 6h MSLP tendency: mslp(t0) - mslp(t0 - 6h) (hPa)
    10: NOAA OISST v2.1 daily SST anomaly (deg C) from t0 - 1 day (strictly causal)

Caches each source by unique UTC timestamp on disk as compact float16 .npz files and
compiles per-year float16 tensor archives so interrupted runs resume cleanly.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import netCDF4
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import xarray as xr

# Steering domain: 5N-55N, 125W-15W
LAT_MIN, LAT_MAX = 5.0, 55.0
LON_MIN, LON_MAX = -125.0, -15.0
GRID_H, GRID_W = 64, 128

TARGET_LATS = np.linspace(LAT_MIN, LAT_MAX, GRID_H, dtype=np.float32)
TARGET_LONS = np.linspace(LON_MIN, LON_MAX, GRID_W, dtype=np.float32)

CHANNEL_NAMES = (
    "irwin_t0",
    "irwin_t0m6",
    "dirwin_6h",
    "irwvp_t0",
    "irwvp_t0m6",
    "dirwvp_6h",
    "z500_t0",
    "dz500_6h",
    "mslp_t0",
    "dmslp_6h",
    "oisst_anom_t0m1d",
)

# Channel group slices for ablation ladder H1 -> H2 -> H3
H1_CHANNELS = (0, 1, 2, 3, 4, 5)           # Pure satellite (IR + WV + 6h tendencies)
H2_CHANNELS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)  # + Synoptic pressure contours (z500, MSLP + tendencies)
H3_CHANNELS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)  # + Causal OISST anomaly

GRIDSAT_BASE = "https://noaa-cdr-gridsat-b1-pds.s3.amazonaws.com/data"
OISST_BASE = "https://noaa-cdr-sea-surface-temp-optimum-interpolation-pds.s3.amazonaws.com/data/v2.1/avhrr"
ARCO_ERA5_URL = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
G_STANDARD = 9.80665
SEALED_TEST_MIN_YEAR = 2021

_NC_LOCK = threading.Lock()
_ERA5_LOCK = threading.Lock()
_THREAD_LOCAL = threading.local()


def _get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        retry = Retry(
            total=4,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.session = sess
    return sess


def _bilinear_regrid_2d(
    src_lat: np.ndarray,
    src_lon: np.ndarray,
    field: np.ndarray,
    dst_lat: np.ndarray = TARGET_LATS,
    dst_lon: np.ndarray = TARGET_LONS,
) -> np.ndarray:
    """Fast vectorized bilinear interpolation from regular (src_lat, src_lon) to (dst_lat, dst_lon)."""
    if src_lat[0] > src_lat[-1]:
        src_lat = src_lat[::-1]
        field = field[::-1, :]
    if src_lon[0] > src_lon[-1]:
        src_lon = src_lon[::-1]
        field = field[:, ::-1]

    fi = np.interp(dst_lat, src_lat, np.arange(len(src_lat), dtype=np.float32))
    fj = np.interp(dst_lon, src_lon, np.arange(len(src_lon), dtype=np.float32))
    i0 = np.clip(np.floor(fi).astype(np.int32), 0, len(src_lat) - 2)
    j0 = np.clip(np.floor(fj).astype(np.int32), 0, len(src_lon) - 2)
    wy = (fi - i0)[:, None]
    wx = (fj - j0)[None, :]

    f00 = field[i0[:, None], j0[None, :]]
    f01 = field[i0[:, None], j0[None, :] + 1]
    f10 = field[i0[:, None] + 1, j0[None, :]]
    f11 = field[i0[:, None] + 1, j0[None, :] + 1]

    w00 = (1.0 - wy) * (1.0 - wx)
    w01 = (1.0 - wy) * wx
    w10 = wy * (1.0 - wx)
    w11 = wy * wx

    num = np.zeros_like(f00, dtype=np.float32)
    den = np.zeros_like(f00, dtype=np.float32)
    for f, w in ((f00, w00), (f01, w01), (f10, w10), (f11, w11)):
        m = np.isfinite(f)
        num += np.where(m, f * w, 0.0)
        den += np.where(m, w, 0.0)
    out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)
    return out.astype(np.float16)


def extract_storm_crop(
    tensor_chw: np.ndarray,
    lat0: float,
    lon0: float,
    crop_size: int = 16,
    half_deg: float = 12.0,
) -> np.ndarray:
    """Bilinearly extract a storm-centered (C, crop_size, crop_size) crop around (lat0, lon0)."""
    dst_lat = np.linspace(lat0 - half_deg, lat0 + half_deg, crop_size, dtype=np.float32)
    dst_lon = np.linspace(lon0 - half_deg, lon0 + half_deg, crop_size, dtype=np.float32)

    fi = (dst_lat - LAT_MIN) / (LAT_MAX - LAT_MIN) * (GRID_H - 1)
    fj = (dst_lon - LON_MIN) / (LON_MAX - LON_MIN) * (GRID_W - 1)
    fi = np.clip(fi, 0.0, GRID_H - 1.001)
    fj = np.clip(fj, 0.0, GRID_W - 1.001)

    i0 = np.floor(fi).astype(np.int32)
    j0 = np.floor(fj).astype(np.int32)
    wy = (fi - i0)[None, :, None]
    wx = (fj - j0)[None, None, :]

    x = tensor_chw.astype(np.float32)
    f00 = x[:, i0[:, None], j0[None, :]]
    f01 = x[:, i0[:, None], j0[None, :] + 1]
    f10 = x[:, i0[:, None] + 1, j0[None, :]]
    f11 = x[:, i0[:, None] + 1, j0[None, :] + 1]

    out = (
        f00 * (1.0 - wy) * (1.0 - wx)
        + f01 * (1.0 - wy) * wx
        + f10 * wy * (1.0 - wx)
        + f11 * wy * wx
    )
    return out.astype(np.float32)


def causal_gridsat_times(t0_utc: datetime) -> tuple[datetime, datetime]:
    """Strictly causal 6-hourly GridSat timestamps: (t0, t0-6h), all <= t0."""
    if t0_utc.tzinfo is None:
        t0_utc = t0_utc.replace(tzinfo=timezone.utc)
    else:
        t0_utc = t0_utc.astimezone(timezone.utc)
    times = (t0_utc, t0_utc - timedelta(hours=6))
    assert all(t <= t0_utc for t in times)
    return times


def causal_era5_times(t0_utc: datetime) -> tuple[datetime, datetime]:
    """Strictly causal ERA5 timestamps: (t0, t0-6h), all <= t0."""
    if t0_utc.tzinfo is None:
        t0_utc = t0_utc.replace(tzinfo=timezone.utc)
    else:
        t0_utc = t0_utc.astimezone(timezone.utc)
    times = (t0_utc, t0_utc - timedelta(hours=6))
    assert all(t <= t0_utc for t in times)
    return times


def causal_oisst_date(t0_utc: datetime) -> date:
    """Strictly causal OISST date: strictly t0 - 1 calendar day (never same-day or future)."""
    if t0_utc.tzinfo is None:
        t0_utc = t0_utc.replace(tzinfo=timezone.utc)
    else:
        t0_utc = t0_utc.astimezone(timezone.utc)
    d = (t0_utc - timedelta(days=1)).date()
    assert d < t0_utc.date()
    return d


class CausalImageryExtractor:
    """Resumable, timestamp-cached extractor for GridSat-B1 + ARCO-ERA5 + NOAA OISST v2.1."""

    def __init__(self, cache_root: str | Path = "/workspace/hurricast/cache/imagery_v1"):
        self.cache_root = Path(cache_root)
        self.gridsat_dir = self.cache_root / "gridsat"
        self.era5_dir = self.cache_root / "era5"
        self.oisst_dir = self.cache_root / "oisst"
        self.tensor_dir = self.cache_root / "tensors"
        for d in (self.gridsat_dir, self.era5_dir, self.oisst_dir, self.tensor_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._era5_ds = None

    def _get_era5_ds(self):
        with _ERA5_LOCK:
            if self._era5_ds is None:
                self._era5_ds = xr.open_zarr(ARCO_ERA5_URL, consolidated=True)
            return self._era5_ds

    def fetch_gridsat_frame(self, ts_utc: datetime) -> tuple[np.ndarray, np.ndarray]:
        """Fetch & cache (irwin_cdr, irwvp) on (64, 128) float16 for UTC timestamp ts_utc."""
        ts_utc = ts_utc.astimezone(timezone.utc)
        key = ts_utc.strftime("%Y%m%d_%H")
        cache_fp = self.gridsat_dir / f"gs_{key}.npz"
        if cache_fp.exists():
            d = np.load(cache_fp)
            return d["irwin"], d["irwvp"]

        url = f"{GRIDSAT_BASE}/{ts_utc.year}/GRIDSAT-B1.{ts_utc.year:04d}.{ts_utc.month:02d}.{ts_utc.day:02d}.{ts_utc.hour:02d}.v02r01.nc"
        sess = _get_http_session()
        resp = sess.get(url, timeout=60)
        if resp.status_code == 404:
            # Rare missing GridSat file: store NaN frame so caller can gracefully impute
            nan_grid = np.full((GRID_H, GRID_W), np.nan, dtype=np.float16)
            np.savez_compressed(cache_fp, irwin=nan_grid, irwvp=nan_grid)
            return nan_grid, nan_grid
        resp.raise_for_status()

        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
            tmp.write(resp.content)
            tmp_path = tmp.name
        try:
            with _NC_LOCK, netCDF4.Dataset(tmp_path, "r") as ds:
                ds.set_auto_maskandscale(False)
                lats = np.asarray(ds["lat"][:], dtype=np.float32)
                lons = np.asarray(ds["lon"][:], dtype=np.float32)
                lat_idx = np.where((lats >= LAT_MIN - 0.5) & (lats <= LAT_MAX + 0.5))[0]
                lon_idx = np.where((lons >= LON_MIN - 0.5) & (lons <= LON_MAX + 0.5))[0]
                i0, i1 = int(lat_idx[0]), int(lat_idx[-1]) + 1
                j0, j1 = int(lon_idx[0]), int(lon_idx[-1]) + 1

                sub_lat = lats[i0:i1]
                sub_lon = lons[j0:j1]

                ir_var = ds["irwin_cdr"]
                wv_var = ds["irwvp"]
                ir_i16 = np.asarray(ir_var[0, i0:i1, j0:j1], dtype=np.int32)
                wv_i16 = np.asarray(wv_var[0, i0:i1, j0:j1], dtype=np.int32)
                ir_fill = int(getattr(ir_var, "_FillValue", -31999))
                wv_fill = int(getattr(wv_var, "_FillValue", -31999))
                ir_scale = float(getattr(ir_var, "scale_factor", 0.01))
                ir_off = float(getattr(ir_var, "add_offset", 200.0))
                wv_scale = float(getattr(wv_var, "scale_factor", 0.01))
                wv_off = float(getattr(wv_var, "add_offset", 200.0))

                ir_raw = np.where(ir_i16 == ir_fill, np.nan, ir_i16 * ir_scale + ir_off).astype(np.float32)
                wv_raw = np.where(wv_i16 == wv_fill, np.nan, wv_i16 * wv_scale + wv_off).astype(np.float32)
                ir_raw = np.where((ir_raw >= 140.0) & (ir_raw <= 375.0), ir_raw, np.nan)
                wv_raw = np.where((wv_raw >= 140.0) & (wv_raw <= 375.0), wv_raw, np.nan)

                ir_grid = _bilinear_regrid_2d(sub_lat, sub_lon, ir_raw)
                wv_grid = _bilinear_regrid_2d(sub_lat, sub_lon, wv_raw)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        np.savez_compressed(cache_fp, irwin=ir_grid, irwvp=wv_grid)
        return ir_grid, wv_grid

    def fetch_era5_frame(self, ts_utc: datetime) -> tuple[np.ndarray, np.ndarray]:
        """Fetch & cache (z500_m, mslp_hpa) on (64, 128) float16 for UTC timestamp ts_utc."""
        ts_utc = ts_utc.astimezone(timezone.utc)
        key = ts_utc.strftime("%Y%m%d_%H")
        cache_fp = self.era5_dir / f"era5_{key}.npz"
        if cache_fp.exists():
            d = np.load(cache_fp)
            return d["z500"], d["mslp"]

        ds = self._get_era5_ds()
        t_sel = np.datetime64(ts_utc.strftime("%Y-%m-%dT%H:00:00"))
        lat_slice = slice(LAT_MAX + 0.5, LAT_MIN - 0.5)
        lon_slice = slice(360.0 + LON_MIN - 0.5, 360.0 + LON_MAX + 0.5)

        z500_da = ds["geopotential"].sel(time=t_sel, level=500, latitude=lat_slice, longitude=lon_slice)
        mslp_da = ds["mean_sea_level_pressure"].sel(time=t_sel, latitude=lat_slice, longitude=lon_slice)

        sub_lat = np.asarray(z500_da["latitude"].values, dtype=np.float32)
        sub_lon = np.asarray(z500_da["longitude"].values, dtype=np.float32) - 360.0
        z500_raw = np.asarray(z500_da.values, dtype=np.float32) / G_STANDARD
        mslp_raw = np.asarray(mslp_da.values, dtype=np.float32) / 100.0

        z500_grid = _bilinear_regrid_2d(sub_lat, sub_lon, z500_raw)
        mslp_grid = _bilinear_regrid_2d(sub_lat, sub_lon, mslp_raw)

        np.savez_compressed(cache_fp, z500=z500_grid, mslp=mslp_grid)
        return z500_grid, mslp_grid

    def fetch_era5_batch(self, ts_list: list[datetime], batch_size: int = 48, max_workers: int = 6) -> list[str]:
        """Fast parallel batched ARCO-ERA5 fetch for uncached timestamps."""
        missing = []
        for t in sorted(set(t.astimezone(timezone.utc) for t in ts_list)):
            key = t.strftime("%Y%m%d_%H")
            if not (self.era5_dir / f"era5_{key}.npz").exists():
                missing.append(t)
        if not missing:
            return []

        ds = self._get_era5_ds()
        lat_slice = slice(LAT_MAX + 0.5, LAT_MIN - 0.5)
        lon_slice = slice(360.0 + LON_MIN - 0.5, 360.0 + LON_MAX + 0.5)
        # Read coordinates once
        sample_da = ds["mean_sea_level_pressure"].sel(latitude=lat_slice, longitude=lon_slice)
        sub_lat = np.asarray(sample_da["latitude"].values, dtype=np.float32)
        sub_lon = np.asarray(sample_da["longitude"].values, dtype=np.float32) - 360.0

        chunks = [missing[i : i + batch_size] for i in range(0, len(missing), batch_size)]
        errors: list[str] = []

        def _fetch_chunk(chunk: list[datetime]):
            t_sel = np.array([np.datetime64(t.strftime("%Y-%m-%dT%H:00:00")) for t in chunk])
            z500_arr = np.asarray(
                ds["geopotential"].sel(time=t_sel, level=500, latitude=lat_slice, longitude=lon_slice).values,
                dtype=np.float32,
            ) / G_STANDARD
            mslp_arr = np.asarray(
                ds["mean_sea_level_pressure"].sel(time=t_sel, latitude=lat_slice, longitude=lon_slice).values,
                dtype=np.float32,
            ) / 100.0
            for idx, t in enumerate(chunk):
                z_grid = _bilinear_regrid_2d(sub_lat, sub_lon, z500_arr[idx])
                p_grid = _bilinear_regrid_2d(sub_lat, sub_lon, mslp_arr[idx])
                key = t.strftime("%Y%m%d_%H")
                np.savez_compressed(self.era5_dir / f"era5_{key}.npz", z500=z_grid, mslp=p_grid)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_fetch_chunk, ch): ch for ch in chunks}
            for fut in as_completed(futs):
                try:
                    fut.result()
                except Exception as exc:
                    errors.append(f"era5_chunk({futs[fut][0].isoformat()}): {exc}")
        return errors

    def fetch_oisst_anom(self, obs_date: date) -> np.ndarray:
        """Fetch & cache NOAA OISST v2.1 daily SST anomaly (deg C) on (64, 128) float16."""
        key = obs_date.strftime("%Y%m%d")
        cache_fp = self.oisst_dir / f"oisst_{key}.npz"
        if cache_fp.exists():
            return np.load(cache_fp)["anom"]

        url = f"{OISST_BASE}/{obs_date.strftime('%Y%m')}/oisst-avhrr-v02r01.{key}.nc"
        sess = _get_http_session()
        resp = sess.get(url, timeout=60)
        resp.raise_for_status()

        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
            tmp.write(resp.content)
            tmp_path = tmp.name
        try:
            with _NC_LOCK, netCDF4.Dataset(tmp_path, "r") as ds:
                lats = np.asarray(ds["lat"][:], dtype=np.float32)
                lons = np.asarray(ds["lon"][:], dtype=np.float32)
                lat_idx = np.where((lats >= LAT_MIN - 0.5) & (lats <= LAT_MAX + 0.5))[0]
                lon_idx = np.where((lons >= 360.0 + LON_MIN - 0.5) & (lons <= 360.0 + LON_MAX + 0.5))[0]
                i0, i1 = int(lat_idx[0]), int(lat_idx[-1]) + 1
                j0, j1 = int(lon_idx[0]), int(lon_idx[-1]) + 1

                sub_lat = lats[i0:i1]
                sub_lon = lons[j0:j1] - 360.0
                anom_raw = np.ma.filled(ds["anom"][0, 0, i0:i1, j0:j1], np.nan).astype(np.float32)
                anom_grid = _bilinear_regrid_2d(sub_lat, sub_lon, anom_raw)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        np.savez_compressed(cache_fp, anom=anom_grid)
        return anom_grid

    def build_tensor(self, t0_utc: datetime, save_tensor: bool = False) -> np.ndarray:
        """Assemble strictly causal (11, 64, 128) float16 synoptic-vision tensor for t0_utc."""
        if t0_utc.tzinfo is None:
            t0_utc = t0_utc.replace(tzinfo=timezone.utc)
        else:
            t0_utc = t0_utc.astimezone(timezone.utc)

        key = t0_utc.strftime("%Y%m%d_%H")
        tensor_fp = self.tensor_dir / f"synop_{key}.npz"
        if save_tensor and tensor_fp.exists():
            return np.load(tensor_fp)["x"]

        gs_t0, gs_t6 = causal_gridsat_times(t0_utc)
        e5_t0, e5_t6 = causal_era5_times(t0_utc)
        sst_day = causal_oisst_date(t0_utc)

        ir0, wv0 = self.fetch_gridsat_frame(gs_t0)
        ir6, wv6 = self.fetch_gridsat_frame(gs_t6)
        z0, p0 = self.fetch_era5_frame(e5_t0)
        z6, p6 = self.fetch_era5_frame(e5_t6)
        sst = self.fetch_oisst_anom(sst_day)

        dir_6h = (ir0.astype(np.float32) - ir6.astype(np.float32)).astype(np.float16)
        dwv_6h = (wv0.astype(np.float32) - wv6.astype(np.float32)).astype(np.float16)
        dz = (z0.astype(np.float32) - z6.astype(np.float32)).astype(np.float16)
        dp = (p0.astype(np.float32) - p6.astype(np.float32)).astype(np.float16)

        tensor = np.stack(
            [ir0, ir6, dir_6h, wv0, wv6, dwv_6h, z0, dz, p0, dp, sst],
            axis=0,
        ).astype(np.float16)
        if save_tensor:
            np.savez_compressed(tensor_fp, x=tensor)
        return tensor

    def prewarm_unique_timestamps(
        self,
        t0_list: list[datetime],
        max_workers: int = 20,
        era5_batch_size: int = 48,
        era5_workers: int = 6,
    ) -> dict:
        """Fetch unique causal timestamps in parallel (deduplicating simultaneous storms)."""
        gs_set: set[datetime] = set()
        e5_set: set[datetime] = set()
        sst_set: set[date] = set()
        for t0 in t0_list:
            for t in causal_gridsat_times(t0):
                gs_set.add(t)
            for t in causal_era5_times(t0):
                e5_set.add(t)
            sst_set.add(causal_oisst_date(t0))

        t_start = time.time()
        errors: list[tuple[str, str, str]] = []

        # 1. OISST + GridSat via connection-pooled thread pool
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {}
            for d in sorted(sst_set):
                futs[pool.submit(self.fetch_oisst_anom, d)] = ("oisst", str(d))
            for t in sorted(gs_set):
                futs[pool.submit(self.fetch_gridsat_frame, t)] = ("gridsat", t.isoformat())
            for fut in as_completed(futs):
                src, key = futs[fut]
                try:
                    fut.result()
                except Exception as exc:
                    errors.append((src, key, str(exc)))

        # 2. Batched ARCO-ERA5 via Zarr chunk reads
        e5_errs = self.fetch_era5_batch(sorted(e5_set), batch_size=era5_batch_size, max_workers=era5_workers)
        for e in e5_errs:
            errors.append(("era5", "batch", e))

        elapsed = time.time() - t_start
        return {
            "n_samples_input": len(t0_list),
            "unique_gridsat_frames": len(gs_set),
            "unique_era5_frames": len(e5_set),
            "unique_oisst_days": len(sst_set),
            "elapsed_sec": elapsed,
            "errors": errors,
        }

    def build_yearly_archives(
        self,
        samples_df: pd.DataFrame,
        out_dir: str | Path,
        years: Iterable[int],
        allow_sealed_test: bool = False,
        max_workers: int = 20,
    ) -> dict:
        """Build compact per-year float16 (N_t0, 11, 64, 128) .npy archives + timestamp index.

        STRICT ANTI-LEAKAGE GUARD: Blocks any year >= 2021 unless allow_sealed_test=True.
        """
        years_list = sorted(int(y) for y in years)
        if not allow_sealed_test and any(y >= SEALED_TEST_MIN_YEAR for y in years_list):
            raise ValueError(
                f"Anti-leakage guard: refusing to extract imagery for sealed test years "
                f"{[y for y in years_list if y >= SEALED_TEST_MIN_YEAR]} without allow_sealed_test=True."
            )

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        summary: dict[str, dict] = {}

        for y in years_list:
            sub = samples_df[samples_df["year"] == y]
            if not allow_sealed_test and (sub["split"] == "sealed_test").any():
                raise ValueError(f"Anti-leakage guard: sealed_test rows found in year {y}!")

            uniq_ts = sorted(
                pd.Timestamp(t).to_pydatetime().replace(tzinfo=timezone.utc)
                for t in sub["t0_utc"].unique()
            )
            npy_fp = out_path / f"hemisphere_{y}.npy"
            idx_fp = out_path / f"timestamps_{y}.json"
            if npy_fp.exists() and idx_fp.exists():
                existing = json.loads(idx_fp.read_text(encoding="utf-8"))
                if len(existing["timestamps_utc"]) == len(uniq_ts):
                    summary[str(y)] = {
                        "status": "cached",
                        "n_timestamps": len(uniq_ts),
                        "bytes": npy_fp.stat().st_size,
                    }
                    continue

            t_y0 = time.time()
            pre = self.prewarm_unique_timestamps(uniq_ts, max_workers=max_workers)
            if pre["errors"]:
                # Retry any transient errors once sequentially
                for src, key, _ in pre["errors"]:
                    if src == "gridsat":
                        self.fetch_gridsat_frame(datetime.fromisoformat(key))
                    elif src == "oisst":
                        self.fetch_oisst_anom(date.fromisoformat(key))
                self.fetch_era5_batch(
                    [t for ts in uniq_ts for t in causal_era5_times(ts)],
                    batch_size=32,
                    max_workers=4,
                )

            arr = np.empty((len(uniq_ts), len(CHANNEL_NAMES), GRID_H, GRID_W), dtype=np.float16)
            for i, ts in enumerate(uniq_ts):
                arr[i] = self.build_tensor(ts, save_tensor=False)

            np.save(npy_fp, arr)
            meta = {
                "year": y,
                "split": str(sub["split"].iloc[0]) if len(sub) else "unknown",
                "channels": list(CHANNEL_NAMES),
                "shape": list(arr.shape),
                "timestamps_utc": [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in uniq_ts],
                "nan_frac_per_channel": [float(np.isnan(arr[:, c]).mean()) for c in range(arr.shape[1])],
            }
            idx_fp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            elapsed = time.time() - t_y0
            summary[str(y)] = {
                "status": "built",
                "n_timestamps": len(uniq_ts),
                "elapsed_sec": round(elapsed, 1),
                "bytes": npy_fp.stat().st_size,
                "nan_max": round(max(meta["nan_frac_per_channel"]), 4),
            }
            print(
                f"[imagery] {y}: {len(uniq_ts)} timestamps built in {elapsed:.1f}s "
                f"({npy_fp.stat().st_size / 1e6:.1f} MB, max_nan={max(meta['nan_frac_per_channel']):.3f})",
                flush=True,
            )

        return summary
