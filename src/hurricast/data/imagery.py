"""Causal Northern Hemisphere synoptic-vision tensor extractor for HurriCast.

Builds compact multi-channel (11, 64, 128) float16 tensors over the Atlantic/North America
steering domain (5N-55N, 125W-15W) strictly causally at forecast time t0:

  Channels (11 total):
    0-2: GridSat-B1 IR window (irwin_cdr, K) at t0, t0-3h, t0-6h
    3-5: GridSat-B1 Water Vapor (irwvp, K) at t0, t0-3h, t0-6h
    6:   ARCO-ERA5 500 hPa geopotential height (z500, m) at t0
    7:   ARCO-ERA5 6h z500 tendency: z500(t0) - z500(t0-6h) (m)
    8:   ARCO-ERA5 MSLP (hPa) at t0
    9:   ARCO-ERA5 6h MSLP tendency: mslp(t0) - mslp(t0-6h) (hPa)
    10:  NOAA OISST v2.1 daily SST anomaly (deg C) from t0 - 1 day (strictly causal)

Caches each source by unique UTC timestamp on disk as compact float16 .npz files so
simultaneous storms share frames and interrupted runs resume cleanly.
"""
from __future__ import annotations

import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import netCDF4
import numpy as np
import requests
import xarray as xr

# Steering domain: 5N-55N, 125W-15W
LAT_MIN, LAT_MAX = 5.0, 55.0
LON_MIN, LON_MAX = -125.0, -15.0
GRID_H, GRID_W = 64, 128

TARGET_LATS = np.linspace(LAT_MIN, LAT_MAX, GRID_H, dtype=np.float32)
TARGET_LONS = np.linspace(LON_MIN, LON_MAX, GRID_W, dtype=np.float32)

CHANNEL_NAMES = (
    "irwin_t0",
    "irwin_t0m3",
    "irwin_t0m6",
    "irwvp_t0",
    "irwvp_t0m3",
    "irwvp_t0m6",
    "z500_t0",
    "dz500_6h",
    "mslp_t0",
    "dmslp_6h",
    "oisst_anom_t0m1d",
)

GRIDSAT_BASE = "https://noaa-cdr-gridsat-b1-pds.s3.amazonaws.com/data"
OISST_BASE = "https://noaa-cdr-sea-surface-temp-optimum-interpolation-pds.s3.amazonaws.com/data/v2.1/avhrr"
ARCO_ERA5_URL = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
G_STANDARD = 9.80665
_NC_LOCK = threading.Lock()
_ERA5_LOCK = threading.Lock()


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

    iy = np.clip(np.searchsorted(src_lat, dst_lat) - 1, 0, len(src_lat) - 2)
    ix = np.clip(np.searchsorted(src_lon, dst_lon) - 1, 0, len(src_lon) - 2)

    wy = ((dst_lat - src_lat[iy]) / np.maximum(src_lat[iy + 1] - src_lat[iy], 1e-9))[:, None]
    wx = ((dst_lon - src_lon[ix]) / np.maximum(src_lon[ix + 1] - src_lon[ix], 1e-9))[None, :]

    f00 = field[np.ix_(iy, ix)]
    f01 = field[np.ix_(iy, ix + 1)]
    f10 = field[np.ix_(iy + 1, ix)]
    f11 = field[np.ix_(iy + 1, ix + 1)]

    # NaN-aware weighted average so isolated missing pixels do not wipe out neighbors
    vals = np.stack([f00, f01, f10, f11], axis=0)
    wts = np.stack(
        [(1.0 - wy) * (1.0 - wx), (1.0 - wy) * wx, wy * (1.0 - wx), wy * wx],
        axis=0,
    )
    valid = np.isfinite(vals)
    w_sum = np.sum(np.where(valid, wts, 0.0), axis=0)
    num = np.sum(np.where(valid, vals * wts, 0.0), axis=0)
    out = np.where(w_sum > 1e-6, num / np.maximum(w_sum, 1e-9), np.nan)
    return out.astype(np.float16)


def causal_oisst_date(t0_utc: datetime) -> date:
    """Strictly causal OISST date: always the calendar day BEFORE t0_utc (never same or future day)."""
    if t0_utc.tzinfo is None:
        t0_utc = t0_utc.replace(tzinfo=timezone.utc)
    else:
        t0_utc = t0_utc.astimezone(timezone.utc)
    return (t0_utc - timedelta(days=1)).date()


def causal_gridsat_times(t0_utc: datetime) -> tuple[datetime, datetime, datetime]:
    """Strictly causal GridSat-B1 timestamps: (t0, t0-3h, t0-6h), all <= t0."""
    if t0_utc.tzinfo is None:
        t0_utc = t0_utc.replace(tzinfo=timezone.utc)
    else:
        t0_utc = t0_utc.astimezone(timezone.utc)
    times = (t0_utc, t0_utc - timedelta(hours=3), t0_utc - timedelta(hours=6))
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
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()

        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
            tmp.write(resp.content)
            tmp_path = tmp.name
        try:
            with _NC_LOCK, netCDF4.Dataset(tmp_path, "r") as ds:
                # GridSat-B1 stores valid_range in Kelvin while data is packed int16, which trips
                # netCDF4's auto-masking before scaling. Disable auto_maskandscale and unpack explicitly.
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
        # ERA5 latitude is 90..-90, longitude is 0..359.75 (125W..15W -> 235..345)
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

    def fetch_oisst_anom(self, obs_date: date) -> np.ndarray:
        """Fetch & cache NOAA OISST v2.1 daily SST anomaly (deg C) on (64, 128) float16."""
        key = obs_date.strftime("%Y%m%d")
        cache_fp = self.oisst_dir / f"oisst_{key}.npz"
        if cache_fp.exists():
            return np.load(cache_fp)["anom"]

        url = f"{OISST_BASE}/{obs_date.strftime('%Y%m')}/oisst-avhrr-v02r01.{key}.nc"
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()

        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
            tmp.write(resp.content)
            tmp_path = tmp.name
        try:
            with _NC_LOCK, netCDF4.Dataset(tmp_path, "r") as ds:
                lats = np.asarray(ds["lat"][:], dtype=np.float32)
                lons = np.asarray(ds["lon"][:], dtype=np.float32)  # 0.125..359.875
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

    def extract_sample(self, storm_id: str, t0_utc: datetime, save_tensor: bool = True) -> np.ndarray:
        """Assemble strictly causal (11, 64, 128) float16 synoptic-vision tensor for (storm_id, t0_utc)."""
        if t0_utc.tzinfo is None:
            t0_utc = t0_utc.replace(tzinfo=timezone.utc)
        else:
            t0_utc = t0_utc.astimezone(timezone.utc)

        tensor_fp = self.tensor_dir / f"{storm_id}_{t0_utc.strftime('%Y%m%d_%H')}.npz"
        if tensor_fp.exists():
            return np.load(tensor_fp)["x"]

        gs_t0, gs_m3, gs_m6 = causal_gridsat_times(t0_utc)
        e5_t0, e5_m6 = causal_era5_times(t0_utc)
        sst_day = causal_oisst_date(t0_utc)

        # Strict causality assertions
        assert gs_t0 <= t0_utc and gs_m3 < t0_utc and gs_m6 < t0_utc
        assert e5_t0 <= t0_utc and e5_m6 < t0_utc
        assert sst_day < t0_utc.date()

        ir0, wv0 = self.fetch_gridsat_frame(gs_t0)
        ir3, wv3 = self.fetch_gridsat_frame(gs_m3)
        ir6, wv6 = self.fetch_gridsat_frame(gs_m6)
        z0, p0 = self.fetch_era5_frame(e5_t0)
        z6, p6 = self.fetch_era5_frame(e5_m6)
        sst = self.fetch_oisst_anom(sst_day)

        dz = (z0.astype(np.float32) - z6.astype(np.float32)).astype(np.float16)
        dp = (p0.astype(np.float32) - p6.astype(np.float32)).astype(np.float16)

        tensor = np.stack([ir0, ir3, ir6, wv0, wv3, wv6, z0, dz, p0, dp, sst], axis=0).astype(np.float16)
        if save_tensor:
            np.savez_compressed(tensor_fp, x=tensor)
        return tensor

    def prewarm_unique_timestamps(
        self,
        t0_list: list[datetime],
        max_workers: int = 4,
    ) -> dict:
        """Fetch unique causal timestamps in parallel (deduplicating simultaneous storms)."""
        gs_set = set()
        e5_set = set()
        sst_set = set()
        for t0 in t0_list:
            for t in causal_gridsat_times(t0):
                gs_set.add(t)
            for t in causal_era5_times(t0):
                e5_set.add(t)
            sst_set.add(causal_oisst_date(t0))

        t_start = time.time()
        errors = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {}
            for d in sorted(sst_set):
                futs[pool.submit(self.fetch_oisst_anom, d)] = ("oisst", str(d))
            for t in sorted(gs_set):
                futs[pool.submit(self.fetch_gridsat_frame, t)] = ("gridsat", t.isoformat())
            for t in sorted(e5_set):
                futs[pool.submit(self.fetch_era5_frame, t)] = ("era5", t.isoformat())
            for fut in as_completed(futs):
                src, key = futs[fut]
                try:
                    fut.result()
                except Exception as exc:
                    errors.append((src, key, str(exc)))

        elapsed = time.time() - t_start
        return {
            "n_samples_input": len(t0_list),
            "unique_gridsat_frames": len(gs_set),
            "unique_era5_frames": len(e5_set),
            "unique_oisst_days": len(sst_set),
            "elapsed_sec": elapsed,
            "errors": errors,
        }
