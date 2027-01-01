"""Strictly causal storm-state, synoptic-physics, and ATCF operational feature builders.

ANTI-LEAKAGE GUARANTEE:
  - Every storm feature at t0 uses ONLY records with timestamp <= t0.
  - Every synoptic tensor feature uses ONLY causal channels at t0, t0-6h, and OISST(t0-1d).
  - Sealed test years (>= 2021) are blocked unless allow_sealed_test=True.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from shapely.geometry import Point

from hurricast.data.geo import AtlanticCoastGeometry, haversine_km
from hurricast.data.imagery import extract_storm_crop
from hurricast.eval.baselines import compute_causal_nhc_cone_radii

LEADS_H = (24, 48, 72, 96, 120)
SEALED_TEST_MIN_YEAR = 2021
DEFAULT_NE10_SHP = "/workspace/hurricast/raw/geo/ne10/ne_10m_admin_0_countries.shp"

STORM_STATE_COLS = (
    "lat0",
    "lon0",
    "wind0_kt",
    "pres0_mb",
    "pres0_missing",
    "sin_doy",
    "cos_doy",
    "dlat_6h",
    "dlon_6h",
    "dlat_12h",
    "dlon_12h",
    "speed_6h_kmh",
    "heading_sin",
    "heading_cos",
    "has_prev6h",
    "hours_since_genesis",
    "is_over_land0",
    "prior_landfalls_count",
    "dist_atl_km",
    "dist_us_km",
)


def default_coast_geometry(shp_path: str | Path = DEFAULT_NE10_SHP) -> AtlanticCoastGeometry:
    return AtlanticCoastGeometry(shp_path)


def point_coast_dist_km(coast: AtlanticCoastGeometry, lat: float, lon: float, us_only: bool = False) -> float:
    return coast.distance_to_coast_deg(Point(lon, lat), us_only=us_only) * 111.132


def load_dev_samples(
    samples_path: str | Path = "/workspace/hurricast/processed/hurdat2_samples.parquet",
    min_year: int = 2001,
    max_year: int = 2020,
    allow_sealed_test: bool = False,
) -> pd.DataFrame:
    """Load HURDAT2 samples with hard anti-leakage guard against Sealed Test (2021-2025)."""
    if not allow_sealed_test and max_year >= SEALED_TEST_MIN_YEAR:
        raise ValueError(f"Anti-leakage guard: max_year={max_year} touches sealed test (>=2021)!")
    df = pd.read_parquet(samples_path)
    df = df[(df["year"] >= min_year) & (df["year"] <= max_year)].copy()
    if not allow_sealed_test and (df["split"] == "sealed_test").any():
        raise ValueError("Anti-leakage guard: sealed_test rows detected!")
    df["t0_utc"] = pd.to_datetime(df["t0_utc"], utc=True)
    df = df.sort_values(["storm_id", "t0_utc"]).reset_index(drop=True)
    return df


def compute_causal_storm_state(
    df: pd.DataFrame,
    coast: AtlanticCoastGeometry | None = None,
) -> pd.DataFrame:
    """Add strictly causal (<= t0) storm-state and coastal proximity features."""
    out = df.copy()
    if coast is None:
        coast = default_coast_geometry()

    doy = out["t0_utc"].dt.dayofyear.to_numpy(dtype=np.float64)
    out["sin_doy"] = np.sin(2.0 * math.pi * doy / 365.25)
    out["cos_doy"] = np.cos(2.0 * math.pi * doy / 365.25)

    out["pres0_missing"] = out["pres0_mb"].isna().astype(np.float32)
    out["pres0_mb"] = out["pres0_mb"].fillna(1005.0).astype(np.float32)
    out["wind0_kt"] = out["wind0_kt"].fillna(30.0).astype(np.float32)
    out["is_over_land0"] = out["is_over_land0"].astype(np.float32)
    out["prior_landfalls_count"] = out["prior_landfalls_count"].astype(np.float32)

    dlat_6 = np.zeros(len(out), dtype=np.float32)
    dlon_6 = np.zeros(len(out), dtype=np.float32)
    dlat_12 = np.zeros(len(out), dtype=np.float32)
    dlon_12 = np.zeros(len(out), dtype=np.float32)
    speed_6 = np.zeros(len(out), dtype=np.float32)
    h_sin = np.zeros(len(out), dtype=np.float32)
    h_cos = np.zeros(len(out), dtype=np.float32)
    has_p6 = np.zeros(len(out), dtype=np.float32)
    age_h = np.zeros(len(out), dtype=np.float32)

    for _, grp in out.groupby("storm_id", sort=False):
        idx = grp.index.to_numpy()
        times = grp["t0_utc"].to_numpy()
        lats = grp["lat0"].to_numpy(dtype=np.float64)
        lons = grp["lon0"].to_numpy(dtype=np.float64)
        t_start = times[0]
        t_map = {times[k]: k for k in range(len(idx))}

        for k in range(len(idx)):
            i = idx[k]
            age_h[i] = float((times[k] - t_start) / np.timedelta64(1, "h"))
            t6 = times[k] - np.timedelta64(6, "h")
            if t6 in t_map:
                p = t_map[t6]
                dl = lats[k] - lats[p]
                dn = lons[k] - lons[p]
                dlat_6[i] = dl
                dlon_6[i] = dn
                has_p6[i] = 1.0
                dist = float(haversine_km(lats[p], lons[p], lats[k], lons[k]))
                speed_6[i] = dist / 6.0
                ang = math.atan2(dl, dn * math.cos(math.radians(lats[k])) + 1e-9)
                h_sin[i] = math.sin(ang)
                h_cos[i] = math.cos(ang)
            t12 = times[k] - np.timedelta64(12, "h")
            if t12 in t_map:
                p2 = t_map[t12]
                dlat_12[i] = lats[k] - lats[p2]
                dlon_12[i] = lons[k] - lons[p2]

    out["dlat_6h"] = dlat_6
    out["dlon_6h"] = dlon_6
    out["dlat_12h"] = dlat_12
    out["dlon_12h"] = dlon_12
    out["speed_6h_kmh"] = speed_6
    out["heading_sin"] = h_sin
    out["heading_cos"] = h_cos
    out["has_prev6h"] = has_p6
    out["hours_since_genesis"] = age_h

    dist_atl = np.empty(len(out), dtype=np.float32)
    dist_us = np.empty(len(out), dtype=np.float32)
    lats_all = out["lat0"].to_numpy(dtype=np.float64)
    lons_all = out["lon0"].to_numpy(dtype=np.float64)
    for i in range(len(out)):
        dist_atl[i] = point_coast_dist_km(coast, lats_all[i], lons_all[i], us_only=False)
        dist_us[i] = point_coast_dist_km(coast, lats_all[i], lons_all[i], us_only=True)
    out["dist_atl_km"] = dist_atl
    out["dist_us_km"] = dist_us
    return out


class YearlyImageryStore:
    """Fast in-RAM lookup of yearly (N_t0, 11, 64, 128) float16 hemisphere archives."""

    def __init__(self, imagery_dir: str | Path, years: Iterable[int], allow_sealed_test: bool = False):
        self.imagery_dir = Path(imagery_dir)
        self.years = sorted(int(y) for y in years)
        if not allow_sealed_test and any(y >= SEALED_TEST_MIN_YEAR for y in self.years):
            raise ValueError("Anti-leakage guard: refusing to load sealed test imagery!")
        self.arrays: dict[int, np.ndarray] = {}
        self.ts_index: dict[str, tuple[int, int]] = {}
        for y in self.years:
            npy_fp = self.imagery_dir / f"hemisphere_{y}.npy"
            idx_fp = self.imagery_dir / f"timestamps_{y}.json"
            if not npy_fp.exists() or not idx_fp.exists():
                raise FileNotFoundError(f"Missing imagery archive for year {y} in {self.imagery_dir}")
            arr = np.load(npy_fp)
            meta = json.loads(idx_fp.read_text(encoding="utf-8"))
            self.arrays[y] = arr
            for k, ts_str in enumerate(meta["timestamps_utc"]):
                self.ts_index[ts_str] = (y, k)

    def get(self, t0_utc: pd.Timestamp) -> np.ndarray:
        key = pd.Timestamp(t0_utc).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        y, k = self.ts_index[key]
        return self.arrays[y][k]


def extract_synoptic_physics_features(
    df: pd.DataFrame,
    store: YearlyImageryStore,
) -> pd.DataFrame:
    """Extract interpretable causal synoptic-steering & thermodynamic summary features from the 11-ch tensor."""
    feats = []
    for row in df.itertuples(index=False):
        x = store.get(row.t0_utc).astype(np.float32)
        crop = extract_storm_crop(x, float(row.lat0), float(row.lon0), crop_size=16, half_deg=12.0)

        def _safe_mean(a):
            m = np.isfinite(a)
            return float(a[m].mean()) if m.any() else np.nan

        def _safe_std(a):
            m = np.isfinite(a)
            return float(a[m].std()) if m.any() else np.nan

        ir_core = _safe_mean(crop[0, 5:11, 5:11])
        ir_core_min = float(np.nanmin(crop[0, 5:11, 5:11])) if np.isfinite(crop[0, 5:11, 5:11]).any() else 250.0
        dir_core = _safe_mean(crop[2, 5:11, 5:11])
        wv_core = _safe_mean(crop[3, 5:11, 5:11])
        wv_nw = _safe_mean(crop[3, 10:16, 0:6])
        wv_ne = _safe_mean(crop[3, 10:16, 10:16])
        wv_asym_ew = wv_ne - wv_nw
        dwv_nw = _safe_mean(crop[5, 10:16, 0:6])

        z_n = _safe_mean(crop[6, 11:16, 4:12])
        z_s = _safe_mean(crop[6, 0:5, 4:12])
        z_e = _safe_mean(crop[6, 4:12, 11:16])
        z_w = _safe_mean(crop[6, 4:12, 0:5])
        z_grad_ns = z_n - z_s
        z_grad_ew = z_e - z_w
        dz_nw = _safe_mean(crop[7, 10:16, 0:6])
        z_hemi_nw_min = float(np.nanmin(x[6, 32:60, 20:80])) if np.isfinite(x[6, 32:60, 20:80]).any() else 5500.0

        p_core = _safe_mean(crop[8, 6:10, 6:10])
        p_grad_ns = _safe_mean(crop[8, 11:16, 4:12]) - _safe_mean(crop[8, 0:5, 4:12])
        p_grad_ew = _safe_mean(crop[8, 4:12, 11:16]) - _safe_mean(crop[8, 4:12, 0:5])
        dp_core = _safe_mean(crop[9, 6:10, 6:10])

        sst_local = _safe_mean(crop[10, 5:11, 5:11])
        sst_nw = _safe_mean(crop[10, 8:15, 1:8])
        sst_std = _safe_std(crop[10, :, :])

        feats.append({
            "syn_ir_core": ir_core,
            "syn_ir_core_min": ir_core_min,
            "syn_dir_core": dir_core,
            "syn_wv_core": wv_core,
            "syn_wv_nw": wv_nw,
            "syn_wv_ne": wv_ne,
            "syn_wv_asym_ew": wv_asym_ew,
            "syn_dwv_nw": dwv_nw,
            "syn_z_grad_ns": z_grad_ns,
            "syn_z_grad_ew": z_grad_ew,
            "syn_dz_nw": dz_nw,
            "syn_z_hemi_nw_min": z_hemi_nw_min,
            "syn_p_core": p_core,
            "syn_p_grad_ns": p_grad_ns,
            "syn_p_grad_ew": p_grad_ew,
            "syn_dp_core": dp_core,
            "syn_sst_local": sst_local,
            "syn_sst_nw": sst_nw,
            "syn_sst_std": sst_std,
        })
    return pd.DataFrame(feats, index=df.index)


def join_atcf_operational_features(
    df: pd.DataFrame,
    atcf_path: str | Path = "/workspace/hurricast/processed/atcf_forecasts_2001_2020.parquet",
    coast: AtlanticCoastGeometry | None = None,
) -> tuple[pd.DataFrame, dict[int, dict[int, float]]]:
    """Join strictly causal ATCF operational forecasts & year-specific causal NHC 67% cone radii."""
    if coast is None:
        coast = default_coast_geometry()
    atcf = pd.read_parquet(atcf_path)
    atcf["t0_utc"] = pd.to_datetime(atcf["t0_utc"], utc=True)

    # Strictly causal year-specific NHC cone radii for every year >= 2006 (fallback to 2006 for earlier)
    target_years = tuple(sorted(set(int(y) for y in df["year"].unique() if int(y) >= 2006)))
    full_samples = pd.read_parquet("/workspace/hurricast/processed/hurdat2_samples.parquet")
    full_samples["t0_utc"] = pd.to_datetime(full_samples["t0_utc"], utc=True)
    cone_radii = compute_causal_nhc_cone_radii(full_samples, atcf, target_years=target_years)
    # Fill earlier years with first valid causal year (only used as feature for <= 2005 if needed)
    earliest_r = cone_radii[min(target_years)]
    for y in df["year"].unique():
        if int(y) not in cone_radii:
            cone_radii[int(y)] = earliest_r

    techs = ("OFCL", "TVCN", "AVNI", "GFSO", "CLP5")
    atcf_sub = atcf[atcf["tech"].isin(techs) & atcf["tau_h"].isin(LEADS_H)].copy()
    atcf_sub = atcf_sub.drop_duplicates(subset=["storm_id", "t0_utc", "tech", "tau_h"], keep="last")

    out = df[["storm_id", "t0_utc", "year", "lat0", "lon0"]].copy()
    for tech in techs:
        sub = atcf_sub[atcf_sub["tech"] == tech]
        piv_lat = sub.pivot(index=["storm_id", "t0_utc"], columns="tau_h", values="fcst_lat")
        piv_lon = sub.pivot(index=["storm_id", "t0_utc"], columns="tau_h", values="fcst_lon")
        piv_lat.columns = [f"{tech}_lat_{int(c)}h" for c in piv_lat.columns]
        piv_lon.columns = [f"{tech}_lon_{int(c)}h" for c in piv_lon.columns]
        merged = pd.concat([piv_lat, piv_lon], axis=1).reset_index()
        out = out.merge(merged, on=["storm_id", "t0_utc"], how="left")

    for tau in LEADS_H:
        t_lat = out[f"TVCN_lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon = out[f"TVCN_lon_{tau}h"].to_numpy(dtype=np.float64)
        a_lat = out[f"AVNI_lat_{tau}h"].to_numpy(dtype=np.float64)
        a_lon = out[f"AVNI_lon_{tau}h"].to_numpy(dtype=np.float64)
        g_lat = out[f"GFSO_lat_{tau}h"].to_numpy(dtype=np.float64)
        g_lon = out[f"GFSO_lon_{tau}h"].to_numpy(dtype=np.float64)
        c_lat = out[f"CLP5_lat_{tau}h"].to_numpy(dtype=np.float64)
        c_lon = out[f"CLP5_lon_{tau}h"].to_numpy(dtype=np.float64)

        has_tvcn = np.isfinite(t_lat) & np.isfinite(t_lon)
        anc_lat = np.where(has_tvcn, t_lat, a_lat)
        anc_lon = np.where(has_tvcn, t_lon, a_lon)
        out[f"CONS_lat_{tau}h"] = anc_lat
        out[f"CONS_lon_{tau}h"] = anc_lon
        out[f"CONS_has_tvcn_{tau}h"] = has_tvcn.astype(np.float32)

        def _pair_dist(la1, lo1, la2, lo2):
            d = np.full(len(out), np.nan, dtype=np.float32)
            m = np.isfinite(la1) & np.isfinite(lo1) & np.isfinite(la2) & np.isfinite(lo2)
            if m.any():
                d[m] = haversine_km(la1[m], lo1[m], la2[m], lo2[m]).astype(np.float32)
            return d

        out[f"spread_avni_cons_{tau}h"] = _pair_dist(a_lat, a_lon, anc_lat, anc_lon)
        out[f"spread_gfso_cons_{tau}h"] = _pair_dist(g_lat, g_lon, anc_lat, anc_lon)
        out[f"spread_clp5_cons_{tau}h"] = _pair_dist(c_lat, c_lon, anc_lat, anc_lon)
        out[f"spread_avni_gfso_{tau}h"] = _pair_dist(a_lat, a_lon, g_lat, g_lon)

        d_atl = np.full(len(out), np.nan, dtype=np.float32)
        d_us = np.full(len(out), np.nan, dtype=np.float32)
        for i in range(len(out)):
            if np.isfinite(anc_lat[i]) and np.isfinite(anc_lon[i]):
                d_atl[i] = point_coast_dist_km(coast, anc_lat[i], anc_lon[i], us_only=False)
                d_us[i] = point_coast_dist_km(coast, anc_lat[i], anc_lon[i], us_only=True)
        out[f"CONS_dist_atl_{tau}h"] = d_atl
        out[f"CONS_dist_us_{tau}h"] = d_us
        out[f"nhc_cone_r_{tau}h"] = [cone_radii[int(yr)][tau] for yr in out["year"].to_numpy()]

    return out.drop(columns=["storm_id", "t0_utc", "year", "lat0", "lon0"]), cone_radii
