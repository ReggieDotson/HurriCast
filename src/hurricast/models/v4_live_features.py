"""100% Operationally Causal Feature Builder for HurriCast v4-Live.

STRICT OPERATIONAL INPUT CONTRACT (ZERO ERA5, ZERO OISST, ZERO HURDAT2 INPUTS, ZERO OFCL/HCCA):
  1. Storm initial state & 6h/12h/24h motion/intensity trends: STRICTLY from real-time CARQ (<= t0_utc).
  2. Dynamical guidance & ensemble spread: live ATCF A-deck early/interpolated tracks
     (TVCN, AVNI, HWFI, AEMN, CMCI, UKMI_EGRI, EMXI, NVGI, DEEP_BAM, SHAL_BAM, GFSO, CLP5)
     and GEFS 20-member directional spread. NEVER OFCL, NEVER HCCA.
  3. Storm-specific recent 12h/24h model accuracy (F2): verified STRICTLY against real-time
     CARQ(t0_utc), NEVER post-season HURDAT2.
  4. Optional causal satellite-only IR & Water Vapor features: strictly from GridSat-B1
     channels 0-5 (irwin_cdr & irwvp, GOES-16/19 ABI compatible) anchored at CARQ(lat0, lon0),
     with explicit missingness fraction flags. ZERO ERA5 z500/MSLP/winds, ZERO OISST, ZERO H2/H3 CNN.
  5. Causal trailing-5-year NHC cone radius nhc_cone_r_km computed strictly from prior seasons < Y.

Post-season HURDAT2 is used ONLY as ground-truth targets y during training and final forecast
verification (matching NHC's official verification protocol), NEVER as any input feature.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from hurricast.data.geo import AtlanticCoastGeometry, haversine_km
from hurricast.data.imagery import TARGET_LATS, TARGET_LONS
from hurricast.models.features import (
    LEADS_H,
    YearlyImageryStore,
    default_coast_geometry,
    join_atcf_operational_features,
    point_coast_dist_km,
)

DYN_MODELS = ("AVNI", "HWFI", "AEMN", "CMCI", "UKMI_EGRI", "EMXI", "NVGI")

CARQ_STATE_COLS = (
    "carq_lat0",
    "carq_lon0",
    "carq_wind0_kt",
    "carq_mslp0_mb",
    "carq_vx_6h_kmh",
    "carq_vy_6h_kmh",
    "carq_speed_6h_kmh",
    "carq_vx_12h_kmh",
    "carq_vy_12h_kmh",
    "carq_speed_12h_kmh",
    "carq_accel_6h_kmh",
    "carq_heading_sin",
    "carq_heading_cos",
    "carq_turn_rate_6h",
    "carq_d_wind_6h",
    "carq_d_wind_12h",
    "carq_dist_atl_km",
    "carq_dist_us_km",
    "carq_is_over_land0",
    "doy_sin",
    "doy_cos",
)

SAT_ONLY_COLS = (
    "sat_ir_core_mean",
    "sat_ir_core_min",
    "sat_ir_core_std",
    "sat_dir_core_6h",
    "sat_wv_nw_mean",
    "sat_wv_ne_mean",
    "sat_wv_sw_mean",
    "sat_wv_se_mean",
    "sat_wv_grad_ew",
    "sat_wv_grad_ns",
    "sat_dwv_nw_6h",
    "sat_irwin_missing_frac",
    "sat_irwvp_missing_frac",
)

F2_CARQ_TRACK_COLS = (
    "tvcn_verif_bias_along_12h_km",
    "tvcn_verif_bias_cross_12h_km",
    "tvcn_verif_bias_along_24h_km",
    "tvcn_verif_bias_cross_24h_km",
    "skill_cons_along_km",
    "skill_cons_cross_km",
    "best_model_along_km",
    "best_model_cross_km",
)

F2_CARQ_UNC_COLS = (
    "tvcn_verif_err_12h_rel",
    "tvcn_verif_err_24h_rel",
    "recent_dyn_err_mean_rel",
    "recent_dyn_err_min_rel",
    "recent_skill_spread_rel",
)

FORBIDDEN_INPUT_SUBSTRINGS = (
    "era5",
    "oisst",
    "z500",
    "mslp_grad",
    "p_grad",
    "h2_",
    "h3_",
    "ofcl",
    "hcca",
    "hurdat",
)


def assert_operational_feature_names(cols: list[str] | tuple[str, ...]) -> None:
    """Hard guard ensuring zero ERA5, OISST, H2/H3, OFCL, HCCA, or HURDAT2 input columns."""
    bad = []
    for c in cols:
        cl = c.lower()
        for sub in FORBIDDEN_INPUT_SUBSTRINGS:
            if sub in cl:
                bad.append((c, sub))
    if bad:
        raise ValueError(f"Operational input contract violation! Forbidden features found: {bad}")


def compute_carq_storm_state(
    carq_df: pd.DataFrame,
    coast: AtlanticCoastGeometry,
) -> pd.DataFrame:
    """Compute strictly operational storm state features from real-time CARQ records only."""
    df = carq_df.copy()
    lat0 = df["carq_lat0"].to_numpy(dtype=np.float64)
    lon0 = df["carq_lon0"].to_numpy(dtype=np.float64)
    lat6 = df["carq_lat_m6h"].to_numpy(dtype=np.float64)
    lon6 = df["carq_lon_m6h"].to_numpy(dtype=np.float64)
    lat12 = df["carq_lat_m12h"].to_numpy(dtype=np.float64)
    lon12 = df["carq_lon_m12h"].to_numpy(dtype=np.float64)

    cos0 = np.clip(np.cos(np.deg2rad(lat0)), 0.2, 1.0)
    vx6 = (lon0 - lon6) * 111.132 * cos0 / 6.0
    vy6 = (lat0 - lat6) * 111.132 / 6.0
    spd6 = np.hypot(vx6, vy6)

    vx12 = (lon0 - lon12) * 111.132 * cos0 / 12.0
    vy12 = (lat0 - lat12) * 111.132 / 12.0
    spd12 = np.hypot(vx12, vy12)

    # Prior 6h velocity (from -12h to -6h) for acceleration & turn rate
    vx_prev = (lon6 - lon12) * 111.132 * cos0 / 6.0
    vy_prev = (lat6 - lat12) * 111.132 / 6.0
    spd_prev = np.hypot(vx_prev, vy_prev)
    accel6 = spd6 - spd_prev

    hdg_now = np.arctan2(vx6, vy6)
    hdg_prev = np.arctan2(vx_prev, vy_prev)
    d_hdg = (hdg_now - hdg_prev + np.pi) % (2.0 * np.pi) - np.pi
    turn_rate = np.where((spd6 > 2.0) & (spd_prev > 2.0), d_hdg, 0.0)

    df["carq_vx_6h_kmh"] = np.clip(vx6, -120.0, 120.0).astype(np.float32)
    df["carq_vy_6h_kmh"] = np.clip(vy6, -120.0, 120.0).astype(np.float32)
    df["carq_speed_6h_kmh"] = np.clip(spd6, 0.0, 140.0).astype(np.float32)
    df["carq_vx_12h_kmh"] = np.clip(vx12, -120.0, 120.0).astype(np.float32)
    df["carq_vy_12h_kmh"] = np.clip(vy12, -120.0, 120.0).astype(np.float32)
    df["carq_speed_12h_kmh"] = np.clip(spd12, 0.0, 140.0).astype(np.float32)
    df["carq_accel_6h_kmh"] = np.clip(accel6, -60.0, 60.0).astype(np.float32)
    df["carq_heading_sin"] = np.where(spd6 > 0.5, vx6 / np.maximum(spd6, 1e-6), 0.0).astype(np.float32)
    df["carq_heading_cos"] = np.where(spd6 > 0.5, vy6 / np.maximum(spd6, 1e-6), 1.0).astype(np.float32)
    df["carq_turn_rate_6h"] = np.clip(turn_rate, -np.pi, np.pi).astype(np.float32)

    w0 = df["carq_wind0_kt"].to_numpy(dtype=np.float64)
    w6 = df["carq_wind_m6h"].to_numpy(dtype=np.float64)
    w12 = df["carq_wind_m12h"].to_numpy(dtype=np.float64)
    df["carq_d_wind_6h"] = np.where(np.isfinite(w0) & np.isfinite(w6), w0 - w6, 0.0).astype(np.float32)
    df["carq_d_wind_12h"] = np.where(np.isfinite(w0) & np.isfinite(w12), w0 - w12, 0.0).astype(np.float32)

    # Coastal distance & over-land flag from CARQ position ONLY
    d_atl = np.empty(len(df), dtype=np.float32)
    d_us = np.empty(len(df), dtype=np.float32)
    over_land = np.zeros(len(df), dtype=np.float32)
    for i in range(len(df)):
        la, lo = float(lat0[i]), float(lon0[i])
        da = point_coast_dist_km(coast, la, lo, us_only=False)
        du = point_coast_dist_km(coast, la, lo, us_only=True)
        d_atl[i] = da
        d_us[i] = du
        over_land[i] = 1.0 if (da <= 0.1) else 0.0
    df["carq_dist_atl_km"] = d_atl
    df["carq_dist_us_km"] = d_us
    df["carq_is_over_land0"] = over_land

    doy = pd.to_datetime(df["t0_utc"], utc=True).dt.dayofyear.to_numpy(dtype=np.float64)
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)
    return df


def extract_satellite_only_features(
    df: pd.DataFrame,
    store: YearlyImageryStore,
) -> pd.DataFrame:
    """Extract strictly causal satellite-only (GridSat-B1 IR & WV, ch 0-5) features anchored at CARQ(lat0, lon0).

    ZERO ERA5 (ch 6-9) and ZERO OISST (ch 10) channels are read. Includes explicit missingness
    fraction flags so 2024-2025 irwvp gaps or live GOES-ABI outages degrade cleanly.
    """
    n = len(df)
    out = {c: np.full(n, np.nan, dtype=np.float32) for c in SAT_ONLY_COLS}

    lats = TARGET_LATS
    lons = TARGET_LONS
    years = df["year"].to_numpy(dtype=np.int32)
    t0s = pd.to_datetime(df["t0_utc"], utc=True)
    lat0s = df["carq_lat0"].to_numpy(dtype=np.float64)
    lon0s = df["carq_lon0"].to_numpy(dtype=np.float64)

    for i in range(n):
        try:
            t = store.get(t0s.iloc[i])
        except KeyError:
            t = None
        if t is None:
            out["sat_irwin_missing_frac"][i] = 1.0
            out["sat_irwvp_missing_frac"][i] = 1.0
            continue
        # ONLY satellite channels 0 (irwin_t0), 2 (dirwin_6h), 3 (irwvp_t0), 5 (dirwvp_6h)
        ir0 = t[0].astype(np.float32)
        dir6 = t[2].astype(np.float32)
        wv0 = t[3].astype(np.float32)
        dwv6 = t[5].astype(np.float32)

        # Clean sentinel / physical bounds guard (brightness temp 140 K - 340 K)
        ir0 = np.where((ir0 >= 140.0) & (ir0 <= 340.0), ir0, np.nan)
        wv0 = np.where((wv0 >= 140.0) & (wv0 <= 330.0), wv0, np.nan)
        dir6 = np.where(np.abs(dir6) <= 120.0, dir6, np.nan)
        dwv6 = np.where(np.abs(dwv6) <= 100.0, dwv6, np.nan)

        out["sat_irwin_missing_frac"][i] = float(np.isnan(ir0).mean())
        out["sat_irwvp_missing_frac"][i] = float(np.isnan(wv0).mean())

        la, lo = float(lat0s[i]), float(lon0s[i])
        # Storm core box: +/- 3 deg around CARQ position
        m_lat_c = (lats >= la - 3.0) & (lats <= la + 3.0)
        m_lon_c = (lons >= lo - 3.0) & (lons <= lo + 3.0)
        if m_lat_c.any() and m_lon_c.any():
            patch_ir = ir0[np.ix_(m_lat_c, m_lon_c)]
            if np.isfinite(patch_ir).any():
                out["sat_ir_core_mean"][i] = float(np.nanmean(patch_ir))
                out["sat_ir_core_min"][i] = float(np.nanmin(patch_ir))
                out["sat_ir_core_std"][i] = float(np.nanstd(patch_ir))
            patch_dir = dir6[np.ix_(m_lat_c, m_lon_c)]
            if np.isfinite(patch_dir).any():
                out["sat_dir_core_6h"][i] = float(np.nanmean(patch_dir))

        # Synoptic WV quadrants relative to CARQ storm center (trough NW vs ridge NE)
        def _qmean(arr2d: np.ndarray, la_lo: float, la_hi: float, lo_lo: float, lo_hi: float) -> float:
            ml = (lats >= la_lo) & (lats <= la_hi)
            mn = (lons >= lo_lo) & (lons <= lo_hi)
            if not (ml.any() and mn.any()):
                return float("nan")
            sub = arr2d[np.ix_(ml, mn)]
            return float(np.nanmean(sub)) if np.isfinite(sub).any() else float("nan")

        wv_nw = _qmean(wv0, la + 4.0, la + 22.0, lo - 22.0, lo - 4.0)
        wv_ne = _qmean(wv0, la + 4.0, la + 22.0, lo + 4.0, lo + 22.0)
        wv_sw = _qmean(wv0, la - 16.0, la - 2.0, lo - 20.0, lo - 4.0)
        wv_se = _qmean(wv0, la - 16.0, la - 2.0, lo + 4.0, lo + 20.0)
        dwv_nw = _qmean(dwv6, la + 4.0, la + 22.0, lo - 22.0, lo - 4.0)

        out["sat_wv_nw_mean"][i] = wv_nw
        out["sat_wv_ne_mean"][i] = wv_ne
        out["sat_wv_sw_mean"][i] = wv_sw
        out["sat_wv_se_mean"][i] = wv_se
        if math.isfinite(wv_ne) and math.isfinite(wv_nw):
            out["sat_wv_grad_ew"][i] = wv_ne - wv_nw
        if math.isfinite(wv_nw) and math.isfinite(wv_ne) and math.isfinite(wv_sw) and math.isfinite(wv_se):
            out["sat_wv_grad_ns"][i] = 0.5 * (wv_nw + wv_ne) - 0.5 * (wv_sw + wv_se)
        out["sat_dwv_nw_6h"][i] = dwv_nw

    return pd.DataFrame(out)


def normalize_extended_atcf_operational(atcf_ext_paths: list[Path]) -> pd.DataFrame:
    """Load and normalize extended ATCF dynamical models (NEVER OFCL or HCCA as features)."""
    parts = [pd.read_parquet(p) for p in atcf_ext_paths]
    ext = pd.concat(parts, ignore_index=True)
    ext["t0_utc"] = pd.to_datetime(ext["t0_utc"], utc=True)

    ext_uk = ext[ext["tech"].isin(["EGRI", "UKMI"])].copy()
    ext_uk["prio"] = np.where(ext_uk["tech"] == "EGRI", 0, 1)
    ext_uk = ext_uk.sort_values("prio").drop_duplicates(["storm_id", "t0_utc", "tau_h"])
    ext_uk["tech"] = "UKMI_EGRI"

    ext_deep = ext[ext["tech"].isin(["TABD", "BAMD"])].copy()
    ext_deep["prio"] = np.where(ext_deep["tech"] == "TABD", 0, 1)
    ext_deep = ext_deep.sort_values("prio").drop_duplicates(["storm_id", "t0_utc", "tau_h"])
    ext_deep["tech"] = "DEEP_BAM"

    ext_shal = ext[ext["tech"].isin(["TABS", "BAMS"])].copy()
    ext_shal["prio"] = np.where(ext_shal["tech"] == "TABS", 0, 1)
    ext_shal = ext_shal.sort_values("prio").drop_duplicates(["storm_id", "t0_utc", "tau_h"])
    ext_shal["tech"] = "SHAL_BAM"

    keep_direct = ["TVCN", "AVNI", "HWFI", "AEMN", "CMCI", "EMXI", "NVGI", "GFSO", "CLP5"]
    out = pd.concat(
        [
            ext[ext["tech"].isin(keep_direct)],
            ext_uk.drop(columns=["prio"]),
            ext_deep.drop(columns=["prio"]),
            ext_shal.drop(columns=["prio"]),
        ],
        ignore_index=True,
    )
    return out.drop_duplicates(["storm_id", "t0_utc", "tech", "tau_h"]).reset_index(drop=True)


def join_operational_atcf_and_gefs(
    df: pd.DataFrame,
    ext_all: pd.DataFrame,
    gefs: pd.DataFrame,
    coast: AtlanticCoastGeometry,
) -> dict[int, pd.DataFrame]:
    """For each lead tau, build dynamical model offsets from TVCN anchored on CARQ(lat0, lon0)."""
    keys = df[["storm_id", "t0_utc", "carq_lat0", "carq_lon0"]].copy()
    per_lead: dict[int, pd.DataFrame] = {}

    for tau in LEADS_H:
        sub = ext_all[ext_all["tau_h"] == tau]
        piv_lat = sub.pivot_table(index=["storm_id", "t0_utc"], columns="tech", values="fcst_lat", aggfunc="first")
        piv_lon = sub.pivot_table(index=["storm_id", "t0_utc"], columns="tech", values="fcst_lon", aggfunc="first")

        m = keys.merge(piv_lat.add_suffix("_lat"), on=["storm_id", "t0_utc"], how="left")
        m = m.merge(piv_lon.add_suffix("_lon"), on=["storm_id", "t0_utc"], how="left")

        g_sub = gefs[gefs["tau_h"] == tau][
            ["storm_id", "t0_utc", "gefs_n", "gefs_lat", "gefs_lon", "gefs_spread_km", "gefs_std_x_km", "gefs_std_y_km", "gefs_cov_xy_km2"]
        ]
        m = m.merge(g_sub, on=["storm_id", "t0_utc"], how="left")

        # Anchor = TVCN (fallback to AEMN/AVNI only if TVCN absent)
        tv_lat = m["TVCN_lat"].to_numpy(dtype=np.float64) if "TVCN_lat" in m else np.full(len(m), np.nan)
        tv_lon = m["TVCN_lon"].to_numpy(dtype=np.float64) if "TVCN_lon" in m else np.full(len(m), np.nan)
        has_tvcn = np.isfinite(tv_lat) & np.isfinite(tv_lon)
        for fb in ("AEMN", "AVNI"):
            if f"{fb}_lat" in m:
                fb_lat = m[f"{fb}_lat"].to_numpy(dtype=np.float64)
                fb_lon = m[f"{fb}_lon"].to_numpy(dtype=np.float64)
                use = (~np.isfinite(tv_lat)) & np.isfinite(fb_lat) & np.isfinite(fb_lon)
                tv_lat = np.where(use, fb_lat, tv_lat)
                tv_lon = np.where(use, fb_lon, tv_lon)

        lat0 = m["carq_lat0"].to_numpy(dtype=np.float64)
        lon0 = m["carq_lon0"].to_numpy(dtype=np.float64)

        cos_mid = np.clip(np.cos(np.deg2rad(0.5 * (lat0 + np.where(np.isfinite(tv_lat), tv_lat, lat0)))), 0.2, 1.0)
        dx_tv = (tv_lon - lon0) * 111.132 * cos_mid
        dy_tv = (tv_lat - lat0) * 111.132
        dist_tv = np.hypot(dx_tv, dy_tv)
        ux = np.where(dist_tv > 1.0, dx_tv / np.maximum(dist_tv, 1e-6), 1.0)
        uy = np.where(dist_tv > 1.0, dy_tv / np.maximum(dist_tv, 1e-6), 0.0)

        out = pd.DataFrame(index=df.index)
        out["anc_lat"] = tv_lat.astype(np.float64)
        out["anc_lon"] = tv_lon.astype(np.float64)
        out["has_tvcn"] = has_tvcn.astype(np.float32)
        out["tvcn_ux"] = ux.astype(np.float32)
        out["tvcn_uy"] = uy.astype(np.float32)
        out["tvcn_dist_km"] = np.where(np.isfinite(dist_tv), dist_tv, np.nan).astype(np.float32)

        # Coastal distances of anchor forecast point
        d_atl = np.full(len(m), np.nan, dtype=np.float32)
        d_us = np.full(len(m), np.nan, dtype=np.float32)
        for i in range(len(m)):
            if np.isfinite(tv_lat[i]) and np.isfinite(tv_lon[i]):
                d_atl[i] = point_coast_dist_km(coast, float(tv_lat[i]), float(tv_lon[i]), us_only=False)
                d_us[i] = point_coast_dist_km(coast, float(tv_lat[i]), float(tv_lon[i]), us_only=True)
        out["anc_dist_atl_km"] = d_atl
        out["anc_dist_us_km"] = d_us

        cos_tv = np.clip(np.cos(np.deg2rad(np.where(np.isfinite(tv_lat), tv_lat, lat0))), 0.2, 1.0)

        along_stack = []
        cross_stack = []
        for dm in DYN_MODELS:
            la = m[f"{dm}_lat"].to_numpy(dtype=np.float64) if f"{dm}_lat" in m else np.full(len(m), np.nan)
            lo = m[f"{dm}_lon"].to_numpy(dtype=np.float64) if f"{dm}_lon" in m else np.full(len(m), np.nan)
            ok = np.isfinite(la) & np.isfinite(lo) & np.isfinite(tv_lat) & np.isfinite(tv_lon)
            ex = (lo - tv_lon) * 111.132 * cos_tv
            ey = (la - tv_lat) * 111.132
            oa = np.where(ok, np.clip(ex * ux + ey * uy, -1500.0, 1500.0), np.nan)
            oc = np.where(ok, np.clip(-ex * uy + ey * ux, -1500.0, 1500.0), np.nan)
            out[f"off_{dm}_along_km"] = oa.astype(np.float32)
            out[f"off_{dm}_cross_km"] = oc.astype(np.float32)
            out[f"has_{dm}"] = ok.astype(np.float32)
            along_stack.append(oa)
            cross_stack.append(oc)

        A = np.vstack(along_stack)
        C = np.vstack(cross_stack)
        n_avail = np.sum(np.isfinite(A), axis=0)
        out["n_dyn_avail"] = n_avail.astype(np.float32)
        with np.errstate(all="ignore"):
            out["dyn_along_mean_km"] = np.where(n_avail >= 1, np.nanmean(A, axis=0), 0.0).astype(np.float32)
            out["dyn_cross_mean_km"] = np.where(n_avail >= 1, np.nanmean(C, axis=0), 0.0).astype(np.float32)
            out["dyn_along_std_km"] = np.where(n_avail >= 2, np.nanstd(A, axis=0, ddof=1), np.nan).astype(np.float32)
            out["dyn_cross_std_km"] = np.where(n_avail >= 2, np.nanstd(C, axis=0, ddof=1), np.nan).astype(np.float32)
            out["dyn_total_spread_km"] = np.hypot(out["dyn_along_std_km"], out["dyn_cross_std_km"]).astype(np.float32)

        # CLP5 & GFSO spread vs anchor
        for ref_m in ("CLP5", "GFSO"):
            rl = m[f"{ref_m}_lat"].to_numpy(dtype=np.float64) if f"{ref_m}_lat" in m else np.full(len(m), np.nan)
            rlo = m[f"{ref_m}_lon"].to_numpy(dtype=np.float64) if f"{ref_m}_lon" in m else np.full(len(m), np.nan)
            ok = np.isfinite(rl) & np.isfinite(rlo) & np.isfinite(tv_lat) & np.isfinite(tv_lon)
            d = np.full(len(m), np.nan, dtype=np.float32)
            if ok.any():
                d[ok] = haversine_km(rl[ok], rlo[ok], tv_lat[ok], tv_lon[ok]).astype(np.float32)
            out[f"spread_{ref_m.lower()}_anc_km"] = d

        # BAM deep vs shallow vertical steering divergence
        dla = m["DEEP_BAM_lat"].to_numpy(dtype=np.float64) if "DEEP_BAM_lat" in m else np.full(len(m), np.nan)
        dlo = m["DEEP_BAM_lon"].to_numpy(dtype=np.float64) if "DEEP_BAM_lon" in m else np.full(len(m), np.nan)
        sla = m["SHAL_BAM_lat"].to_numpy(dtype=np.float64) if "SHAL_BAM_lat" in m else np.full(len(m), np.nan)
        slo = m["SHAL_BAM_lon"].to_numpy(dtype=np.float64) if "SHAL_BAM_lon" in m else np.full(len(m), np.nan)
        ok_bam = np.isfinite(dla) & np.isfinite(dlo) & np.isfinite(sla) & np.isfinite(slo)
        bam_div = np.full(len(m), np.nan, dtype=np.float32)
        if ok_bam.any():
            bam_div[ok_bam] = haversine_km(dla[ok_bam], dlo[ok_bam], sla[ok_bam], slo[ok_bam]).astype(np.float32)
        out["bam_deep_shal_div_km"] = bam_div

        # GEFS 20-member directional spread projected onto (ux, uy)
        gl = m["gefs_lat"].to_numpy(dtype=np.float64)
        glo = m["gefs_lon"].to_numpy(dtype=np.float64)
        ok_g = np.isfinite(gl) & np.isfinite(glo) & np.isfinite(tv_lat) & np.isfinite(tv_lon)
        gex = (glo - tv_lon) * 111.132 * cos_tv
        gey = (gl - tv_lat) * 111.132
        out["has_gefs"] = ok_g.astype(np.float32)
        out["gefs_along_off_km"] = np.where(ok_g, np.clip(gex * ux + gey * uy, -1500.0, 1500.0), np.nan).astype(np.float32)
        out["gefs_cross_off_km"] = np.where(ok_g, np.clip(-gex * uy + gey * ux, -1500.0, 1500.0), np.nan).astype(np.float32)
        out["gefs_spread_km"] = m["gefs_spread_km"].to_numpy(dtype=np.float32)

        sx = m["gefs_std_x_km"].to_numpy(dtype=np.float64)
        sy = m["gefs_std_y_km"].to_numpy(dtype=np.float64)
        cxy = m["gefs_cov_xy_km2"].to_numpy(dtype=np.float64)
        var_a = np.maximum(0.0, (ux ** 2) * (sx ** 2) + (uy ** 2) * (sy ** 2) + 2.0 * ux * uy * cxy)
        var_c = np.maximum(0.0, (uy ** 2) * (sx ** 2) + (ux ** 2) * (sy ** 2) - 2.0 * ux * uy * cxy)
        out["gefs_std_along_km"] = np.where(np.isfinite(sx) & np.isfinite(sy), np.sqrt(var_a), np.nan).astype(np.float32)
        out["gefs_std_cross_km"] = np.where(np.isfinite(sx) & np.isfinite(sy), np.sqrt(var_c), np.nan).astype(np.float32)

        per_lead[tau] = out
    return per_lead


def compute_carq_verified_f2_features(
    df: pd.DataFrame,
    ext_split: dict[int, pd.DataFrame],
    nhc_r: np.ndarray,
    ext_all: pd.DataFrame,
) -> dict[int, pd.DataFrame]:
    """Compute strictly CARQ-verified F2 recent 12h/24h storm-specific model accuracy (ZERO HURDAT2!).

    At cycle (storm_id, t0_utc), verifies forecasts issued at t0-12h (tau=12) and t0-24h (tau=24)
    STRICTLY against real-time CARQ(storm_id, t0_utc).
    """
    n = len(df)
    sids = df["storm_id"].to_numpy()
    t0s = pd.to_datetime(df["t0_utc"], utc=True)
    carq_lat0 = df["carq_lat0"].to_numpy(dtype=np.float64)
    carq_lon0 = df["carq_lon0"].to_numpy(dtype=np.float64)

    # Index past forecasts by (storm_id, t0_issue, tech, tau_h) -> (lat, lon)
    sub_ver = ext_all[ext_all["tau_h"].isin([12, 24]) & ext_all["tech"].isin(["TVCN", *DYN_MODELS])]
    fcst_lut: dict[tuple[str, pd.Timestamp, str, int], tuple[float, float]] = {}
    for row in sub_ver.itertuples(index=False):
        fcst_lut[(str(row.storm_id), pd.Timestamp(row.t0_utc), str(row.tech), int(row.tau_h))] = (
            float(row.fcst_lat),
            float(row.fcst_lon),
        )

    # Compute CARQ-verified 12h/24h errors for TVCN and each DYN_MODEL at each row i
    tvcn_err12_x = np.full(n, np.nan)
    tvcn_err12_y = np.full(n, np.nan)
    tvcn_err12_km = np.full(n, np.nan)
    tvcn_err24_x = np.full(n, np.nan)
    tvcn_err24_y = np.full(n, np.nan)
    tvcn_err24_km = np.full(n, np.nan)

    dyn_err = {dm: np.full(n, np.nan) for dm in DYN_MODELS}

    for i in range(n):
        sid = str(sids[i])
        t0 = pd.Timestamp(t0s.iloc[i])
        clat, clon = float(carq_lat0[i]), float(carq_lon0[i])
        if not (math.isfinite(clat) and math.isfinite(clon)):
            continue
        cos_c = max(math.cos(math.radians(clat)), 0.2)

        # TVCN verified at t0 against CARQ(t0)
        p12 = fcst_lut.get((sid, t0 - pd.Timedelta(hours=12), "TVCN", 12))
        if p12 is not None:
            ex = (clat * 0.0) + (clon - p12[1]) * 111.132 * cos_c
            ey = (clat - p12[0]) * 111.132
            tvcn_err12_x[i] = ex
            tvcn_err12_y[i] = ey
            tvcn_err12_km[i] = math.hypot(ex, ey)

        p24 = fcst_lut.get((sid, t0 - pd.Timedelta(hours=24), "TVCN", 24))
        if p24 is not None:
            ex = (clon - p24[1]) * 111.132 * cos_c
            ey = (clat - p24[0]) * 111.132
            tvcn_err24_x[i] = ex
            tvcn_err24_y[i] = ey
            tvcn_err24_km[i] = math.hypot(ex, ey)

        # Individual dynamical models verified at t0 against CARQ(t0)
        for dm in DYN_MODELS:
            errs = []
            for lag in (12, 24):
                pm = fcst_lut.get((sid, t0 - pd.Timedelta(hours=lag), dm, lag))
                if pm is not None:
                    d_km = float(haversine_km(clat, clon, pm[0], pm[1]))
                    # Normalize 12h and 24h to comparable 24h-equivalent scale (12h * 1.6)
                    errs.append(d_km * (1.6 if lag == 12 else 1.0))
            if errs:
                dyn_err[dm][i] = float(np.mean(errs))

    per_lead: dict[int, pd.DataFrame] = {}
    for k, tau in enumerate(LEADS_H):
        ext_tau = ext_split[tau]
        ux = ext_tau["tvcn_ux"].to_numpy(dtype=np.float64)
        uy = ext_tau["tvcn_uy"].to_numpy(dtype=np.float64)
        r_ref = np.maximum(nhc_r[:, 0], 30.0)  # Normalize recent 12h/24h errors by 24h NHC cone radius

        out = pd.DataFrame(index=df.index)
        out["tvcn_verif_bias_along_12h_km"] = np.clip(tvcn_err12_x * ux + tvcn_err12_y * uy, -500.0, 500.0).astype(np.float32)
        out["tvcn_verif_bias_cross_12h_km"] = np.clip(-tvcn_err12_x * uy + tvcn_err12_y * ux, -500.0, 500.0).astype(np.float32)
        out["tvcn_verif_bias_along_24h_km"] = np.clip(tvcn_err24_x * ux + tvcn_err24_y * uy, -600.0, 600.0).astype(np.float32)
        out["tvcn_verif_bias_cross_24h_km"] = np.clip(-tvcn_err24_x * uy + tvcn_err24_y * ux, -600.0, 600.0).astype(np.float32)

        # Skill-weighted consensus offset and best-recent-model offset
        skill_a = np.full(n, np.nan, dtype=np.float64)
        skill_c = np.full(n, np.nan, dtype=np.float64)
        best_a = np.full(n, np.nan, dtype=np.float64)
        best_c = np.full(n, np.nan, dtype=np.float64)
        err_mean = np.full(n, np.nan, dtype=np.float64)
        err_min = np.full(n, np.nan, dtype=np.float64)
        skill_spread = np.full(n, np.nan, dtype=np.float64)

        oa_map = {dm: ext_tau[f"off_{dm}_along_km"].to_numpy(dtype=np.float64) for dm in DYN_MODELS}
        oc_map = {dm: ext_tau[f"off_{dm}_cross_km"].to_numpy(dtype=np.float64) for dm in DYN_MODELS}

        for i in range(n):
            ws, as_, cs_, es = [], [], [], []
            for dm in DYN_MODELS:
                e = dyn_err[dm][i]
                oa = oa_map[dm][i]
                oc = oc_map[dm][i]
                if math.isfinite(e) and math.isfinite(oa) and math.isfinite(oc):
                    # Inverse-squared-error skill weight with smooth floor (35 km)
                    w = 1.0 / ((max(e, 35.0) / 100.0) ** 2)
                    ws.append(w)
                    as_.append(oa)
                    cs_.append(oc)
                    es.append(e)
            if len(ws) >= 2:
                ws_arr = np.array(ws)
                ws_arr /= ws_arr.sum()
                a_arr = np.array(as_)
                c_arr = np.array(cs_)
                e_arr = np.array(es)
                skill_a[i] = float(np.sum(ws_arr * a_arr))
                skill_c[i] = float(np.sum(ws_arr * c_arr))
                bi = int(np.argmin(e_arr))
                best_a[i] = float(a_arr[bi])
                best_c[i] = float(c_arr[bi])
                err_mean[i] = float(np.mean(e_arr))
                err_min[i] = float(np.min(e_arr))
                var_s = float(np.sum(ws_arr * ((a_arr - skill_a[i]) ** 2 + (c_arr - skill_c[i]) ** 2)))
                skill_spread[i] = math.sqrt(max(var_s, 0.0))

        out["skill_cons_along_km"] = np.clip(skill_a, -1000.0, 1000.0).astype(np.float32)
        out["skill_cons_cross_km"] = np.clip(skill_c, -1000.0, 1000.0).astype(np.float32)
        out["best_model_along_km"] = np.clip(best_a, -1000.0, 1000.0).astype(np.float32)
        out["best_model_cross_km"] = np.clip(best_c, -1000.0, 1000.0).astype(np.float32)

        out["tvcn_verif_err_12h_rel"] = (tvcn_err12_km / r_ref).astype(np.float32)
        out["tvcn_verif_err_24h_rel"] = (tvcn_err24_km / r_ref).astype(np.float32)
        out["recent_dyn_err_mean_rel"] = (err_mean / r_ref).astype(np.float32)
        out["recent_dyn_err_min_rel"] = (err_min / r_ref).astype(np.float32)
        out["recent_skill_spread_rel"] = (skill_spread / np.maximum(nhc_r[:, k], 30.0)).astype(np.float32)

        per_lead[tau] = out
    return per_lead


def build_v4_lead_features(
    bundle: dict,
    split_key: str,
    tau: int,
    include_satellite: bool = True,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Build (X_all, regime_cols, track_cols, unc_cols) for v4-Live at lead tau.

    100% operationally causal: ZERO ERA5, ZERO OISST, ZERO HURDAT2 inputs, ZERO OFCL/HCCA.
    """
    k = LEADS_H.index(tau)
    df = bundle[f"df_{split_key}"]
    ext_tau = bundle[f"ext_{split_key}"][tau]
    f2_tau = bundle[f"f2_{split_key}"][tau]
    sat = bundle[f"sat_{split_key}"]
    nhc_r = bundle[f"nhc_r_{split_key}"][:, k]
    r_safe = np.maximum(nhc_r, 30.0)

    X = pd.DataFrame(index=df.index)
    # 1. Operational CARQ storm state
    for c in CARQ_STATE_COLS:
        X[c] = df[c].to_numpy(dtype=np.float32)

    # 2. ATCF dynamical offsets & spreads (anchored on CARQ -> TVCN)
    X["tvcn_ux"] = ext_tau["tvcn_ux"].to_numpy(dtype=np.float32)
    X["tvcn_uy"] = ext_tau["tvcn_uy"].to_numpy(dtype=np.float32)
    X["tvcn_dist_km"] = ext_tau["tvcn_dist_km"].to_numpy(dtype=np.float32)
    X["anc_dist_atl_km"] = ext_tau["anc_dist_atl_km"].to_numpy(dtype=np.float32)
    X["anc_dist_us_km"] = ext_tau["anc_dist_us_km"].to_numpy(dtype=np.float32)
    X["nhc_cone_r_km"] = nhc_r.astype(np.float32)

    for dm in DYN_MODELS:
        X[f"off_{dm}_along_km"] = ext_tau[f"off_{dm}_along_km"].to_numpy(dtype=np.float32)
        X[f"off_{dm}_cross_km"] = ext_tau[f"off_{dm}_cross_km"].to_numpy(dtype=np.float32)
        X[f"has_{dm}"] = ext_tau[f"has_{dm}"].to_numpy(dtype=np.float32)

    X["n_dyn_avail"] = ext_tau["n_dyn_avail"].to_numpy(dtype=np.float32)
    X["dyn_along_mean_km"] = ext_tau["dyn_along_mean_km"].to_numpy(dtype=np.float32)
    X["dyn_cross_mean_km"] = ext_tau["dyn_cross_mean_km"].to_numpy(dtype=np.float32)
    X["dyn_along_std_km"] = ext_tau["dyn_along_std_km"].to_numpy(dtype=np.float32)
    X["dyn_cross_std_km"] = ext_tau["dyn_cross_std_km"].to_numpy(dtype=np.float32)
    X["dyn_total_spread_km"] = ext_tau["dyn_total_spread_km"].to_numpy(dtype=np.float32)
    X["dyn_along_std_rel"] = (ext_tau["dyn_along_std_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)
    X["dyn_cross_std_rel"] = (ext_tau["dyn_cross_std_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)
    X["dyn_total_spread_rel"] = (ext_tau["dyn_total_spread_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)

    X["spread_clp5_anc_rel"] = (ext_tau["spread_clp5_anc_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)
    X["spread_gfso_anc_rel"] = (ext_tau["spread_gfso_anc_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)
    X["bam_deep_shal_div_rel"] = (ext_tau["bam_deep_shal_div_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)

    X["has_gefs"] = ext_tau["has_gefs"].to_numpy(dtype=np.float32)
    X["gefs_along_off_km"] = ext_tau["gefs_along_off_km"].to_numpy(dtype=np.float32)
    X["gefs_cross_off_km"] = ext_tau["gefs_cross_off_km"].to_numpy(dtype=np.float32)
    X["gefs_spread_rel"] = (ext_tau["gefs_spread_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)
    X["gefs_std_along_rel"] = (ext_tau["gefs_std_along_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)
    X["gefs_std_cross_rel"] = (ext_tau["gefs_std_cross_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)

    # 3. CARQ-verified F2 storm-specific recent model accuracy
    for c in F2_CARQ_TRACK_COLS + F2_CARQ_UNC_COLS:
        X[c] = f2_tau[c].to_numpy(dtype=np.float32)

    # 4. Optional causal satellite-only features (GridSat-B1 IR & WV, GOES-ABI compatible)
    if include_satellite:
        for c in SAT_ONLY_COLS:
            X[c] = sat[c].to_numpy(dtype=np.float32)

    # Regime-consensus linear feature subset (M2)
    regime_cols = [
        *[f"off_{dm}_along_km" for dm in DYN_MODELS],
        *[f"off_{dm}_cross_km" for dm in DYN_MODELS],
        "dyn_along_mean_km",
        "dyn_cross_mean_km",
        "gefs_along_off_km",
        "gefs_cross_off_km",
        *F2_CARQ_TRACK_COLS,
        "carq_lat0",
        "carq_lon0",
        "carq_wind0_kt",
        "carq_vx_6h_kmh",
        "carq_vy_6h_kmh",
        "carq_speed_6h_kmh",
        "carq_turn_rate_6h",
        "tvcn_ux",
        "tvcn_uy",
        "doy_sin",
        "doy_cos",
    ]
    if include_satellite:
        regime_cols += ["sat_wv_grad_ew", "sat_wv_grad_ns", "sat_ir_core_mean", "sat_irwvp_missing_frac"]

    # Track GBDT feature subset (M3)
    track_cols = list(X.columns)

    # Uncertainty feature subset (for relative along/cross & circle scale prediction)
    unc_cols = [
        "carq_lat0",
        "carq_lon0",
        "carq_wind0_kt",
        "carq_mslp0_mb",
        "carq_speed_6h_kmh",
        "carq_accel_6h_kmh",
        "carq_heading_sin",
        "carq_heading_cos",
        "carq_turn_rate_6h",
        "carq_d_wind_12h",
        "carq_dist_atl_km",
        "carq_dist_us_km",
        "tvcn_ux",
        "tvcn_uy",
        "tvcn_dist_km",
        "n_dyn_avail",
        "dyn_along_std_rel",
        "dyn_cross_std_rel",
        "dyn_total_spread_rel",
        "spread_clp5_anc_rel",
        "spread_gfso_anc_rel",
        "bam_deep_shal_div_rel",
        "has_gefs",
        "gefs_spread_rel",
        "gefs_std_along_rel",
        "gefs_std_cross_rel",
        *F2_CARQ_UNC_COLS,
        "doy_sin",
        "doy_cos",
    ]
    if include_satellite:
        unc_cols += list(SAT_ONLY_COLS)

    assert_operational_feature_names(track_cols)
    assert_operational_feature_names(regime_cols)
    assert_operational_feature_names(unc_cols)
    return X, regime_cols, track_cols, unc_cols


def load_v4_live_bundle(
    proc_dir: str | Path = "/workspace/hurricast/processed",
    include_test: bool = True,
) -> dict:
    """Load 100% operationally causal CARQ + ATCF + GEFS + Satellite-only bundle for Train/Val/(Test).

    HURDAT2 columns are kept ONLY for post-season verification targets (lat_24h..120h, y_lf_*, y_us_lf_*).
    Every single input feature is strictly operational (CARQ + live ATCF/GEFS + causal satellite).
    """
    proc_dir = Path(proc_dir)
    coast = default_coast_geometry()

    h = pd.read_parquet(proc_dir / "hurdat2_samples.parquet")
    h["t0_utc"] = pd.to_datetime(h["t0_utc"], utc=True)
    h = h[(h["year"] >= 2008) & (h["year"] <= (2025 if include_test else 2020)) & (h["is_tropical_subtropical"])].copy()

    carq = pd.read_parquet(proc_dir / "carq_operational_2001_2025.parquet")
    carq["t0_utc"] = pd.to_datetime(carq["t0_utc"], utc=True)
    carq = compute_carq_storm_state(carq, coast)

    # Inner-join on (storm_id, t0_utc): operational model only issues forecasts when real-time CARQ exists
    merged = h.merge(
        carq[["storm_id", "t0_utc", *CARQ_STATE_COLS]],
        on=["storm_id", "t0_utc"],
        how="inner",
    ).sort_values(["year", "storm_id", "t0_utc"]).reset_index(drop=True)

    # Also join OFCL/TVCN verification reference tracks (ONLY for benchmark evaluation, NEVER as input!)
    atcf_all, cone_radii = join_atcf_operational_features(
        merged,
        atcf_path=proc_dir / "atcf_forecasts_2001_2025_combined.parquet",
        coast=coast,
    )

    ext_paths = [proc_dir / "atcf_extended_2001_2020.parquet"]
    gefs_parts = [pd.read_parquet(proc_dir / "gefs_spread_2001_2020.parquet")]
    if include_test:
        ext_paths.append(proc_dir / "atcf_extended_2021_2025.parquet")
        gefs_parts.append(pd.read_parquet(proc_dir / "gefs_spread_2021_2025.parquet"))
    ext_all = normalize_extended_atcf_operational(ext_paths)
    gefs_all = pd.concat(gefs_parts, ignore_index=True)
    gefs_all["t0_utc"] = pd.to_datetime(gefs_all["t0_utc"], utc=True)

    bundle: dict = {"coast": coast, "cone_radii": cone_radii}

    split_specs = [("tr", 2008, 2016), ("va", 2017, 2020)]
    if include_test:
        split_specs.append(("te", 2021, 2025))

    for sk, ylo, yhi in split_specs:
        mask = (merged["year"] >= ylo) & (merged["year"] <= yhi)
        df_s = merged.loc[mask].reset_index(drop=True)
        atcf_s = atcf_all.loc[mask].reset_index(drop=True)

        nhc_r_s = np.zeros((len(df_s), len(LEADS_H)), dtype=np.float64)
        for k, tau in enumerate(LEADS_H):
            nhc_r_s[:, k] = [cone_radii[int(y)][tau] for y in df_s["year"]]

        ext_s = join_operational_atcf_and_gefs(df_s, ext_all, gefs_all, coast)
        f2_s = compute_carq_verified_f2_features(df_s, ext_s, nhc_r_s, ext_all)

        store_s = YearlyImageryStore(
            proc_dir / "imagery_v1",
            years=list(range(ylo, yhi + 1)),
            allow_sealed_test=(sk == "te"),
        )
        sat_s = extract_satellite_only_features(df_s, store_s)

        bundle[f"df_{sk}"] = df_s
        bundle[f"atcf_{sk}"] = atcf_s
        bundle[f"ext_{sk}"] = ext_s
        bundle[f"f2_{sk}"] = f2_s
        bundle[f"sat_{sk}"] = sat_s
        bundle[f"nhc_r_{sk}"] = nhc_r_s

    return bundle
