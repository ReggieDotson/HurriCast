"""Phase 4c lean, physically grounded v3 feature engineering (strictly 2008-2020; Sealed Test locked).

Adds 3 compact, strictly causal feature families on top of Frozen v2 (Phase 4b):
  F1 (Trend & Wobble): 6h/12h run-to-run TVCN shifts (same-valid-time & same-lead), wobble consistency,
                       and 12h inter-model / GEFS spread convergence rate.
  F2 (Recent Skill):   Strictly causal 12h & 24h prior verified model accuracy against observed (lat0, lon0)
                       at t0_utc, TVCN recent bias, and recent-skill-weighted dynamical consensus offsets.
  F3 (Depth x Steer):  Storm intensity/depth x directional (DEEP_BAM - SHAL_BAM) steering & ERA5 shear
                       interactions, plus 12h synoptic trough approach rates from cached GridSat/ERA5 imagery.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hurricast.data.geo import haversine_km
from hurricast.models.features import (
    LEADS_H,
    YearlyImageryStore,
    compute_causal_storm_state,
    default_coast_geometry,
    extract_synoptic_physics_features,
    load_dev_samples,
)
from hurricast.models.phase4b_features import (
    DYN_MODELS,
    build_lead_features as build_v2_lead_features,
    load_phase4b_bundle,
)

# Exact column lists per feature family (used for clean ablation & pruning)
F1_TREND_COLS = (
    "trend_svt_along_6h_km",
    "trend_svt_cross_6h_km",
    "trend_svt_along_12h_km",
    "trend_svt_cross_12h_km",
    "trend_sl_along_12h_km",
    "trend_sl_cross_12h_km",
    "wobble_mag_rel",
    "wobble_consistency",
    "wobble_flip_rel",
    "d_dyn_spread_12h_rel",
    "d_gefs_spread_12h_rel",
)

F2_SKILL_COLS = (
    "tvcn_verif_err_12h_rel",
    "tvcn_verif_err_24h_rel",
    "tvcn_verif_bias_along_12h_km",
    "tvcn_verif_bias_cross_12h_km",
    "tvcn_verif_bias_along_24h_km",
    "tvcn_verif_bias_cross_24h_km",
    "skill_cons_along_km",
    "skill_cons_cross_km",
    "best_model_along_km",
    "best_model_cross_km",
    "recent_dyn_err_mean_rel",
    "recent_dyn_err_min_rel",
    "recent_skill_spread_rel",
)

F3_DEPTH_TROUGH_COLS = (
    "bam_ds_along_km",
    "bam_ds_cross_km",
    "depth_x_bam_along_km",
    "depth_x_bam_cross_km",
    "depth_x_bam_rel",
    "depth_x_shear",
    "dsyn_wv_nw_12h",
    "dsyn_z_grad_ns_12h",
    "dsyn_z_grad_ew_12h",
    "dsyn_p_grad_ns_12h",
)

# Strictly causal signed-offset features suitable for regime consensus (track) vs uncertainty/landfall
F1_TRACK_COLS = (
    "trend_svt_along_6h_km",
    "trend_svt_cross_6h_km",
    "trend_svt_along_12h_km",
    "trend_svt_cross_12h_km",
    "trend_sl_along_12h_km",
    "trend_sl_cross_12h_km",
)
F1_UNC_COLS = (
    "wobble_mag_rel",
    "wobble_consistency",
    "wobble_flip_rel",
    "d_dyn_spread_12h_rel",
    "d_gefs_spread_12h_rel",
)
F2_TRACK_COLS = (
    "tvcn_verif_bias_along_12h_km",
    "tvcn_verif_bias_cross_12h_km",
    "tvcn_verif_bias_along_24h_km",
    "tvcn_verif_bias_cross_24h_km",
    "skill_cons_along_km",
    "skill_cons_cross_km",
    "best_model_along_km",
    "best_model_cross_km",
)
F2_UNC_COLS = (
    "tvcn_verif_err_12h_rel",
    "tvcn_verif_err_24h_rel",
    "recent_dyn_err_mean_rel",
    "recent_dyn_err_min_rel",
    "recent_skill_spread_rel",
)
F3_TRACK_COLS = (
    "bam_ds_along_km",
    "bam_ds_cross_km",
    "depth_x_bam_along_km",
    "depth_x_bam_cross_km",
    "dsyn_wv_nw_12h",
    "dsyn_z_grad_ns_12h",
    "dsyn_z_grad_ew_12h",
    "dsyn_p_grad_ns_12h",
)
F3_UNC_COLS = (
    "depth_x_bam_rel",
    "depth_x_shear",
    "dsyn_wv_nw_12h",
    "dsyn_z_grad_ns_12h",
    "dsyn_z_grad_ew_12h",
    "dsyn_p_grad_ns_12h",
)


def _normalize_extended_atcf(
    atcf_ext_path: str | Path = "/workspace/hurricast/processed/atcf_extended_2001_2020.parquet",
    allow_sealed_test: bool = False,
) -> pd.DataFrame:
    """Load and normalize extended ATCF table (strictly <= 2020), unifying UKMI/EGRI and DEEP/SHAL BAM."""
    ext = pd.read_parquet(atcf_ext_path)
    if not allow_sealed_test and int(ext["year"].max()) > 2020:
        raise ValueError("Anti-leakage guard: sealed test years (>2020) found in ATCF extended table!")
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

    keep_base = ext[ext["tech"].isin(["TVCN", "AVNI", "HWFI", "AEMN", "CMCI", "EMXI", "NVGI"])]
    return pd.concat(
        [keep_base, ext_uk.drop(columns=["prio"]), ext_deep.drop(columns=["prio"]), ext_shal.drop(columns=["prio"])],
        ignore_index=True,
    )


def _lookup_interp_tvcn(
    tvcn_piv_lat: pd.DataFrame,
    tvcn_piv_lon: pd.DataFrame,
    storm_ids: pd.Series,
    query_t0: pd.Series,
    tau_lo: int,
    tau_hi: int,
    w_hi: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal lookup & linear interpolation of TVCN at (storm_id, query_t0) between tau_lo and tau_hi."""
    idx = pd.MultiIndex.from_arrays([storm_ids.to_numpy(), pd.to_datetime(query_t0, utc=True).to_numpy()])
    if tau_lo == tau_hi or w_hi == 0.0:
        lat = tvcn_piv_lat[tau_lo].reindex(idx).to_numpy(dtype=np.float64)
        lon = tvcn_piv_lon[tau_lo].reindex(idx).to_numpy(dtype=np.float64)
        return lat, lon
    la1 = tvcn_piv_lat[tau_lo].reindex(idx).to_numpy(dtype=np.float64)
    lo1 = tvcn_piv_lon[tau_lo].reindex(idx).to_numpy(dtype=np.float64)
    la2 = tvcn_piv_lat[tau_hi].reindex(idx).to_numpy(dtype=np.float64)
    lo2 = tvcn_piv_lon[tau_hi].reindex(idx).to_numpy(dtype=np.float64)
    lat = (1.0 - w_hi) * la1 + w_hi * la2
    lon = (1.0 - w_hi) * lo1 + w_hi * lo2
    return lat, lon


def _project_diff_km(
    lat_a: np.ndarray,
    lon_a: np.ndarray,
    lat_b: np.ndarray,
    lon_b: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    clip_km: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project (a - b) in km onto heading (ux, uy) -> (along_km, cross_km, valid_mask)."""
    ok = np.isfinite(lat_a) & np.isfinite(lon_a) & np.isfinite(lat_b) & np.isfinite(lon_b)
    cos_mid = np.clip(np.cos(np.deg2rad(0.5 * (np.where(ok, lat_a, 25.0) + np.where(ok, lat_b, 25.0)))), 0.2, 1.0)
    dx = np.where(ok, (lon_a - lon_b) * 111.132 * cos_mid, 0.0)
    dy = np.where(ok, (lat_a - lat_b) * 111.132, 0.0)
    along = np.clip(dx * ux + dy * uy, -clip_km, clip_km)
    cross = np.clip(-dx * uy + dy * ux, -clip_km, clip_km)
    return along, cross, ok


def compute_v3_extra_features_for_split(
    df: pd.DataFrame,
    ext_per_lead: dict[int, pd.DataFrame],
    nhc_r: np.ndarray,
    ext_all: pd.DataFrame,
    gefs_df: pd.DataFrame,
    syn_all_lookup: pd.DataFrame,
    era5_split: pd.DataFrame,
    allow_sealed_test: bool = False,
) -> dict[int, pd.DataFrame]:
    """Compute all 3 strictly causal v3 feature families for a split (df_tr or df_va).

    Causality invariant:
      - Every lookup uses forecast issue time <= t0_utc (specifically t0, t0-6h, t0-12h, t0-24h).
      - Verified errors compare forecasts valid at t0_utc strictly against observed (lat0, lon0) at t0_utc.
      - Synoptic 12h tendencies compare imagery at t0_utc vs imagery at t0_utc - 12h.
    """
    # Guard against any sealed test rows
    if not allow_sealed_test and int(df["year"].max()) > 2020:
        raise ValueError("Anti-leakage guard: compute_v3_extra_features_for_split received year > 2020!")

    n = len(df)
    sids = df["storm_id"]
    t0 = pd.to_datetime(df["t0_utc"], utc=True)
    t0_m6 = t0 - pd.Timedelta(hours=6)
    t0_m12 = t0 - pd.Timedelta(hours=12)
    t0_m24 = t0 - pd.Timedelta(hours=24)
    lat0 = df["lat0"].to_numpy(dtype=np.float64)
    lon0 = df["lon0"].to_numpy(dtype=np.float64)
    wind0 = df["wind0_kt"].to_numpy(dtype=np.float64)
    depth_z = np.clip((np.nan_to_num(wind0, nan=45.0) - 50.0) / 40.0, -1.0, 2.0)

    # Pre-pivot TVCN by (storm_id, t0_utc) x tau_h for fast causal lookups
    tvcn_sub = ext_all[ext_all["tech"] == "TVCN"]
    tvcn_piv_lat = tvcn_sub.pivot_table(index=["storm_id", "t0_utc"], columns="tau_h", values="fcst_lat", aggfunc="first")
    tvcn_piv_lon = tvcn_sub.pivot_table(index=["storm_id", "t0_utc"], columns="tau_h", values="fcst_lon", aggfunc="first")

    # Pre-compute dynamical spread at (storm_id, t0_utc, tau_h) for 12h convergence rate
    dyn_sub = ext_all[ext_all["tech"].isin(DYN_MODELS)]
    tv_ref = tvcn_sub[["storm_id", "t0_utc", "tau_h", "fcst_lat", "fcst_lon"]].rename(
        columns={"fcst_lat": "tv_lat", "fcst_lon": "tv_lon"}
    )
    dyn_m = dyn_sub.merge(tv_ref, on=["storm_id", "t0_utc", "tau_h"], how="inner")
    dyn_m["dist_km"] = haversine_km(
        dyn_m["fcst_lat"].to_numpy(dtype=np.float64),
        dyn_m["fcst_lon"].to_numpy(dtype=np.float64),
        dyn_m["tv_lat"].to_numpy(dtype=np.float64),
        dyn_m["tv_lon"].to_numpy(dtype=np.float64),
    )
    dyn_spr_piv = dyn_m.pivot_table(index=["storm_id", "t0_utc"], columns="tau_h", values="dist_km", aggfunc="mean")
    gefs_piv = gefs_df.pivot_table(index=["storm_id", "t0_utc"], columns="tau_h", values="gefs_spread_km", aggfunc="first")

    # Pre-compute DEEP_BAM and SHAL_BAM pivots for directional steering vector
    deep_sub = ext_all[ext_all["tech"] == "DEEP_BAM"]
    shal_sub = ext_all[ext_all["tech"] == "SHAL_BAM"]
    deep_lat_piv = deep_sub.pivot_table(index=["storm_id", "t0_utc"], columns="tau_h", values="fcst_lat", aggfunc="first")
    deep_lon_piv = deep_sub.pivot_table(index=["storm_id", "t0_utc"], columns="tau_h", values="fcst_lon", aggfunc="first")
    shal_lat_piv = shal_sub.pivot_table(index=["storm_id", "t0_utc"], columns="tau_h", values="fcst_lat", aggfunc="first")
    shal_lon_piv = shal_sub.pivot_table(index=["storm_id", "t0_utc"], columns="tau_h", values="fcst_lon", aggfunc="first")

    # ---- Family 2 (lead-independent part): Strictly causal 12h & 24h verified error at t0_utc ----
    idx_m12 = pd.MultiIndex.from_arrays([sids.to_numpy(), t0_m12.to_numpy()])
    idx_m24 = pd.MultiIndex.from_arrays([sids.to_numpy(), t0_m24.to_numpy()])

    verif_err_12: dict[str, np.ndarray] = {}
    verif_err_24: dict[str, np.ndarray] = {}
    verif_recent: dict[str, np.ndarray] = {}
    tvcn_f12_lat = tvcn_f12_lon = tvcn_f24_lat = tvcn_f24_lon = None

    for tech in ("TVCN",) + DYN_MODELS:
        sub12 = ext_all[(ext_all["tech"] == tech) & (ext_all["tau_h"] == 12)].drop_duplicates(["storm_id", "t0_utc"])
        sub24 = ext_all[(ext_all["tech"] == tech) & (ext_all["tau_h"] == 24)].drop_duplicates(["storm_id", "t0_utc"])
        s12 = sub12.set_index(["storm_id", "t0_utc"])
        s24 = sub24.set_index(["storm_id", "t0_utc"])

        la12 = s12["fcst_lat"].reindex(idx_m12).to_numpy(dtype=np.float64)
        lo12 = s12["fcst_lon"].reindex(idx_m12).to_numpy(dtype=np.float64)
        la24 = s24["fcst_lat"].reindex(idx_m24).to_numpy(dtype=np.float64)
        lo24 = s24["fcst_lon"].reindex(idx_m24).to_numpy(dtype=np.float64)

        if tech == "TVCN":
            tvcn_f12_lat, tvcn_f12_lon = la12, lo12
            tvcn_f24_lat, tvcn_f24_lon = la24, lo24

        e12 = np.where(np.isfinite(la12) & np.isfinite(lo12), haversine_km(la12, lo12, lat0, lon0), np.nan)
        e24 = np.where(np.isfinite(la24) & np.isfinite(lo24), haversine_km(la24, lo24, lat0, lon0), np.nan)
        e12 = np.clip(e12, 0.0, 1200.0)
        e24 = np.clip(e24, 0.0, 1500.0)
        verif_err_12[tech] = e12
        verif_err_24[tech] = e24
        with np.errstate(all="ignore"):
            # Combined causal recent error (prioritizing 12h & 24h equally when both exist; scale 24h by 0.6 to match 12h scale)
            e24_scaled = e24 * 0.6
            comb = np.nanmean(np.vstack([e12, e24_scaled]), axis=0)
        verif_recent[tech] = comb

    # Stack dynamical recent errors: shape (M, N)
    dyn_recent_mat = np.vstack([verif_recent[m] for m in DYN_MODELS])
    with np.errstate(all="ignore"):
        dyn_err_mean = np.nanmean(dyn_recent_mat, axis=0)
        dyn_err_min = np.nanmin(dyn_recent_mat, axis=0)
        dyn_err_std = np.nanstd(dyn_recent_mat, axis=0)

    # ---- Family 3 (lead-independent part): 12h synoptic trough approach rates ----
    idx_now = pd.MultiIndex.from_arrays([sids.to_numpy(), t0.to_numpy()])
    syn_cols_diff = ("syn_wv_nw", "syn_z_grad_ns", "syn_z_grad_ew", "syn_p_grad_ns")
    dsyn_12h: dict[str, np.ndarray] = {}
    for c in syn_cols_diff:
        if c in syn_all_lookup.columns:
            v_now = syn_all_lookup[c].reindex(idx_now).to_numpy(dtype=np.float64)
            v_m12 = syn_all_lookup[c].reindex(idx_m12).to_numpy(dtype=np.float64)
            dsyn_12h[c] = np.where(np.isfinite(v_now) & np.isfinite(v_m12), v_now - v_m12, 0.0).astype(np.float32)
        else:
            dsyn_12h[c] = np.zeros(n, dtype=np.float32)

    shear_mag = era5_split["era5_shear_mag"].to_numpy(dtype=np.float64)
    depth_x_shear = (depth_z * shear_mag).astype(np.float32)

    # Interpolation recipes for same-valid-time lookups (strictly causal: issue_time < t0_utc!)
    # (tau_now, (t0-6h: tau_lo, tau_hi, w_hi), (t0-12h: tau_lo, tau_hi, w_hi))
    svt_spec = {
        24: (24, (24, 36, 0.50), (36, 36, 0.00)),
        48: (48, (48, 60, 0.50), (60, 60, 0.00)),
        72: (72, (72, 96, 0.25), (72, 96, 0.50)),
        96: (96, (96, 120, 0.25), (96, 120, 0.50)),
        # For 120h, t0-6h/t0-12h don't extend beyond 120h, so use nearest overlapping valid time (t0+96h)
        120: (96, (96, 120, 0.25), (96, 120, 0.50)),
    }

    per_lead: dict[int, pd.DataFrame] = {}
    for k, tau in enumerate(LEADS_H):
        ext = ext_per_lead[tau]
        ux = ext["tvcn_ux"].to_numpy(dtype=np.float64)
        uy = ext["tvcn_uy"].to_numpy(dtype=np.float64)
        r_safe = np.maximum(nhc_r[:, k].astype(np.float64), 30.0)

        out = pd.DataFrame(index=df.index)

        # ---- F1: Run-to-Run Forecast Trend & Wobble ----
        tau_ref, spec6, spec12 = svt_spec[tau]
        lat_now_svt, lon_now_svt = _lookup_interp_tvcn(tvcn_piv_lat, tvcn_piv_lon, sids, t0, tau_ref, tau_ref, 0.0)
        lat_m6_svt, lon_m6_svt = _lookup_interp_tvcn(tvcn_piv_lat, tvcn_piv_lon, sids, t0_m6, *spec6)
        lat_m12_svt, lon_m12_svt = _lookup_interp_tvcn(tvcn_piv_lat, tvcn_piv_lon, sids, t0_m12, *spec12)

        s6_a, s6_c, ok6 = _project_diff_km(lat_now_svt, lon_now_svt, lat_m6_svt, lon_m6_svt, ux, uy, clip_km=800.0)
        s12_a, s12_c, ok12 = _project_diff_km(lat_now_svt, lon_now_svt, lat_m12_svt, lon_m12_svt, ux, uy, clip_km=1000.0)
        sp_a, sp_c, okp = _project_diff_km(lat_m6_svt, lon_m6_svt, lat_m12_svt, lon_m12_svt, ux, uy, clip_km=800.0)

        out["trend_svt_along_6h_km"] = np.where(ok6, s6_a, 0.0).astype(np.float32)
        out["trend_svt_cross_6h_km"] = np.where(ok6, s6_c, 0.0).astype(np.float32)
        out["trend_svt_along_12h_km"] = np.where(ok12, s12_a, 0.0).astype(np.float32)
        out["trend_svt_cross_12h_km"] = np.where(ok12, s12_c, 0.0).astype(np.float32)

        # Same-lead 12h shift: TVCN(t0, tau) - TVCN(t0 - 12h, tau)
        lat_now_sl, lon_now_sl = _lookup_interp_tvcn(tvcn_piv_lat, tvcn_piv_lon, sids, t0, tau, tau, 0.0)
        lat_m12_sl, lon_m12_sl = _lookup_interp_tvcn(tvcn_piv_lat, tvcn_piv_lon, sids, t0_m12, tau, tau, 0.0)
        sl12_a, sl12_c, ok_sl12 = _project_diff_km(lat_now_sl, lon_now_sl, lat_m12_sl, lon_m12_sl, ux, uy, clip_km=1200.0)
        out["trend_sl_along_12h_km"] = np.where(ok_sl12, sl12_a, 0.0).astype(np.float32)
        out["trend_sl_cross_12h_km"] = np.where(ok_sl12, sl12_c, 0.0).astype(np.float32)

        # Wobble magnitude, sign consistency, and flip-flop acceleration
        n6 = np.hypot(s6_a, s6_c)
        np6 = np.hypot(sp_a, sp_c)
        both_w = ok6 & okp
        out["wobble_mag_rel"] = np.where(both_w, (n6 + np6) / r_safe, np.where(ok6, 2.0 * n6 / r_safe, np.nan)).astype(np.float32)
        dot_w = s6_a * sp_a + s6_c * sp_c
        out["wobble_consistency"] = np.where(both_w, dot_w / (n6 * np6 + 25.0), 0.0).astype(np.float32)
        flip_mag = np.hypot(s6_a - sp_a, s6_c - sp_c)
        out["wobble_flip_rel"] = np.where(both_w, flip_mag / r_safe, np.nan).astype(np.float32)

        # 12h change in inter-model & GEFS spread (negative = converging, positive = diverging)
        spr_now = dyn_spr_piv[tau].reindex(idx_now).to_numpy(dtype=np.float64) if tau in dyn_spr_piv.columns else np.full(n, np.nan)
        spr_m12 = dyn_spr_piv[tau].reindex(idx_m12).to_numpy(dtype=np.float64) if tau in dyn_spr_piv.columns else np.full(n, np.nan)
        out["d_dyn_spread_12h_rel"] = np.where(
            np.isfinite(spr_now) & np.isfinite(spr_m12), (spr_now - spr_m12) / r_safe, 0.0
        ).astype(np.float32)

        gspr_now = gefs_piv[tau].reindex(idx_now).to_numpy(dtype=np.float64) if tau in gefs_piv.columns else np.full(n, np.nan)
        gspr_m12 = gefs_piv[tau].reindex(idx_m12).to_numpy(dtype=np.float64) if tau in gefs_piv.columns else np.full(n, np.nan)
        out["d_gefs_spread_12h_rel"] = np.where(
            np.isfinite(gspr_now) & np.isfinite(gspr_m12), (gspr_now - gspr_m12) / r_safe, 0.0
        ).astype(np.float32)

        # ---- F2: Strictly Causal Recent Storm-Specific Model Accuracy ----
        out["tvcn_verif_err_12h_rel"] = (verif_err_12["TVCN"] / r_safe).astype(np.float32)
        out["tvcn_verif_err_24h_rel"] = (verif_err_24["TVCN"] / r_safe).astype(np.float32)

        # Signed TVCN recent bias: (observed truth at t0) - (TVCN forecast valid at t0), projected onto heading (ux, uy)
        b12_a, b12_c, okb12 = _project_diff_km(lat0, lon0, tvcn_f12_lat, tvcn_f12_lon, ux, uy, clip_km=600.0)
        b24_a, b24_c, okb24 = _project_diff_km(lat0, lon0, tvcn_f24_lat, tvcn_f24_lon, ux, uy, clip_km=800.0)
        out["tvcn_verif_bias_along_12h_km"] = np.where(okb12, b12_a, 0.0).astype(np.float32)
        out["tvcn_verif_bias_cross_12h_km"] = np.where(okb12, b12_c, 0.0).astype(np.float32)
        out["tvcn_verif_bias_along_24h_km"] = np.where(okb24, b24_a, 0.0).astype(np.float32)
        out["tvcn_verif_bias_cross_24h_km"] = np.where(okb24, b24_c, 0.0).astype(np.float32)

        # Recent-skill-weighted dynamical consensus offset from TVCN at lead tau
        off_a_mat = np.vstack([ext[f"off_{m}_along_km"].to_numpy(dtype=np.float64) for m in DYN_MODELS])
        off_c_mat = np.vstack([ext[f"off_{m}_cross_km"].to_numpy(dtype=np.float64) for m in DYN_MODELS])
        has_mat = np.vstack([ext[f"has_{m}"].to_numpy(dtype=np.float64) > 0.5 for m in DYN_MODELS])

        valid_skill = has_mat & np.isfinite(dyn_recent_mat)
        # Smooth inverse-error weights 1 / (err + 35 km)
        w1 = np.where(valid_skill, 1.0 / (np.where(valid_skill, dyn_recent_mat, 0.0) + 35.0), 0.0)
        w1_sum = np.sum(w1, axis=0)
        sk_a = np.where(w1_sum > 0, np.sum(w1 * off_a_mat, axis=0) / np.maximum(w1_sum, 1e-9), 0.0)
        sk_c = np.where(w1_sum > 0, np.sum(w1 * off_c_mat, axis=0) / np.maximum(w1_sum, 1e-9), 0.0)
        out["skill_cons_along_km"] = np.clip(sk_a, -1000.0, 1000.0).astype(np.float32)
        out["skill_cons_cross_km"] = np.clip(sk_c, -1000.0, 1000.0).astype(np.float32)

        # Sharper inverse-square weights 1 / (err + 20 km)^2 leaning toward the hottest model(s)
        w2 = np.where(valid_skill, 1.0 / ((np.where(valid_skill, dyn_recent_mat, 0.0) + 20.0) ** 2), 0.0)
        w2_sum = np.sum(w2, axis=0)
        bm_a = np.where(w2_sum > 0, np.sum(w2 * off_a_mat, axis=0) / np.maximum(w2_sum, 1e-12), 0.0)
        bm_c = np.where(w2_sum > 0, np.sum(w2 * off_c_mat, axis=0) / np.maximum(w2_sum, 1e-12), 0.0)
        out["best_model_along_km"] = np.clip(bm_a, -1000.0, 1000.0).astype(np.float32)
        out["best_model_cross_km"] = np.clip(bm_c, -1000.0, 1000.0).astype(np.float32)

        out["recent_dyn_err_mean_rel"] = (dyn_err_mean / r_safe).astype(np.float32)
        out["recent_dyn_err_min_rel"] = (dyn_err_min / r_safe).astype(np.float32)
        out["recent_skill_spread_rel"] = (dyn_err_std / r_safe).astype(np.float32)

        # ---- F3: Storm-Depth x Steering Interaction & 12h Synoptic Trough Approach ----
        d_la = deep_lat_piv[tau].reindex(idx_now).to_numpy(dtype=np.float64) if tau in deep_lat_piv.columns else np.full(n, np.nan)
        d_lo = deep_lon_piv[tau].reindex(idx_now).to_numpy(dtype=np.float64) if tau in deep_lon_piv.columns else np.full(n, np.nan)
        s_la = shal_lat_piv[tau].reindex(idx_now).to_numpy(dtype=np.float64) if tau in shal_lat_piv.columns else np.full(n, np.nan)
        s_lo = shal_lon_piv[tau].reindex(idx_now).to_numpy(dtype=np.float64) if tau in shal_lon_piv.columns else np.full(n, np.nan)
        bam_a, bam_c, ok_bam = _project_diff_km(d_la, d_lo, s_la, s_lo, ux, uy, clip_km=1500.0)

        out["bam_ds_along_km"] = np.where(ok_bam, bam_a, 0.0).astype(np.float32)
        out["bam_ds_cross_km"] = np.where(ok_bam, bam_c, 0.0).astype(np.float32)
        out["depth_x_bam_along_km"] = np.where(ok_bam, depth_z * bam_a, 0.0).astype(np.float32)
        out["depth_x_bam_cross_km"] = np.where(ok_bam, depth_z * bam_c, 0.0).astype(np.float32)

        bam_rel = ext["bam_deep_shal_km"].to_numpy(dtype=np.float64) / r_safe
        out["depth_x_bam_rel"] = np.where(np.isfinite(bam_rel), depth_z * bam_rel, np.nan).astype(np.float32)
        out["depth_x_shear"] = depth_x_shear

        out["dsyn_wv_nw_12h"] = dsyn_12h["syn_wv_nw"]
        out["dsyn_z_grad_ns_12h"] = dsyn_12h["syn_z_grad_ns"]
        out["dsyn_z_grad_ew_12h"] = dsyn_12h["syn_z_grad_ew"]
        out["dsyn_p_grad_ns_12h"] = dsyn_12h["syn_p_grad_ns"]

        per_lead[tau] = out

    return per_lead


def load_phase4c_bundle(
    era5_path: str | Path = "/workspace/hurricast/processed/era5_steering_2008_2020.parquet",
    imagery_dir: str | Path = "/workspace/hurricast/processed/imagery_v1",
    phase4_models_dir: str | Path = "/workspace/hurricast/models/phase4_v1",
    atcf_ext_path: str | Path = "/workspace/hurricast/processed/atcf_extended_2001_2020.parquet",
    gefs_path: str | Path = "/workspace/hurricast/processed/gefs_spread_2001_2020.parquet",
    allow_sealed_test: bool = False,
) -> dict:
    """Load Phase 4b bundle plus strictly causal v3 extra feature tables for Train (2008-2016) & Val (2017-2020)."""
    if allow_sealed_test:
        raise ValueError("Phase 4c must NEVER touch Sealed Test 2021-2025!")

    bundle = load_phase4b_bundle(
        era5_path=era5_path,
        imagery_dir=imagery_dir,
        phase4_models_dir=phase4_models_dir,
        allow_sealed_test=False,
    )

    ext_all = _normalize_extended_atcf(atcf_ext_path)
    gefs_df = pd.read_parquet(gefs_path)
    if int(gefs_df["year"].max()) > 2020:
        raise ValueError("Anti-leakage guard: sealed test years (>2020) found in GEFS spread table!")
    gefs_df["t0_utc"] = pd.to_datetime(gefs_df["t0_utc"], utc=True)

    # Build synoptic lookup across ALL 2008-2020 cycles (including non-tropical precursors) so t0 - 12h is maximal
    df_all_0820 = load_dev_samples(min_year=2008, max_year=2020, allow_sealed_test=False)
    store_all = YearlyImageryStore(imagery_dir, years=list(range(2008, 2021)), allow_sealed_test=False)
    syn_all = extract_synoptic_physics_features(df_all_0820, store_all)
    syn_all["storm_id"] = df_all_0820["storm_id"].to_numpy()
    syn_all["t0_utc"] = pd.to_datetime(df_all_0820["t0_utc"], utc=True).to_numpy()
    syn_all_lookup = syn_all.drop_duplicates(["storm_id", "t0_utc"]).set_index(["storm_id", "t0_utc"])

    bundle["v3_tr"] = compute_v3_extra_features_for_split(
        bundle["df_tr"], bundle["ext_tr"], bundle["nhc_r_tr"], ext_all, gefs_df, syn_all_lookup, bundle["era5_tr"]
    )
    bundle["v3_va"] = compute_v3_extra_features_for_split(
        bundle["df_va"], bundle["ext_va"], bundle["nhc_r_va"], ext_all, gefs_df, syn_all_lookup, bundle["era5_va"]
    )
    return bundle


def build_v3_lead_features(
    bundle: dict,
    split: str,
    tau: int,
    enable_f1: bool = True,
    enable_f2: bool = True,
    enable_f3: bool = True,
) -> pd.DataFrame:
    """Build v3 lead feature matrix = Frozen v2 features + selected v3 families (F1/F2/F3)."""
    X = build_v2_lead_features(bundle, split, tau, include_synoptic_imagery=True)
    extra = bundle[f"v3_{split}"][tau]
    cols: list[str] = []
    if enable_f1:
        cols.extend(F1_TREND_COLS)
    if enable_f2:
        cols.extend(F2_SKILL_COLS)
    if enable_f3:
        cols.extend(F3_DEPTH_TROUGH_COLS)
    if cols:
        X = pd.concat([X, extra[cols]], axis=1)
    return X
