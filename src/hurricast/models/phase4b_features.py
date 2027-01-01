"""Phase 4b lean, physically grounded feature matrix builder (strictly 2008-2020; Sealed Test locked)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from hurricast.data.geo import AtlanticCoastGeometry, haversine_km
from hurricast.models.features import (
    point_coast_dist_km,
    LEADS_H,
    SEALED_TEST_MIN_YEAR,
    YearlyImageryStore,
    compute_causal_storm_state,
    default_coast_geometry,
    extract_synoptic_physics_features,
    join_atcf_operational_features,
    load_dev_samples,
)

# Individual dynamical models used for regime-aware consensus & directional spread
DYN_MODELS = ("AVNI", "HWFI", "AEMN", "CMCI", "UKMI_EGRI", "EMXI", "NVGI")


def _join_extended_atcf_and_gefs(
    df: pd.DataFrame,
    atcf_ext_path: str | Path = "/workspace/hurricast/processed/atcf_extended_2001_2020.parquet",
    gefs_path: str | Path = "/workspace/hurricast/processed/gefs_spread_2001_2020.parquet",
) -> dict[int, pd.DataFrame]:
    """For each lead tau, build compact dynamical model offsets from TVCN, directional spread, GEFS & BAM divergence."""
    ext = pd.read_parquet(atcf_ext_path)
    ext["t0_utc"] = pd.to_datetime(ext["t0_utc"], utc=True)
    gefs = pd.read_parquet(gefs_path)
    gefs["t0_utc"] = pd.to_datetime(gefs["t0_utc"], utc=True)

    # Combine UKMI and EGRI (NHC's UKMET interpolated tracker changed name from UKMI -> EGRI)
    ext_uk = ext[ext["tech"].isin(["EGRI", "UKMI"])].copy()
    ext_uk["prio"] = np.where(ext_uk["tech"] == "EGRI", 0, 1)
    ext_uk = ext_uk.sort_values("prio").drop_duplicates(["storm_id", "t0_utc", "tau_h"])
    ext_uk["tech"] = "UKMI_EGRI"

    # Combine BAMD/TABD (deep steering) and BAMS/TABS (shallow steering)
    ext_deep = ext[ext["tech"].isin(["TABD", "BAMD"])].copy()
    ext_deep["prio"] = np.where(ext_deep["tech"] == "TABD", 0, 1)
    ext_deep = ext_deep.sort_values("prio").drop_duplicates(["storm_id", "t0_utc", "tau_h"])
    ext_deep["tech"] = "DEEP_BAM"

    ext_shal = ext[ext["tech"].isin(["TABS", "BAMS"])].copy()
    ext_shal["prio"] = np.where(ext_shal["tech"] == "TABS", 0, 1)
    ext_shal = ext_shal.sort_values("prio").drop_duplicates(["storm_id", "t0_utc", "tau_h"])
    ext_shal["tech"] = "SHAL_BAM"

    ext_all = pd.concat(
        [
            ext[ext["tech"].isin(["TVCN", "OFCL", "HCCA", "AVNI", "HWFI", "AEMN", "CMCI", "EMXI", "NVGI"])],
            ext_uk.drop(columns=["prio"]),
            ext_deep.drop(columns=["prio"]),
            ext_shal.drop(columns=["prio"]),
        ],
        ignore_index=True,
    )

    keys = df[["storm_id", "t0_utc", "lat0", "lon0"]].copy()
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

        # Anchor track = TVCN (fallback to AEMN/AVNI only if TVCN missing)
        tv_lat = m["TVCN_lat"].to_numpy(dtype=np.float64)
        tv_lon = m["TVCN_lon"].to_numpy(dtype=np.float64)
        lat0 = m["lat0"].to_numpy(dtype=np.float64)
        lon0 = m["lon0"].to_numpy(dtype=np.float64)

        # Forecast heading unit vector from (lat0, lon0) -> (tv_lat, tv_lon)
        cos_mid = np.clip(np.cos(np.deg2rad(0.5 * (lat0 + np.where(np.isfinite(tv_lat), tv_lat, lat0)))), 0.2, 1.0)
        dx_f = (tv_lon - lon0) * 111.132 * cos_mid
        dy_f = (tv_lat - lat0) * 111.132
        fnorm = np.hypot(dx_f, dy_f)
        ux = np.where((fnorm > 1.0) & np.isfinite(fnorm), dx_f / np.where(fnorm > 1.0, fnorm, 1.0), 1.0)
        uy = np.where((fnorm > 1.0) & np.isfinite(fnorm), dy_f / np.where(fnorm > 1.0, fnorm, 1.0), 0.0)

        out = pd.DataFrame(index=df.index)
        out["tvcn_ux"] = ux.astype(np.float32)
        out["tvcn_uy"] = uy.astype(np.float32)
        out["tvcn_disp_km"] = np.where(np.isfinite(fnorm), fnorm, 0.0).astype(np.float32)

        # Individual dynamical model offsets from TVCN in (dlat, dlon) AND (along_km, cross_km)
        along_offsets = []
        cross_offsets = []
        iso_dists = []
        avail_count = np.zeros(len(df), dtype=np.float32)

        for tech in DYN_MODELS:
            la = m.get(f"{tech}_lat", pd.Series(np.nan, index=m.index)).to_numpy(dtype=np.float64)
            lo = m.get(f"{tech}_lon", pd.Series(np.nan, index=m.index)).to_numpy(dtype=np.float64)
            ok = np.isfinite(la) & np.isfinite(lo) & np.isfinite(tv_lat) & np.isfinite(tv_lon)
            avail_count += ok.astype(np.float32)

            dlat = np.where(ok, la - tv_lat, 0.0)
            dlon = np.where(ok, lo - tv_lon, 0.0)
            ex = dlon * 111.132 * cos_mid
            ey = dlat * 111.132
            ea = ex * ux + ey * uy
            ec = -ex * uy + ey * ux

            # Clip extreme outlier offsets (> 1200 km) to keep linear models robust
            ea = np.clip(ea, -1200.0, 1200.0)
            ec = np.clip(ec, -1200.0, 1200.0)
            out[f"off_{tech}_along_km"] = np.where(ok, ea, 0.0).astype(np.float32)
            out[f"off_{tech}_cross_km"] = np.where(ok, ec, 0.0).astype(np.float32)
            out[f"has_{tech}"] = ok.astype(np.float32)

            along_offsets.append(np.where(ok, ea, np.nan))
            cross_offsets.append(np.where(ok, ec, np.nan))
            iso_dists.append(np.where(ok, np.hypot(ea, ec), np.nan))

        A_mat = np.vstack(along_offsets)  # (M, N)
        C_mat = np.vstack(cross_offsets)
        D_mat = np.vstack(iso_dists)

        with np.errstate(all="ignore"):
            out["dyn_n_models"] = avail_count
            out["dyn_spread_iso_km"] = np.nan_to_num(np.nanmean(D_mat, axis=0), nan=0.0).astype(np.float32)
            out["dyn_spread_max_km"] = np.nan_to_num(np.nanmax(D_mat, axis=0), nan=0.0).astype(np.float32)
            out["dyn_along_std_km"] = np.nan_to_num(np.nanstd(A_mat, axis=0), nan=0.0).astype(np.float32)
            out["dyn_cross_std_km"] = np.nan_to_num(np.nanstd(C_mat, axis=0), nan=0.0).astype(np.float32)

        # GEFS 20-member directional spread projected onto forecast heading (ux, uy)
        sx = m["gefs_std_x_km"].to_numpy(dtype=np.float64)
        sy = m["gefs_std_y_km"].to_numpy(dtype=np.float64)
        cxy = m["gefs_cov_xy_km2"].to_numpy(dtype=np.float64)
        var_along = np.maximum(ux * ux * sx * sx + uy * uy * sy * sy + 2.0 * ux * uy * cxy, 0.0)
        var_cross = np.maximum(uy * uy * sx * sx + ux * ux * sy * sy - 2.0 * ux * uy * cxy, 0.0)
        has_gefs = np.isfinite(m["gefs_spread_km"].to_numpy(dtype=np.float64))
        out["has_gefs"] = has_gefs.astype(np.float32)
        out["gefs_spread_km"] = np.where(has_gefs, m["gefs_spread_km"].to_numpy(dtype=np.float64), np.nan).astype(np.float32)
        out["gefs_along_std_km"] = np.where(has_gefs, np.sqrt(var_along), np.nan).astype(np.float32)
        out["gefs_cross_std_km"] = np.where(has_gefs, np.sqrt(var_cross), np.nan).astype(np.float32)

        # GEFS mean vs TVCN offset
        g_lat = m["gefs_lat"].to_numpy(dtype=np.float64)
        g_lon = m["gefs_lon"].to_numpy(dtype=np.float64)
        g_ok = has_gefs & np.isfinite(tv_lat) & np.isfinite(tv_lon)
        gx = np.where(g_ok, (g_lon - tv_lon) * 111.132 * cos_mid, 0.0)
        gy = np.where(g_ok, (g_lat - tv_lat) * 111.132, 0.0)
        out["gefs_tvcn_along_km"] = np.clip(gx * ux + gy * uy, -1200.0, 1200.0).astype(np.float32)
        out["gefs_tvcn_cross_km"] = np.clip(-gx * uy + gy * ux, -1200.0, 1200.0).astype(np.float32)

        # Deep vs Shallow Beta-and-Advection steering divergence (baroclinic shear sensitivity)
        d_lat = m.get("DEEP_BAM_lat", pd.Series(np.nan, index=m.index)).to_numpy(dtype=np.float64)
        d_lon = m.get("DEEP_BAM_lon", pd.Series(np.nan, index=m.index)).to_numpy(dtype=np.float64)
        s_lat = m.get("SHAL_BAM_lat", pd.Series(np.nan, index=m.index)).to_numpy(dtype=np.float64)
        s_lon = m.get("SHAL_BAM_lon", pd.Series(np.nan, index=m.index)).to_numpy(dtype=np.float64)
        bam_ok = np.isfinite(d_lat) & np.isfinite(d_lon) & np.isfinite(s_lat) & np.isfinite(s_lon)
        bam_dist = np.where(bam_ok, haversine_km(d_lat, d_lon, s_lat, s_lon), np.nan)
        out["bam_deep_shal_km"] = np.clip(bam_dist, 0.0, 2500.0).astype(np.float32)

        # Keep HCCA as reference-only column (never used as model input!)
        if "HCCA_lat" in m.columns:
            out["REF_HCCA_lat"] = m["HCCA_lat"].to_numpy(dtype=np.float32)
            out["REF_HCCA_lon"] = m["HCCA_lon"].to_numpy(dtype=np.float32)

        per_lead[tau] = out

    return per_lead


def load_phase4b_bundle(
    era5_path: str | Path = "/workspace/hurricast/processed/era5_steering_2008_2020.parquet",
    imagery_dir: str | Path = "/workspace/hurricast/processed/imagery_v1",
    phase4_models_dir: str | Path = "/workspace/hurricast/models/phase4_v1",
    allow_sealed_test: bool = False,
) -> dict:
    """Load strictly aligned Train (2008-2016) & Val (2017-2020) datasets for Phase 4b experiments."""
    if allow_sealed_test:
        raise ValueError("Phase 4b must NEVER touch Sealed Test 2021-2025!")

    coast = default_coast_geometry()
    df_all = load_dev_samples(min_year=2001, max_year=2020, allow_sealed_test=False)
    df_all = compute_causal_storm_state(df_all, coast=coast)
    atcf_all, cone_radii = join_atcf_operational_features(df_all, coast=coast)

    # Load H2 and H3 OOF (2001-2016) and Val (2017-2020) predictions from Phase 4
    phase4_models_dir = Path(phase4_models_dir)
    h2_oof = dict(np.load(phase4_models_dir / "H2" / "H2_oof.npz"))
    h2_val = dict(np.load(phase4_models_dir / "H2" / "H2_val.npz"))
    h3_oof = dict(np.load(phase4_models_dir / "H3" / "H3_oof.npz"))
    h3_val = dict(np.load(phase4_models_dir / "H3" / "H3_val.npz"))

    # Align indices identically to Phase 4 (H2/H3 OOF has all 7,836 train rows; Val has 1,815 tropical/subtropical rows)
    is_tr_raw = (df_all["split"] == "train").to_numpy()
    df_tr_raw = df_all.loc[is_tr_raw].reset_index(drop=True)
    atcf_tr_raw = atcf_all.loc[is_tr_raw].reset_index(drop=True)
    assert len(df_tr_raw) == h2_oof["pred_lat"].shape[0], f"Mismatch {len(df_tr_raw)} vs {h2_oof['pred_lat'].shape[0]}"

    m_tr_keep = ((df_tr_raw["year"] >= 2008) & (df_tr_raw["is_tropical_subtropical"])).to_numpy()
    df_tr = df_tr_raw.loc[m_tr_keep].reset_index(drop=True)
    atcf_tr = atcf_tr_raw.loc[m_tr_keep].reset_index(drop=True)

    is_va = ((df_all["split"] == "val") & (df_all["is_tropical_subtropical"])).to_numpy()
    df_va = df_all.loc[is_va].reset_index(drop=True)
    atcf_va = atcf_all.loc[is_va].reset_index(drop=True)
    assert len(df_va) == h2_val["pred_lat"].shape[0], f"Mismatch {len(df_va)} vs {h2_val['pred_lat'].shape[0]}"

    assert set(df_tr["year"].unique()).issubset(set(range(2008, 2017)))
    assert set(df_va["year"].unique()).issubset(set(range(2017, 2021)))

    # Slice H2/H3 OOF strictly to 2008-2016 tropical/subtropical cycles
    h2_tr = {k: v[m_tr_keep] for k, v in h2_oof.items() if isinstance(v, np.ndarray) and v.shape[0] == len(df_tr_raw)}
    h3_tr = {k: v[m_tr_keep] for k, v in h3_oof.items() if isinstance(v, np.ndarray) and v.shape[0] == len(df_tr_raw)}

    # Join ERA5 causal steering & shear
    era5 = pd.read_parquet(era5_path)
    era5["t0_utc"] = pd.to_datetime(era5["t0_utc"], utc=True)
    era5_cols = [c for c in era5.columns if c.startswith("era5_")]

    def _merge_era5(d: pd.DataFrame) -> pd.DataFrame:
        m = d[["storm_id", "t0_utc", "heading_sin", "heading_cos"]].merge(
            era5[["storm_id", "t0_utc"] + era5_cols], on=["storm_id", "t0_utc"], how="left"
        )
        assert not m[era5_cols].isna().any().any(), f"Missing ERA5 rows: {m[era5_cols].isna().sum().to_dict()}"
        # Alignment between storm's prior 6h motion vector (heading_sin=east, heading_cos=north) and 500 hPa steering
        spd = np.maximum(m["era5_spd500"].to_numpy(dtype=np.float64), 0.5)
        align = (
            m["heading_sin"].to_numpy(dtype=np.float64) * m["era5_u500"].to_numpy(dtype=np.float64)
            + m["heading_cos"].to_numpy(dtype=np.float64) * m["era5_v500"].to_numpy(dtype=np.float64)
        ) / spd
        m["era5_steer_align_cos"] = np.clip(align, -1.0, 1.0).astype(np.float32)
        return m[era5_cols + ["era5_steer_align_cos"]].reset_index(drop=True)

    era5_tr = _merge_era5(df_tr)
    era5_va = _merge_era5(df_va)

    # Extract compact synoptic-vision physics scalars (GridSat WV trough, z500/MSLP gradients)
    store_tr = YearlyImageryStore(imagery_dir, years=list(range(2008, 2017)), allow_sealed_test=False)
    store_va = YearlyImageryStore(imagery_dir, years=[2017, 2018, 2019, 2020], allow_sealed_test=False)
    syn_tr = extract_synoptic_physics_features(df_tr, store_tr)
    syn_va = extract_synoptic_physics_features(df_va, store_va)

    # Join extended dynamical ATCF models + GEFS directional spread
    ext_tr = _join_extended_atcf_and_gefs(df_tr)
    ext_va = _join_extended_atcf_and_gefs(df_va)

    # Add causal NHC trailing-5y cone radii per row & lead
    nhc_r_tr = np.zeros((len(df_tr), len(LEADS_H)), dtype=np.float64)
    nhc_r_va = np.zeros((len(df_va), len(LEADS_H)), dtype=np.float64)
    for k, tau in enumerate(LEADS_H):
        nhc_r_tr[:, k] = [cone_radii[int(y)][tau] for y in df_tr["year"]]
        nhc_r_va[:, k] = [cone_radii[int(y)][tau] for y in df_va["year"]]

    # Train climatological landfall rates (for BSS)
    train_clim_lf = {tau: float(df_tr[f"y_lf_{tau}h"].mean()) for tau in LEADS_H}
    train_clim_us = {tau: float(df_tr[f"y_us_lf_{tau}h"].mean()) for tau in LEADS_H}

    return {
        "coast": coast,
        "cone_radii": cone_radii,
        "df_tr": df_tr,
        "df_va": df_va,
        "atcf_tr": atcf_tr,
        "atcf_va": atcf_va,
        "era5_tr": era5_tr,
        "era5_va": era5_va,
        "syn_tr": syn_tr,
        "syn_va": syn_va,
        "ext_tr": ext_tr,
        "ext_va": ext_va,
        "h2_tr": h2_tr,
        "h2_va": h2_val,
        "h3_tr": h3_tr,
        "h3_va": h3_val,
        "nhc_r_tr": nhc_r_tr,
        "nhc_r_va": nhc_r_va,
        "train_clim_lf": train_clim_lf,
        "train_clim_us": train_clim_us,
    }


def build_lead_features(
    bundle: dict,
    split: str,
    tau: int,
    include_synoptic_imagery: bool = True,
) -> pd.DataFrame:
    """Build lean feature DataFrame for lead tau, toggling synoptic/imagery physics cleanly."""
    assert split in ("tr", "va", "te")
    k = LEADS_H.index(tau)
    df = bundle[f"df_{split}"]
    atcf = bundle[f"atcf_{split}"]
    ext = bundle[f"ext_{split}"][tau]
    nhc_r = bundle[f"nhc_r_{split}"][:, k]

    # 1. Lean Storm State (13 high-signal variables)
    base_cols = [
        "lat0", "lon0", "wind0_kt", "pres0_mb",
        "sin_doy", "cos_doy", "speed_6h_kmh", "heading_sin", "heading_cos",
        "dlat_6h", "dlon_6h", "dist_us_km", "dist_atl_km", "is_over_land0",
    ]
    X = df[base_cols].copy()

    # 2. Operational NWP Consensus & Spread + GEFS Directional Spread + BAM Vertical Divergence
    X["nhc_cone_r_km"] = nhc_r.astype(np.float32)
    X["tvcn_lat"] = atcf[f"TVCN_lat_{tau}h"].to_numpy(dtype=np.float32)
    X["tvcn_lon"] = atcf[f"TVCN_lon_{tau}h"].to_numpy(dtype=np.float32)
    # Cumulative minimum forecast distance to US & Atlantic coast over leads 0..tau (causal along TVCN forecast path)
    coast = bundle["coast"]
    n_rows = len(df)
    tv_lats_all = np.column_stack([atcf[f"TVCN_lat_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H[: k + 1]])
    tv_lons_all = np.column_stack([atcf[f"TVCN_lon_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H[: k + 1]])
    lat0_arr = df["lat0"].to_numpy(dtype=np.float64)
    lon0_arr = df["lon0"].to_numpy(dtype=np.float64)
    min_us = np.full(n_rows, np.nan, dtype=np.float32)
    min_atl = np.full(n_rows, np.nan, dtype=np.float32)
    end_us = np.full(n_rows, np.nan, dtype=np.float32)
    for i in range(n_rows):
        pts = [(lat0_arr[i], lon0_arr[i])]
        for j in range(k + 1):
            if np.isfinite(tv_lats_all[i, j]) and np.isfinite(tv_lons_all[i, j]):
                pts.append((tv_lats_all[i, j], tv_lons_all[i, j]))
        if len(pts) > 1:
            d_us_list = [point_coast_dist_km(coast, float(a), float(b), us_only=True) for a, b in pts[1:]]
            d_atl_list = [point_coast_dist_km(coast, float(a), float(b), us_only=False) for a, b in pts[1:]]
            min_us[i] = min(d_us_list)
            min_atl[i] = min(d_atl_list)
            end_us[i] = d_us_list[-1]
    X["tvcn_dist_us_km"] = min_us
    X["tvcn_dist_atl_km"] = min_atl
    X["tvcn_end_dist_us_km"] = end_us

    # Normalized spread ratios (dimensionless relative to NHC cone radius!)
    r_safe = np.maximum(nhc_r, 30.0)
    X["dyn_n_models"] = ext["dyn_n_models"].to_numpy(dtype=np.float32)
    X["dyn_spread_iso_rel"] = (ext["dyn_spread_iso_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)
    X["dyn_spread_max_rel"] = (ext["dyn_spread_max_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)
    X["dyn_along_std_rel"] = (ext["dyn_along_std_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)
    X["dyn_cross_std_rel"] = (ext["dyn_cross_std_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)

    X["has_gefs"] = ext["has_gefs"].to_numpy(dtype=np.float32)
    X["gefs_spread_rel"] = (ext["gefs_spread_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)
    X["gefs_along_std_rel"] = (ext["gefs_along_std_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)
    X["gefs_cross_std_rel"] = (ext["gefs_cross_std_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)
    X["gefs_tvcn_along_km"] = ext["gefs_tvcn_along_km"].to_numpy(dtype=np.float32)
    X["gefs_tvcn_cross_km"] = ext["gefs_tvcn_cross_km"].to_numpy(dtype=np.float32)
    X["bam_deep_shal_rel"] = (ext["bam_deep_shal_km"].to_numpy(dtype=np.float64) / r_safe).astype(np.float32)

    # Individual dynamical model offsets from TVCN (for regime-aware consensus)
    for tech in DYN_MODELS:
        X[f"off_{tech}_along_km"] = ext[f"off_{tech}_along_km"].to_numpy(dtype=np.float32)
        X[f"off_{tech}_cross_km"] = ext[f"off_{tech}_cross_km"].to_numpy(dtype=np.float32)
        X[f"has_{tech}"] = ext[f"has_{tech}"].to_numpy(dtype=np.float32)

    # 3. Lean Synoptic Physics & Imagery (NO 32-dim CNN embeddings!)
    if include_synoptic_imagery:
        era5 = bundle[f"era5_{split}"]
        syn = bundle[f"syn_{split}"]
        h2 = bundle[f"h2_{split}"]
        h3 = bundle[f"h3_{split}"]

        # Compact ERA5 steering & 200-850 hPa shear (7 scalars)
        for c in ("era5_u500", "era5_v500", "era5_spd500", "era5_shear_u", "era5_shear_v", "era5_shear_mag", "era5_steer_align_cos"):
            X[c] = era5[c].to_numpy(dtype=np.float32)

        # Compact GridSat-B1 WV trough & z500/MSLP gradients (6 scalars — top ranked in Phase 4!)
        for c in ("syn_wv_nw", "syn_wv_asym_ew", "syn_z_grad_ns", "syn_z_grad_ew", "syn_p_grad_ns", "syn_dz_nw"):
            if c in syn.columns:
                X[c] = syn[c].to_numpy(dtype=np.float32)

        # Compact H2-vs-TVCN disagreement (along/cross/dist) + H2/H3 landfall probability
        tv_lat = atcf[f"TVCN_lat_{tau}h"].to_numpy(dtype=np.float64)
        tv_lon = atcf[f"TVCN_lon_{tau}h"].to_numpy(dtype=np.float64)
        h2_lat = h2["pred_lat"][:, k].astype(np.float64)
        h2_lon = h2["pred_lon"][:, k].astype(np.float64)
        ok = np.isfinite(tv_lat) & np.isfinite(tv_lon) & np.isfinite(h2_lat) & np.isfinite(h2_lon)
        cos_mid = np.clip(np.cos(np.deg2rad(np.where(ok, tv_lat, 25.0))), 0.2, 1.0)
        hx = np.where(ok, (h2_lon - tv_lon) * 111.132 * cos_mid, 0.0)
        hy = np.where(ok, (h2_lat - tv_lat) * 111.132, 0.0)
        ux = ext["tvcn_ux"].to_numpy(dtype=np.float64)
        uy = ext["tvcn_uy"].to_numpy(dtype=np.float64)
        X["h2_tvcn_dist_rel"] = (np.hypot(hx, hy) / r_safe).astype(np.float32)
        X["h2_tvcn_along_km"] = np.clip(hx * ux + hy * uy, -1500.0, 1500.0).astype(np.float32)
        X["h2_tvcn_cross_km"] = np.clip(-hx * uy + hy * ux, -1500.0, 1500.0).astype(np.float32)
        X["h2_prob_us_lf"] = h2["prob_us_lf"][:, k].astype(np.float32)
        X["h3_prob_us_lf"] = h3["prob_us_lf"][:, k].astype(np.float32)
        X["h2_prob_lf"] = h2["prob_lf"][:, k].astype(np.float32)
        X["h3_prob_lf"] = h3["prob_lf"][:, k].astype(np.float32)

    return X
