"""Phase 4b evaluation suite: Circle & Oriented Ellipse 67% Cones, Winkler Score, Paired Bootstrap vs OFCL & TVCN."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from shapely.ops import unary_union
from sklearn.metrics import brier_score_loss, roc_auc_score

from hurricast.data.geo import AtlanticCoastGeometry, haversine_km
from hurricast.eval.baselines import (
    along_cross_track_km,
    paired_storm_bootstrap_diff,
    polygon_area_km2,
    storm_block_bootstrap,
)
from hurricast.models.features import LEADS_H

VAL_YEARS = (2017, 2018, 2019, 2020)
ALPHA_67 = 1.0 - 0.67  # 0.33


def compute_track_heading_unit(
    lat0: float,
    lon0: float,
    pred_lats: np.ndarray,
    pred_lons: np.ndarray,
    k: int,
) -> tuple[float, float]:
    """Unit tangent vector (ux, uy) in local km coordinates (east, north) at lead index k."""
    if k == 0:
        p_lat, p_lon = lat0, lon0
    else:
        p_lat, p_lon = float(pred_lats[k - 1]), float(pred_lons[k - 1])
    c_lat, c_lon = float(pred_lats[k]), float(pred_lons[k])
    cos_lat = max(math.cos(math.radians(0.5 * (p_lat + c_lat))), 0.2)
    dx = (c_lon - p_lon) * 111.132 * cos_lat
    dy = (c_lat - p_lat) * 111.132
    norm = math.hypot(dx, dy)
    if norm < 1e-3 or not math.isfinite(norm):
        return (1.0, 0.0)
    return (dx / norm, dy / norm)


def make_oriented_ellipse_polygon(
    lat: float,
    lon: float,
    a_along_km: float,
    b_cross_km: float,
    ux: float,
    uy: float,
    n_pts: int = 32,
) -> Polygon:
    """Create a geographic Polygon approximating an oriented ellipse around (lat, lon)."""
    a = max(float(a_along_km), 5.0)
    b = max(float(b_cross_km), 5.0)
    # Cross-track unit vector perpendicular to along-track (ux, uy)
    vx, vy = -uy, ux
    cos_lat = max(math.cos(math.radians(lat)), 0.2)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    ca = a * np.cos(thetas)
    sb = b * np.sin(thetas)
    dx_km = ca * ux + sb * vx
    dy_km = ca * uy + sb * vy
    lons = lon + dx_km / (111.132 * cos_lat)
    lats = lat + dy_km / 111.132
    return Polygon(zip(lons, lats))


def build_cumulative_ellipse_cone(
    lat0: float,
    lon0: float,
    pred_lats: np.ndarray,
    pred_lons: np.ndarray,
    a_along_arr: np.ndarray,
    b_cross_arr: np.ndarray,
    k_max: int,
) -> Polygon:
    """Build cumulative NHC-style cone polygon as union of convex hulls of consecutive ellipses."""
    polys = [make_oriented_ellipse_polygon(lat0, lon0, 10.0, 10.0, 1.0, 0.0, n_pts=16)]
    for j in range(k_max + 1):
        ux, uy = compute_track_heading_unit(lat0, lon0, pred_lats, pred_lons, j)
        polys.append(
            make_oriented_ellipse_polygon(
                float(pred_lats[j]),
                float(pred_lons[j]),
                float(a_along_arr[j]),
                float(b_cross_arr[j]),
                ux,
                uy,
                n_pts=28,
            )
        )
    hulls = []
    for i in range(len(polys) - 1):
        hulls.append(unary_union([polys[i], polys[i + 1]]).convex_hull)
    return unary_union(hulls)


def project_error_onto_heading(
    p_lat: float,
    p_lon: float,
    t_lat: float,
    t_lon: float,
    ux: float,
    uy: float,
) -> tuple[float, float]:
    """Project (truth - pred) error in km onto heading (ux, uy) -> (e_along, e_cross)."""
    cos_lat = max(math.cos(math.radians(0.5 * (p_lat + t_lat))), 0.2)
    ex = (t_lon - p_lon) * 111.132 * cos_lat
    ey = (t_lat - p_lat) * 111.132
    e_along = ex * ux + ey * uy
    e_cross = -ex * uy + ey * ux
    return float(e_along), float(e_cross)


def radial_winkler_score_km(
    e_along: float,
    e_cross: float,
    a_along: float,
    b_cross: float,
    alpha: float = ALPHA_67,
) -> tuple[float, float]:
    """Compute (captured_01, radial_winkler_km) for an oriented ellipse (or circle when a==b).

    Using effective radius r_eff = sqrt(a * b) and normalized Mahalanobis distance
    d_norm = sqrt((e_along/a)^2 + (e_cross/b)^2):
      captured = 1.0 if d_norm <= 1.0 else 0.0
      W = 2 * r_eff + (2 / alpha) * max(0, (d_norm - 1.0) * r_eff)
    Reduces identically to standard radial Winkler score 2*r + (2/alpha)*max(0, err - r) for circles.
    """
    a = max(float(a_along), 1.0)
    b = max(float(b_cross), 1.0)
    r_eff = math.sqrt(a * b)
    d_norm = math.hypot(e_along / a, e_cross / b)
    cap = 1.0 if d_norm <= 1.0 else 0.0
    penalty = (2.0 / alpha) * max(0.0, (d_norm - 1.0) * r_eff)
    return cap, float(2.0 * r_eff + penalty)


def build_reference_cone_cache(
    df_val: pd.DataFrame,
    ref_lats: np.ndarray,
    ref_lons: np.ndarray,
    ref_radii: np.ndarray,
    coast: AtlanticCoastGeometry,
) -> dict[int, pd.DataFrame]:
    """Precompute per-lead cone geometry, capture, and Winkler score for a reference model (OFCL)."""
    lat0 = df_val["lat0"].to_numpy(dtype=np.float64)
    lon0 = df_val["lon0"].to_numpy(dtype=np.float64)
    sids = df_val["storm_id"].to_numpy()
    t0s = df_val["t0_utc"].to_numpy()

    cache: dict[int, pd.DataFrame] = {}
    for k, tau in enumerate(LEADS_H):
        t_lat = df_val[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon = df_val[f"lon_{tau}h"].to_numpy(dtype=np.float64)
        m = np.isfinite(t_lat) & np.isfinite(t_lon) & np.isfinite(ref_lats[:, k]) & np.isfinite(ref_lons[:, k]) & (ref_radii[:, k] > 0)
        rows = []
        for idx in np.where(m)[0]:
            poly = build_cumulative_ellipse_cone(
                float(lat0[idx]), float(lon0[idx]),
                ref_lats[idx], ref_lons[idx],
                ref_radii[idx], ref_radii[idx],
                k,
            )
            ux, uy = compute_track_heading_unit(float(lat0[idx]), float(lon0[idx]), ref_lats[idx], ref_lons[idx], k)
            ea, ec = project_error_onto_heading(
                float(ref_lats[idx, k]), float(ref_lons[idx, k]),
                float(t_lat[idx]), float(t_lon[idx]), ux, uy,
            )
            cap, wink = radial_winkler_score_km(ea, ec, float(ref_radii[idx, k]), float(ref_radii[idx, k]))
            rows.append({
                "row_idx": int(idx),
                "storm_id": str(sids[idx]),
                "t0_utc": str(t0s[idx]),
                "r_eff_km": float(ref_radii[idx, k]),
                "captured": cap,
                "winkler_km": wink,
                "area_km2": float(polygon_area_km2(poly)),
                "atl_span_km": float(coast.corridor_coast_span_km(poly, us_only=False)),
                "us_span_km": float(coast.corridor_coast_span_km(poly, us_only=True)),
            })
        cache[tau] = pd.DataFrame(rows)
    return cache


def evaluate_phase4b_model(
    model_name: str,
    df_val: pd.DataFrame,
    atcf_val: pd.DataFrame,
    pred_lat: np.ndarray,
    pred_lon: np.ndarray,
    a_along_km: np.ndarray,
    b_cross_km: np.ndarray,
    prob_lf: np.ndarray | None,
    prob_us_lf: np.ndarray | None,
    train_clim_lf: dict[int, float],
    train_clim_us: dict[int, float],
    coast: AtlanticCoastGeometry,
    ofcl_cone_cache: dict[int, pd.DataFrame],
    ofcl_us_probs: np.ndarray | None = None,
    tvcn_us_probs: np.ndarray | None = None,
    n_boot: int = 2000,
    allow_sealed_test: bool = False,
) -> dict[str, Any]:
    """Evaluate track, dynamic circle/ellipse 67% cone, recurving capture, Winkler, and landfall vs OFCL & TVCN."""
    if not allow_sealed_test:
        assert set(df_val["year"].unique()).issubset(set(VAL_YEARS)), "Anti-leakage guard: non-val years detected!"
    else:
        assert set(df_val["year"].unique()).issubset({2021, 2022, 2023, 2024, 2025}), "Sealed test must be 2021-2025!"

    out: dict[str, Any] = {
        "model": model_name,
        "track": {},
        "cone": {},
        "landfall_all": {},
        "landfall_us": {},
    }

    lat0 = df_val["lat0"].to_numpy(dtype=np.float64)
    lon0 = df_val["lon0"].to_numpy(dtype=np.float64)
    sids = df_val["storm_id"].to_numpy()
    t0s = df_val["t0_utc"].to_numpy()

    for k, tau in enumerate(LEADS_H):
        t_lat = df_val[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon = df_val[f"lon_{tau}h"].to_numpy(dtype=np.float64)
        p_lat = pred_lat[:, k].astype(np.float64)
        p_lon = pred_lon[:, k].astype(np.float64)
        a_km = a_along_km[:, k].astype(np.float64)
        b_km = b_cross_km[:, k].astype(np.float64)

        ofcl_lat = atcf_val[f"OFCL_lat_{tau}h"].to_numpy(dtype=np.float64)
        ofcl_lon = atcf_val[f"OFCL_lon_{tau}h"].to_numpy(dtype=np.float64)
        tvcn_lat = atcf_val[f"TVCN_lat_{tau}h"].to_numpy(dtype=np.float64)
        tvcn_lon = atcf_val[f"TVCN_lon_{tau}h"].to_numpy(dtype=np.float64)

        # Track metrics (paired against OFCL and TVCN)
        m = np.isfinite(t_lat) & np.isfinite(t_lon) & np.isfinite(p_lat) & np.isfinite(p_lon)
        err = haversine_km(p_lat[m], p_lon[m], t_lat[m], t_lon[m])
        ac = [
            along_cross_track_km(float(la0), float(lo0), float(tl), float(tlo), float(pl), float(plo))
            for la0, lo0, tl, tlo, pl, plo in zip(lat0[m], lon0[m], t_lat[m], t_lon[m], p_lat[m], p_lon[m])
        ]
        along = np.array([x[0] for x in ac], dtype=np.float64)
        cross = np.array([x[1] for x in ac], dtype=np.float64)

        trk_df = pd.DataFrame({"storm_id": sids[m], "err_km": err})
        boot_err = storm_block_bootstrap(trk_df, lambda x: float(np.mean(x)), n_boot=n_boot, seed=100 + tau, cols=("err_km",))

        m_ofcl = m & np.isfinite(ofcl_lat) & np.isfinite(ofcl_lon)
        df_po = pd.DataFrame({
            "storm_id": sids[m_ofcl],
            "m_err": haversine_km(p_lat[m_ofcl], p_lon[m_ofcl], t_lat[m_ofcl], t_lon[m_ofcl]),
            "o_err": haversine_km(ofcl_lat[m_ofcl], ofcl_lon[m_ofcl], t_lat[m_ofcl], t_lon[m_ofcl]),
        })
        diff_ofcl = paired_storm_bootstrap_diff(df_po, "m_err", "o_err", n_boot=n_boot, seed=200 + tau)

        m_tvcn = m & np.isfinite(tvcn_lat) & np.isfinite(tvcn_lon)
        df_pt = pd.DataFrame({
            "storm_id": sids[m_tvcn],
            "m_err": haversine_km(p_lat[m_tvcn], p_lon[m_tvcn], t_lat[m_tvcn], t_lon[m_tvcn]),
            "t_err": haversine_km(tvcn_lat[m_tvcn], tvcn_lon[m_tvcn], t_lat[m_tvcn], t_lon[m_tvcn]),
        })
        diff_tvcn = paired_storm_bootstrap_diff(df_pt, "m_err", "t_err", n_boot=n_boot, seed=250 + tau)

        out["track"][str(tau)] = {
            "n_cycles": int(m.sum()),
            "n_storms": int(trk_df["storm_id"].nunique()),
            "mean_km": round(boot_err["point"], 2),
            "ci95": [round(boot_err["ci95_low"], 2), round(boot_err["ci95_high"], 2)],
            "median_km": round(float(np.median(err)), 2) if len(err) else float("nan"),
            "along_mae_km": round(float(np.nanmean(np.abs(along))), 2) if len(along) else float("nan"),
            "cross_mae_km": round(float(np.nanmean(np.abs(cross))), 2) if len(cross) else float("nan"),
            "delta_vs_ofcl_km": round(diff_ofcl["diff_mean"], 2),
            "delta_vs_ofcl_p": round(diff_ofcl["p_value"], 4),
            "delta_vs_ofcl_ci95": [round(diff_ofcl["ci95_low"], 2), round(diff_ofcl["ci95_high"], 2)],
            "delta_vs_tvcn_km": round(diff_tvcn["diff_mean"], 2),
            "delta_vs_tvcn_p": round(diff_tvcn["p_value"], 4),
            "delta_vs_tvcn_ci95": [round(diff_tvcn["ci95_low"], 2), round(diff_tvcn["ci95_high"], 2)],
            "n_paired_ofcl": int(diff_ofcl["n_cycles"]),
            "n_paired_tvcn": int(diff_tvcn["n_cycles"]),
        }

        # Cone / Ellipse metrics paired on OFCL cone rows
        m_cone = m_ofcl & np.isfinite(a_km) & np.isfinite(b_km) & (a_km > 0) & (b_km > 0)
        # Recurving storm mask (exact Phase 4 definition at each lead)
        dlat_true = t_lat - lat0
        dlon_true = t_lon - lon0
        is_recurving = (dlon_true > 2.0) & (dlat_true > 3.0)

        rows_cone = []
        for idx in np.where(m_cone)[0]:
            poly = build_cumulative_ellipse_cone(
                float(lat0[idx]), float(lon0[idx]),
                pred_lat[idx], pred_lon[idx],
                a_along_km[idx], b_cross_km[idx],
                k,
            )
            ux, uy = compute_track_heading_unit(float(lat0[idx]), float(lon0[idx]), pred_lat[idx], pred_lon[idx], k)
            ea, ec = project_error_onto_heading(
                float(p_lat[idx]), float(p_lon[idx]),
                float(t_lat[idx]), float(t_lon[idx]), ux, uy,
            )
            cap, wink = radial_winkler_score_km(ea, ec, float(a_km[idx]), float(b_km[idx]))
            rows_cone.append({
                "row_idx": int(idx),
                "storm_id": str(sids[idx]),
                "r_eff_km": float(math.sqrt(a_km[idx] * b_km[idx])),
                "aspect_ratio": float(a_km[idx] / max(b_km[idx], 1.0)),
                "captured": cap,
                "is_recurving": bool(is_recurving[idx]),
                "winkler_km": wink,
                "area_km2": float(polygon_area_km2(poly)),
                "atl_span_km": float(coast.corridor_coast_span_km(poly, us_only=False)),
                "us_span_km": float(coast.corridor_coast_span_km(poly, us_only=True)),
            })
        c_df = pd.DataFrame(rows_cone)
        ofcl_c = ofcl_cone_cache[tau]
        merged_c = c_df.merge(
            ofcl_c[["row_idx", "area_km2", "atl_span_km", "us_span_km", "r_eff_km", "captured", "winkler_km"]],
            on="row_idx",
            suffixes=("_m", "_o"),
        )
        diff_area = paired_storm_bootstrap_diff(merged_c, "area_km2_m", "area_km2_o", n_boot=n_boot, seed=320 + tau)
        diff_wink = paired_storm_bootstrap_diff(merged_c, "winkler_km_m", "winkler_km_o", n_boot=n_boot, seed=350 + tau)
        mean_area_red_pct = 100.0 * (1.0 - merged_c["area_km2_m"].mean() / max(merged_c["area_km2_o"].mean(), 1.0))
        med_area_red_pct = 100.0 * (1.0 - merged_c["area_km2_m"].median() / max(merged_c["area_km2_o"].median(), 1.0))

        us_sub = merged_c[merged_c["us_span_km_o"] > 0.0].copy()
        diff_us = paired_storm_bootstrap_diff(us_sub, "us_span_km_m", "us_span_km_o", n_boot=n_boot, seed=330 + tau)
        us_pct_red = 100.0 * (1.0 - us_sub["us_span_km_m"].mean() / max(us_sub["us_span_km_o"].mean(), 1.0)) if len(us_sub) else float("nan")

        rec_sub = merged_c[merged_c["is_recurving"]]
        rec_cap_m = float(rec_sub["captured_m"].mean() * 100.0) if len(rec_sub) else float("nan")
        rec_cap_o = float(rec_sub["captured_o"].mean() * 100.0) if len(rec_sub) else float("nan")

        out["cone"][str(tau)] = {
            "n_paired": int(len(merged_c)),
            "capture_pct": round(float(merged_c["captured_m"].mean() * 100.0), 2),
            "ofcl_capture_pct": round(float(merged_c["captured_o"].mean() * 100.0), 2),
            "recurving_n": int(len(rec_sub)),
            "recurving_capture_pct": round(rec_cap_m, 2),
            "ofcl_recurving_capture_pct": round(rec_cap_o, 2),
            "mean_area_km2": round(float(merged_c["area_km2_m"].mean()), 1),
            "median_area_km2": round(float(merged_c["area_km2_m"].median()), 1),
            "mean_area_red_pct": round(float(mean_area_red_pct), 2),
            "median_area_red_pct": round(float(med_area_red_pct), 2),
            "area_diff_p": round(diff_area["p_value"], 4),
            "us_n": int(len(us_sub)),
            "us_span_km": round(float(us_sub["us_span_km_m"].mean()), 1) if len(us_sub) else float("nan"),
            "ofcl_us_span_km": round(float(us_sub["us_span_km_o"].mean()), 1) if len(us_sub) else float("nan"),
            "us_span_red_pct": round(float(us_pct_red), 2),
            "us_span_diff_p": round(diff_us["p_value"], 4),
            "winkler_km": round(float(merged_c["winkler_km_m"].mean()), 2),
            "ofcl_winkler_km": round(float(merged_c["winkler_km_o"].mean()), 2),
            "winkler_delta_km": round(diff_wink["diff_mean"], 2),
            "winkler_p": round(diff_wink["p_value"], 4),
            "mean_aspect_ratio": round(float(c_df["aspect_ratio"].mean()), 3),
        }

        # Landfall probability metrics (All-basin and US)
        for key, prob_arr, y_col, clim_map, ref_o_arr, ref_t_arr in (
            ("landfall_all", prob_lf, f"y_lf_{tau}h", train_clim_lf, None, None),
            ("landfall_us", prob_us_lf, f"y_us_lf_{tau}h", train_clim_us, ofcl_us_probs, tvcn_us_probs),
        ):
            if prob_arr is None:
                continue
            y = df_val[y_col].to_numpy(dtype=np.float64)
            pr = np.clip(prob_arr[:, k].astype(np.float64), 1e-6, 1.0 - 1e-6)
            ml = np.isfinite(y) & np.isfinite(pr)
            if ml.sum() == 0 or len(np.unique(y[ml])) < 2:
                continue
            bs = float(brier_score_loss(y[ml], pr[ml]))
            bs_clim = float(np.mean((y[ml] - clim_map[tau]) ** 2))
            bss = 1.0 - bs / max(bs_clim, 1e-9)
            auc = float(roc_auc_score(y[ml], pr[ml]))
            rec: dict[str, Any] = {
                "n_cycles": int(ml.sum()),
                "n_pos": int(y[ml].sum()),
                "brier": round(bs, 5),
                "bss": round(bss, 4),
                "roc_auc": round(auc, 4),
            }
            if ref_o_arr is not None:
                po = np.clip(ref_o_arr[:, k].astype(np.float64), 1e-6, 1.0 - 1e-6)
                mo = ml & np.isfinite(po)
                df_bo = pd.DataFrame({
                    "storm_id": sids[mo],
                    "bm": (y[mo] - pr[mo]) ** 2,
                    "bo": (y[mo] - po[mo]) ** 2,
                })
                dbo = paired_storm_bootstrap_diff(df_bo, "bm", "bo", n_boot=n_boot, seed=400 + tau)
                rec["brier_delta_vs_ofcl"] = round(dbo["diff_mean"], 5)
                rec["brier_p_vs_ofcl"] = round(dbo["p_value"], 4)
            if ref_t_arr is not None:
                pt = np.clip(ref_t_arr[:, k].astype(np.float64), 1e-6, 1.0 - 1e-6)
                mt = ml & np.isfinite(pt)
                df_bt = pd.DataFrame({
                    "storm_id": sids[mt],
                    "bm": (y[mt] - pr[mt]) ** 2,
                    "bt": (y[mt] - pt[mt]) ** 2,
                })
                dbt = paired_storm_bootstrap_diff(df_bt, "bm", "bt", n_boot=n_boot, seed=450 + tau)
                rec["brier_delta_vs_tvcn"] = round(dbt["diff_mean"], 5)
                rec["brier_p_vs_tvcn"] = round(dbt["p_value"], 4)
            out[key][str(tau)] = rec

    return out
