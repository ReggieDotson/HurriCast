"""Phase 4 Validation Evaluation, Publication Figure, Report & Model Freeze Manifest.

Evaluates H0 (OFCL, TVCN, AVNI, CLP5), H1 (Pure Satellite), H2 (+ Synoptic Pressure),
H3 (+ Causal OISST), H4_spread_only (Operational Spread Control), and H4 (Imagery + Consensus Fusion)
STRICTLY on Validation (2017-2020) using paired storm-block bootstrap (B = 2,000).

STRICT ANTI-LEAKAGE GUARD: Sealed Test (2021-2025) is NEVER touched.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.ops import unary_union
from sklearn.metrics import brier_score_loss

from hurricast.data.geo import (
    AtlanticCoastGeometry,
    along_cross_track_km,
    geodesic_circle_polygon,
    haversine_km,
    polygon_area_km2,
)
from hurricast.eval.baselines import (
    fast_roc_auc,
    paired_storm_bootstrap_diff,
    storm_block_bootstrap,
)
from hurricast.models.features import LEADS_H

VAL_YEARS = (2017, 2018, 2019, 2020)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_cumulative_cone_poly(
    lat0: float,
    lon0: float,
    pts: list[tuple[float, float, float]],
):
    """Build cumulative track-cone polygon matching Phase 3 OFCL cone geometry."""
    polys = [geodesic_circle_polygon(lat0, lon0, 15.0, n_pts=24)]
    prev_lat, prev_lon, prev_r = lat0, lon0, 15.0
    for lat, lon, r in pts:
        if not (np.isfinite(lat) and np.isfinite(lon) and np.isfinite(r) and r > 0):
            continue
        c_poly = geodesic_circle_polygon(lat, lon, float(r), n_pts=32)
        polys.append(c_poly)
        prev_poly = geodesic_circle_polygon(prev_lat, prev_lon, float(prev_r), n_pts=24)
        polys.append(unary_union([prev_poly, c_poly]).convex_hull)
        prev_lat, prev_lon, prev_r = lat, lon, float(r)
    return unary_union(polys)


def evaluate_model_on_val(
    model_name: str,
    df_val: pd.DataFrame,
    atcf_val: pd.DataFrame,
    pred_lat: np.ndarray,
    pred_lon: np.ndarray,
    radius_km: np.ndarray,
    prob_lf: np.ndarray,
    prob_us_lf: np.ndarray,
    train_clim_lf: dict[int, float],
    train_clim_us: dict[int, float],
    coast: AtlanticCoastGeometry,
    ofcl_cone_cache: dict[int, pd.DataFrame],
    n_boot: int = 2000,
) -> tuple[dict, dict[int, pd.DataFrame]]:
    """Compute track, dynamic 67% cone, coastal span, and landfall metrics on Val (2017-2020)."""
    assert set(df_val["year"].unique()).issubset(set(VAL_YEARS)), "Anti-leakage guard: non-val years detected!"

    out: dict = {
        "model": model_name,
        "track": {},
        "cone": {},
        "landfall_all": {},
        "landfall_us": {},
    }
    per_lead_cone_dfs: dict[int, pd.DataFrame] = {}

    lat0 = df_val["lat0"].to_numpy(dtype=np.float64)
    lon0 = df_val["lon0"].to_numpy(dtype=np.float64)
    sids = df_val["storm_id"].to_numpy()
    t0s = df_val["t0_utc"].to_numpy()

    for k, tau in enumerate(LEADS_H):
        t_lat = df_val[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon = df_val[f"lon_{tau}h"].to_numpy(dtype=np.float64)
        p_lat = pred_lat[:, k].astype(np.float64)
        p_lon = pred_lon[:, k].astype(np.float64)
        r_km = radius_km[:, k].astype(np.float64)

        ofcl_lat = atcf_val[f"OFCL_lat_{tau}h"].to_numpy(dtype=np.float64)
        ofcl_lon = atcf_val[f"OFCL_lon_{tau}h"].to_numpy(dtype=np.float64)

        m = np.isfinite(t_lat) & np.isfinite(t_lon) & np.isfinite(p_lat) & np.isfinite(p_lon)
        err = haversine_km(p_lat[m], p_lon[m], t_lat[m], t_lon[m])
        ac = [along_cross_track_km(float(a), float(b), float(c), float(d), float(e), float(f)) for a,b,c,d,e,f in zip(lat0[m], lon0[m], t_lat[m], t_lon[m], p_lat[m], p_lon[m])]
        along = np.array([x[0] for x in ac], dtype=np.float64)
        cross = np.array([x[1] for x in ac], dtype=np.float64)

        trk_df = pd.DataFrame({
            "storm_id": sids[m],
            "err_km": err,
            "along_abs": np.abs(along),
            "cross_abs": np.abs(cross),
        })
        boot_err = storm_block_bootstrap(trk_df, lambda x: float(np.mean(x)), n_boot=n_boot, seed=100 + tau, cols=("err_km",))

        m_pair = m & np.isfinite(ofcl_lat) & np.isfinite(ofcl_lon)
        pair_df = pd.DataFrame({
            "storm_id": sids[m_pair],
            "m_err": haversine_km(p_lat[m_pair], p_lon[m_pair], t_lat[m_pair], t_lon[m_pair]),
            "o_err": haversine_km(ofcl_lat[m_pair], ofcl_lon[m_pair], t_lat[m_pair], t_lon[m_pair]),
        })
        diff_ofcl = paired_storm_bootstrap_diff(pair_df, "m_err", "o_err", n_boot=n_boot, seed=200 + tau)

        out["track"][str(tau)] = {
            "n_cycles": int(m.sum()),
            "n_storms": int(trk_df["storm_id"].nunique()),
            "mean_km": boot_err["point"],
            "ci95_low": boot_err["ci95_low"],
            "ci95_high": boot_err["ci95_high"],
            "median_km": float(np.median(err)) if len(err) else float("nan"),
            "along_mae_km": float(np.nanmean(np.abs(along))) if len(along) else float("nan"),
            "cross_mae_km": float(np.nanmean(np.abs(cross))) if len(cross) else float("nan"),
            "delta_vs_ofcl_km": diff_ofcl["diff_mean"],
            "delta_vs_ofcl_ci95": [diff_ofcl["ci95_low"], diff_ofcl["ci95_high"]],
            "delta_vs_ofcl_p": diff_ofcl["p_value"],
            "n_paired_ofcl": diff_ofcl["n_cycles"],
        }

        m_cone = m_pair & np.isfinite(r_km) & (r_km > 0)
        idx_cone = np.where(m_cone)[0]
        rows_cone = []
        for idx in idx_cone:
            pts = [(float(pred_lat[idx, j]), float(pred_lon[idx, j]), float(radius_km[idx, j])) for j in range(k + 1)]
            poly = _build_cumulative_cone_poly(float(lat0[idx]), float(lon0[idx]), pts)
            area = polygon_area_km2(poly)
            atl_span = coast.corridor_coast_span_km(poly, us_only=False)
            us_span = coast.corridor_coast_span_km(poly, us_only=True)
            e_i = float(haversine_km(p_lat[idx], p_lon[idx], t_lat[idx], t_lon[idx]))
            cap_i = 1.0 if e_i <= r_km[idx] else 0.0
            rows_cone.append({
                "row_idx": int(idx),
                "storm_id": str(sids[idx]),
                "t0_utc": str(t0s[idx]),
                "radius_km": float(r_km[idx]),
                "captured": cap_i,
                "area_km2": float(area),
                "atl_span_km": float(atl_span),
                "us_span_km": float(us_span),
            })
        c_df = pd.DataFrame(rows_cone)
        per_lead_cone_dfs[tau] = c_df

        boot_cap = storm_block_bootstrap(c_df, lambda x: float(np.mean(x)), n_boot=n_boot, seed=300 + tau, cols=("captured",))
        boot_area = storm_block_bootstrap(c_df, lambda x: float(np.mean(x)), n_boot=n_boot, seed=310 + tau, cols=("area_km2",))

        ofcl_c = ofcl_cone_cache[tau]
        merged_c = c_df.merge(
            ofcl_c[["row_idx", "area_km2", "atl_span_km", "us_span_km", "radius_km", "captured"]],
            on="row_idx",
            suffixes=("_m", "_o"),
        )
        diff_area = paired_storm_bootstrap_diff(merged_c, "area_km2_m", "area_km2_o", n_boot=n_boot, seed=320 + tau)
        area_pct_red = (
            100.0 * (1.0 - merged_c["area_km2_m"].mean() / max(merged_c["area_km2_o"].mean(), 1.0))
            if len(merged_c)
            else float("nan")
        )

        us_sub = merged_c[merged_c["us_span_km_o"] > 0.0].copy()
        atl_sub = merged_c[merged_c["atl_span_km_o"] > 0.0].copy()
        diff_us = paired_storm_bootstrap_diff(us_sub, "us_span_km_m", "us_span_km_o", n_boot=n_boot, seed=330 + tau)
        diff_atl = paired_storm_bootstrap_diff(atl_sub, "atl_span_km_m", "atl_span_km_o", n_boot=n_boot, seed=340 + tau)
        us_pct_red = (
            100.0 * (1.0 - us_sub["us_span_km_m"].mean() / max(us_sub["us_span_km_o"].mean(), 1.0))
            if len(us_sub)
            else float("nan")
        )
        atl_pct_red = (
            100.0 * (1.0 - atl_sub["atl_span_km_m"].mean() / max(atl_sub["atl_span_km_o"].mean(), 1.0))
            if len(atl_sub)
            else float("nan")
        )

        out["cone"][str(tau)] = {
            "n_cycles": int(len(merged_c)),
            "n_storms": int(merged_c["storm_id"].nunique()),
            "mean_radius_km": float(merged_c["radius_km_m"].mean()),
            "ofcl_mean_radius_km": float(merged_c["radius_km_o"].mean()),
            "capture_rate": boot_cap["point"],
            "capture_ci95": [boot_cap["ci95_low"], boot_cap["ci95_high"]],
            "ofcl_capture_rate": float(merged_c["captured_o"].mean()),
            "mean_area_km2": boot_area["point"],
            "ofcl_mean_area_km2": float(merged_c["area_km2_o"].mean()),
            "area_pct_reduction_vs_ofcl": float(area_pct_red),
            "area_diff_km2_vs_ofcl": diff_area["diff_mean"],
            "area_diff_p": diff_area["p_value"],
            "n_us_coast_cycles": int(len(us_sub)),
            "us_span_km": float(us_sub["us_span_km_m"].mean()) if len(us_sub) else float("nan"),
            "ofcl_us_span_km": float(us_sub["us_span_km_o"].mean()) if len(us_sub) else float("nan"),
            "us_span_pct_reduction_vs_ofcl": float(us_pct_red),
            "us_span_diff_km": diff_us["diff_mean"],
            "us_span_diff_ci95": [diff_us["ci95_low"], diff_us["ci95_high"]],
            "us_span_diff_p": diff_us["p_value"],
            "n_atl_coast_cycles": int(len(atl_sub)),
            "atl_span_km": float(atl_sub["atl_span_km_m"].mean()) if len(atl_sub) else float("nan"),
            "ofcl_atl_span_km": float(atl_sub["atl_span_km_o"].mean()) if len(atl_sub) else float("nan"),
            "atl_span_pct_reduction_vs_ofcl": float(atl_pct_red),
            "atl_span_diff_p": diff_atl["p_value"],
        }

        for key_out, y_col, probs, clim_map in (
            ("landfall_all", f"y_lf_{tau}h", prob_lf[:, k], train_clim_lf),
            ("landfall_us", f"y_us_lf_{tau}h", prob_us_lf[:, k], train_clim_us),
        ):
            y = df_val[y_col].to_numpy(dtype=np.int32)
            p = np.clip(probs.astype(np.float64), 0.0, 1.0)
            valid_p = np.isfinite(p)
            sub_df = pd.DataFrame({"storm_id": sids[valid_p], "y": y[valid_p], "p": p[valid_p]})
            yy = sub_df["y"].to_numpy()
            pp = sub_df["p"].to_numpy()
            brier = float(brier_score_loss(yy, pp))
            brier_clim = float(np.mean((yy - clim_map[tau]) ** 2))
            bss = 1.0 - brier / brier_clim if brier_clim > 0 else float("nan")
            boot_brier = storm_block_bootstrap(sub_df, lambda a, b: float(np.mean((a - b) ** 2)), n_boot=n_boot, seed=400 + tau, cols=("y", "p"))
            boot_auc = storm_block_bootstrap(sub_df, fast_roc_auc, n_boot=n_boot, seed=410 + tau, cols=("y", "p"))
            pred_bin = (pp >= 0.5).astype(np.int32)
            tp = int(((yy == 1) & (pred_bin == 1)).sum())
            fp = int(((yy == 0) & (pred_bin == 1)).sum())
            fn = int(((yy == 1) & (pred_bin == 0)).sum())
            tn = int(((yy == 0) & (pred_bin == 0)).sum())
            out[key_out][str(tau)] = {
                "n_cycles": int(len(sub_df)),
                "n_pos": int(yy.sum()),
                "brier": brier,
                "brier_ci95": [boot_brier["ci95_low"], boot_brier["ci95_high"]],
                "bss_vs_train_clim": float(bss),
                "roc_auc": boot_auc["point"],
                "roc_auc_ci95": [boot_auc["ci95_low"], boot_auc["ci95_high"]],
                "pod_at_0p5": tp / (tp + fn) if (tp + fn) > 0 else float("nan"),
                "fpr_at_0p5": fp / (fp + tn) if (fp + tn) > 0 else float("nan"),
            }

    return out, per_lead_cone_dfs


def build_ofcl_cone_cache(
    df_val: pd.DataFrame,
    atcf_val: pd.DataFrame,
    coast: AtlanticCoastGeometry,
    cone_radii: dict[int, dict[int, float]],
) -> dict[int, pd.DataFrame]:
    """Precompute OFCL year-specific causal 67% cone area & coastal spans for exact pairing."""
    cache: dict[int, pd.DataFrame] = {}
    lat0 = df_val["lat0"].to_numpy(dtype=np.float64)
    lon0 = df_val["lon0"].to_numpy(dtype=np.float64)
    sids = df_val["storm_id"].to_numpy()
    years = df_val["year"].to_numpy(dtype=np.int32)

    for k, tau in enumerate(LEADS_H):
        t_lat = df_val[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon = df_val[f"lon_{tau}h"].to_numpy(dtype=np.float64)
        o_lat = atcf_val[f"OFCL_lat_{tau}h"].to_numpy(dtype=np.float64)
        o_lon = atcf_val[f"OFCL_lon_{tau}h"].to_numpy(dtype=np.float64)
        m = np.isfinite(t_lat) & np.isfinite(t_lon) & np.isfinite(o_lat) & np.isfinite(o_lon)
        rows = []
        for idx in np.where(m)[0]:
            yr = int(years[idx])
            pts = []
            for j in range(k + 1):
                tj = LEADS_H[j]
                la = float(atcf_val[f"OFCL_lat_{tj}h"].iloc[idx])
                lo = float(atcf_val[f"OFCL_lon_{tj}h"].iloc[idx])
                rj = cone_radii[yr][tj]
                pts.append((la, lo, rj))
            poly = _build_cumulative_cone_poly(float(lat0[idx]), float(lon0[idx]), pts)
            r_tau = cone_radii[yr][tau]
            err = float(haversine_km(o_lat[idx], o_lon[idx], t_lat[idx], t_lon[idx]))
            rows.append({
                "row_idx": int(idx),
                "storm_id": str(sids[idx]),
                "radius_km": r_tau,
                "captured": 1.0 if err <= r_tau else 0.0,
                "area_km2": float(polygon_area_km2(poly)),
                "atl_span_km": float(coast.corridor_coast_span_km(poly, us_only=False)),
                "us_span_km": float(coast.corridor_coast_span_km(poly, us_only=True)),
            })
        cache[tau] = pd.DataFrame(rows)
    return cache


def plot_phase4_verification_figure(
    results: dict[str, dict],
    df_val: pd.DataFrame,
    atcf_val: pd.DataFrame,
    h4_val: dict[str, np.ndarray],
    coast: AtlanticCoastGeometry,
    cone_radii: dict[int, dict[int, float]],
    out_path: str | Path,
) -> None:
    """Generate publication-grade 4-panel Phase 4 Validation verification figure."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=160)
    plt.rcParams.update({"font.size": 10})
    leads = list(LEADS_H)

    ax = axes[0, 0]
    h4_area_red = [results["H4"]["cone"][str(t)]["area_pct_reduction_vs_ofcl"] for t in leads]
    h4_us_red = [results["H4"]["cone"][str(t)]["us_span_pct_reduction_vs_ofcl"] for t in leads]
    sp_area_red = [results["H4_spread_only"]["cone"][str(t)]["area_pct_reduction_vs_ofcl"] for t in leads]
    sp_us_red = [results["H4_spread_only"]["cone"][str(t)]["us_span_pct_reduction_vs_ofcl"] for t in leads]

    x = np.arange(len(leads))
    w = 0.20
    ax.bar(x - 1.5 * w, h4_area_red, width=w, color="#1b6ca8", label="H4 Cone Area Red. (%)")
    ax.bar(x - 0.5 * w, h4_us_red, width=w, color="#0f9d58", label="H4 US Coast Span Red. (%)")
    ax.bar(x + 0.5 * w, sp_area_red, width=w, color="#90caf9", label="H4-NoImg Area Red. (%)")
    ax.bar(x + 1.5 * w, sp_us_red, width=w, color="#a5d6a7", label="H4-NoImg US Span Red. (%)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}h" for t in leads])
    ax.set_ylabel("% Reduction vs. NHC Official 67% Cone")
    ax.set_title("(a) Dynamic 67% Cone & US Coastline Shrinkage (Val 2017-2020)", fontweight="bold")
    ax.legend(fontsize=8, loc="best")
    ax.grid(axis="y", alpha=0.3)

    for i, t in enumerate(leads):
        cap = results["H4"]["cone"][str(t)]["capture_rate"] * 100.0
        y_pos = max(h4_area_red[i], h4_us_red[i], 2.0) + 1.5
        ax.text(i - w, y_pos, f"cap\n{cap:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#1b6ca8", fontweight="bold")

    ax = axes[0, 1]
    palette = {
        "OFCL": ("#222222", "--", "o"),
        "H1": ("#d95f02", "-", "^"),
        "H2": ("#7570b3", "-", "s"),
        "H3": ("#e7298a", "-", "D"),
        "H4": ("#1b6ca8", "-", "o"),
    }
    for m_name, (col, ls, mk) in palette.items():
        if m_name not in results:
            continue
        ys = [results[m_name]["track"][str(t)]["mean_km"] for t in leads]
        ax.plot(leads, ys, color=col, linestyle=ls, marker=mk, lw=2.0, label=m_name)
    ax.set_xticks(leads)
    ax.set_xticklabels([f"{t}h" for t in leads])
    ax.set_ylabel("Mean Track Error (km)")
    ax.set_title("(b) Track Forecast Error Across Ablation Ladder (Val 2017-2020)", fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for m_name, (col, ls, mk) in palette.items():
        if m_name not in results:
            continue
        ys = [results[m_name]["landfall_us"][str(t)]["brier"] for t in leads]
        ax.plot(leads, ys, color=col, linestyle=ls, marker=mk, lw=2.0, label=f"{m_name}")
    ax.set_xticks(leads)
    ax.set_xticklabels([f"{t}h" for t in leads])
    ax.set_ylabel("US Landfall Brier Score (Lower = Better)")
    ax.set_title("(c) US Landfall Probability Skill (Brier Score, Val 2017-2020)", fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    chosen_idx = None
    chosen_label = ""
    for sid, label in [("AL132020", "Hurricane Laura (2020)"), ("AL142018", "Hurricane Michael (2018)"), ("AL112017", "Hurricane Irma (2017)")]:
        sub_i = df_val.index[
            (df_val["storm_id"] == sid)
            & (df_val["first_us_lf_lead_h"] >= 48.0)
            & (df_val["first_us_lf_lead_h"] <= 84.0)
            & np.isfinite(atcf_val["OFCL_lat_72h"])
            & np.isfinite(h4_val["pred_lat"][:, 2])
        ].tolist()
        if sub_i:
            chosen_idx = sub_i[len(sub_i) // 2]
            chosen_label = label
            break

    if chosen_idx is not None:
        row = df_val.iloc[chosen_idx]
        yr = int(row["year"])
        l0, n0 = float(row["lat0"]), float(row["lon0"])
        ofcl_pts = [
            (float(atcf_val[f"OFCL_lat_{t}h"].iloc[chosen_idx]), float(atcf_val[f"OFCL_lon_{t}h"].iloc[chosen_idx]), cone_radii[yr][t])
            for t in (24, 48, 72)
        ]
        h4_pts = [
            (float(h4_val["pred_lat"][chosen_idx, j]), float(h4_val["pred_lon"][chosen_idx, j]), float(h4_val["cal_radius_km"][chosen_idx, j]))
            for j in range(3)
        ]
        poly_o = _build_cumulative_cone_poly(l0, n0, ofcl_pts)
        poly_h = _build_cumulative_cone_poly(l0, n0, h4_pts)

        for geom in getattr(coast.basin_coast, "geoms", [coast.basin_coast]):
            xs, ys = geom.xy
            ax.plot(xs, ys, color="#666666", lw=0.8, zorder=1)
        for geom in getattr(coast.us_coast, "geoms", [coast.us_coast]):
            xs, ys = geom.xy
            ax.plot(xs, ys, color="#222222", lw=1.2, zorder=2)

        def _plot_poly(poly, fc, ec, label, z):
            geoms = getattr(poly, "geoms", [poly])
            first = True
            for g in geoms:
                xs, ys = g.exterior.xy
                ax.fill(xs, ys, facecolor=fc, edgecolor=ec, lw=1.6, alpha=0.35, label=label if first else None, zorder=z)
                first = False

        _plot_poly(poly_o, "#e53935", "#b71c1c", f"NHC Official 72h Cone ({polygon_area_km2(poly_o)/1e3:.0f}k km2)", 3)
        _plot_poly(poly_h, "#1e88e5", "#0d47a1", f"HurriCast H4 72h Cone ({polygon_area_km2(poly_h)/1e3:.0f}k km2)", 4)

        storm_rows = df_val[df_val["storm_id"] == row["storm_id"]].sort_values("t0_utc")
        ax.plot(storm_rows["lon0"], storm_rows["lat0"], color="black", lw=2.0, linestyle="-", label="Actual HURDAT2 Track", zorder=5)
        ax.scatter([n0], [l0], color="gold", edgecolor="black", s=80, zorder=6, label="Issuance t0")
        ax.scatter([row["lon_72h"]], [row["lat_72h"]], color="lime", edgecolor="black", marker="*", s=140, zorder=7, label="Actual 72h Pos")

        ax.set_xlim(min(n0, float(row["lon_72h"])) - 8, max(n0, float(row["lon_72h"])) + 8)
        ax.set_ylim(min(l0, float(row["lat_72h"])) - 6, max(l0, float(row["lat_72h"])) + 7)
        t0_str = pd.Timestamp(row["t0_utc"]).strftime("%Y-%m-%d %HZ")
        ax.set_title(f"(d) Case Study: {chosen_label} - 72h Cone at {t0_str}", fontweight="bold")
        ax.set_xlabel("Longitude (deg E)")
        ax.set_ylabel("Latitude (deg N)")
        ax.legend(fontsize=7.5, loc="lower left")
        ax.grid(alpha=0.25)

    plt.suptitle("HurriCast Phase 4 - Causal Synoptic-Vision Ablation Ladder (Validation 2017-2020 Only)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def write_phase4_report(
    results: dict[str, dict],
    extraction_meta: dict,
    out_md: str | Path,
) -> None:
    """Write clean peer-review-grade Phase 4 Validation report."""
    lines = [
        "# HurriCast Phase 4 - Causal Hemisphere Imagery & Ablation Ladder (H1-H4)",
        "",
        "**Evaluated Split:** Validation ONLY (2017-2020, 85 storms, tropical/subtropical cycles)  ",
        "**Training Split:** 2001-2016 (266 storms, 7,836 cycles; 2008-2016 ATCF TVCN overlap for H4)  ",
        "**Sealed Test (2021-2025):** LOCKED_UNTOUCHED  ",
        "**Calibration:** Split-conformal 67% uncertainty scaling fit strictly on chronological year-blocked Train OOF residuals  ",
        "**Bootstrap:** Paired storm-block bootstrap, B = 2,000  ",
        f"**Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        "",
        "## 1. Track Error Progression Across the Ablation Ladder (2017-2020 Validation)",
        "",
        "| Model | 24h Mean km (dOFCL, p) | 48h Mean km (dOFCL, p) | 72h Mean km (dOFCL, p) | 96h Mean km (dOFCL, p) | 120h Mean km (dOFCL, p) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    order = [m for m in ("OFCL", "TVCN", "H1", "H2", "H3", "H4_spread_only", "H4") if m in results]
    for m in order:
        cells = []
        for t in LEADS_H:
            r = results[m]["track"][str(t)]
            if m == "OFCL":
                cells.append(f"{r['mean_km']:.1f}")
            else:
                cells.append(f"{r['mean_km']:.1f} ({r['delta_vs_ofcl_km']:+.1f}, p={r['delta_vs_ofcl_p']:.3f})")
        lines.append(f"| **{m}** | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 2. Dynamic 67% Cone Area & US Coastline Impact Corridor Shrinkage vs. NHC Official (2017-2020)",
        "",
        "| Model | Lead | Capture % (OFCL %) | Mean Area km2 (OFCL) | Area Red. % (p) | US Coast Span km (OFCL) | US Span Red. % (p) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ("H1", "H2", "H3", "H4_spread_only", "H4"):
        if m not in results:
            continue
        for t in LEADS_H:
            c = results[m]["cone"][str(t)]
            lines.append(
                f"| **{m}** | {t}h | {c['capture_rate']*100:.1f}% ({c['ofcl_capture_rate']*100:.1f}%) | "
                f"{c['mean_area_km2']:,.0f} ({c['ofcl_mean_area_km2']:,.0f}) | "
                f"{c['area_pct_reduction_vs_ofcl']:+.1f}% (p={c['area_diff_p']:.3f}) | "
                f"{c['us_span_km']:.0f} ({c['ofcl_us_span_km']:.0f}) | "
                f"{c['us_span_pct_reduction_vs_ofcl']:+.1f}% (p={c['us_span_diff_p']:.3f}) |"
            )

    lines += [
        "",
        "## 3. US Landfall vs. No-Landfall Probability Skill (2017-2020 Validation)",
        "",
        "| Model | 24h Brier / AUC | 48h Brier / AUC | 72h Brier / AUC | 96h Brier / AUC | 120h Brier / AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in order:
        cells = []
        for t in LEADS_H:
            r = results[m]["landfall_us"][str(t)]
            cells.append(f"{r['brier']:.4f} / {r['roc_auc']:.3f}")
        lines.append(f"| **{m}** | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 4. All-Basin Landfall vs. No-Landfall Probability Skill (2017-2020 Validation)",
        "",
        "| Model | 24h Brier / AUC | 48h Brier / AUC | 72h Brier / AUC | 96h Brier / AUC | 120h Brier / AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in order:
        cells = []
        for t in LEADS_H:
            r = results[m]["landfall_all"][str(t)]
            cells.append(f"{r['brier']:.4f} / {r['roc_auc']:.3f}")
        lines.append(f"| **{m}** | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 5. Verification Figure",
        "",
        "![HurriCast Phase 4 Validation Ablations](figures/phase4_val_ablations.png)",
        "",
    ]
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text("\n".join(lines), encoding="utf-8")
