"""Phase 3 (H0) Operational Baseline Audit on Validation (2017-2020 ONLY).

Computes peer-review-grade track, year-specific causal 67% cone, coastal corridor,
and landfall/no-landfall classification metrics for OFCL, TVCN, AVNI/GFSO, and CLP5/OCD5
with paired storm-block bootstrap 95% CIs (B = 2,000).

STRICT ANTI-LEAKAGE GUARD: Never evaluates on Sealed Test (2021-2025).
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import LineString
from shapely.ops import unary_union
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def fast_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC in pure numpy/scipy (~15x faster than sklearn inside bootstrap)."""
    n_pos = int(np.sum(y_true == 1))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score)
    sum_pos = float(np.sum(ranks[y_true == 1]))
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

from hurricast.data.geo import (
    AtlanticCoastGeometry,
    NM_TO_KM,
    along_cross_track_km,
    geodesic_circle_polygon,
    haversine_km,
    polygon_area_km2,
)

LEADS_H = (24, 48, 72, 96, 120)
VAL_YEARS = (2017, 2018, 2019, 2020)
TECHS_EVAL = ("OFCL", "TVCN", "AVNI", "GFSO", "CLP5", "OCD5")


def storm_block_bootstrap(
    df: pd.DataFrame,
    stat_fn,
    n_boot: int = 2000,
    seed: int = 42,
    cols: tuple[str, ...] | None = None,
) -> dict:
    """Resample whole storms with replacement using pre-extracted numpy arrays (fast)."""
    storms = df["storm_id"].unique()
    n_storms = len(storms)
    if cols is None:
        point = float(stat_fn(df))
    else:
        arrs = tuple(df[c].to_numpy() for c in cols)
        point = float(stat_fn(*arrs))
    if n_storms < 2 or math.isnan(point):
        return {"point": point, "ci95_low": float("nan"), "ci95_high": float("nan"), "n_storms": int(n_storms)}

    sids = df["storm_id"].to_numpy()
    if cols is not None:
        groups = [tuple(df[c].to_numpy()[sids == s] for c in cols) for s in storms]
        rng = np.random.default_rng(seed)
        vals = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            draw = rng.integers(0, n_storms, size=n_storms)
            sampled = tuple(np.concatenate([groups[i][k] for i in draw]) for k in range(len(cols)))
            vals[b] = stat_fn(*sampled)
    else:
        groups = [df.index[sids == s].to_numpy() for s in storms]
        rng = np.random.default_rng(seed)
        vals = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            draw = rng.integers(0, n_storms, size=n_storms)
            idx = np.concatenate([groups[i] for i in draw])
            vals[b] = stat_fn(df.loc[idx])
    valid = vals[np.isfinite(vals)]
    if len(valid) == 0:
        return {"point": point, "ci95_low": float("nan"), "ci95_high": float("nan"), "n_storms": int(n_storms)}
    return {
        "point": point,
        "ci95_low": float(np.percentile(valid, 2.5)),
        "ci95_high": float(np.percentile(valid, 97.5)),
        "n_storms": int(n_storms),
    }


def paired_storm_bootstrap_diff(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Paired storm-block bootstrap for mean(col_a - col_b) with 95% CI and two-sided p-value."""
    sub = df[["storm_id", col_a, col_b]].dropna()
    storms = sub["storm_id"].unique()
    n_storms = len(storms)
    if n_storms < 2:
        return {
            "diff_mean": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "p_value": float("nan"),
            "n_cycles": len(sub),
            "n_storms": int(n_storms),
        }

    diff_arr = (sub[col_a] - sub[col_b]).to_numpy(dtype=np.float64)
    point = float(np.mean(diff_arr))

    storm_diffs = []
    storm_ids = sub["storm_id"].to_numpy()
    for s in storms:
        m = storm_ids == s
        storm_diffs.append((float(np.sum(diff_arr[m])), int(np.sum(m))))
    sums = np.array([x[0] for x in storm_diffs], dtype=np.float64)
    cnts = np.array([x[1] for x in storm_diffs], dtype=np.float64)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_storms, size=(n_boot, n_storms))
    boot_means = sums[draws].sum(axis=1) / cnts[draws].sum(axis=1)

    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    p_pos = float(np.mean(boot_means >= 0.0))
    p_neg = float(np.mean(boot_means <= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "diff_mean": point,
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "p_value": p_val,
        "n_cycles": int(len(sub)),
        "n_storms": int(n_storms),
    }


def compute_causal_nhc_cone_radii(
    samples_df: pd.DataFrame,
    atcf_df: pd.DataFrame,
    target_years: tuple[int, ...] = VAL_YEARS,
) -> dict[int, dict[int, float]]:
    """Compute strictly causal year-specific NHC 67% cone radii (km) for each year Y.

    Uses the 66.67th percentile of OFCL Atlantic track errors over the preceding 5 years
    [Y-5, Y-1], matching the official NHC operational cone definition with zero leakage.
    """
    ofcl = atcf_df[atcf_df["tech"] == "OFCL"].copy()
    hist_samples = samples_df[
        (samples_df["year"] >= min(target_years) - 5)
        & (samples_df["year"] <= max(target_years) - 1)
        & (samples_df["is_tropical_subtropical"])
    ]
    fix_lookup = samples_df.set_index(["storm_id", "t0_utc"])[["lat0", "lon0"]].to_dict("index")

    ofcl_hist = ofcl[ofcl["year"].between(min(target_years) - 5, max(target_years) - 1)].copy()
    valid_cycles = set(zip(hist_samples["storm_id"], hist_samples["t0_utc"]))
    ofcl_hist = ofcl_hist[
        [k in valid_cycles for k in zip(ofcl_hist["storm_id"], ofcl_hist["t0_utc"])]
    ].copy()

    errs = []
    for row in ofcl_hist.itertuples(index=False):
        if row.tau_h == 0:
            continue
        t_ver = row.t0_utc + pd.Timedelta(hours=int(row.tau_h))
        obs = fix_lookup.get((row.storm_id, t_ver))
        if obs is None:
            continue
        e_km = float(haversine_km(obs["lat0"], obs["lon0"], row.fcst_lat, row.fcst_lon))
        errs.append((row.year, int(row.tau_h), e_km))
    err_df = pd.DataFrame(errs, columns=["year", "tau_h", "err_km"])

    radii_by_year: dict[int, dict[int, float]] = {}
    for y in target_years:
        win = err_df[err_df["year"].between(y - 5, y - 1)]
        radii_by_year[y] = {0: 0.0}
        for tau in (12, 24, 36, 48, 60, 72, 96, 120):
            sub = win[win["tau_h"] == tau]["err_km"]
            radii_by_year[y][tau] = float(np.percentile(sub, 66.67)) if len(sub) > 10 else float("nan")
    return radii_by_year


def build_nhc_cone_polygon(
    track_by_tau: dict[int, tuple[float, float]],
    radii_km: dict[int, float],
    max_tau: int,
):
    """Build official NHC cumulative cone polygon from tau=0 through max_tau."""
    taus_present = sorted(
        t for t in track_by_tau.keys()
        if 0 <= t <= max_tau and t in radii_km and not math.isnan(radii_km[t])
    )
    if len(taus_present) < 2:
        return None
    circles = []
    for t in taus_present:
        lat, lon = track_by_tau[t]
        r = max(radii_km[t], 5.0)
        circles.append(geodesic_circle_polygon(lat, lon, r, n_pts=36))
    hulls = []
    for i in range(len(circles) - 1):
        hulls.append(unary_union([circles[i], circles[i + 1]]).convex_hull)
    return unary_union(hulls)


def run_val_baseline_audit(
    samples_path: str | Path,
    atcf_path: str | Path,
    ne10_shp_path: str | Path,
    out_json_path: str | Path,
    out_md_path: str | Path,
    n_boot: int = 2000,
) -> dict:
    samples = pd.read_parquet(samples_path)
    atcf = pd.read_parquet(atcf_path)

    # STRICT ANTI-LEAKAGE CHECKS
    if (atcf["year"] >= 2021).any():
        raise ValueError("Anti-leakage violation: ATCF table contains Sealed Test years (>= 2021)!")

    train_samples = samples[(samples["split"] == "train") & (samples["is_tropical_subtropical"])].copy()
    val_samples = samples[(samples["split"] == "val") & (samples["is_tropical_subtropical"])].copy()
    assert set(val_samples["year"].unique()).issubset(set(VAL_YEARS))

    val_atcf = atcf[atcf["year"].isin(VAL_YEARS)].copy()
    geo = AtlanticCoastGeometry(ne10_shp_path)

    cone_radii = compute_causal_nhc_cone_radii(samples, atcf, VAL_YEARS)

    train_base_rates = {
        str(tau): {
            "all_basin": float(train_samples[f"y_lf_{tau}h"].mean()),
            "us": float(train_samples[f"y_us_lf_{tau}h"].mean()),
        }
        for tau in LEADS_H
    }

    track_results: dict[str, dict] = {}
    paired_vs_ofcl: dict[str, dict] = {}
    merged_by_tech_lead: dict[tuple[str, int], pd.DataFrame] = {}

    for tech in TECHS_EVAL:
        track_results[tech] = {}
        t_df = val_atcf[val_atcf["tech"] == tech]
        for tau in LEADS_H:
            sub = t_df[t_df["tau_h"] == tau].merge(
                val_samples[
                    ["storm_id", "year", "t0_utc", "lat0", "lon0", f"lat_{tau}h", f"lon_{tau}h"]
                ],
                on=["storm_id", "year", "t0_utc"],
                how="inner",
            )
            sub = sub.dropna(subset=[f"lat_{tau}h", f"lon_{tau}h"]).copy()
            if sub.empty:
                track_results[tech][str(tau)] = {"n_cycles": 0, "n_storms": 0}
                continue

            sub["err_km"] = haversine_km(
                sub[f"lat_{tau}h"].to_numpy(),
                sub[f"lon_{tau}h"].to_numpy(),
                sub["fcst_lat"].to_numpy(),
                sub["fcst_lon"].to_numpy(),
            )
            alongs = []
            crosses = []
            for r in sub.itertuples(index=False):
                a, c = along_cross_track_km(
                    r.lat0, r.lon0, getattr(r, f"lat_{tau}h"), getattr(r, f"lon_{tau}h"), r.fcst_lat, r.fcst_lon
                )
                alongs.append(a)
                crosses.append(c)
            sub["along_km"] = alongs
            sub["cross_km"] = crosses
            merged_by_tech_lead[(tech, tau)] = sub

            boot_mean = storm_block_bootstrap(sub, lambda a: float(np.mean(a)), n_boot=n_boot, seed=100 + tau, cols=("err_km",))
            boot_med = storm_block_bootstrap(sub, lambda a: float(np.median(a)), n_boot=n_boot, seed=200 + tau, cols=("err_km",))

            track_results[tech][str(tau)] = {
                "n_cycles": int(len(sub)),
                "n_storms": int(sub["storm_id"].nunique()),
                "mean_km": boot_mean["point"],
                "mean_km_ci95": [boot_mean["ci95_low"], boot_mean["ci95_high"]],
                "mean_nm": boot_mean["point"] / NM_TO_KM,
                "median_km": boot_med["point"],
                "median_km_ci95": [boot_med["ci95_low"], boot_med["ci95_high"]],
                "p67_km": float(np.percentile(sub["err_km"], 66.67)),
                "along_bias_km": float(np.nanmean(sub["along_km"])),
                "along_mae_km": float(np.nanmean(np.abs(sub["along_km"]))),
                "cross_bias_km": float(np.nanmean(sub["cross_km"])),
                "cross_mae_km": float(np.nanmean(np.abs(sub["cross_km"]))),
            }

    for tech in ("TVCN", "AVNI", "GFSO", "CLP5", "OCD5"):
        paired_vs_ofcl[tech] = {}
        for tau in LEADS_H:
            df_ofcl = merged_by_tech_lead.get(("OFCL", tau))
            df_t = merged_by_tech_lead.get((tech, tau))
            if df_ofcl is None or df_t is None:
                continue
            pair = df_ofcl[["storm_id", "t0_utc", "err_km"]].merge(
                df_t[["storm_id", "t0_utc", "err_km"]],
                on=["storm_id", "t0_utc"],
                suffixes=("_ofcl", "_tech"),
            )
            paired_vs_ofcl[tech][str(tau)] = paired_storm_bootstrap_diff(
                pair, "err_km_tech", "err_km_ofcl", n_boot=n_boot, seed=300 + tau
            )

    # 3. NHC 67% Cone Capture Rate, Cone Area, & Coastal Impact Corridor Span
    ofcl_grouped = {}
    for (sid, t0), grp in val_atcf[val_atcf["tech"] == "OFCL"].groupby(["storm_id", "t0_utc"]):
        ofcl_grouped[(sid, t0)] = {
            int(r.tau_h): (float(r.fcst_lat), float(r.fcst_lon)) for r in grp.itertuples(index=False)
        }

    cone_results: dict[str, dict] = {}
    for tau in LEADS_H:
        sub = merged_by_tech_lead[("OFCL", tau)].copy()
        sub["cone_radius_km"] = [cone_radii[int(y)][tau] for y in sub["year"]]
        sub["in_cone"] = (sub["err_km"] <= sub["cone_radius_km"]).astype(float)

        cone_areas = []
        coast_spans = []
        us_coast_spans = []
        for r in sub.itertuples(index=False):
            trk = ofcl_grouped.get((r.storm_id, r.t0_utc), {})
            poly = build_nhc_cone_polygon(trk, cone_radii[int(r.year)], tau)
            if poly is not None and not poly.is_empty:
                cone_areas.append(polygon_area_km2(poly))
                if geo.basin_land_prep.intersects(poly):
                    coast_spans.append(geo.corridor_coast_span_km(poly, us_only=False))
                    us_coast_spans.append(geo.corridor_coast_span_km(poly, us_only=True) if geo.us_land_prep.intersects(poly) else 0.0)
                else:
                    coast_spans.append(0.0)
                    us_coast_spans.append(0.0)
            else:
                cone_areas.append(np.nan)
                coast_spans.append(np.nan)
                us_coast_spans.append(np.nan)

        sub["cone_area_km2"] = cone_areas
        sub["coast_span_km"] = coast_spans
        sub["us_coast_span_km"] = us_coast_spans

        boot_cap = storm_block_bootstrap(sub, lambda a: float(np.mean(a)), n_boot=n_boot, seed=400 + tau, cols=("in_cone",))
        coast_pos = sub[sub["coast_span_km"] > 0]
        us_pos = sub[sub["us_coast_span_km"] > 0]

        cone_results[str(tau)] = {
            "n_cycles": int(len(sub)),
            "n_storms": int(sub["storm_id"].nunique()),
            "mean_radius_km": float(sub["cone_radius_km"].mean()),
            "mean_radius_nm": float(sub["cone_radius_km"].mean() / NM_TO_KM),
            "circle_area_km2": float(np.mean(np.pi * (sub["cone_radius_km"] ** 2))),
            "cumulative_cone_area_mean_km2": float(np.nanmean(sub["cone_area_km2"])),
            "cumulative_cone_area_median_km2": float(np.nanmedian(sub["cone_area_km2"])),
            "capture_rate": boot_cap["point"],
            "capture_rate_ci95": [boot_cap["ci95_low"], boot_cap["ci95_high"]],
            "coast_intersecting_cycles": int(len(coast_pos)),
            "coast_span_mean_km_when_hit": float(coast_pos["coast_span_km"].mean()) if len(coast_pos) else 0.0,
            "coast_span_median_km_when_hit": float(coast_pos["coast_span_km"].median()) if len(coast_pos) else 0.0,
            "us_coast_intersecting_cycles": int(len(us_pos)),
            "us_coast_span_mean_km_when_hit": float(us_pos["us_coast_span_km"].mean()) if len(us_pos) else 0.0,
        }

    # 4. Landfall vs. No-Landfall Classification Skill
    landfall_results: dict[str, dict] = {}
    val_index = val_samples.set_index(["storm_id", "t0_utc"])

    for tech in ("OFCL", "TVCN", "AVNI", "GFSO", "CLP5", "OCD5"):
        landfall_results[tech] = {}
        t_df = val_atcf[val_atcf["tech"] == tech]
        tracks = {}
        for (sid, t0), grp in t_df.groupby(["storm_id", "t0_utc"]):
            if (sid, t0) not in val_index.index:
                continue
            pts = sorted((int(r.tau_h), float(r.fcst_lat), float(r.fcst_lon)) for r in grp.itertuples(index=False))
            tracks[(sid, t0)] = pts

        for tau in LEADS_H:
            rows_lf = []
            for (sid, t0), pts in tracks.items():
                sub_pts = [(lat, lon) for h, lat, lon in pts if 0 <= h <= tau]
                if len(sub_pts) < 2:
                    continue
                srow = val_index.loc[(sid, t0)]
                year = int(srow["year"])
                y_true = int(srow[f"y_lf_{tau}h"])
                y_us_true = int(srow[f"y_us_lf_{tau}h"])

                ls = LineString([(lon, lat) for lat, lon in sub_pts])
                hit_all = int(geo.basin_land_prep.intersects(ls))
                hit_us = int(geo.us_land_prep.intersects(ls))

                if hit_all:
                    dist_all_km = 0.0
                else:
                    d_deg = geo.distance_to_coast_deg(ls, us_only=False)
                    mid_lat = float(np.mean([p[0] for p in sub_pts]))
                    dist_all_km = float(d_deg * 111.2 * math.cos(math.radians(mid_lat * 0.5)))

                r_cone = cone_radii[year][tau]
                prob_all = float(math.exp(-0.5 * (dist_all_km / max(r_cone, 1.0)) ** 2))

                if hit_us:
                    dist_us_km = 0.0
                else:
                    d_deg_us = geo.distance_to_coast_deg(ls, us_only=True)
                    mid_lat = float(np.mean([p[0] for p in sub_pts]))
                    dist_us_km = float(d_deg_us * 111.2 * math.cos(math.radians(mid_lat * 0.5)))
                prob_us = float(math.exp(-0.5 * (dist_us_km / max(r_cone, 1.0)) ** 2))

                rows_lf.append(
                    {
                        "storm_id": sid,
                        "y_all": y_true,
                        "pred_all": hit_all,
                        "prob_all": prob_all,
                        "y_us": y_us_true,
                        "pred_us": hit_us,
                        "prob_us": prob_us,
                    }
                )

            lf_df = pd.DataFrame(rows_lf)
            if lf_df.empty:
                continue

            def _cls_metrics(y_col: str, p_col: str, prob_col: str, base_rate: float) -> dict:
                y = lf_df[y_col].to_numpy()
                pred = lf_df[p_col].to_numpy()
                prob = lf_df[prob_col].to_numpy()
                tp = int(((y == 1) & (pred == 1)).sum())
                fp = int(((y == 0) & (pred == 1)).sum())
                fn = int(((y == 1) & (pred == 0)).sum())
                tn = int(((y == 0) & (pred == 0)).sum())
                hit_rate = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
                far_rate = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
                far_ratio = fp / (tp + fp) if (tp + fp) > 0 else float("nan")
                csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan")

                brier_det = float(brier_score_loss(y, pred))
                brier_prob = float(brier_score_loss(y, prob))
                brier_clim = float(np.mean((y - base_rate) ** 2))
                bss = 1.0 - (brier_prob / brier_clim) if brier_clim > 0 else float("nan")

                auc = float(roc_auc_score(y, prob)) if len(np.unique(y)) == 2 else float("nan")
                prauc = float(average_precision_score(y, prob)) if len(np.unique(y)) == 2 else float("nan")

                boot_brier = storm_block_bootstrap(
                    lf_df, lambda yy, pp: float(np.mean((yy - pp) ** 2)), n_boot=n_boot, seed=500 + tau, cols=(y_col, prob_col)
                )
                boot_auc = storm_block_bootstrap(
                    lf_df,
                    fast_roc_auc,
                    n_boot=n_boot,
                    seed=600 + tau,
                    cols=(y_col, prob_col),
                )
                return {
                    "n_cycles": int(len(lf_df)),
                    "n_storms": int(lf_df["storm_id"].nunique()),
                    "n_pos": int(y.sum()),
                    "pos_rate": float(y.mean()),
                    "hit_rate_pod": float(hit_rate),
                    "false_alarm_rate_fpr": float(far_rate),
                    "false_alarm_ratio": float(far_ratio),
                    "csi": float(csi),
                    "brier_centerline": brier_det,
                    "brier_cone_prob": brier_prob,
                    "brier_cone_prob_ci95": [boot_brier["ci95_low"], boot_brier["ci95_high"]],
                    "bss_vs_train_clim": float(bss),
                    "roc_auc": auc,
                    "roc_auc_ci95": [boot_auc["ci95_low"], boot_auc["ci95_high"]],
                    "pr_auc": prauc,
                }

            landfall_results[tech][str(tau)] = {
                "all_basin": _cls_metrics("y_all", "pred_all", "prob_all", train_base_rates[str(tau)]["all_basin"]),
                "us": _cls_metrics("y_us", "pred_us", "prob_us", train_base_rates[str(tau)]["us"]),
            }

    report = {
        "schema_version": "hurricast.phase3_val_baselines.v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split_evaluated": "val",
        "years_evaluated": list(VAL_YEARS),
        "sealed_test_status": "LOCKED_UNTOUCHED",
        "bootstrap_replicates": n_boot,
        "notes": {
            "gfs_aid_note": "GFSI does not exist in NHC ATCF archive; GFS is reported as AVNI (operational 6h interpolated GFS) and GFSO (raw synoptic GFS).",
            "cliper5_note": "Both CLP5 (pure CLIPER5 track) and OCD5 (CLIPER5 + SHIFOR5 operational benchmark) are reported.",
            "cone_radii_note": "Year-specific 67% cone radii computed strictly causally from OFCL 66.67th percentile track errors over the preceding 5-year window [Y-5, Y-1].",
        },
        "causal_nhc_cone_radii_km": {
            str(y): {str(k): round(v, 2) for k, v in d.items()} for y, d in cone_radii.items()
        },
        "train_climatology_landfall_rates": train_base_rates,
        "track_errors": track_results,
        "paired_track_diff_vs_ofcl_km": paired_vs_ofcl,
        "nhc_cone_metrics": cone_results,
        "landfall_classification": landfall_results,
    }

    out_json = Path(out_json_path)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = _render_markdown(report)
    out_md = Path(out_md_path)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    return report


def _render_markdown(r: dict) -> str:
    bt = chr(96)
    lines = [
        f"# HurriCast Phase 3 — Operational Baseline Audit ({bt}H0{bt})",
        "",
        f"**Evaluated Split:** Validation ONLY ({bt}2017–2020{bt}, 85 systems / 80 storm-strength)  ",
        f"**Sealed Test ({bt}2021–2025{bt}):** {bt}{r['sealed_test_status']}{bt}  ",
        f"**Bootstrap:** Paired storm-block bootstrap, *B* = {r['bootstrap_replicates']:,}  ",
        f"**Generated (UTC):** {r['generated_utc']}",
        "",
        f"> **ATCF Aid Notes:** {bt}GFSI{bt} is absent from NHC ATCF archives; GFS is reported as **{bt}AVNI{bt}** (operational interpolated GFS) and **{bt}GFSO{bt}** (raw GFS). CLIPER5 is reported as **{bt}CLP5{bt}** and **{bt}OCD5{bt}**.",
        "",
        f"## 1. Track Forecast Error on Validation ({bt}2017–2020{bt})",
        "",
        "| Tech | Lead | Cycles (Storms) | Mean Error km (95% CI) | Median km | Along-Track MAE km | Cross-Track MAE km | Δ vs OFCL km (95% CI, p) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tau in ("24", "48", "72", "96", "120"):
        for tech in ("OFCL", "TVCN", "AVNI", "GFSO", "CLP5", "OCD5"):
            m = r["track_errors"].get(tech, {}).get(tau)
            if not m or m.get("n_cycles", 0) == 0:
                continue
            ci = m["mean_km_ci95"]
            if tech == "OFCL":
                diff_s = "baseline"
            else:
                d = r["paired_track_diff_vs_ofcl_km"].get(tech, {}).get(tau, {})
                if d and not math.isnan(d.get("diff_mean", float("nan"))):
                    diff_s = f"{d['diff_mean']:+.1f} [{d['ci95_low']:+.1f}, {d['ci95_high']:+.1f}] (p={d['p_value']:.3f})"
                else:
                    diff_s = "—"
            lines.append(
                f"| **{tech}** | {tau}h | {m['n_cycles']} ({m['n_storms']}) | "
                f"{m['mean_km']:.1f} [{ci[0]:.1f}, {ci[1]:.1f}] | {m['median_km']:.1f} | "
                f"{m['along_mae_km']:.1f} | {m['cross_mae_km']:.1f} | {diff_s} |"
            )

    lines += [
        "",
        f"## 2. Year-Specific Causal NHC 67% Cone Capture & Coastal Corridor ({bt}OFCL{bt}, {bt}2017–2020{bt})",
        "",
        "| Lead | Mean Cone Radius km (nm) | Empirical Capture (95% CI) | Mean Cumulative Cone Area (km²) | Coast-Hitting Cycles | Mean Atlantic Coast Span (km) | Mean US Coast Span (km) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tau in ("24", "48", "72", "96", "120"):
        c = r["nhc_cone_metrics"][tau]
        ci = c["capture_rate_ci95"]
        lines.append(
            f"| {tau}h | {c['mean_radius_km']:.1f} ({c['mean_radius_nm']:.1f}) | "
            f"{c['capture_rate']*100:.1f}% [{ci[0]*100:.1f}%, {ci[1]*100:.1f}%] | "
            f"{c['cumulative_cone_area_mean_km2']:,.0f} | {c['coast_intersecting_cycles']} | "
            f"{c['coast_span_mean_km_when_hit']:.0f} | {c['us_coast_span_mean_km_when_hit']:.0f} |"
        )

    lines += [
        "",
        f"## 3. Landfall vs. No-Landfall Classification Skill (All-Basin, {bt}2017–2020{bt})",
        "",
        "| Tech | Lead | Cycles (Pos) | Hit Rate (POD) | False Alarm Rate (FPR) | Brier (Cone Prob) | BSS vs Train Clim | ROC-AUC (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tau in ("24", "48", "72", "96", "120"):
        for tech in ("OFCL", "TVCN", "AVNI", "CLP5"):
            m = r["landfall_classification"].get(tech, {}).get(tau, {}).get("all_basin")
            if not m:
                continue
            aci = m["roc_auc_ci95"]
            lines.append(
                f"| **{tech}** | {tau}h | {m['n_cycles']} ({m['n_pos']}) | "
                f"{m['hit_rate_pod']*100:.1f}% | {m['false_alarm_rate_fpr']*100:.1f}% | "
                f"{m['brier_cone_prob']:.4f} | {m['bss_vs_train_clim']:+.3f} | "
                f"{m['roc_auc']:.3f} [{aci[0]:.3f}, {aci[1]:.3f}] |"
            )

    lines += [
        "",
        f"## 4. US Landfall vs. No-Landfall Classification Skill ({bt}2017–2020{bt})",
        "",
        "| Tech | Lead | Cycles (US Pos) | Hit Rate (POD) | False Alarm Rate (FPR) | Brier (Cone Prob) | BSS vs Train Clim | ROC-AUC (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tau in ("24", "48", "72", "96", "120"):
        for tech in ("OFCL", "TVCN", "AVNI", "CLP5"):
            m = r["landfall_classification"].get(tech, {}).get(tau, {}).get("us")
            if not m:
                continue
            aci = m["roc_auc_ci95"]
            lines.append(
                f"| **{tech}** | {tau}h | {m['n_cycles']} ({m['n_pos']}) | "
                f"{m['hit_rate_pod']*100:.1f}% | {m['false_alarm_rate_fpr']*100:.1f}% | "
                f"{m['brier_cone_prob']:.4f} | {m['bss_vs_train_clim']:+.3f} | "
                f"{m['roc_auc']:.3f} [{aci[0]:.3f}, {aci[1]:.3f}] |"
            )

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    root = Path("/workspace/hurricast")
    res = run_val_baseline_audit(
        samples_path=root / "processed/hurdat2_samples.parquet",
        atcf_path=root / "processed/atcf_forecasts_2001_2020.parquet",
        ne10_shp_path=root / "raw/geo/ne10/ne_10m_admin_0_countries.shp",
        out_json_path=root / "repo/manifests/phase3_val_baselines.json",
        out_md_path=root / "repo/reports/phase3_val_baselines.md",
        n_boot=2000,
    )
    print("Phase 3 Validation Baseline Audit complete!")
    print(Path(root / "repo/reports/phase3_val_baselines.md").read_text(encoding="utf-8"))
