"""Phase 4c: HurriCast v3 Lean Feature Engineering vs Frozen v2 on Validation (2017-2020).

Non-Negotiable Scientific Guardrails:
  - Frozen v2 (/workspace/hurricast/models/phase4b_v2/ & manifests/frozen_model_v2.json) is NEVER modified.
  - Sealed Test (2021-2025) remains 100% LOCKED_UNTOUCHED.
  - Paired storm-block bootstrap (B=2,000) directly compares v3 vs Frozen v2, OFCL, and TVCN.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hurricast.data.geo import haversine_km
from hurricast.eval.baselines import paired_storm_bootstrap_diff, polygon_area_km2
from hurricast.eval.phase4b_eval import (
    build_cumulative_ellipse_cone,
    build_reference_cone_cache,
    compute_track_heading_unit,
    evaluate_phase4b_model,
    project_error_onto_heading,
    radial_winkler_score_km,
)
from hurricast.models.features import LEADS_H, point_coast_dist_km
from hurricast.models.phase4c_features import load_phase4c_bundle
from hurricast.models.phase4c_v3 import predict_from_frozen_v2, train_and_predict_phase4c

REPO_ROOT = Path("/workspace/hurricast/repo")
MODELS_V3_DIR = Path("/workspace/hurricast/models/phase4c_v3")
N_BOOT = 2000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _baseline_landfall_probs(atcf_va: pd.DataFrame, nhc_r_va: np.ndarray, coast, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    n, nl = len(atcf_va), len(LEADS_H)
    lats = np.column_stack([atcf_va[f"{prefix}_lat_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
    lons = np.column_stack([atcf_va[f"{prefix}_lon_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
    p_all = np.full((n, nl), np.nan)
    p_us = np.full((n, nl), np.nan)
    for k in range(nl):
        for i in range(n):
            if np.isfinite(lats[i, k]) and np.isfinite(lons[i, k]):
                d_atl = min(
                    point_coast_dist_km(coast, float(lats[i, j]), float(lons[i, j]), us_only=False)
                    for j in range(k + 1)
                    if np.isfinite(lats[i, j]) and np.isfinite(lons[i, j])
                )
                d_us = min(
                    point_coast_dist_km(coast, float(lats[i, j]), float(lons[i, j]), us_only=True)
                    for j in range(k + 1)
                    if np.isfinite(lats[i, j]) and np.isfinite(lons[i, j])
                )
                sig = max(float(nhc_r_va[i, k]) / 1.4891, 20.0)
                p_all[i, k] = math.exp(-0.5 * (d_atl / sig) ** 2)
                p_us[i, k] = math.exp(-0.5 * (d_us / sig) ** 2)
    return p_all, p_us


def _per_row_cone_metrics(
    df_val: pd.DataFrame,
    atcf_val: pd.DataFrame,
    coast,
    pred_lat: np.ndarray,
    pred_lon: np.ndarray,
    a_along_km: np.ndarray,
    b_cross_km: np.ndarray,
) -> dict[int, pd.DataFrame]:
    """Compute per-row cone metrics (winkler, area, us_span, captured) for exact paired bootstrap vs Frozen v2."""
    lat0 = df_val["lat0"].to_numpy(dtype=np.float64)
    lon0 = df_val["lon0"].to_numpy(dtype=np.float64)
    sids = df_val["storm_id"].to_numpy()
    out: dict[int, pd.DataFrame] = {}
    for k, tau in enumerate(LEADS_H):
        t_lat = df_val[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon = df_val[f"lon_{tau}h"].to_numpy(dtype=np.float64)
        ofcl_lat = atcf_val[f"OFCL_lat_{tau}h"].to_numpy(dtype=np.float64)
        ofcl_lon = atcf_val[f"OFCL_lon_{tau}h"].to_numpy(dtype=np.float64)
        p_lat = pred_lat[:, k].astype(np.float64)
        p_lon = pred_lon[:, k].astype(np.float64)
        a_km = a_along_km[:, k].astype(np.float64)
        b_km = b_cross_km[:, k].astype(np.float64)

        m = (
            np.isfinite(t_lat) & np.isfinite(t_lon)
            & np.isfinite(ofcl_lat) & np.isfinite(ofcl_lon)
            & np.isfinite(p_lat) & np.isfinite(p_lon)
            & np.isfinite(a_km) & np.isfinite(b_km) & (a_km > 0) & (b_km > 0)
        )
        rows = []
        for idx in np.where(m)[0]:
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
            rows.append({
                "row_idx": int(idx),
                "storm_id": str(sids[idx]),
                "captured": cap,
                "winkler_km": wink,
                "area_km2": float(polygon_area_km2(poly)),
                "us_span_km": float(coast.corridor_coast_span_km(poly, us_only=True)),
            })
        out[tau] = pd.DataFrame(rows)
    return out


def paired_head_to_head_vs_v2(
    df_val: pd.DataFrame,
    v3_lat: np.ndarray,
    v3_lon: np.ndarray,
    v3_cone_rows: dict[int, pd.DataFrame],
    v3_prob_lf: np.ndarray,
    v3_prob_us: np.ndarray,
    v2_lat: np.ndarray,
    v2_lon: np.ndarray,
    v2_cone_rows: dict[int, pd.DataFrame],
    v2_prob_lf: np.ndarray,
    v2_prob_us: np.ndarray,
    ofcl_cone_cache: dict[int, pd.DataFrame],
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Direct paired storm-block bootstrap (B=2,000) of candidate v3 minus Frozen v2 across all metrics."""
    sids = df_val["storm_id"].to_numpy()
    res: dict[str, Any] = {"track": {}, "cone": {}, "landfall_us": {}, "landfall_all": {}}
    for k, tau in enumerate(LEADS_H):
        t_lat = df_val[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon = df_val[f"lon_{tau}h"].to_numpy(dtype=np.float64)
        m = np.isfinite(t_lat) & np.isfinite(v3_lat[:, k]) & np.isfinite(v2_lat[:, k])
        df_t = pd.DataFrame({
            "storm_id": sids[m],
            "e3": haversine_km(v3_lat[m, k], v3_lon[m, k], t_lat[m], t_lon[m]),
            "e2": haversine_km(v2_lat[m, k], v2_lon[m, k], t_lat[m], t_lon[m]),
        })
        dt = paired_storm_bootstrap_diff(df_t, "e3", "e2", n_boot=n_boot, seed=500 + tau)
        res["track"][str(tau)] = {
            "delta_km": round(dt["diff_mean"], 2),
            "ci95": [round(dt["ci95_low"], 2), round(dt["ci95_high"], 2)],
            "p_value": round(dt["p_value"], 4),
            "n_cycles": int(dt["n_cycles"]),
        }

        # Cone head-to-head vs v2
        mc = v3_cone_rows[tau].merge(v2_cone_rows[tau], on=["row_idx", "storm_id"], suffixes=("_3", "_2"))
        ofcl_us_pos = set(ofcl_cone_cache[tau].loc[ofcl_cone_cache[tau]["us_span_km"] > 0.0, "row_idx"].tolist())
        dw = paired_storm_bootstrap_diff(mc, "winkler_km_3", "winkler_km_2", n_boot=n_boot, seed=600 + tau)
        da = paired_storm_bootstrap_diff(mc, "area_km2_3", "area_km2_2", n_boot=n_boot, seed=650 + tau)
        mc_us = mc[mc["row_idx"].isin(ofcl_us_pos)]
        du = paired_storm_bootstrap_diff(mc_us, "us_span_km_3", "us_span_km_2", n_boot=n_boot, seed=700 + tau)
        area_pct = 100.0 * (mc["area_km2_3"].mean() / max(mc["area_km2_2"].mean(), 1.0) - 1.0)
        us_pct = 100.0 * (mc_us["us_span_km_3"].mean() / max(mc_us["us_span_km_2"].mean(), 1.0) - 1.0) if len(mc_us) else float("nan")
        res["cone"][str(tau)] = {
            "winkler_delta_km": round(dw["diff_mean"], 2),
            "winkler_p": round(dw["p_value"], 4),
            "area_delta_pct": round(float(area_pct), 2),
            "area_p": round(da["p_value"], 4),
            "us_span_delta_pct": round(float(us_pct), 2),
            "us_span_p": round(du["p_value"], 4),
        }

        # Landfall Brier head-to-head vs v2
        for key, p3, p2, ycol in (
            ("landfall_us", v3_prob_us[:, k], v2_prob_us[:, k], f"y_us_lf_{tau}h"),
            ("landfall_all", v3_prob_lf[:, k], v2_prob_lf[:, k], f"y_lf_{tau}h"),
        ):
            y = df_val[ycol].to_numpy(dtype=np.float64)
            ml = np.isfinite(y) & np.isfinite(p3) & np.isfinite(p2)
            df_b = pd.DataFrame({
                "storm_id": sids[ml],
                "b3": (y[ml] - np.clip(p3[ml], 1e-6, 1 - 1e-6)) ** 2,
                "b2": (y[ml] - np.clip(p2[ml], 1e-6, 1 - 1e-6)) ** 2,
            })
            db = paired_storm_bootstrap_diff(df_b, "b3", "b2", n_boot=n_boot, seed=750 + tau)
            res[key][str(tau)] = {
                "brier_delta": round(db["diff_mean"], 5),
                "p_value": round(db["p_value"], 4),
            }
    return res


def make_comparison_figure(results: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    leads = [24, 48, 72, 96, 120]
    x = np.arange(len(leads))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=150)
    fig.suptitle(
        "HurriCast Phase 4c — v3 Feature Engineering vs Frozen v2, NHC OFCL & TVCN (Validation 2017–2020, 85 Storms)\n"
        "[Sealed Test 2021–2025: LOCKED_UNTOUCHED | Paired Storm-Block Bootstrap B=2,000]",
        fontsize=12.0, fontweight="bold", y=0.98,
    )

    # Panel A: Track MAE delta vs OFCL (km, lower = better)
    ax = axes[0, 0]
    for nm, label, col, mk, ls in [
        ("TVCN", "NHC TVCN", "#666666", "s", "--"),
        ("Frozen_v2_Ellipse_Rolling", "Frozen HurriCast v2", "#1f77b4", "o", "-"),
        ("v3_Pruned_F2_Rolling", "v3 Pruned (v2 + F2 Recent Skill)", "#2ca02c", "D", "-"),
        ("v3_F1_F2_Rolling", "v3 (v2 + F1 Trend + F2 Skill)", "#ff7f0e", "^", "-."),
        ("v3_Full_Rolling", "v3 Full (F1 + F2 + F3)", "#d62728", "v", ":"),
    ]:
        if nm not in results:
            continue
        vals = [results[nm]["track"][str(t)]["delta_vs_ofcl_km"] for t in leads]
        ax.plot(leads, vals, marker=mk, linestyle=ls, linewidth=2.0, color=col, label=label)
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle=":")
    ax.set_title("A. Track Error Δ vs NHC OFCL (km, lower = better)")
    ax.set_xlabel("Forecast Lead (hours)")
    ax.set_ylabel("Δ Track MAE vs OFCL (km)")
    ax.set_xticks(leads)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="best")

    # Panel B: Oriented Ellipse Radial Winkler Score Δ vs OFCL (km, lower = better)
    ax = axes[0, 1]
    w = 0.20
    models_b = [
        ("Frozen_v2_Ellipse_Rolling", "Frozen v2", "#1f77b4"),
        ("v3_Pruned_F2_Rolling", "v3 Pruned (F2)", "#2ca02c"),
        ("v3_F1_F2_Rolling", "v3 (F1+F2)", "#ff7f0e"),
        ("v3_Full_Rolling", "v3 Full", "#d62728"),
    ]
    for idx, (nm, label, col) in enumerate(models_b):
        if nm not in results:
            continue
        vals = [results[nm]["cone"][str(t)]["winkler_delta_km"] for t in leads]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=label, alpha=0.9)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_title("B. Radial Winkler Score Δ vs NHC OFCL (km, more negative = better)")
    ax.set_xlabel("Forecast Lead (hours)")
    ax.set_ylabel("Δ Radial Winkler vs OFCL (km)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}h" for t in leads])
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="best")

    # Panel C: US Coastline Span Reduction (%) vs OFCL
    ax = axes[1, 0]
    for idx, (nm, label, col) in enumerate(models_b):
        if nm not in results:
            continue
        vals = [results[nm]["cone"][str(t)]["us_span_red_pct"] for t in leads]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=label, alpha=0.9)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_title("C. US Coastline Warning Span Reduction vs OFCL (%, higher = narrower)")
    ax.set_xlabel("Forecast Lead (hours)")
    ax.set_ylabel("US Coast Span Reduction (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}h" for t in leads])
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="best")

    # Panel D: US Landfall Brier Score vs OFCL
    ax = axes[1, 1]
    for nm, label, col, mk, ls in [
        ("OFCL", "NHC OFCL", "#111111", "s", "--"),
        ("Frozen_v2_Ellipse_Rolling", "Frozen v2", "#1f77b4", "o", "-"),
        ("v3_Pruned_F2_Rolling", "v3 Pruned (F2)", "#2ca02c", "D", "-"),
        ("v3_Full_Rolling", "v3 Full", "#d62728", "v", ":"),
    ]:
        if nm not in results:
            continue
        vals = [results[nm]["landfall_us"][str(t)]["brier"] for t in leads]
        ax.plot(leads, vals, marker=mk, linestyle=ls, linewidth=2.0, color=col, label=label)
    ax.set_title("D. US Landfall Probability Brier Score (lower = better)")
    ax.set_xlabel("Forecast Lead (hours)")
    ax.set_ylabel("Brier Score")
    ax.set_xticks(leads)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="best")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    bundle = load_phase4c_bundle(allow_sealed_test=False)
    df_va = bundle["df_va"]
    atcf_va = bundle["atcf_va"]
    coast = bundle["coast"]
    nhc_r_va = bundle["nhc_r_va"]
    print(f"Loaded Phase 4c bundle in {time.time() - t0:.1f}s", flush=True)

    # 1. Load untouched Frozen v2 from disk
    v2_frozen = predict_from_frozen_v2(bundle)
    print("Loaded untouched Frozen v2 predictions from checkpoints.", flush=True)

    # 2. Train v3 candidates strictly on Train (2008-2016)
    MODELS_V3_DIR.mkdir(parents=True, exist_ok=True)
    v3_f2 = train_and_predict_phase4c(
        bundle, enable_f1=False, enable_f2=True, enable_f3=False, lean_lf_head=True,
        save_dir=MODELS_V3_DIR / "v3_pruned_f2", tag="v3_pruned_f2",
    )
    v3_f1f2 = train_and_predict_phase4c(
        bundle, enable_f1=True, enable_f2=True, enable_f3=False, lean_lf_head=True,
        save_dir=MODELS_V3_DIR / "v3_f1_f2", tag="v3_f1_f2",
    )
    v3_full = train_and_predict_phase4c(
        bundle, enable_f1=True, enable_f2=True, enable_f3=True, lean_lf_head=False,
        save_dir=MODELS_V3_DIR / "v3_full", tag="v3_full",
    )

    # 3. 50/50 Blend of Frozen v2 + v3_Pruned_F2
    v2_v3_blend = {
        "val_lat": 0.5 * v2_frozen["val_lat"] + 0.5 * v3_f2["val_lat"],
        "val_lon": 0.5 * v2_frozen["val_lon"] + 0.5 * v3_f2["val_lon"],
        "val_cones": {
            ck: {
                "a": 0.5 * v2_frozen["val_cones"][ck]["a"] + 0.5 * v3_f2["val_cones"][ck]["a"],
                "b": 0.5 * v2_frozen["val_cones"][ck]["b"] + 0.5 * v3_f2["val_cones"][ck]["b"],
            }
            for ck in ("ellipse_static", "ellipse_rolling")
        },
        "val_prob_lf": 0.5 * v2_frozen["val_prob_lf"] + 0.5 * v3_f2["val_prob_lf"],
        "val_prob_us": 0.5 * v2_frozen["val_prob_us"] + 0.5 * v3_f2["val_prob_us"],
    }

    # 4. Reference caches (OFCL & TVCN)
    ofcl_lat = np.column_stack([atcf_va[f"OFCL_lat_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
    ofcl_lon = np.column_stack([atcf_va[f"OFCL_lon_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
    ofcl_cone_cache = build_reference_cone_cache(df_va, ofcl_lat, ofcl_lon, nhc_r_va, coast)
    ofcl_p_all, ofcl_p_us = _baseline_landfall_probs(atcf_va, nhc_r_va, coast, "OFCL")
    tvcn_p_all, tvcn_p_us = _baseline_landfall_probs(atcf_va, nhc_r_va, coast, "TVCN")
    tvcn_lat = np.column_stack([atcf_va[f"TVCN_lat_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
    tvcn_lon = np.column_stack([atcf_va[f"TVCN_lon_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])

    eval_kwargs = dict(
        df_val=df_va, atcf_val=atcf_va, coast=coast,
        ofcl_cone_cache=ofcl_cone_cache,
        train_clim_lf=bundle["train_clim_lf"],
        train_clim_us=bundle["train_clim_us"],
        ofcl_us_probs=ofcl_p_us,
        tvcn_us_probs=tvcn_p_us,
        n_boot=N_BOOT,
    )

    # 5. Evaluate all models vs OFCL & TVCN
    print("Running paired storm-block bootstrap (B=2,000) on Validation 2017-2020...", flush=True)
    results: dict[str, Any] = {}
    results["OFCL"] = evaluate_phase4b_model(
        model_name="OFCL", pred_lat=ofcl_lat, pred_lon=ofcl_lon, a_along_km=nhc_r_va, b_cross_km=nhc_r_va,
        prob_lf=ofcl_p_all, prob_us_lf=ofcl_p_us, **eval_kwargs,
    )
    results["TVCN"] = evaluate_phase4b_model(
        model_name="TVCN", pred_lat=tvcn_lat, pred_lon=tvcn_lon, a_along_km=nhc_r_va, b_cross_km=nhc_r_va,
        prob_lf=tvcn_p_all, prob_us_lf=tvcn_p_us, **eval_kwargs,
    )

    eval_specs = [
        ("Frozen_v2_Ellipse_Static", v2_frozen, "ellipse_static"),
        ("Frozen_v2_Ellipse_Rolling", v2_frozen, "ellipse_rolling"),
        ("v3_Pruned_F2_Static", v3_f2, "ellipse_static"),
        ("v3_Pruned_F2_Rolling", v3_f2, "ellipse_rolling"),
        ("v3_F1_F2_Rolling", v3_f1f2, "ellipse_rolling"),
        ("v3_Full_Rolling", v3_full, "ellipse_rolling"),
        ("v2_v3_Blend_Rolling", v2_v3_blend, "ellipse_rolling"),
    ]
    for nm, obj, ck in eval_specs:
        results[nm] = evaluate_phase4b_model(
            model_name=nm, pred_lat=obj["val_lat"], pred_lon=obj["val_lon"],
            a_along_km=obj["val_cones"][ck]["a"], b_cross_km=obj["val_cones"][ck]["b"],
            prob_lf=obj["val_prob_lf"], prob_us_lf=obj["val_prob_us"], **eval_kwargs,
        )

    # 6. Direct head-to-head paired bootstrap vs Frozen v2
    v2_rows_stat = _per_row_cone_metrics(
        df_va, atcf_va, coast, v2_frozen["val_lat"], v2_frozen["val_lon"],
        v2_frozen["val_cones"]["ellipse_static"]["a"], v2_frozen["val_cones"]["ellipse_static"]["b"],
    )
    v2_rows_roll = _per_row_cone_metrics(
        df_va, atcf_va, coast, v2_frozen["val_lat"], v2_frozen["val_lon"],
        v2_frozen["val_cones"]["ellipse_rolling"]["a"], v2_frozen["val_cones"]["ellipse_rolling"]["b"],
    )

    h2h_vs_v2: dict[str, Any] = {}
    for nm, obj, ck, v2_ref_rows in [
        ("v3_Pruned_F2_Static", v3_f2, "ellipse_static", v2_rows_stat),
        ("v3_Pruned_F2_Rolling", v3_f2, "ellipse_rolling", v2_rows_roll),
        ("v3_F1_F2_Rolling", v3_f1f2, "ellipse_rolling", v2_rows_roll),
        ("v3_Full_Rolling", v3_full, "ellipse_rolling", v2_rows_roll),
        ("v2_v3_Blend_Rolling", v2_v3_blend, "ellipse_rolling", v2_rows_roll),
    ]:
        c_rows = _per_row_cone_metrics(
            df_va, atcf_va, coast, obj["val_lat"], obj["val_lon"],
            obj["val_cones"][ck]["a"], obj["val_cones"][ck]["b"],
        )
        h2h_vs_v2[nm] = paired_head_to_head_vs_v2(
            df_va,
            obj["val_lat"], obj["val_lon"], c_rows, obj["val_prob_lf"], obj["val_prob_us"],
            v2_frozen["val_lat"], v2_frozen["val_lon"], v2_ref_rows, v2_frozen["val_prob_lf"], v2_frozen["val_prob_us"],
            ofcl_cone_cache, n_boot=N_BOOT,
        )

    # 7. Save manifests/phase4c_val_results.json and comparison figure
    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evaluated_split": "val_2017_2020_only",
        "train_years": list(range(2008, 2017)),
        "val_years": [2017, 2018, 2019, 2020],
        "sealed_test_status": "LOCKED_UNTOUCHED",
        "bootstrap_B": N_BOOT,
        "train_oof_meta": {
            "v3_pruned_f2": v3_f2["meta"],
            "v3_f1_f2": v3_f1f2["meta"],
            "v3_full": v3_full["meta"],
        },
        "results": results,
        "head_to_head_vs_frozen_v2": h2h_vs_v2,
    }
    (REPO_ROOT / "manifests" / "phase4c_val_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_comparison_figure(results, REPO_ROOT / "reports" / "figures" / "phase4c_v3_vs_v2_val.png")

    # 8. Print concise head-to-head summary tables
    print("\n================ VALIDATION 2017-2020 HEAD-TO-HEAD SUMMARY ================")
    print("\n--- TRACK MAE (km) ---")
    print(f"{'Model':28s} | {'24h':>7s} {'48h':>7s} {'72h':>7s} {'96h':>7s} {'120h':>7s}")
    for nm in ("OFCL", "TVCN", "Frozen_v2_Ellipse_Rolling", "v3_Pruned_F2_Rolling", "v3_F1_F2_Rolling", "v3_Full_Rolling", "v2_v3_Blend_Rolling"):
        vals = [results[nm]["track"][str(t)]["mean_km"] for t in LEADS_H]
        print(f"{nm:28s} | {vals[0]:7.2f} {vals[1]:7.2f} {vals[2]:7.2f} {vals[3]:7.2f} {vals[4]:7.2f}")

    print("\n--- TRACK Δ vs FROZEN v2 (km, paired storm-block bootstrap p) ---")
    for nm in ("v3_Pruned_F2_Rolling", "v3_F1_F2_Rolling", "v3_Full_Rolling", "v2_v3_Blend_Rolling"):
        parts = [f"{h2h_vs_v2[nm]['track'][str(t)]['delta_km']:+6.2f} (p={h2h_vs_v2[nm]['track'][str(t)]['p_value']:.3f})" for t in LEADS_H]
        print(f"{nm:24s} | " + " | ".join(parts))

    print("\n--- ELLIPSE ROLLING: CAPTURE %, RECURVING %, AREA RED %, US SPAN RED %, WINKLER Δ vs v2 ---")
    for nm in ("Frozen_v2_Ellipse_Rolling", "v3_Pruned_F2_Rolling", "v3_F1_F2_Rolling", "v3_Full_Rolling", "v2_v3_Blend_Rolling"):
        print(f"\n  [{nm}]")
        for t in LEADS_H:
            c = results[nm]["cone"][str(t)]
            h = h2h_vs_v2[nm]["cone"][str(t)] if nm in h2h_vs_v2 else None
            h_str = f" | vs_v2: wink={h['winkler_delta_km']:+.2f}(p={h['winkler_p']:.3f}), area={h['area_delta_pct']:+.2f}%, us={h['us_span_delta_pct']:+.2f}%" if h else ""
            print(f"    {t:3d}h: cap={c['capture_pct']:5.1f}%, rec={c['recurving_capture_pct']:5.1f}%, area_red={c['mean_area_red_pct']:+5.1f}%, us_red={c['us_span_red_pct']:+5.1f}%, wink={c['winkler_km']:6.1f}{h_str}")

    print("\n--- LANDFALL US BRIER (vs OFCL & vs Frozen v2) ---")
    for nm in ("OFCL", "Frozen_v2_Ellipse_Rolling", "v3_Pruned_F2_Rolling", "v3_F1_F2_Rolling", "v3_Full_Rolling", "v2_v3_Blend_Rolling"):
        parts = [f"{results[nm]['landfall_us'][str(t)]['brier']:.5f}" for t in LEADS_H]
        print(f"{nm:28s} | " + "  ".join(parts))
    print("\n--- LANDFALL ALL-BASIN BRIER ---")
    for nm in ("OFCL", "Frozen_v2_Ellipse_Rolling", "v3_Pruned_F2_Rolling", "v3_F1_F2_Rolling", "v3_Full_Rolling", "v2_v3_Blend_Rolling"):
        parts = [f"{results[nm]['landfall_all'][str(t)]['brier']:.5f}" for t in LEADS_H]
        print(f"{nm:28s} | " + "  ".join(parts))

    print(f"\nDone in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
