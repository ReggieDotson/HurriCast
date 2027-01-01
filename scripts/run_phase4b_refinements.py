"""Run Phase 4b Lean Physically Grounded Refinements, Relative Cone Calibration & Ensemble Benchmarks.

Strictly trains on 2008-2016 (chronological 4-fold CV) and evaluates ONLY on Validation (2017-2020).
Sealed Test (2021-2025) remains 100% LOCKED_UNTOUCHED.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hurricast.eval.phase4b_eval import build_reference_cone_cache, evaluate_phase4b_model
import math
from hurricast.models.features import LEADS_H, point_coast_dist_km
from hurricast.models.phase4b_features import load_phase4b_bundle
from hurricast.models.phase4b_lean import train_and_predict_phase4b

REPO_ROOT = Path("/workspace/hurricast/repo")
MODELS_V2_DIR = Path("/workspace/hurricast/models/phase4b_v2")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _baseline_landfall_probs(atcf_va: pd.DataFrame, nhc_r_va: np.ndarray, coast, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    """Replicate exact Phase 4 operational baseline Gaussian coastal-distance landfall probability."""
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


def make_comparison_figure(results: dict, out_path: Path) -> None:
    """Create 4-panel publication-grade Phase 4b Validation (2017-2020) comparison figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    leads = [24, 48, 72, 96, 120]
    x = np.arange(len(leads))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=150)
    fig.suptitle(
        "HurriCast Phase 4b — Validation (2017–2020, 85 Storms) vs NHC Official (OFCL) & TVCN\n"
        "[Sealed Test 2021–2025: LOCKED_UNTOUCHED | Paired Storm-Block Bootstrap B=2,000]",
        fontsize=12.5, fontweight="bold", y=0.98,
    )

    # Panel 1: Track MAE delta vs OFCL (km, negative = beats OFCL)
    ax = axes[0, 0]
    for nm, label, col, mk, ls in [
        ("TVCN", "NHC TVCN", "#555555", "s", "--"),
        ("M2_Regime_Consensus_Syn", "M2 Regime Consensus (+Syn)", "#1f77b4", "o", "-"),
        ("M4_v2_NoImagery_Control", "v2 Control (No Imagery)", "#ff7f0e", "^", "-."),
        ("M4_v2_Full_Ellipse_Rolling", "HurriCast v2 (+Syn/Imagery)", "#2ca02c", "D", "-"),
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
    ax.legend(fontsize=8.5, loc="best")

    # Panel 2: 67%-Matched Dynamic Cone Area Reduction (%) vs OFCL
    ax = axes[0, 1]
    w = 0.24
    for idx, (nm, label, col) in enumerate([
        ("M4_v2_Full_Circle_Static", "v2 Circle (Static)", "#4c78a8"),
        ("M4_v2_Full_Ellipse_Static", "v2 Ellipse (Static)", "#f58518"),
        ("M4_v2_Full_Ellipse_Rolling", "v2 Ellipse (Causal Rolling)", "#2ca02c"),
    ]):
        if nm not in results:
            continue
        vals = [results[nm]["cone"][str(t)]["mean_area_red_pct"] for t in leads]
        ax.bar(x + (idx - 1) * w, vals, width=w, color=col, label=label, alpha=0.9)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_title("B. Mean Cone Area Reduction vs NHC OFCL (%, higher = narrower)")
    ax.set_xlabel("Forecast Lead (hours)")
    ax.set_ylabel("Area Reduction vs OFCL (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}h" for t in leads])
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="best")

    # Panel 3: Empirical Capture (%) Overall & Recurving Storms
    ax = axes[1, 0]
    ofcl_cap = [results["OFCL"]["cone"][str(t)]["capture_pct"] for t in leads]
    v2_cap = [results["M4_v2_Full_Ellipse_Rolling"]["cone"][str(t)]["capture_pct"] for t in leads]
    ofcl_rec = [results["OFCL"]["cone"][str(t)]["recurving_capture_pct"] for t in leads]
    v2_rec = [results["M4_v2_Full_Ellipse_Rolling"]["cone"][str(t)]["recurving_capture_pct"] for t in leads]
    ax.plot(leads, ofcl_cap, "k--s", linewidth=1.8, label="OFCL All Storms")
    ax.plot(leads, v2_cap, "g-D", linewidth=2.2, label="HurriCast v2 Ellipse All Storms")
    ax.plot(leads, ofcl_rec, "r--o", linewidth=1.8, label="OFCL Recurving Storms")
    ax.plot(leads, v2_rec, "b-^", linewidth=2.2, label="HurriCast v2 Ellipse Recurving")
    ax.axhline(67.0, color="gray", linestyle=":", linewidth=1.2, label="67% Target")
    ax.set_title("C. Empirical 67% Capture: All vs Recurving Storms")
    ax.set_xlabel("Forecast Lead (hours)")
    ax.set_ylabel("Empirical Capture (%)")
    ax.set_xticks(leads)
    ax.set_ylim(35, 95)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower left")

    # Panel 4: US Landfall Brier Score (lower = better)
    ax = axes[1, 1]
    for nm, label, col, mk, ls in [
        ("OFCL", "NHC OFCL", "#111111", "s", "--"),
        ("TVCN", "NHC TVCN", "#777777", "o", ":"),
        ("M4_v2_NoImagery_Control", "v2 Control (No Imagery)", "#ff7f0e", "^", "-."),
        ("M4_v2_Full_Ellipse_Rolling", "HurriCast v2 (+Syn/Imagery)", "#2ca02c", "D", "-"),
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
    ax.legend(fontsize=8.5, loc="upper left")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    print("=== Loading Phase 4b Bundle (Train 2008-2016, Val 2017-2020; Sealed Test LOCKED) ===", flush=True)
    bundle = load_phase4b_bundle(allow_sealed_test=False)
    df_va = bundle["df_va"]
    atcf_va = bundle["atcf_va"]
    nhc_r_va = bundle["nhc_r_va"]
    coast = bundle["coast"]

    # Reference baselines: OFCL & TVCN
    ofcl_lat = np.column_stack([atcf_va[f"OFCL_lat_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
    ofcl_lon = np.column_stack([atcf_va[f"OFCL_lon_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
    tvcn_lat = np.column_stack([atcf_va[f"TVCN_lat_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
    tvcn_lon = np.column_stack([atcf_va[f"TVCN_lon_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])

    ofcl_p_all, ofcl_p_us = _baseline_landfall_probs(atcf_va, nhc_r_va, coast, "OFCL")
    tvcn_p_all, tvcn_p_us = _baseline_landfall_probs(atcf_va, nhc_r_va, coast, "TVCN")

    print("=== Building OFCL Reference Cone Cache on Val (2017-2020) ===", flush=True)
    ofcl_cone_cache = build_reference_cone_cache(df_va, ofcl_lat, ofcl_lon, nhc_r_va, coast)

    print("=== Training Control (No-Imagery / NWP+Storm only) ===", flush=True)
    res_ctrl = train_and_predict_phase4b(bundle, include_synoptic_imagery=False, save_dir=MODELS_V2_DIR / "control_no_imagery")

    print("=== Training HurriCast v2 (+Lean Synoptic Physics, ERA5 Steering/Shear & Imagery) ===", flush=True)
    res_full = train_and_predict_phase4b(bundle, include_synoptic_imagery=True, save_dir=MODELS_V2_DIR / "hurricast_v2_full")

    # Evaluate all models & calibration modes with paired storm-block bootstrap B=2,000
    print("=== Running Paired Storm-Block Bootstrap Evaluation (B=2,000) ===", flush=True)
    eval_args = dict(
        df_val=df_va,
        atcf_val=atcf_va,
        train_clim_lf=bundle["train_clim_lf"],
        train_clim_us=bundle["train_clim_us"],
        coast=coast,
        ofcl_cone_cache=ofcl_cone_cache,
        ofcl_us_probs=ofcl_p_us,
        tvcn_us_probs=tvcn_p_us,
        n_boot=2000,
    )

    models_out: dict = {}
    models_out["OFCL"] = evaluate_phase4b_model(
        "OFCL", pred_lat=ofcl_lat, pred_lon=ofcl_lon, a_along_km=nhc_r_va, b_cross_km=nhc_r_va,
        prob_lf=ofcl_p_all, prob_us_lf=ofcl_p_us, **eval_args
    )
    models_out["TVCN"] = evaluate_phase4b_model(
        "TVCN", pred_lat=tvcn_lat, pred_lon=tvcn_lon, a_along_km=nhc_r_va, b_cross_km=nhc_r_va,
        prob_lf=tvcn_p_all, prob_us_lf=tvcn_p_us, **eval_args
    )

    # Individual track architecture benchmarks (+Synoptic/Imagery)
    for nm, key in (
        ("M1_Ridge_Resid_Syn", "M1_Ridge_Resid"),
        ("M2_Regime_Consensus_Syn", "M2_Regime_Consensus"),
        ("M3_LGBM_Shallow_Syn", "M3_LGBM_Shallow"),
    ):
        models_out[nm] = evaluate_phase4b_model(
            nm,
            pred_lat=res_full["val_tracks"][key]["lat"],
            pred_lon=res_full["val_tracks"][key]["lon"],
            a_along_km=res_full["val_cones"]["ellipse_rolling"]["a"],
            b_cross_km=res_full["val_cones"]["ellipse_rolling"]["b"],
            prob_lf=res_full["val_prob_lf"],
            prob_us_lf=res_full["val_prob_us"],
            **eval_args,
        )

    # Control (No-Imagery) ablation (both Static and Causal Rolling Ellipse)
    for ck, label in (
        ("ellipse_static", "M4_v2_NoImagery_Control_Static"),
        ("ellipse_rolling", "M4_v2_NoImagery_Control"),
    ):
        models_out[label] = evaluate_phase4b_model(
            label,
            pred_lat=res_ctrl["val_tracks"]["M4_Blend_Selective"]["lat"],
            pred_lon=res_ctrl["val_tracks"]["M4_Blend_Selective"]["lon"],
            a_along_km=res_ctrl["val_cones"][ck]["a"],
            b_cross_km=res_ctrl["val_cones"][ck]["b"],
            prob_lf=res_ctrl["val_prob_lf"],
            prob_us_lf=res_ctrl["val_prob_us"],
            **eval_args,
        )

    # HurriCast v2 Full (+Lean Synoptic/Imagery) across all 4 Cone/Calibration modes
    for ck, label in (
        ("circle_static", "M4_v2_Full_Circle_Static"),
        ("circle_rolling", "M4_v2_Full_Circle_Rolling"),
        ("ellipse_static", "M4_v2_Full_Ellipse_Static"),
        ("ellipse_rolling", "M4_v2_Full_Ellipse_Rolling"),
    ):
        models_out[label] = evaluate_phase4b_model(
            label,
            pred_lat=res_full["val_tracks"]["M4_Blend_Selective"]["lat"],
            pred_lon=res_full["val_tracks"]["M4_Blend_Selective"]["lon"],
            a_along_km=res_full["val_cones"][ck]["a"],
            b_cross_km=res_full["val_cones"][ck]["b"],
            prob_lf=res_full["val_prob_lf"],
            prob_us_lf=res_full["val_prob_us"],
            **eval_args,
        )

    # Save manifests/phase4b_val_results.json
    payload = {
        "phase": "4b_lean_refinements",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split_evaluated": "val_only",
        "years_evaluated": [2017, 2018, 2019, 2020],
        "train_years": list(range(2008, 2017)),
        "sealed_test_status": "LOCKED_UNTOUCHED",
        "n_train_cycles": int(len(bundle["df_tr"])),
        "n_val_cycles": int(len(df_va)),
        "meta_control": res_ctrl["meta"],
        "meta_full": res_full["meta"],
        "models": models_out,
    }
    out_json = REPO_ROOT / "manifests" / "phase4b_val_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Save manifests/frozen_model_v2.json with SHA-256 checksums of v2 checkpoints
    ckpts = {}
    for fp in sorted((MODELS_V2_DIR / "hurricast_v2_full").glob("*.joblib")):
        ckpts[fp.name] = {"path": str(fp), "bytes": fp.stat().st_size, "sha256": sha256_file(fp)}
    frozen_v2 = {
        "version": "hurricast_v2_phase4b",
        "generated_utc": payload["generated_utc"],
        "train_years": list(range(2008, 2017)),
        "val_years": [2017, 2018, 2019, 2020],
        "sealed_test_status": "LOCKED_UNTOUCHED",
        "checkpoints": ckpts,
        "meta": res_full["meta"],
    }
    (REPO_ROOT / "manifests" / "frozen_model_v2.json").write_text(json.dumps(frozen_v2, indent=2), encoding="utf-8")

    # Generate figure
    fig_fp = REPO_ROOT / "reports" / "figures" / "phase4b_val_refinements.png"
    make_comparison_figure(models_out, fig_fp)
    print(f"Saved {out_json}, frozen_model_v2.json, and {fig_fp}", flush=True)


if __name__ == "__main__":
    main()
