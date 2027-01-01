"""End-to-end Phase 4 Training, Conformal Calibration, Validation Evaluation & Freeze Orchestrator.

Runs H1 -> H2 -> H3 -> H4_spread_only -> H4 strictly on Train (2001-2016) and evaluates on Val (2017-2020).
Sealed Test (2021-2025) is strictly LOCKED AND UNTOUCHED.
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hurricast.models.features import default_coast_geometry, point_coast_dist_km
from hurricast.data.imagery import H1_CHANNELS, H2_CHANNELS, H3_CHANNELS
from hurricast.eval.phase4_eval import (
    build_ofcl_cone_cache,
    evaluate_model_on_val,
    plot_phase4_verification_figure,
    sha256_file,
    write_phase4_report,
)
from hurricast.models.features import (
    LEADS_H,
    YearlyImageryStore,
    compute_causal_storm_state,
    extract_synoptic_physics_features,
    join_atcf_operational_features,
    load_dev_samples,
)
from hurricast.models.fusion_h4 import train_h4_fusion
from hurricast.models.vision_net import train_vision_tier_cv

REPO_ROOT = Path("/workspace/hurricast/repo")
IMAGERY_DIR = Path("/workspace/hurricast/processed/imagery_v1")
MODELS_DIR = Path("/workspace/hurricast/models/phase4_v1")
DEV_YEARS = list(range(2001, 2021))


def main() -> None:
    t_start = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    coast = default_coast_geometry()

    print("[Phase 4] Loading Train (2001-2016) and Val (2017-2020) samples...", flush=True)
    df_all = load_dev_samples(min_year=2001, max_year=2020, allow_sealed_test=False)
    df_all = compute_causal_storm_state(df_all, coast=coast)
    atcf_all, cone_radii = join_atcf_operational_features(df_all, coast=coast)

    print("[Phase 4] Loading yearly causal hemisphere imagery archives (2001-2020)...", flush=True)
    store = YearlyImageryStore(IMAGERY_DIR, years=DEV_YEARS, allow_sealed_test=False)
    syn_all = extract_synoptic_physics_features(df_all, store)

    is_train = (df_all["split"] == "train").to_numpy()
    is_val = ((df_all["split"] == "val") & (df_all["is_tropical_subtropical"])).to_numpy()
    assert is_train.sum() > 0 and is_val.sum() > 0
    assert not (df_all["split"] == "sealed_test").any()

    df_train = df_all.loc[is_train].reset_index(drop=True)
    df_val = df_all.loc[is_val].reset_index(drop=True)
    atcf_train = atcf_all.loc[is_train].reset_index(drop=True)
    atcf_val = atcf_all.loc[is_val].reset_index(drop=True)
    syn_train = syn_all.loc[is_train].reset_index(drop=True)
    syn_val = syn_all.loc[is_val].reset_index(drop=True)

    train_clim_lf = {tau: float(df_train[f"y_lf_{tau}h"].mean()) for tau in LEADS_H}
    train_clim_us = {tau: float(df_train[f"y_us_lf_{tau}h"].mean()) for tau in LEADS_H}

    vision_runs = {}
    for tier_name, chs in (("H1", H1_CHANNELS), ("H2", H2_CHANNELS), ("H3", H3_CHANNELS)):
        print(f"\n=== Training {tier_name} ({len(chs)} channels) ===", flush=True)
        vision_runs[tier_name] = train_vision_tier_cv(
            tier_name=tier_name,
            df_train=df_train,
            df_val=df_val,
            store=store,
            channels=chs,
            save_dir=MODELS_DIR / tier_name,
            epochs=12,
            batch_size=128,
            lr=2.0e-3,
            seed=42,
        )

    print("\n=== Training H4_spread_only (No-Imagery Control) ===", flush=True)
    h4_sp = train_h4_fusion(
        name="H4_spread_only",
        df_train=df_train,
        atcf_train=atcf_train,
        syn_train=syn_train,
        h3_oof=vision_runs["H3"]["oof"],
        df_val=df_val,
        atcf_val=atcf_val,
        syn_val=syn_val,
        h3_val=vision_runs["H3"]["val"],
        save_dir=MODELS_DIR / "H4_spread_only",
        include_imagery=False,
    )

    print("\n=== Training H4 (Full Synoptic-Vision + Operational Consensus Fusion) ===", flush=True)
    h4_full = train_h4_fusion(
        name="H4",
        df_train=df_train,
        atcf_train=atcf_train,
        syn_train=syn_train,
        h3_oof=vision_runs["H3"]["oof"],
        df_val=df_val,
        atcf_val=atcf_val,
        syn_val=syn_val,
        h3_val=vision_runs["H3"]["val"],
        save_dir=MODELS_DIR / "H4",
        include_imagery=True,
    )

    print("\n=== Running Paired Storm-Block Bootstrap Validation Evaluation (B=2,000) ===", flush=True)
    ofcl_cone_cache = build_ofcl_cone_cache(df_val, atcf_val, coast, cone_radii)

    n_va = len(df_val)
    ofcl_lat = np.stack([atcf_val[f"OFCL_lat_{t}h"].to_numpy(dtype=np.float32) for t in LEADS_H], axis=1)
    ofcl_lon = np.stack([atcf_val[f"OFCL_lon_{t}h"].to_numpy(dtype=np.float32) for t in LEADS_H], axis=1)
    ofcl_r = np.stack(
        [[cone_radii[int(yr)][t] for yr in df_val["year"].to_numpy()] for t in LEADS_H],
        axis=1,
    ).astype(np.float32)

    ofcl_prob_lf = np.full((n_va, len(LEADS_H)), np.nan, dtype=np.float32)
    ofcl_prob_us = np.full((n_va, len(LEADS_H)), np.nan, dtype=np.float32)
    for k, tau in enumerate(LEADS_H):
        for i in range(n_va):
            if np.isfinite(ofcl_lat[i, k]) and np.isfinite(ofcl_lon[i, k]):
                d_atl = min(
                    point_coast_dist_km(coast, float(ofcl_lat[i, j]), float(ofcl_lon[i, j]))
                    for j in range(k + 1)
                    if np.isfinite(ofcl_lat[i, j])
                )
                d_us = min(
                    point_coast_dist_km(coast, float(ofcl_lat[i, j]), float(ofcl_lon[i, j]), us_only=True)
                    for j in range(k + 1)
                    if np.isfinite(ofcl_lat[i, j])
                )
                sig = max(float(ofcl_r[i, k]) / 1.4891, 20.0)
                ofcl_prob_lf[i, k] = math.exp(-0.5 * (d_atl / sig) ** 2)
                ofcl_prob_us[i, k] = math.exp(-0.5 * (d_us / sig) ** 2)

    all_results: dict[str, dict] = {}
    all_results["OFCL"], _ = evaluate_model_on_val(
        "OFCL", df_val, atcf_val, ofcl_lat, ofcl_lon, ofcl_r, ofcl_prob_lf, ofcl_prob_us,
        train_clim_lf, train_clim_us, coast, ofcl_cone_cache, n_boot=2000,
    )

    # Also evaluate TVCN operational consensus on exact same Validation cycles
    tvcn_lat = np.stack([atcf_val[f"TVCN_lat_{t}h"].to_numpy(dtype=np.float32) for t in LEADS_H], axis=1)
    tvcn_lon = np.stack([atcf_val[f"TVCN_lon_{t}h"].to_numpy(dtype=np.float32) for t in LEADS_H], axis=1)
    tvcn_prob_lf = np.full((n_va, len(LEADS_H)), np.nan, dtype=np.float32)
    tvcn_prob_us = np.full((n_va, len(LEADS_H)), np.nan, dtype=np.float32)
    for k, tau in enumerate(LEADS_H):
        for i in range(n_va):
            if np.isfinite(tvcn_lat[i, k]) and np.isfinite(tvcn_lon[i, k]):
                d_atl = min(
                    point_coast_dist_km(coast, float(tvcn_lat[i, j]), float(tvcn_lon[i, j]))
                    for j in range(k + 1)
                    if np.isfinite(tvcn_lat[i, j])
                )
                d_us = min(
                    point_coast_dist_km(coast, float(tvcn_lat[i, j]), float(tvcn_lon[i, j]), us_only=True)
                    for j in range(k + 1)
                    if np.isfinite(tvcn_lat[i, j])
                )
                sig = max(float(ofcl_r[i, k]) / 1.4891, 20.0)
                tvcn_prob_lf[i, k] = math.exp(-0.5 * (d_atl / sig) ** 2)
                tvcn_prob_us[i, k] = math.exp(-0.5 * (d_us / sig) ** 2)

    all_results["TVCN"], _ = evaluate_model_on_val(
        "TVCN", df_val, atcf_val, tvcn_lat, tvcn_lon, ofcl_r, tvcn_prob_lf, tvcn_prob_us,
        train_clim_lf, train_clim_us, coast, ofcl_cone_cache, n_boot=2000,
    )


    for m_name, run_obj in (
        ("H1", vision_runs["H1"]),
        ("H2", vision_runs["H2"]),
        ("H3", vision_runs["H3"]),
        ("H4_spread_only", h4_sp),
        ("H4", h4_full),
    ):
        v = run_obj["val"]
        all_results[m_name], _ = evaluate_model_on_val(
            m_name, df_val, atcf_val,
            v["pred_lat"], v["pred_lon"], v["cal_radius_km"], v["prob_lf"], v["prob_us_lf"],
            train_clim_lf, train_clim_us, coast, ofcl_cone_cache, n_boot=2000,
        )

    ext_meta = json.loads((IMAGERY_DIR / "extraction_summary.json").read_text(encoding="utf-8"))
    val_manifest = {
        "phase": "phase4_val_ablations",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split_evaluated": "val",
        "years_evaluated": [2017, 2018, 2019, 2020],
        "train_years_vision": list(range(2001, 2017)),
        "train_years_h4": list(range(2008, 2017)),
        "sealed_test_status": "LOCKED_UNTOUCHED",
        "n_train_cycles": int(len(df_train)),
        "n_val_cycles": int(len(df_val)),
        "conformal_q67": {
            "H1": vision_runs["H1"]["conformal_q67"],
            "H2": vision_runs["H2"]["conformal_q67"],
            "H3": vision_runs["H3"]["conformal_q67"],
            "H4_spread_only": h4_sp["conformal_q67"],
            "H4": h4_full["conformal_q67"],
        },
        "models": all_results,
    }
    (REPO_ROOT / "manifests" / "phase4_val_results.json").write_text(
        json.dumps(val_manifest, indent=2), encoding="utf-8"
    )

    frozen_files = {}
    for p in sorted(MODELS_DIR.rglob("*.pt")) + sorted(MODELS_DIR.rglob("*.joblib")):
        rel = str(p.relative_to(MODELS_DIR))
        frozen_files[rel] = {
            "path": str(p),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
    freeze_manifest = {
        "version": "hurricast_v1_frozen_phase4",
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sealed_test_status": "LOCKED_UNTOUCHED",
        "ready_for_phase5_sealed_test": True,
        "conformal_q67": val_manifest["conformal_q67"],
        "artifacts": frozen_files,
    }
    (REPO_ROOT / "manifests" / "frozen_model_v1.json").write_text(
        json.dumps(freeze_manifest, indent=2), encoding="utf-8"
    )

    fig_path = REPO_ROOT / "reports" / "figures" / "phase4_val_ablations.png"
    plot_phase4_verification_figure(all_results, df_val, atcf_val, h4_full["val"], coast, cone_radii, fig_path)
    write_phase4_report(all_results, ext_meta, REPO_ROOT / "reports" / "phase4_val_ablations.md")

    print(f"\n[Phase 4] COMPLETE in {time.time() - t_start:.1f}s! Figure: {fig_path}", flush=True)


if __name__ == "__main__":
    main()
