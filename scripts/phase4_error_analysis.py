"""Physically motivated Validation (2017-2020) Error Analysis for HurriCast Phase 4.

Analyzes H1-H4 vs OFCL/TVCN across physical regimes:
  - Recurving vs. straight-moving tracks
  - High-speed / accelerating vs. slow-moving storms
  - Tropical Storm vs. Hurricane vs. Major Hurricane intensity regimes
  - Named 2017-2020 US landfalling hurricanes (Harvey, Irma, Michael, Laura, Sally, Zeta)
  - H4 LightGBM feature importance (imagery/synoptic vs operational spread)
  - Residual correlation with physical diagnostics to identify 1-3 minimal, high-leverage variables

STRICT ANTI-LEAKAGE GUARD: Validation (2017-2020) ONLY. Sealed Test (2021-2025) untouched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hurricast.data.geo import haversine_km
from hurricast.models.features import (
    LEADS_H,
    YearlyImageryStore,
    compute_causal_storm_state,
    default_coast_geometry,
    extract_synoptic_physics_features,
    join_atcf_operational_features,
    load_dev_samples,
)

MODELS_DIR = Path("/workspace/hurricast/models/phase4_v1")
IMAGERY_DIR = Path("/workspace/hurricast/processed/imagery_v1")
REPO_ROOT = Path("/workspace/hurricast/repo")

NAMED_STORMS = [
    ("AL092017", "Harvey (2017)"),
    ("AL112017", "Irma (2017)"),
    ("AL142018", "Michael (2018)"),
    ("AL052019", "Dorian (2019)"),
    ("AL132020", "Laura (2020)"),
    ("AL192020", "Sally (2020)"),
    ("AL282020", "Zeta (2020)"),
]


def main() -> None:
    coast = default_coast_geometry()
    df_all = load_dev_samples(min_year=2001, max_year=2020, allow_sealed_test=False)
    df_all = compute_causal_storm_state(df_all, coast=coast)
    atcf_all, cone_radii = join_atcf_operational_features(df_all, coast=coast)

    is_val = ((df_all["split"] == "val") & (df_all["is_tropical_subtropical"])).to_numpy()
    df_val = df_all.loc[is_val].reset_index(drop=True)
    atcf_val = atcf_all.loc[is_val].reset_index(drop=True)

    store = YearlyImageryStore(IMAGERY_DIR, years=[2017, 2018, 2019, 2020], allow_sealed_test=False)
    syn_val = extract_synoptic_physics_features(df_val, store)

    preds = {}
    for m in ("H1", "H2", "H3", "H4_spread_only", "H4"):
        preds[m] = dict(np.load(MODELS_DIR / m / f"{m}_val.npz"))

    # Analyze at 72h (primary landfall-narrowing lead) and 48h
    report = {"regimes_72h": {}, "named_storms_72h": [], "h4_top_features": {}, "miss_correlations_72h": {}}

    k72 = LEADS_H.index(72)
    t_lat = df_val["lat_72h"].to_numpy(dtype=np.float64)
    t_lon = df_val["lon_72h"].to_numpy(dtype=np.float64)
    o_lat = atcf_val["OFCL_lat_72h"].to_numpy(dtype=np.float64)
    o_lon = atcf_val["OFCL_lon_72h"].to_numpy(dtype=np.float64)
    h4_lat = preds["H4"]["pred_lat"][:, k72].astype(np.float64)
    h4_lon = preds["H4"]["pred_lon"][:, k72].astype(np.float64)
    h4_r = preds["H4"]["cal_radius_km"][:, k72].astype(np.float64)
    h3_lat = preds["H3"]["pred_lat"][:, k72].astype(np.float64)
    h3_lon = preds["H3"]["pred_lon"][:, k72].astype(np.float64)
    ofcl_r = np.array([cone_radii[int(y)][72] for y in df_val["year"]], dtype=np.float64)

    m = np.isfinite(t_lat) & np.isfinite(o_lat) & np.isfinite(h4_lat)
    err_ofcl = np.where(m, haversine_km(o_lat, o_lon, t_lat, t_lon), np.nan)
    err_h4 = np.where(m, haversine_km(h4_lat, h4_lon, t_lat, t_lon), np.nan)
    err_h3 = np.where(m, haversine_km(h3_lat, h3_lon, t_lat, t_lon), np.nan)

    # Physical regime masks (strictly diagnostic on Val)
    # 1. Recurving: true 72h motion turns east (dlon_72h > +2 deg while moving north dlat_72h > +3 deg)
    dlat_true = t_lat - df_val["lat0"].to_numpy(dtype=np.float64)
    dlon_true = t_lon - df_val["lon0"].to_numpy(dtype=np.float64)
    is_recurving = m & (dlon_true > 2.0) & (dlat_true > 3.0)
    is_straight_west = m & (dlon_true <= -2.0)
    is_fast = m & (df_val["speed_6h_kmh"].to_numpy() >= 25.0)
    is_slow = m & (df_val["speed_6h_kmh"].to_numpy() < 15.0)
    is_major = m & (df_val["wind0_kt"].to_numpy() >= 96.0)
    is_weak = m & (df_val["wind0_kt"].to_numpy() < 50.0)

    for label, mask in (
        ("Recurving (NE turn)", is_recurving),
        ("Straight Westward", is_straight_west),
        ("Fast-moving (>=25 km/h)", is_fast),
        ("Slow/Stalling (<15 km/h)", is_slow),
        ("Major Hurricane (>=96 kt)", is_major),
        ("Weak TS/TD (<50 kt)", is_weak),
    ):
        n = int(mask.sum())
        if n == 0:
            continue
        report["regimes_72h"][label] = {
            "n": n,
            "ofcl_err_km": round(float(np.nanmean(err_ofcl[mask])), 1),
            "h3_err_km": round(float(np.nanmean(err_h3[mask])), 1),
            "h4_err_km": round(float(np.nanmean(err_h4[mask])), 1),
            "ofcl_cap_pct": round(float(np.nanmean(err_ofcl[mask] <= ofcl_r[mask])) * 100.0, 1),
            "h4_cap_pct": round(float(np.nanmean(err_h4[mask] <= h4_r[mask])) * 100.0, 1),
            "ofcl_r_km": round(float(np.nanmean(ofcl_r[mask])), 1),
            "h4_r_km": round(float(np.nanmean(h4_r[mask])), 1),
            "r_red_pct": round(100.0 * (1.0 - float(np.nanmean(h4_r[mask])) / float(np.nanmean(ofcl_r[mask]))), 1),
        }

    # Named 2017-2020 US landfalling hurricanes at 72h
    for sid, name in NAMED_STORMS:
        mask = m & (df_val["storm_id"].to_numpy() == sid)
        if mask.sum() == 0:
            continue
        report["named_storms_72h"].append({
            "storm_id": sid,
            "name": name,
            "n_72h_cycles": int(mask.sum()),
            "ofcl_err_km": round(float(np.nanmean(err_ofcl[mask])), 1),
            "h4_err_km": round(float(np.nanmean(err_h4[mask])), 1),
            "ofcl_r_km": round(float(np.nanmean(ofcl_r[mask])), 1),
            "h4_r_km": round(float(np.nanmean(h4_r[mask])), 1),
            "r_red_pct": round(100.0 * (1.0 - float(np.nanmean(h4_r[mask])) / float(np.nanmean(ofcl_r[mask]))), 1),
            "ofcl_cap_pct": round(float(np.nanmean(err_ofcl[mask] <= ofcl_r[mask])) * 100.0, 1),
            "h4_cap_pct": round(float(np.nanmean(err_h4[mask] <= h4_r[mask])) * 100.0, 1),
        })

    # Feature importance for H4 dynamic uncertainty radius model at 48h, 72h, 96h
    for tau in (48, 72, 96):
        art = joblib.load(MODELS_DIR / "H4" / f"H4_tau{tau}h.joblib")
        fnames = art["feature_names"]
        imp = np.mean([fm["rad"].feature_importances_ for fm in art["fold_models"]], axis=0)
        order = np.argsort(imp)[::-1][:12]
        report["h4_top_features"][f"rad_{tau}h"] = [
            {"feature": fnames[i], "importance": round(float(imp[i]), 1)} for i in order
        ]

    # Residual miss correlations at 72h (what drives H4's largest misses where err_h4 > h4_r?)
    h4_miss_excess = err_h4[m] - h4_r[m]
    diag_cols = {
        "lat0": df_val["lat0"].to_numpy()[m],
        "lon0": df_val["lon0"].to_numpy()[m],
        "wind0_kt": df_val["wind0_kt"].to_numpy()[m],
        "speed_6h_kmh": df_val["speed_6h_kmh"].to_numpy()[m],
        "syn_z_grad_ew": syn_val["syn_z_grad_ew"].to_numpy()[m],
        "syn_dz_nw": syn_val["syn_dz_nw"].to_numpy()[m],
        "syn_wv_asym_ew": syn_val["syn_wv_asym_ew"].to_numpy()[m],
        "syn_sst_local": syn_val["syn_sst_local"].to_numpy()[m],
    }
    for k, v in diag_cols.items():
        fin = np.isfinite(v) & np.isfinite(h4_miss_excess)
        if fin.sum() > 10:
            report["miss_correlations_72h"][k] = round(float(np.corrcoef(v[fin], h4_miss_excess[fin])[0, 1]), 3)

    out_fp = REPO_ROOT / "manifests" / "phase4_error_analysis.json"
    out_fp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
