"""Phase 5: One-Time Sealed Out-of-Sample Test (2021-2025) for HurriCast.

Evaluates Frozen HurriCast v2 and Frozen HurriCast v3 head-to-head against NHC Official (OFCL)
and TVCN on strictly causal 2021-2025 Atlantic hurricane seasons with ZERO retraining, ZERO
refitting, and ZERO hyperparameter/threshold tuning.

Outputs:
  - manifests/phase5_sealed_test_results.json
  - manifests/replay_examples_2021_2025.json
  - /workspace/hurricast/models/phase4_v1/H2/H2_sealed_test.npz
  - /workspace/hurricast/models/phase4_v1/H3/H3_sealed_test.npz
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

import joblib
import numpy as np
import pandas as pd
import torch
from shapely.geometry import mapping
from sklearn.metrics import brier_score_loss, roc_auc_score

from hurricast.data.geo import haversine_km
from hurricast.eval.baselines import (
    paired_storm_bootstrap_diff,
    polygon_area_km2,
)
from hurricast.eval.phase4b_eval import (
    build_cumulative_ellipse_cone,
    build_reference_cone_cache,
    compute_track_heading_unit,
    evaluate_phase4b_model,
    project_error_onto_heading,
    radial_winkler_score_km,
)
from hurricast.models.features import (
    LEADS_H,
    YearlyImageryStore,
    compute_causal_storm_state,
    default_coast_geometry,
    extract_synoptic_physics_features,
    join_atcf_operational_features,
    point_coast_dist_km,
)
from hurricast.models.phase4b_features import (
    _join_extended_atcf_and_gefs,
    build_lead_features as build_v2_lead_features,
)
from hurricast.models.phase4b_lean import (
    _along_cross_to_latlon,
    _build_regime_consensus_matrix,
    _truth_along_cross_error,
)
from hurricast.models.phase4c_features import (
    _normalize_extended_atcf,
    build_v3_lead_features,
    compute_v3_extra_features_for_split,
    load_phase4c_bundle,
)
from hurricast.models.phase4c_v3 import _build_v3_regime_matrix
from hurricast.models.vision_net import (
    ChannelScaler,
    SynopticDataset,
    SynopticVisionNet,
    predict_dataset,
)

REPO_ROOT = Path("/workspace/hurricast/repo")
PROC_DIR = Path("/workspace/hurricast/processed")
MODELS_V1_DIR = Path("/workspace/hurricast/models/phase4_v1")
MODELS_V2_DIR = Path("/workspace/hurricast/models/phase4b_v2/hurricast_v2_full")
MODELS_V3_DIR = Path("/workspace/hurricast/models/phase4c_v3/v3_pruned_f2")
SEALED_YEARS = [2021, 2022, 2023, 2024, 2025]
N_BOOT = 2000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all_frozen_checksums() -> dict[str, Any]:
    """Verify SHA-256 of ALL frozen v1 (H2/H3), v2, and v3 checkpoints before touching 2021-2025."""
    audit: dict[str, Any] = {"verified_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "checkpoints": {}}

    m1 = json.loads((REPO_ROOT / "manifests" / "frozen_model_v1.json").read_text())
    for k, info in m1["artifacts"].items():
        if not (k.startswith("H2/") or k.startswith("H3/")):
            continue
        p = Path(info["path"])
        actual = sha256_file(p)
        assert actual == info["sha256"], f"SHA-256 mismatch for {k}: {actual} != {info['sha256']}"
        audit["checkpoints"][f"v1/{k}"] = {"sha256": actual, "bytes": p.stat().st_size, "verified": True}

    for tag, fname in [("v2", "frozen_model_v2.json"), ("v3", "frozen_model_v3.json")]:
        m = json.loads((REPO_ROOT / "manifests" / fname).read_text())
        for k, info in m["checkpoints"].items():
            p = Path(info["path"])
            actual = sha256_file(p)
            assert actual == info["sha256"], f"SHA-256 mismatch for {tag}/{k}: {actual} != {info['sha256']}"
            assert p.stat().st_size == info["bytes"], f"Size mismatch for {tag}/{k}"
            audit["checkpoints"][f"{tag}/{k}"] = {"sha256": actual, "bytes": p.stat().st_size, "verified": True}

    return audit


def run_frozen_vision_inference(
    tier_name: str,
    df_te: pd.DataFrame,
    store_te: YearlyImageryStore,
) -> dict[str, np.ndarray]:
    """Run zero-retraining 4-fold ensemble inference with frozen H2 or H3 checkpoints."""
    torch.set_num_threads(8)
    tier_dir = MODELS_V1_DIR / tier_name
    out_npz = tier_dir / f"{tier_name}_sealed_test.npz"
    if out_npz.exists():
        loaded = dict(np.load(out_npz))
        if loaded["pred_lat"].shape[0] == len(df_te):
            print(f"[{tier_name}] Loaded cached sealed-test predictions from {out_npz}", flush=True)
            return loaded

    fold_preds = []
    for f_idx in range(4):
        ckpt = torch.load(tier_dir / f"{tier_name}_fold{f_idx}.pt", map_location="cpu", weights_only=False)
        channels = tuple(int(c) for c in ckpt["channels"])
        sc_d = ckpt["scaler"]
        scaler = ChannelScaler(
            mean=np.asarray(sc_d["mean"], dtype=np.float32),
            std=np.asarray(sc_d["std"], dtype=np.float32),
            state_mean=np.asarray(sc_d["state_mean"], dtype=np.float32),
            state_std=np.asarray(sc_d["state_std"], dtype=np.float32),
        )
        model = SynopticVisionNet(in_channels=len(channels), emb_dim=32)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        ds_te = SynopticDataset(df_te, store_te, channels, scaler)
        fold_preds.append(predict_dataset(model, ds_te, batch_size=128))

    ens = {
        k: np.mean([fp[k] for fp in fold_preds], axis=0).astype(np.float32)
        for k in ("pred_lat", "pred_lon", "raw_radius_km", "prob_lf", "prob_us_lf", "embedding")
    }
    np.savez_compressed(out_npz, **ens)
    print(f"[{tier_name}] Ran frozen 4-fold inference on {len(df_te)} cycles -> {out_npz}", flush=True)
    return ens


def build_sealed_test_bundle() -> tuple[dict[str, Any], dict[str, Any]]:
    """Build strictly causal 2021-2025 feature bundle matching Phase 4b/4c identically."""
    coast = default_coast_geometry()
    df_all = pd.read_parquet(PROC_DIR / "hurdat2_samples.parquet")
    df_all["t0_utc"] = pd.to_datetime(df_all["t0_utc"], utc=True)

    df_te_all = df_all[df_all["year"].isin(SEALED_YEARS)].copy().reset_index(drop=True)
    df_te_all = compute_causal_storm_state(df_te_all, coast=coast)

    # Combine 2001-2020 + 2021-2025 ATCF strictly for causal trailing-5y NHC cone radii (< Y)
    atcf_01_20 = pd.read_parquet(PROC_DIR / "atcf_forecasts_2001_2020.parquet")
    atcf_21_25 = pd.read_parquet(PROC_DIR / "atcf_forecasts_2021_2025.parquet")
    atcf_combined_path = PROC_DIR / "atcf_forecasts_2001_2025_combined.parquet"
    pd.concat([atcf_01_20, atcf_21_25], ignore_index=True).to_parquet(atcf_combined_path, index=False)

    atcf_te_all, cone_radii = join_atcf_operational_features(
        df_te_all, atcf_path=atcf_combined_path, coast=coast
    )

    # Match Validation & NHC official verification: tropical/subtropical cycles
    is_ts = df_te_all["is_tropical_subtropical"].to_numpy(dtype=bool)
    df_te = df_te_all.loc[is_ts].reset_index(drop=True)
    atcf_te = atcf_te_all.loc[is_ts].reset_index(drop=True)

    # ERA5 causal steering & shear
    era5 = pd.read_parquet(PROC_DIR / "era5_steering_2021_2025.parquet")
    era5["t0_utc"] = pd.to_datetime(era5["t0_utc"], utc=True)
    era5_cols = [c for c in era5.columns if c.startswith("era5_")]
    m_e5 = df_te[["storm_id", "t0_utc", "heading_sin", "heading_cos"]].merge(
        era5[["storm_id", "t0_utc"] + era5_cols], on=["storm_id", "t0_utc"], how="left"
    )
    assert not m_e5[era5_cols].isna().any().any(), f"Missing ERA5 rows: {m_e5[era5_cols].isna().sum().to_dict()}"
    spd = np.maximum(m_e5["era5_spd500"].to_numpy(dtype=np.float64), 0.5)
    align = (
        m_e5["heading_sin"].to_numpy(dtype=np.float64) * m_e5["era5_u500"].to_numpy(dtype=np.float64)
        + m_e5["heading_cos"].to_numpy(dtype=np.float64) * m_e5["era5_v500"].to_numpy(dtype=np.float64)
    ) / spd
    m_e5["era5_steer_align_cos"] = np.clip(align, -1.0, 1.0).astype(np.float32)
    era5_te = m_e5[era5_cols + ["era5_steer_align_cos"]].reset_index(drop=True)

    # Synoptic-vision tensors & physics scalars
    store_te = YearlyImageryStore(PROC_DIR / "imagery_v1", years=SEALED_YEARS, allow_sealed_test=True)
    syn_te = extract_synoptic_physics_features(df_te, store_te)

    # Frozen H2 & H3 4-fold ensemble inference (ZERO retraining)
    h2_te = run_frozen_vision_inference("H2", df_te, store_te)
    h3_te = run_frozen_vision_inference("H3", df_te, store_te)

    # Extended dynamical ATCF + GEFS directional spread
    ext_te = _join_extended_atcf_and_gefs(
        df_te,
        atcf_ext_path=PROC_DIR / "atcf_extended_2021_2025.parquet",
        gefs_path=PROC_DIR / "gefs_spread_2021_2025.parquet",
    )

    nhc_r_te = np.zeros((len(df_te), len(LEADS_H)), dtype=np.float64)
    for k, tau in enumerate(LEADS_H):
        nhc_r_te[:, k] = [cone_radii[int(y)][tau] for y in df_te["year"]]

    # Strictly causal v3 extra features (F2 recent verified storm model skill <= t0_utc)
    ext_all_te = _normalize_extended_atcf(PROC_DIR / "atcf_extended_2021_2025.parquet", allow_sealed_test=True)
    gefs_raw_te = pd.read_parquet(PROC_DIR / "gefs_spread_2021_2025.parquet")
    gefs_raw_te["t0_utc"] = pd.to_datetime(gefs_raw_te["t0_utc"], utc=True)

    syn_all_te = extract_synoptic_physics_features(df_te_all, store_te)
    syn_lookup_te = pd.concat([df_te_all[["storm_id", "t0_utc"]], syn_all_te], axis=1)

    v3_extra_te = compute_v3_extra_features_for_split(
        df_te, ext_te, nhc_r_te, ext_all_te, gefs_raw_te, syn_lookup_te, era5_te,
        allow_sealed_test=True,
    )

    # Also load Train climatological landfall rates from 2008-2016 (strictly frozen from Train)
    df_tr = df_all[(df_all["split"] == "train") & (df_all["year"] >= 2008) & (df_all["is_tropical_subtropical"])]
    train_clim_lf = {tau: float(df_tr[f"y_lf_{tau}h"].mean()) for tau in LEADS_H}
    train_clim_us = {tau: float(df_tr[f"y_us_lf_{tau}h"].mean()) for tau in LEADS_H}

    # Data coverage audit
    coverage = {
        "total_hurdat2_cycles_2021_2025": int(len(df_te_all)),
        "tropical_subtropical_cycles_2021_2025": int(len(df_te)),
        "n_storms_all": int(df_te_all["storm_id"].nunique()),
        "n_storms_tropical_subtropical": int(df_te["storm_id"].nunique()),
        "by_year": {},
        "era5_nan_rate": 0.0,
        "nhc_causal_trailing_5y_cone_radii_km": {
            str(y): {str(t): round(float(cone_radii[y][t]), 2) for t in LEADS_H} for y in SEALED_YEARS
        },
        "lead_availability": {},
    }
    for yr in SEALED_YEARS:
        sub = df_te[df_te["year"] == yr]
        sub_atcf = atcf_te.loc[sub.index]
        coverage["by_year"][str(yr)] = {
            "cycles": int(len(sub)),
            "storms": int(sub["storm_id"].nunique()),
            "ofcl_24h": int(sub_atcf["OFCL_lat_24h"].notna().sum()),
            "tvcn_24h": int(sub_atcf["TVCN_lat_24h"].notna().sum()),
            "max_t0_utc": str(sub["t0_utc"].max()),
        }
    for tau in LEADS_H:
        has_truth = df_te[f"lat_{tau}h"].notna()
        has_ofcl = atcf_te[f"OFCL_lat_{tau}h"].notna()
        has_tvcn = atcf_te[f"TVCN_lat_{tau}h"].notna()
        has_gefs = ext_te[tau]["has_gefs"].to_numpy() > 0.5
        coverage["lead_availability"][str(tau)] = {
            "truth_cycles": int(has_truth.sum()),
            "ofcl_verified": int((has_truth & has_ofcl).sum()),
            "tvcn_verified": int((has_truth & has_tvcn).sum()),
            "paired_ofcl_tvcn": int((has_truth & has_ofcl & has_tvcn).sum()),
            "gefs_coverage_pct": round(100.0 * float(has_gefs[has_truth].mean()), 1),
        }

    bundle_te = {
        "coast": coast,
        "cone_radii": cone_radii,
        "df_te": df_te,
        "df_te_all": df_te_all,
        "atcf_te": atcf_te,
        "era5_te": era5_te,
        "syn_te": syn_te,
        "ext_te": ext_te,
        "h2_te": h2_te,
        "h3_te": h3_te,
        "nhc_r_te": nhc_r_te,
        "v3_te": v3_extra_te,
        "train_clim_lf": train_clim_lf,
        "train_clim_us": train_clim_us,
    }
    return bundle_te, coverage


def predict_frozen_model_raw(
    model_version: str,
    bundle: dict[str, Any],
    split: str,
    frozen_dir: Path,
) -> dict[str, Any]:
    """Run ZERO-RETRAINING inference for Frozen v2 or Frozen v3 on split ('va' or 'te').

    Returns track predictions, raw uncalibrated cone axes (r_raw, a_raw, b_raw), static-frozen
    cones, nonconformity scores (for causal rolling < Y calibration), and landfall probabilities.
    """
    df = bundle[f"df_{split}"]
    atcf = bundle[f"atcf_{split}"]
    nhc_r = bundle[f"nhc_r_{split}"]
    n, nl = len(df), len(LEADS_H)

    pred_lat = np.full((n, nl), np.nan)
    pred_lon = np.full((n, nl), np.nan)
    r_raw = np.full((n, nl), np.nan)
    a_raw = np.full((n, nl), np.nan)
    b_raw = np.full((n, nl), np.nan)
    s_circ = np.full((n, nl), np.nan)
    s_ell = np.full((n, nl), np.nan)
    valid_truth = np.zeros((n, nl), dtype=bool)
    q_circ_static = {}
    q_ell_static = {}
    prob_lf = np.full((n, nl), np.nan)
    prob_us = np.full((n, nl), np.nan)

    prefix = "v2" if model_version == "v2" else "v3"
    for k, tau in enumerate(LEADS_H):
        ckpt = joblib.load(frozen_dir / f"{prefix}_tau{tau}h.joblib")
        if model_version == "v2":
            X = build_v2_lead_features(bundle, split, tau, include_synoptic_imagery=True)
            M = _build_regime_consensus_matrix(X, include_synoptic_imagery=True)[ckpt["regime_cols"]]
        else:
            X = build_v3_lead_features(
                bundle, split, tau,
                enable_f1=bool(ckpt["enable_f1"]),
                enable_f2=bool(ckpt["enable_f2"]),
                enable_f3=bool(ckpt["enable_f3"]),
            )
            M = _build_v3_regime_matrix(
                X,
                enable_f1=bool(ckpt["enable_f1"]),
                enable_f2=bool(ckpt["enable_f2"]),
                enable_f3=bool(ckpt["enable_f3"]),
            )[ckpt["regime_cols"]]

        X_trk = X[ckpt["track_cols"]]
        U = X[ckpt["unc_cols"]]

        tv_lat = atcf[f"TVCN_lat_{tau}h"].to_numpy(dtype=np.float64)
        tv_lon = atcf[f"TVCN_lon_{tau}h"].to_numpy(dtype=np.float64)
        ux = bundle[f"ext_{split}"][tau]["tvcn_ux"].to_numpy(dtype=np.float64)
        uy = bundle[f"ext_{split}"][tau]["tvcn_uy"].to_numpy(dtype=np.float64)
        r_safe = np.maximum(nhc_r[:, k], 30.0)

        m2_a = np.mean([f["m2_a"].predict(M) for f in ckpt["track_folds"]], axis=0)
        m2_c = np.mean([f["m2_c"].predict(M) for f in ckpt["track_folds"]], axis=0)
        m3_a = np.mean([f["m3_a"].predict(X_trk) for f in ckpt["track_folds"]], axis=0)
        m3_c = np.mean([f["m3_c"].predict(X_trk) for f in ckpt["track_folds"]], axis=0)
        alpha = float(ckpt["alpha_opt"])
        da = alpha * (0.5 * m2_a + 0.5 * m3_a)
        dc = alpha * (0.5 * m2_c + 0.5 * m3_c)
        pl, plo = _along_cross_to_latlon(tv_lat, tv_lon, ux, uy, da, dc)
        pred_lat[:, k] = pl
        pred_lon[:, k] = plo

        va_iso = np.mean([0.5 * f["ri_iso"].predict(U) + 0.5 * f["lg_iso"].predict(U) for f in ckpt["unc_folds"]], axis=0)
        va_a = np.mean([0.5 * f["ri_a"].predict(U) + 0.5 * f["lg_a"].predict(U) for f in ckpt["unc_folds"]], axis=0)
        va_b = np.mean([0.5 * f["ri_b"].predict(U) + 0.5 * f["lg_b"].predict(U) for f in ckpt["unc_folds"]], axis=0)

        rr = np.clip(np.exp(va_iso) - 0.15, 0.35, 2.20) * r_safe
        a_rel = np.clip(np.exp(va_a) - 0.12, 0.25, 2.20)
        b_rel = np.clip(np.exp(va_b) - 0.12, 0.25, 2.20)
        ratio = np.clip(a_rel / np.maximum(b_rel, 0.1), 0.65, 1.85)
        geo = np.sqrt(a_rel * b_rel)
        ar = geo * np.sqrt(ratio) * r_safe
        br = (geo / np.sqrt(ratio)) * r_safe

        r_raw[:, k] = rr
        a_raw[:, k] = ar
        b_raw[:, k] = br
        q_circ_static[tau] = float(ckpt["q_circ_static"])
        q_ell_static[tau] = float(ckpt["q_ell_static"])

        # Nonconformity scores (used strictly for causal rolling < Y calibration on future years)
        t_lat = df[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon = df[f"lon_{tau}h"].to_numpy(dtype=np.float64)
        vt = np.isfinite(tv_lat) & np.isfinite(tv_lon) & np.isfinite(t_lat) & np.isfinite(t_lon)
        valid_truth[:, k] = vt
        err = haversine_km(pl, plo, t_lat, t_lon)
        ea, ec = _truth_along_cross_error(pl, plo, t_lat, t_lon, ux, uy)
        s_circ[:, k] = err / np.maximum(rr, 10.0)
        s_ell[:, k] = np.hypot(ea / np.maximum(ar, 10.0), ec / np.maximum(br, 10.0))

        # Landfall probabilities (using strictly frozen q_static just as in training)
        L = U.copy()
        L["dist_us_over_r"] = (L["tvcn_dist_us_km"].to_numpy(dtype=np.float64) / np.maximum(rr * q_circ_static[tau], 20.0)).astype(np.float32)
        L["dist_us_over_b"] = (L["tvcn_dist_us_km"].to_numpy(dtype=np.float64) / np.maximum(br * q_ell_static[tau], 20.0)).astype(np.float32)
        L["dist_atl_over_r"] = (L["tvcn_dist_atl_km"].to_numpy(dtype=np.float64) / np.maximum(rr * q_circ_static[tau], 20.0)).astype(np.float32)
        L = L[ckpt["lf_cols"]]

        prob_lf[:, k] = np.mean(
            [0.5 * f["lr_lf"].predict_proba(L)[:, 1] + 0.5 * f["lg_lf"].predict_proba(L)[:, 1] for f in ckpt["lf_folds"]],
            axis=0,
        )
        prob_us[:, k] = np.mean(
            [0.5 * f["lr_us"].predict_proba(L)[:, 1] + 0.5 * f["lg_us"].predict_proba(L)[:, 1] for f in ckpt["lf_folds"]],
            axis=0,
        )

    return {
        "pred_lat": pred_lat,
        "pred_lon": pred_lon,
        "r_raw": r_raw,
        "a_raw": a_raw,
        "b_raw": b_raw,
        "s_circ": s_circ,
        "s_ell": s_ell,
        "valid_truth": valid_truth,
        "q_circ_static": q_circ_static,
        "q_ell_static": q_ell_static,
        "prob_lf": prob_lf,
        "prob_us": prob_us,
    }


def apply_static_and_causal_rolling_cones(
    pred_va: dict[str, Any],
    yrs_va: np.ndarray,
    pred_te: dict[str, Any],
    yrs_te: np.ndarray,
    target_q: float = 0.67,
    window_years: int = 5,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Compute Static-Frozen (2008-2016) and Strictly Causal Rolling (< Y, trailing-5y) cones on 2021-2025.

    Causal invariant: for Sealed Test year Y in {2021..2025}, rolling q(Y) uses ONLY years in
    [Y - window_years, Y - 1] strictly < Y (2017-2020 validation + earlier sealed test years < Y).
    """
    q_eff = min(0.73, target_q + 0.04)  # 0.71, exact Phase 4b/4c formula
    n_te, nl = pred_te["pred_lat"].shape
    cones = {
        "ellipse_static": {"a": np.full((n_te, nl), np.nan), "b": np.full((n_te, nl), np.nan)},
        "ellipse_rolling": {"a": np.full((n_te, nl), np.nan), "b": np.full((n_te, nl), np.nan)},
    }
    q_log: dict[str, Any] = {}

    for k, tau in enumerate(LEADS_H):
        q_es = pred_te["q_ell_static"][tau]
        cones["ellipse_static"]["a"][:, k] = pred_te["a_raw"][:, k] * q_es
        cones["ellipse_static"]["b"][:, k] = pred_te["b_raw"][:, k] * q_es

        q_roll_yr: dict[int, float] = {}
        for y in SEALED_YEARS:
            lo, hi = y - window_years, y - 1
            pts = []
            m_va = pred_va["valid_truth"][:, k] & (yrs_va >= lo) & (yrs_va <= hi) & np.isfinite(pred_va["s_ell"][:, k])
            if m_va.sum() > 0:
                pts.append(pred_va["s_ell"][m_va, k])
            m_te = pred_te["valid_truth"][:, k] & (yrs_te >= lo) & (yrs_te <= hi) & np.isfinite(pred_te["s_ell"][:, k])
            if m_te.sum() > 0:
                pts.append(pred_te["s_ell"][m_te, k])
            arr = np.concatenate(pts) if pts else np.array([])
            q_roll_yr[y] = float(np.quantile(arr, q_eff)) if len(arr) >= 30 else q_es

        q_vec = np.array([q_roll_yr[int(y)] for y in yrs_te], dtype=np.float64)
        cones["ellipse_rolling"]["a"][:, k] = pred_te["a_raw"][:, k] * q_vec
        cones["ellipse_rolling"]["b"][:, k] = pred_te["b_raw"][:, k] * q_vec
        q_log[str(tau)] = {
            "q_ell_static": round(q_es, 4),
            "q_ell_rolling": {str(y): round(v, 4) for y, v in q_roll_yr.items()},
        }
    return cones, q_log


def _baseline_landfall_probs(atcf_df: pd.DataFrame, nhc_r: np.ndarray, coast, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    n, nl = len(atcf_df), len(LEADS_H)
    lats = np.column_stack([atcf_df[f"{prefix}_lat_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
    lons = np.column_stack([atcf_df[f"{prefix}_lon_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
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
                sig = max(float(nhc_r[i, k]) / 1.4891, 20.0)
                p_all[i, k] = math.exp(-0.5 * (d_atl / sig) ** 2)
                p_us[i, k] = math.exp(-0.5 * (d_us / sig) ** 2)
    return p_all, p_us


def _per_row_cone_metrics(
    df: pd.DataFrame,
    atcf: pd.DataFrame,
    coast,
    pred_lat: np.ndarray,
    pred_lon: np.ndarray,
    a_along_km: np.ndarray,
    b_cross_km: np.ndarray,
) -> dict[int, pd.DataFrame]:
    lat0 = df["lat0"].to_numpy(dtype=np.float64)
    lon0 = df["lon0"].to_numpy(dtype=np.float64)
    sids = df["storm_id"].to_numpy()
    yrs = df["year"].to_numpy(dtype=np.int32)
    out: dict[int, pd.DataFrame] = {}
    for k, tau in enumerate(LEADS_H):
        t_lat = df[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon = df[f"lon_{tau}h"].to_numpy(dtype=np.float64)
        ofcl_lat = atcf[f"OFCL_lat_{tau}h"].to_numpy(dtype=np.float64)
        ofcl_lon = atcf[f"OFCL_lon_{tau}h"].to_numpy(dtype=np.float64)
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
        dlat_true = t_lat - lat0
        dlon_true = t_lon - lon0
        is_rec = (dlon_true > 2.0) & (dlat_true > 3.0)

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
                "year": int(yrs[idx]),
                "is_recurving": bool(is_rec[idx]),
                "captured": cap,
                "winkler_km": wink,
                "area_km2": float(polygon_area_km2(poly)),
                "us_span_km": float(coast.corridor_coast_span_km(poly, us_only=True)),
            })
        out[tau] = pd.DataFrame(rows)
    return out


def paired_h2h_v3_vs_v2(
    df: pd.DataFrame,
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
    sids = df["storm_id"].to_numpy()
    res: dict[str, Any] = {"track": {}, "cone": {}, "landfall_all": {}, "landfall_us": {}}
    for k, tau in enumerate(LEADS_H):
        t_lat = df[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon = df[f"lon_{tau}h"].to_numpy(dtype=np.float64)
        m = (
            np.isfinite(t_lat) & np.isfinite(t_lon)
            & np.isfinite(v3_lat[:, k]) & np.isfinite(v2_lat[:, k])
        )
        e3 = haversine_km(v3_lat[m, k], v3_lon[m, k], t_lat[m], t_lon[m])
        e2 = haversine_km(v2_lat[m, k], v2_lon[m, k], t_lat[m], t_lon[m])
        dt = paired_storm_bootstrap_diff(
            pd.DataFrame({"storm_id": sids[m], "v3": e3, "v2": e2}),
            "v3", "v2", n_boot=n_boot, seed=800 + tau,
        )
        res["track"][str(tau)] = {
            "n_cycles": int(m.sum()),
            "v3_mae_km": round(float(np.mean(e3)), 2),
            "v2_mae_km": round(float(np.mean(e2)), 2),
            "delta_v3_minus_v2_km": round(dt["diff_mean"], 2),
            "delta_pct": round(100.0 * dt["diff_mean"] / max(float(np.mean(e2)), 1e-6), 2),
            "ci95": [round(dt["ci95_low"], 2), round(dt["ci95_high"], 2)],
            "p_value": round(dt["p_value"], 4),
        }

        c3 = v3_cone_rows[tau].merge(v2_cone_rows[tau], on=["row_idx", "storm_id"], suffixes=("_v3", "_v2"))
        c3 = c3.merge(ofcl_cone_cache[tau][["row_idx", "us_span_km"]].rename(columns={"us_span_km": "ofcl_us_span"}), on="row_idx", how="left")
        dw = paired_storm_bootstrap_diff(c3, "winkler_km_v3", "winkler_km_v2", n_boot=n_boot, seed=810 + tau)
        da = paired_storm_bootstrap_diff(c3, "area_km2_v3", "area_km2_v2", n_boot=n_boot, seed=820 + tau)
        us_sub = c3[c3["ofcl_us_span"] > 0]
        ds = paired_storm_bootstrap_diff(us_sub, "us_span_km_v3", "us_span_km_v2", n_boot=n_boot, seed=830 + tau) if len(us_sub) >= 10 else {"diff_mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "p_value": 1.0}
        res["cone"][str(tau)] = {
            "n_cycles": int(len(c3)),
            "delta_winkler_km": round(dw["diff_mean"], 2),
            "winkler_ci95": [round(dw["ci95_low"], 2), round(dw["ci95_high"], 2)],
            "winkler_p": round(dw["p_value"], 4),
            "delta_area_pct": round(100.0 * da["diff_mean"] / max(float(c3["area_km2_v2"].mean()), 1.0), 2),
            "delta_us_span_km": round(ds["diff_mean"], 2),
            "us_span_p": round(ds["p_value"], 4),
        }

        for key_name, y_col, p3_arr, p2_arr, sd in [
            ("landfall_all", f"y_lf_{tau}h", v3_prob_lf[:, k], v2_prob_lf[:, k], 840 + tau),
            ("landfall_us", f"y_us_lf_{tau}h", v3_prob_us[:, k], v2_prob_us[:, k], 850 + tau),
        ]:
            y = df[y_col].to_numpy(dtype=np.float64)
            ml = np.isfinite(y) & np.isfinite(p3_arr) & np.isfinite(p2_arr)
            b3 = (np.clip(p3_arr[ml], 1e-6, 1 - 1e-6) - y[ml]) ** 2
            b2 = (np.clip(p2_arr[ml], 1e-6, 1 - 1e-6) - y[ml]) ** 2
            db = paired_storm_bootstrap_diff(
                pd.DataFrame({"storm_id": sids[ml], "b3": b3, "b2": b2}),
                "b3", "b2", n_boot=n_boot, seed=sd,
            )
            res[key_name][str(tau)] = {
                "v3_brier": round(float(np.mean(b3)), 5),
                "v2_brier": round(float(np.mean(b2)), 5),
                "delta_brier": round(db["diff_mean"], 5),
                "p_value": round(db["p_value"], 4),
            }
    return res


def compute_calibration_reliability(df: pd.DataFrame, prob_arr: np.ndarray, y_prefix: str, n_bins: int = 5) -> dict[str, Any]:
    out = {}
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for k, tau in enumerate(LEADS_H):
        y = df[f"{y_prefix}_{tau}h"].to_numpy(dtype=np.float64)
        p = prob_arr[:, k].astype(np.float64)
        m = np.isfinite(y) & np.isfinite(p)
        yv, pv = y[m], np.clip(p[m], 0.0, 1.0)
        bins = []
        ece = 0.0
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            mb = (pv >= lo) & (pv <= hi if b == n_bins - 1 else pv < hi)
            cnt = int(mb.sum())
            if cnt > 0:
                mp = float(pv[mb].mean())
                my = float(yv[mb].mean())
                ece += (cnt / len(yv)) * abs(mp - my)
                bins.append({"bin": [round(lo, 2), round(hi, 2)], "n": cnt, "mean_pred": round(mp, 4), "obs_rate": round(my, 4)})
            else:
                bins.append({"bin": [round(lo, 2), round(hi, 2)], "n": 0, "mean_pred": None, "obs_rate": None})
        out[str(tau)] = {"ece": round(float(ece), 4), "bins": bins}
    return out


def compute_yearly_breakdown(
    df: pd.DataFrame,
    atcf: pd.DataFrame,
    pred_v2: dict[str, Any],
    pred_v3: dict[str, Any],
    v2_cones_roll: dict[int, pd.DataFrame],
    v3_cones_roll: dict[int, pd.DataFrame],
    ofcl_cone_cache: dict[int, pd.DataFrame],
    ofcl_us_probs: np.ndarray,
) -> dict[str, Any]:
    out = {}
    for yr in SEALED_YEARS:
        my = (df["year"] == yr).to_numpy()
        yr_d: dict[str, Any] = {
            "n_cycles": int(my.sum()),
            "n_storms": int(df.loc[my, "storm_id"].nunique()),
            "leads": {},
        }
        for k, tau in enumerate(LEADS_H):
            t_lat = df[f"lat_{tau}h"].to_numpy(dtype=np.float64)
            t_lon = df[f"lon_{tau}h"].to_numpy(dtype=np.float64)
            o_lat = atcf[f"OFCL_lat_{tau}h"].to_numpy(dtype=np.float64)
            o_lon = atcf[f"OFCL_lon_{tau}h"].to_numpy(dtype=np.float64)
            tv_lat = atcf[f"TVCN_lat_{tau}h"].to_numpy(dtype=np.float64)
            tv_lon = atcf[f"TVCN_lon_{tau}h"].to_numpy(dtype=np.float64)
            m = my & np.isfinite(t_lat) & np.isfinite(o_lat) & np.isfinite(pred_v3["pred_lat"][:, k]) & np.isfinite(pred_v2["pred_lat"][:, k])
            if m.sum() == 0:
                continue
            eo = float(np.mean(haversine_km(o_lat[m], o_lon[m], t_lat[m], t_lon[m])))
            etv = float(np.mean(haversine_km(tv_lat[m], tv_lon[m], t_lat[m], t_lon[m])))
            ev2 = float(np.mean(haversine_km(pred_v2["pred_lat"][m, k], pred_v2["pred_lon"][m, k], t_lat[m], t_lon[m])))
            ev3 = float(np.mean(haversine_km(pred_v3["pred_lat"][m, k], pred_v3["pred_lon"][m, k], t_lat[m], t_lon[m])))

            # Cone span & recurving capture for this year
            c3 = v3_cones_roll[tau]
            c3_y = c3[c3["year"] == yr].merge(
                ofcl_cone_cache[tau][["row_idx", "captured", "us_span_km"]].rename(
                    columns={"captured": "ofcl_cap", "us_span_km": "ofcl_us_span"}
                ),
                on="row_idx", how="inner",
            )
            us_m = c3_y["ofcl_us_span"] > 0
            us_red = round(100.0 * (1.0 - float(c3_y.loc[us_m, "us_span_km"].mean()) / float(c3_y.loc[us_m, "ofcl_us_span"].mean())), 1) if us_m.sum() >= 3 else None

            # US landfall Brier
            y_us = df[f"y_us_lf_{tau}h"].to_numpy(dtype=np.float64)
            ml = my & np.isfinite(y_us) & np.isfinite(ofcl_us_probs[:, k]) & np.isfinite(pred_v3["prob_us"][:, k])
            bs_o = float(brier_score_loss(y_us[ml], np.clip(ofcl_us_probs[ml, k], 1e-6, 1 - 1e-6))) if ml.sum() >= 5 else None
            bs_v3 = float(brier_score_loss(y_us[ml], np.clip(pred_v3["prob_us"][ml, k], 1e-6, 1 - 1e-6))) if ml.sum() >= 5 else None

            yr_d["leads"][str(tau)] = {
                "n": int(m.sum()),
                "ofcl_mae_km": round(eo, 2),
                "tvcn_mae_km": round(etv, 2),
                "v2_mae_km": round(ev2, 2),
                "v3_mae_km": round(ev3, 2),
                "v3_vs_ofcl_pct": round(100.0 * (eo - ev3) / max(eo, 1e-6), 2),
                "v2_vs_ofcl_pct": round(100.0 * (eo - ev2) / max(eo, 1e-6), 2),
                "v3_us_span_red_pct": us_red,
                "ofcl_us_brier": round(bs_o, 5) if bs_o is not None else None,
                "v3_us_brier": round(bs_v3, 5) if bs_v3 is not None else None,
            }
        out[str(yr)] = yr_d
    return out


def extract_major_storm_case_studies(
    df: pd.DataFrame,
    atcf: pd.DataFrame,
    pred_v2: dict[str, Any],
    pred_v3: dict[str, Any],
    v2_cones_roll: dict[int, pd.DataFrame],
    v3_cones_roll: dict[int, pd.DataFrame],
    ofcl_cone_cache: dict[int, pd.DataFrame],
    ofcl_us_probs: np.ndarray,
) -> list[dict[str, Any]]:
    """Extract storm-by-storm verification for iconic 2021-2025 hurricanes + top 2025 storms."""
    target_names = [
        ("IDA", 2021),
        ("IAN", 2022),
        ("FIONA", 2022),
        ("IDALIA", 2023),
        ("BERYL", 2024),
        ("HELENE", 2024),
        ("MILTON", 2024),
    ]
    # Add top 2 hurricanes of 2025 by peak wind0_kt
    s25 = (
        df[df["year"] == 2025]
        .groupby(["storm_id", "name"], as_index=False)
        .agg(max_wind=("wind0_kt", "max"), us_lf=("y_us_lf_120h", "max"), n_cyc=("storm_id", "size"))
        .sort_values(["us_lf", "max_wind", "n_cyc"], ascending=False)
    )
    for _, r in s25.head(2).iterrows():
        target_names.append((str(r["name"]).upper(), 2025))

    cases = []
    for name, yr in target_names:
        sub = df[(df["year"] == yr) & (df["name"].str.upper() == name)]
        if len(sub) == 0:
            continue
        sid = str(sub["storm_id"].iloc[0])
        m_sid = (df["storm_id"] == sid).to_numpy()
        case: dict[str, Any] = {
            "storm_id": sid,
            "name": name.title(),
            "year": yr,
            "n_cycles": int(m_sid.sum()),
            "peak_wind_kt": int(sub["wind0_kt"].max()),
            "us_landfall": bool(sub["y_us_lf_120h"].max() > 0.5),
            "leads": {},
        }
        for k, tau in enumerate([24, 48, 72]):
            t_lat = df[f"lat_{tau}h"].to_numpy(dtype=np.float64)
            t_lon = df[f"lon_{tau}h"].to_numpy(dtype=np.float64)
            o_lat = atcf[f"OFCL_lat_{tau}h"].to_numpy(dtype=np.float64)
            o_lon = atcf[f"OFCL_lon_{tau}h"].to_numpy(dtype=np.float64)
            m = m_sid & np.isfinite(t_lat) & np.isfinite(o_lat) & np.isfinite(pred_v3["pred_lat"][:, k])
            if m.sum() == 0:
                continue
            eo = float(np.mean(haversine_km(o_lat[m], o_lon[m], t_lat[m], t_lon[m])))
            ev2 = float(np.mean(haversine_km(pred_v2["pred_lat"][m, k], pred_v2["pred_lon"][m, k], t_lat[m], t_lon[m])))
            ev3 = float(np.mean(haversine_km(pred_v3["pred_lat"][m, k], pred_v3["pred_lon"][m, k], t_lat[m], t_lon[m])))

            c3 = v3_cones_roll[tau]
            c3_s = c3[c3["storm_id"] == sid].merge(
                ofcl_cone_cache[tau][["row_idx", "captured", "us_span_km"]].rename(
                    columns={"captured": "ofcl_cap", "us_span_km": "ofcl_us_span"}
                ),
                on="row_idx", how="inner",
            )
            us_m = c3_s["ofcl_us_span"] > 0
            case["leads"][str(tau)] = {
                "n": int(m.sum()),
                "ofcl_mae_km": round(eo, 1),
                "v2_mae_km": round(ev2, 1),
                "v3_mae_km": round(ev3, 1),
                "ofcl_cap_pct": round(100.0 * float(c3_s["ofcl_cap"].mean()), 1) if len(c3_s) else None,
                "v3_cap_pct": round(100.0 * float(c3_s["captured"].mean()), 1) if len(c3_s) else None,
                "ofcl_us_span_km": round(float(c3_s.loc[us_m, "ofcl_us_span"].mean()), 1) if us_m.sum() else None,
                "v3_us_span_km": round(float(c3_s.loc[us_m, "us_span_km"].mean()), 1) if us_m.sum() else None,
                "ofcl_mean_us_prob": round(float(np.nanmean(ofcl_us_probs[m, k])), 3),
                "v3_mean_us_prob": round(float(np.nanmean(pred_v3["prob_us"][m, k])), 3),
            }
        cases.append(case)
    return cases


def _poly_to_coords(poly) -> list[list[list[float]]]:
    """Convert Shapely Polygon/MultiPolygon to compact rounded GeoJSON-style coordinate rings [[lon, lat], ...]."""
    g = mapping(poly)
    rings = []
    if g["type"] == "Polygon":
        rings.append([[round(float(x), 3), round(float(y), 3)] for x, y in g["coordinates"][0]])
    elif g["type"] == "MultiPolygon":
        for p in g["coordinates"]:
            rings.append([[round(float(x), 3), round(float(y), 3)] for x, y in p[0]])
    return rings


def build_replay_examples(
    winner_name: str,
    df: pd.DataFrame,
    df_all: pd.DataFrame,
    atcf: pd.DataFrame,
    nhc_r: np.ndarray,
    coast,
    win_pred: dict[str, Any],
    win_cones_roll: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Build 4 iconic historical replay cycles (Ian 2022, Idalia 2023, Helene 2024, Milton 2024) for /hurricast/live."""
    targets = [
        ("IAN", 2022, 48, "Hurricane Ian (2022) — 48h pre-landfall SW Florida"),
        ("IDALIA", 2023, 48, "Hurricane Idalia (2023) — 48h pre-landfall Big Bend FL"),
        ("HELENE", 2024, 48, "Hurricane Helene (2024) — 48h pre-landfall Big Bend FL"),
        ("MILTON", 2024, 48, "Hurricane Milton (2024) — 48h pre-landfall Tampa/Sarasota FL"),
    ]
    replays = []
    for name, yr, target_lead_h, title in targets:
        sub = df[(df["year"] == yr) & (df["name"].str.upper() == name)].copy()
        if len(sub) == 0:
            continue
        sid = str(sub["storm_id"].iloc[0])
        full_storm = df_all[df_all["storm_id"] == sid].sort_values("t0_utc").reset_index(drop=True)

        # Find first US landfall cycle (over land or dist_us_km < 25 km after being offshore)
        lf_rows = full_storm[full_storm["dist_us_km"] < 30.0]
        if len(lf_rows) == 0:
            continue
        lf_row = lf_rows.iloc[0]
        lf_time = pd.Timestamp(lf_row["t0_utc"])
        target_t0 = lf_time - pd.Timedelta(hours=target_lead_h)

        # Pick closest cycle in df that has valid 24/48/72h OFCL and winner forecasts
        sub["dt_diff_h"] = (sub["t0_utc"] - target_t0).abs().dt.total_seconds() / 3600.0
        best_idx = None
        for idx, row in sub.sort_values("dt_diff_h").iterrows():
            ok_o = np.isfinite(atcf.loc[idx, "OFCL_lat_48h"]) and np.isfinite(atcf.loc[idx, "OFCL_lat_72h"])
            ok_w = np.isfinite(win_pred["pred_lat"][idx, 1]) and np.isfinite(win_pred["pred_lat"][idx, 2])
            if ok_o and ok_w:
                best_idx = int(idx)
                break
        if best_idx is None:
            continue

        row = df.loc[best_idx]
        t0 = pd.Timestamp(row["t0_utc"])
        lat0, lon0 = float(row["lat0"]), float(row["lon0"])

        # Build winner 5-day (or max available lead) oriented ellipse cone & NHC official circular cone
        w_lats = win_pred["pred_lat"][best_idx]
        w_lons = win_pred["pred_lon"][best_idx]
        w_a = win_cones_roll["a"][best_idx]
        w_b = win_cones_roll["b"][best_idx]
        max_k = max(k for k in range(len(LEADS_H)) if np.isfinite(w_lats[k]) and np.isfinite(atcf.loc[best_idx, f"OFCL_lat_{LEADS_H[k]}h"]))

        w_poly = build_cumulative_ellipse_cone(lat0, lon0, w_lats, w_lons, w_a, w_b, max_k)
        o_lats = np.array([atcf.loc[best_idx, f"OFCL_lat_{t}h"] for t in LEADS_H], dtype=np.float64)
        o_lons = np.array([atcf.loc[best_idx, f"OFCL_lon_{t}h"] for t in LEADS_H], dtype=np.float64)
        o_r = nhc_r[best_idx]
        o_poly = build_cumulative_ellipse_cone(lat0, lon0, o_lats, o_lons, o_r, o_r, max_k)

        w_span = float(coast.corridor_coast_span_km(w_poly, us_only=True))
        o_span = float(coast.corridor_coast_span_km(o_poly, us_only=True))

        # Track points
        hc_track = [{"tau_h": 0, "lat": round(lat0, 3), "lon": round(lon0, 3)}]
        ofcl_track = [{"tau_h": 0, "lat": round(lat0, 3), "lon": round(lon0, 3)}]
        for k in range(max_k + 1):
            tau = LEADS_H[k]
            ux, uy = compute_track_heading_unit(lat0, lon0, w_lats, w_lons, k)
            hdg_deg = round(float(math.degrees(math.atan2(ux, uy)) % 360.0), 1)
            hc_track.append({
                "tau_h": tau,
                "lat": round(float(w_lats[k]), 3),
                "lon": round(float(w_lons[k]), 3),
                "a_along_km": round(float(w_a[k]), 1),
                "b_cross_km": round(float(w_b[k]), 1),
                "heading_deg": hdg_deg,
                "prob_us_lf": round(float(win_pred["prob_us"][best_idx, k]), 3),
                "prob_all_lf": round(float(win_pred["prob_lf"][best_idx, k]), 3),
            })
            ofcl_track.append({
                "tau_h": tau,
                "lat": round(float(o_lats[k]), 3),
                "lon": round(float(o_lons[k]), 3),
                "radius_km": round(float(o_r[k]), 1),
            })

        obs_past = [
            {"t_utc": pd.Timestamp(r["t0_utc"]).strftime("%Y-%m-%dT%H:%MZ"), "lat": round(float(r["lat0"]), 3), "lon": round(float(r["lon0"]), 3), "wind_kt": int(r["wind0_kt"])}
            for _, r in full_storm[full_storm["t0_utc"] <= t0].iterrows()
        ]
        obs_future = [
            {"t_utc": pd.Timestamp(r["t0_utc"]).strftime("%Y-%m-%dT%H:%MZ"), "lat": round(float(r["lat0"]), 3), "lon": round(float(r["lon0"]), 3), "wind_kt": int(r["wind0_kt"])}
            for _, r in full_storm[full_storm["t0_utc"] > t0].iterrows()
        ]

        replays.append({
            "id": f"{sid.lower()}_{t0.strftime('%Y%m%d_%H')}z",
            "is_historical_replay": True,
            "banner_label": f"HISTORICAL REPLAY — {title}",
            "storm_id": sid,
            "name": name.title(),
            "year": yr,
            "t0_utc": t0.strftime("%Y-%m-%dT%H:%MZ"),
            "wind0_kt": int(row["wind0_kt"]),
            "pres0_mb": int(row["pres0_mb"]) if np.isfinite(row["pres0_mb"]) else None,
            "max_lead_h": LEADS_H[max_k],
            "landfall_point": {
                "t_utc": lf_time.strftime("%Y-%m-%dT%H:%MZ"),
                "lat": round(float(lf_row["lat0"]), 3),
                "lon": round(float(lf_row["lon0"]), 3),
                "wind_kt": int(lf_row["wind0_kt"]),
            },
            "hurricast_model": winner_name,
            "hurricast_track": hc_track,
            "hurricast_cone_rings": _poly_to_coords(w_poly),
            "ofcl_track": ofcl_track,
            "ofcl_cone_rings": _poly_to_coords(o_poly),
            "observed_past_track": obs_past,
            "observed_future_track": obs_future,
            "comparison_summary": {
                "hurricast_us_span_km": round(w_span, 1),
                "ofcl_us_span_km": round(o_span, 1),
                "us_span_reduction_pct": round(100.0 * (1.0 - w_span / max(o_span, 1.0)), 1) if o_span > 0 else None,
                "hurricast_cone_area_km2": round(float(polygon_area_km2(w_poly)), 0),
                "ofcl_cone_area_km2": round(float(polygon_area_km2(o_poly)), 0),
            },
        })

    return {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "Clearly labeled historical replay cycles from the 2021-2025 out-of-sample test set for off-season /hurricast/live demonstration.",
        "winner_model": winner_name,
        "replays": replays,
    }


def main() -> None:
    t0 = time.time()
    print("=== [1/6] Verifying ALL Frozen Checksums (H2, H3, v2, v3) ===", flush=True)
    checksum_audit = verify_all_frozen_checksums()
    print(f"Verified {len(checksum_audit['checkpoints'])} checkpoints 100% SHA-256 match.", flush=True)

    print("=== [2/6] Building Strictly Causal 2021-2025 Sealed Test Bundle ===", flush=True)
    bundle_te, coverage = build_sealed_test_bundle()
    df_te = bundle_te["df_te"]
    atcf_te = bundle_te["atcf_te"]
    coast = bundle_te["coast"]
    nhc_r_te = bundle_te["nhc_r_te"]
    yrs_te = df_te["year"].to_numpy(dtype=np.int32)
    print(f"Sealed Test tropical/subtropical cycles: {len(df_te)} across {df_te['storm_id'].nunique()} storms", flush=True)

    print("=== [3/6] Loading Validation Bundle strictly for Causal Rolling (< Y) Calibration History ===", flush=True)
    bundle_dev = load_phase4c_bundle()
    yrs_va = bundle_dev["df_va"]["year"].to_numpy(dtype=np.int32)

    print("=== [4/6] Zero-Retraining Inference: Frozen v2 & Frozen v3 on 2021-2025 ===", flush=True)
    v2_va = predict_frozen_model_raw("v2", bundle_dev, "va", MODELS_V2_DIR)
    v3_va = predict_frozen_model_raw("v3", bundle_dev, "va", MODELS_V3_DIR)
    v2_te = predict_frozen_model_raw("v2", bundle_te, "te", MODELS_V2_DIR)
    v3_te = predict_frozen_model_raw("v3", bundle_te, "te", MODELS_V3_DIR)

    v2_cones, v2_qlog = apply_static_and_causal_rolling_cones(v2_va, yrs_va, v2_te, yrs_te)
    v3_cones, v3_qlog = apply_static_and_causal_rolling_cones(v3_va, yrs_va, v3_te, yrs_te)

    print("=== [5/6] Paired Storm-Block Bootstrap Evaluation (B=2,000) ===", flush=True)
    ofcl_lat = np.column_stack([atcf_te[f"OFCL_lat_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
    ofcl_lon = np.column_stack([atcf_te[f"OFCL_lon_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
    ofcl_cone_cache = build_reference_cone_cache(df_te, ofcl_lat, ofcl_lon, nhc_r_te, coast)
    ofcl_all_p, ofcl_us_p = _baseline_landfall_probs(atcf_te, nhc_r_te, coast, "OFCL")
    tvcn_all_p, tvcn_us_p = _baseline_landfall_probs(atcf_te, nhc_r_te, coast, "TVCN")
    tvcn_lat = np.column_stack([atcf_te[f"TVCN_lat_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
    tvcn_lon = np.column_stack([atcf_te[f"TVCN_lon_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])

    eval_ofcl = evaluate_phase4b_model(
        "NHC_OFCL", df_te, atcf_te, ofcl_lat, ofcl_lon, nhc_r_te, nhc_r_te,
        ofcl_all_p, ofcl_us_p, bundle_te["train_clim_lf"], bundle_te["train_clim_us"],
        coast, ofcl_cone_cache, ofcl_us_probs=ofcl_us_p, tvcn_us_probs=tvcn_us_p,
        n_boot=N_BOOT, allow_sealed_test=True,
    )
    eval_tvcn = evaluate_phase4b_model(
        "TVCN", df_te, atcf_te, tvcn_lat, tvcn_lon, nhc_r_te, nhc_r_te,
        tvcn_all_p, tvcn_us_p, bundle_te["train_clim_lf"], bundle_te["train_clim_us"],
        coast, ofcl_cone_cache, ofcl_us_probs=ofcl_us_p, tvcn_us_probs=tvcn_us_p,
        n_boot=N_BOOT, allow_sealed_test=True,
    )

    eval_v2_stat = evaluate_phase4b_model(
        "HurriCast_v2_static", df_te, atcf_te, v2_te["pred_lat"], v2_te["pred_lon"],
        v2_cones["ellipse_static"]["a"], v2_cones["ellipse_static"]["b"],
        v2_te["prob_lf"], v2_te["prob_us"], bundle_te["train_clim_lf"], bundle_te["train_clim_us"],
        coast, ofcl_cone_cache, ofcl_us_probs=ofcl_us_p, tvcn_us_probs=tvcn_us_p,
        n_boot=N_BOOT, allow_sealed_test=True,
    )
    eval_v2_roll = evaluate_phase4b_model(
        "HurriCast_v2_rolling", df_te, atcf_te, v2_te["pred_lat"], v2_te["pred_lon"],
        v2_cones["ellipse_rolling"]["a"], v2_cones["ellipse_rolling"]["b"],
        v2_te["prob_lf"], v2_te["prob_us"], bundle_te["train_clim_lf"], bundle_te["train_clim_us"],
        coast, ofcl_cone_cache, ofcl_us_probs=ofcl_us_p, tvcn_us_probs=tvcn_us_p,
        n_boot=N_BOOT, allow_sealed_test=True,
    )
    eval_v3_stat = evaluate_phase4b_model(
        "HurriCast_v3_static", df_te, atcf_te, v3_te["pred_lat"], v3_te["pred_lon"],
        v3_cones["ellipse_static"]["a"], v3_cones["ellipse_static"]["b"],
        v3_te["prob_lf"], v3_te["prob_us"], bundle_te["train_clim_lf"], bundle_te["train_clim_us"],
        coast, ofcl_cone_cache, ofcl_us_probs=ofcl_us_p, tvcn_us_probs=tvcn_us_p,
        n_boot=N_BOOT, allow_sealed_test=True,
    )
    eval_v3_roll = evaluate_phase4b_model(
        "HurriCast_v3_rolling", df_te, atcf_te, v3_te["pred_lat"], v3_te["pred_lon"],
        v3_cones["ellipse_rolling"]["a"], v3_cones["ellipse_rolling"]["b"],
        v3_te["prob_lf"], v3_te["prob_us"], bundle_te["train_clim_lf"], bundle_te["train_clim_us"],
        coast, ofcl_cone_cache, ofcl_us_probs=ofcl_us_p, tvcn_us_probs=tvcn_us_p,
        n_boot=N_BOOT, allow_sealed_test=True,
    )

    # Direct head-to-head v3 vs v2 paired bootstrap (both Static and Rolling)
    v2_rows_stat = _per_row_cone_metrics(df_te, atcf_te, coast, v2_te["pred_lat"], v2_te["pred_lon"], v2_cones["ellipse_static"]["a"], v2_cones["ellipse_static"]["b"])
    v3_rows_stat = _per_row_cone_metrics(df_te, atcf_te, coast, v3_te["pred_lat"], v3_te["pred_lon"], v3_cones["ellipse_static"]["a"], v3_cones["ellipse_static"]["b"])
    v2_rows_roll = _per_row_cone_metrics(df_te, atcf_te, coast, v2_te["pred_lat"], v2_te["pred_lon"], v2_cones["ellipse_rolling"]["a"], v2_cones["ellipse_rolling"]["b"])
    v3_rows_roll = _per_row_cone_metrics(df_te, atcf_te, coast, v3_te["pred_lat"], v3_te["pred_lon"], v3_cones["ellipse_rolling"]["a"], v3_cones["ellipse_rolling"]["b"])

    h2h_stat = paired_h2h_v3_vs_v2(
        df_te, v3_te["pred_lat"], v3_te["pred_lon"], v3_rows_stat, v3_te["prob_lf"], v3_te["prob_us"],
        v2_te["pred_lat"], v2_te["pred_lon"], v2_rows_stat, v2_te["prob_lf"], v2_te["prob_us"],
        ofcl_cone_cache, n_boot=N_BOOT,
    )
    h2h_roll = paired_h2h_v3_vs_v2(
        df_te, v3_te["pred_lat"], v3_te["pred_lon"], v3_rows_roll, v3_te["prob_lf"], v3_te["prob_us"],
        v2_te["pred_lat"], v2_te["pred_lon"], v2_rows_roll, v2_te["prob_lf"], v2_te["prob_us"],
        ofcl_cone_cache, n_boot=N_BOOT,
    )

    # Calibration reliability bins (ECE)
    calibration = {
        "v2_us": compute_calibration_reliability(df_te, v2_te["prob_us"], "y_us_lf"),
        "v2_all": compute_calibration_reliability(df_te, v2_te["prob_lf"], "y_lf"),
        "v3_us": compute_calibration_reliability(df_te, v3_te["prob_us"], "y_us_lf"),
        "v3_all": compute_calibration_reliability(df_te, v3_te["prob_lf"], "y_lf"),
        "ofcl_us": compute_calibration_reliability(df_te, ofcl_us_p, "y_us_lf"),
        "ofcl_all": compute_calibration_reliability(df_te, ofcl_all_p, "y_lf"),
    }

    # Year-by-year stability & Major storm case studies
    yearly = compute_yearly_breakdown(df_te, atcf_te, v2_te, v3_te, v2_rows_roll, v3_rows_roll, ofcl_cone_cache, ofcl_us_p)
    cases = extract_major_storm_case_studies(df_te, atcf_te, v2_te, v3_te, v2_rows_roll, v3_rows_roll, ofcl_cone_cache, ofcl_us_p)

    # Objective Winner Declaration (v3 vs v2) across primary metrics
    trk_wins_v3 = sum(1 for t in LEADS_H if h2h_roll["track"][str(t)]["delta_v3_minus_v2_km"] < 0)
    wink_wins_v3 = sum(1 for t in LEADS_H if h2h_roll["cone"][str(t)]["delta_winkler_km"] < 0)
    mean_trk_delta = float(np.mean([h2h_roll["track"][str(t)]["delta_v3_minus_v2_km"] for t in LEADS_H]))
    mean_wink_delta = float(np.mean([h2h_roll["cone"][str(t)]["delta_winkler_km"] for t in LEADS_H]))
    winner = "HurriCast_v3" if (trk_wins_v3 >= 3 and mean_trk_delta < 0 and mean_wink_delta <= 0) else (
        "HurriCast_v3" if (mean_trk_delta < -0.5 and mean_wink_delta <= 1.0) else "HurriCast_v2"
    )
    winner_decision = {
        "winner": winner,
        "v3_track_leads_won_of_5": trk_wins_v3,
        "v3_winkler_leads_won_of_5": wink_wins_v3,
        "mean_track_delta_v3_minus_v2_km": round(mean_trk_delta, 2),
        "mean_winkler_delta_v3_minus_v2_km": round(mean_wink_delta, 2),
    }

    print("=== [6/6] Saving Results & Historical Replays ===", flush=True)
    win_pred = v3_te if winner == "HurriCast_v3" else v2_te
    win_cones = v3_cones["ellipse_rolling"] if winner == "HurriCast_v3" else v2_cones["ellipse_rolling"]
    replays = build_replay_examples(winner, df_te, bundle_te["df_te_all"], atcf_te, nhc_r_te, coast, win_pred, win_cones)

    results = {
        "phase": "phase5_one_time_sealed_test_2021_2025",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sealed_years": SEALED_YEARS,
        "bootstrap_B": N_BOOT,
        "retraining_performed": False,
        "checksum_audit": checksum_audit,
        "data_coverage": coverage,
        "conformal_scales": {"v2": v2_qlog, "v3": v3_qlog},
        "models": {
            "NHC_OFCL": eval_ofcl,
            "TVCN": eval_tvcn,
            "HurriCast_v2_static": eval_v2_stat,
            "HurriCast_v2_rolling": eval_v2_roll,
            "HurriCast_v3_static": eval_v3_stat,
            "HurriCast_v3_rolling": eval_v3_roll,
        },
        "head_to_head_v3_vs_v2": {"static": h2h_stat, "rolling": h2h_roll},
        "calibration_reliability": calibration,
        "yearly_breakdown": yearly,
        "major_storm_case_studies": cases,
        "winner_decision": winner_decision,
    }

    res_path = REPO_ROOT / "manifests" / "phase5_sealed_test_results.json"
    rep_path = REPO_ROOT / "manifests" / "replay_examples_2021_2025.json"
    res_path.write_text(json.dumps(results, indent=2))
    rep_path.write_text(json.dumps(replays, indent=2))

    # Print compact executive table
    print(f"\n=== PHASE 5 SEALED TEST COMPLETE in {time.time()-t0:.1f}s | WINNER: {winner} ===", flush=True)
    print("Lead | OFCL | TVCN |  v2  |  v3  | v3 vs OFCL (p) | v3 vs v2 (p) | US Span Red (Roll/Stat) | Rec Cap (OFCL->v3) | US Brier (OFCL->v3)")
    for t in LEADS_H:
        ts = str(t)
        eo = eval_ofcl["track"][ts]["mean_km"]
        et = eval_tvcn["track"][ts]["mean_km"]
        e2 = eval_v2_roll["track"][ts]["mean_km"]
        e3 = eval_v3_roll["track"][ts]["mean_km"]
        d_o = eval_v3_roll["track"][ts]["delta_vs_ofcl_km"]
        p_o = eval_v3_roll["track"][ts]["delta_vs_ofcl_p"]
        d_2 = h2h_roll["track"][ts]["delta_v3_minus_v2_km"]
        p_2 = h2h_roll["track"][ts]["p_value"]
        sr_r = eval_v3_roll["cone"][ts]["us_span_red_pct"]
        sr_s = eval_v3_stat["cone"][ts]["us_span_red_pct"]
        rc_o = eval_v3_roll["cone"][ts]["ofcl_recurving_capture_pct"]
        rc_3 = eval_v3_roll["cone"][ts]["recurving_capture_pct"]
        bs_o = eval_ofcl["landfall_us"][ts]["brier"]
        bs_3 = eval_v3_roll["landfall_us"][ts]["brier"]
        print(f"{t:3d}h | {eo:5.1f} | {et:5.1f} | {e2:5.1f} | {e3:5.1f} | {d_o:+6.2f} ({p_o:.4f}) | {d_2:+5.2f} ({p_2:.4f}) | {sr_r:+5.1f}% / {sr_s:+5.1f}% | {rc_o:4.1f}% -> {rc_3:4.1f}% | {bs_o:.4f} -> {bs_3:.4f}")


if __name__ == "__main__":
    main()
