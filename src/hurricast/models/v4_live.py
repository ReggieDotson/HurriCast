"""HurriCast v4-Live: 100% Operationally Causal Track, Oriented Ellipse, and Landfall Model.

Trained STRICTLY on 2008-2016 (4-year chronological OOF CV inside Train), validated on 2017-2020,
and frozen with SHA-256 checksums before evaluation on 2021-2025.

ZERO ERA5, ZERO OISST, ZERO H2/H3 CNN, ZERO HURDAT2 inputs, ZERO OFCL/HCCA inputs.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hurricast.data.geo import haversine_km
from hurricast.models.features import LEADS_H, point_coast_dist_km
from hurricast.models.phase4b_lean import (
    CHRONO_FOLDS,
    _along_cross_to_latlon,
    _causal_conformal_scales,
    _select_shrinkage_oof,
    _truth_along_cross_error,
)
from hurricast.models.v4_live_features import (
    assert_operational_feature_names,
    build_v4_lead_features,
)

FROZEN_V4_DIR = Path("/workspace/hurricast/models/v4_live")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_ridge(alphas=(25.0, 100.0, 500.0, 2000.0, 10000.0)) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("reg", RidgeCV(alphas=alphas)),
    ])


def _make_lgbm_reg(seed: int = 42, n_estimators: int = 160, lr: float = 0.03, max_depth: int = 3) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=lr,
        num_leaves=7,
        max_depth=max_depth,
        min_child_samples=35,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=3.0,
        reg_lambda=12.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )


def _make_lgbm_clf(seed: int = 42) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=140,
        learning_rate=0.03,
        num_leaves=7,
        max_depth=3,
        min_child_samples=35,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )


def _make_logreg() -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, max_iter=1000)),
    ])


def _build_landfall_features(
    df: pd.DataFrame,
    pred_lat: np.ndarray,
    pred_lon: np.ndarray,
    a_km: np.ndarray,
    b_km: np.ndarray,
    nhc_r: np.ndarray,
    coast,
    k: int,
) -> pd.DataFrame:
    """Build strictly operational landfall probability features for lead index k."""
    n = len(df)
    p_lat = pred_lat[:, k]
    p_lon = pred_lon[:, k]
    r_eff = np.sqrt(np.maximum(a_km[:, k], 5.0) * np.maximum(b_km[:, k], 5.0))
    r_nhc = np.maximum(nhc_r[:, k], 30.0)

    # Minimum predicted coastal distance along leads 0..k
    d_atl_k = np.full(n, np.nan, dtype=np.float32)
    d_us_k = np.full(n, np.nan, dtype=np.float32)
    min_d_atl = np.full(n, np.inf, dtype=np.float32)
    min_d_us = np.full(n, np.inf, dtype=np.float32)
    pred_over_land = np.zeros(n, dtype=np.float32)

    carq_da = df["carq_dist_atl_km"].to_numpy(dtype=np.float32)
    carq_du = df["carq_dist_us_km"].to_numpy(dtype=np.float32)
    min_d_atl = np.minimum(min_d_atl, carq_da)
    min_d_us = np.minimum(min_d_us, carq_du)

    for j in range(k + 1):
        jl = pred_lat[:, j]
        jlo = pred_lon[:, j]
        for i in range(n):
            if np.isfinite(jl[i]) and np.isfinite(jlo[i]):
                da = point_coast_dist_km(coast, float(jl[i]), float(jlo[i]), us_only=False)
                du = point_coast_dist_km(coast, float(jl[i]), float(jlo[i]), us_only=True)
                if da < min_d_atl[i]:
                    min_d_atl[i] = da
                if du < min_d_us[i]:
                    min_d_us[i] = du
                if j == k:
                    d_atl_k[i] = da
                    d_us_k[i] = du
                    pred_over_land[i] = 1.0 if (da <= 0.1) else 0.0

    min_d_atl = np.where(np.isfinite(min_d_atl), min_d_atl, np.nan)
    min_d_us = np.where(np.isfinite(min_d_us), min_d_us, np.nan)

    # Minimum normalized distance (dist / r_eff) across leads 0..k
    out = pd.DataFrame(index=df.index)
    out["carq_lat0"] = df["carq_lat0"].to_numpy(dtype=np.float32)
    out["carq_lon0"] = df["carq_lon0"].to_numpy(dtype=np.float32)
    out["carq_wind0_kt"] = df["carq_wind0_kt"].to_numpy(dtype=np.float32)
    out["carq_speed_6h_kmh"] = df["carq_speed_6h_kmh"].to_numpy(dtype=np.float32)
    out["carq_heading_sin"] = df["carq_heading_sin"].to_numpy(dtype=np.float32)
    out["carq_heading_cos"] = df["carq_heading_cos"].to_numpy(dtype=np.float32)
    out["carq_dist_atl_km"] = carq_da
    out["carq_dist_us_km"] = carq_du
    out["carq_is_over_land0"] = df["carq_is_over_land0"].to_numpy(dtype=np.float32)
    out["pred_lat_k"] = p_lat.astype(np.float32)
    out["pred_lon_k"] = p_lon.astype(np.float32)
    out["pred_dist_atl_k"] = d_atl_k
    out["pred_dist_us_k"] = d_us_k
    out["min_dist_atl_0_k"] = min_d_atl
    out["min_dist_us_0_k"] = min_d_us
    out["pred_over_land_k"] = pred_over_land
    out["r_eff_k"] = r_eff.astype(np.float32)
    out["a_along_k"] = a_km[:, k].astype(np.float32)
    out["b_cross_k"] = b_km[:, k].astype(np.float32)
    out["z_atl_reff"] = (min_d_atl / np.maximum(r_eff, 20.0)).astype(np.float32)
    out["z_us_reff"] = (min_d_us / np.maximum(r_eff, 20.0)).astype(np.float32)
    out["z_atl_nhc"] = (min_d_atl / r_nhc).astype(np.float32)
    out["z_us_nhc"] = (min_d_us / r_nhc).astype(np.float32)
    out["cone_touches_atl"] = (min_d_atl <= r_eff).astype(np.float32)
    out["cone_touches_us"] = (min_d_us <= r_eff).astype(np.float32)
    return out


def enforce_monotonic_probs(probs: np.ndarray) -> np.ndarray:
    """Enforce physical coherence: cumulative landfall P(<= tau) is non-decreasing in tau."""
    out = np.array(probs, dtype=np.float64, copy=True)
    for k in range(1, out.shape[1]):
        both = np.isfinite(out[:, k - 1]) & np.isfinite(out[:, k])
        out[both, k] = np.maximum(out[both, k], out[both, k - 1])
    return np.clip(out, 0.001, 0.999)


def train_and_predict_v4_live(
    bundle: dict,
    include_satellite: bool = True,
    save_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train HurriCast v4-Live strictly on 2008-2016 and predict on Validation (2017-2020)."""
    df_tr = bundle["df_tr"]
    df_va = bundle["df_va"]
    nhc_r_tr = bundle["nhc_r_tr"]
    nhc_r_va = bundle["nhc_r_va"]
    coast = bundle["coast"]

    n_tr, n_va, n_l = len(df_tr), len(df_va), len(LEADS_H)
    yrs_tr = df_tr["year"].to_numpy(dtype=np.int32)
    yrs_va = df_va["year"].to_numpy(dtype=np.int32)

    oof_lat = np.full((n_tr, n_l), np.nan)
    oof_lon = np.full((n_tr, n_l), np.nan)
    val_lat = np.full((n_va, n_l), np.nan)
    val_lon = np.full((n_va, n_l), np.nan)

    oof_a_raw = np.full((n_tr, n_l), np.nan)
    oof_b_raw = np.full((n_tr, n_l), np.nan)
    oof_c_raw = np.full((n_tr, n_l), np.nan)

    cone_keys = ("circle_static", "circle_rolling", "ellipse_static", "ellipse_rolling")
    val_cones = {ck: {"a": np.full((n_va, n_l), np.nan), "b": np.full((n_va, n_l), np.nan)} for ck in cone_keys}
    oof_cones_static = {"a": np.full((n_tr, n_l), np.nan), "b": np.full((n_tr, n_l), np.nan)}

    val_prob_lf = np.full((n_va, n_l), np.nan)
    val_prob_us = np.full((n_va, n_l), np.nan)

    save_path = Path(save_dir) if save_dir is not None else None
    if save_path is not None:
        save_path.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {"include_satellite": include_satellite, "leads": {}}
    ckpts_mem: dict[int, dict[str, Any]] = {}

    # Pass 1: Track + Uncertainty Cones across all 5 leads
    for k, tau in enumerate(LEADS_H):
        X_tr, regime_cols, track_cols, unc_cols = build_v4_lead_features(
            bundle, "tr", tau, include_satellite=include_satellite
        )
        X_va, _, _, _ = build_v4_lead_features(
            bundle, "va", tau, include_satellite=include_satellite
        )
        assert_operational_feature_names(track_cols)

        anc_lat_tr = bundle["ext_tr"][tau]["anc_lat"].to_numpy(dtype=np.float64)
        anc_lon_tr = bundle["ext_tr"][tau]["anc_lon"].to_numpy(dtype=np.float64)
        anc_lat_va = bundle["ext_va"][tau]["anc_lat"].to_numpy(dtype=np.float64)
        anc_lon_va = bundle["ext_va"][tau]["anc_lon"].to_numpy(dtype=np.float64)

        ux_tr = bundle["ext_tr"][tau]["tvcn_ux"].to_numpy(dtype=np.float64)
        uy_tr = bundle["ext_tr"][tau]["tvcn_uy"].to_numpy(dtype=np.float64)
        ux_va = bundle["ext_va"][tau]["tvcn_ux"].to_numpy(dtype=np.float64)
        uy_va = bundle["ext_va"][tau]["tvcn_uy"].to_numpy(dtype=np.float64)

        t_lat_tr = df_tr[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon_tr = df_tr[f"lon_{tau}h"].to_numpy(dtype=np.float64)
        t_lat_va = df_va[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon_va = df_va[f"lon_{tau}h"].to_numpy(dtype=np.float64)

        valid_tr = np.isfinite(anc_lat_tr) & np.isfinite(anc_lon_tr) & np.isfinite(t_lat_tr) & np.isfinite(t_lon_tr)
        valid_va = np.isfinite(anc_lat_va) & np.isfinite(anc_lon_va)

        ea_tr, ec_tr = _truth_along_cross_error(anc_lat_tr, anc_lon_tr, t_lat_tr, t_lon_tr, ux_tr, uy_tr)
        ea_clip = np.clip(ea_tr, -1200.0, 1200.0)
        ec_clip = np.clip(ec_tr, -1200.0, 1200.0)

        oof_m2_a = np.zeros(n_tr)
        oof_m2_c = np.zeros(n_tr)
        oof_m3_a = np.zeros(n_tr)
        oof_m3_c = np.zeros(n_tr)
        va_m2_a, va_m2_c, va_m3_a, va_m3_c = [], [], [], []
        track_folds = []

        for f_idx, val_yrs in enumerate(CHRONO_FOLDS):
            is_fva = np.isin(yrs_tr, val_yrs)
            m_fit = valid_tr & (~is_fva)
            m_fva = valid_tr & is_fva

            m2_a = _make_ridge(alphas=(50.0, 200.0, 1000.0, 5000.0, 20000.0)).fit(X_tr.loc[m_fit, regime_cols], ea_clip[m_fit])
            m2_c = _make_ridge(alphas=(50.0, 200.0, 1000.0, 5000.0, 20000.0)).fit(X_tr.loc[m_fit, regime_cols], ec_clip[m_fit])
            oof_m2_a[m_fva] = m2_a.predict(X_tr.loc[m_fva, regime_cols])
            oof_m2_c[m_fva] = m2_c.predict(X_tr.loc[m_fva, regime_cols])
            va_m2_a.append(m2_a.predict(X_va[regime_cols]))
            va_m2_c.append(m2_c.predict(X_va[regime_cols]))

            m3_a = _make_lgbm_reg(seed=300 + tau + f_idx).fit(X_tr.loc[m_fit, track_cols], ea_clip[m_fit])
            m3_c = _make_lgbm_reg(seed=400 + tau + f_idx).fit(X_tr.loc[m_fit, track_cols], ec_clip[m_fit])
            oof_m3_a[m_fva] = m3_a.predict(X_tr.loc[m_fva, track_cols])
            oof_m3_c[m_fva] = m3_c.predict(X_tr.loc[m_fva, track_cols])
            va_m3_a.append(m3_a.predict(X_va[track_cols]))
            va_m3_c.append(m3_c.predict(X_va[track_cols]))

            track_folds.append({"m2_a": m2_a, "m2_c": m2_c, "m3_a": m3_a, "m3_c": m3_c})

        blend_da_oof = 0.5 * oof_m2_a + 0.5 * oof_m3_a
        blend_dc_oof = 0.5 * oof_m2_c + 0.5 * oof_m3_c
        blend_da_va = 0.5 * np.mean(va_m2_a, axis=0) + 0.5 * np.mean(va_m3_a, axis=0)
        blend_dc_va = 0.5 * np.mean(va_m2_c, axis=0) + 0.5 * np.mean(va_m3_c, axis=0)

        alpha_opt, base_oof_mae, m4_oof_mae = _select_shrinkage_oof(
            anc_lat_tr, anc_lon_tr, t_lat_tr, t_lon_tr, ux_tr, uy_tr,
            blend_da_oof, blend_dc_oof, valid_tr, years_tr=yrs_tr, tau=tau,
        )
        m4_lat_tr, m4_lon_tr = _along_cross_to_latlon(
            anc_lat_tr, anc_lon_tr, ux_tr, uy_tr, alpha_opt * blend_da_oof, alpha_opt * blend_dc_oof
        )
        m4_lat_va, m4_lon_va = _along_cross_to_latlon(
            anc_lat_va, anc_lon_va, ux_va, uy_va, alpha_opt * blend_da_va, alpha_opt * blend_dc_va
        )
        oof_lat[:, k] = m4_lat_tr
        oof_lon[:, k] = m4_lon_tr
        val_lat[:, k] = m4_lat_va
        val_lon[:, k] = m4_lon_va

        # ---- Relative Uncertainty (Circle & Oriented Ellipse) ----
        m4_err_tr = haversine_km(m4_lat_tr, m4_lon_tr, t_lat_tr, t_lon_tr)
        m4_ea_tr, m4_ec_tr = _truth_along_cross_error(m4_lat_tr, m4_lon_tr, t_lat_tr, t_lon_tr, ux_tr, uy_tr)
        r_safe_tr = np.maximum(nhc_r_tr[:, k], 30.0)
        r_safe_va = np.maximum(nhc_r_va[:, k], 30.0)

        y_log_r = np.log(np.clip(m4_err_tr / r_safe_tr, 0.08, 4.5))
        y_log_a = np.log(np.clip(np.abs(m4_ea_tr) / r_safe_tr, 0.06, 4.5))
        y_log_c = np.log(np.clip(np.abs(m4_ec_tr) / r_safe_tr, 0.06, 4.5))

        oof_lr = np.zeros(n_tr)
        oof_la = np.zeros(n_tr)
        oof_lc = np.zeros(n_tr)
        va_lr, va_la, va_lc = [], [], []
        unc_folds = []

        for f_idx, val_yrs in enumerate(CHRONO_FOLDS):
            is_fva = np.isin(yrs_tr, val_yrs)
            m_fit = valid_tr & (~is_fva)
            m_fva = valid_tr & is_fva

            ur = _make_lgbm_reg(seed=500 + tau + f_idx, n_estimators=130, lr=0.03, max_depth=3).fit(X_tr.loc[m_fit, unc_cols], y_log_r[m_fit])
            ua = _make_lgbm_reg(seed=600 + tau + f_idx, n_estimators=130, lr=0.03, max_depth=3).fit(X_tr.loc[m_fit, unc_cols], y_log_a[m_fit])
            uc = _make_lgbm_reg(seed=700 + tau + f_idx, n_estimators=130, lr=0.03, max_depth=3).fit(X_tr.loc[m_fit, unc_cols], y_log_c[m_fit])

            oof_lr[m_fva] = ur.predict(X_tr.loc[m_fva, unc_cols])
            oof_la[m_fva] = ua.predict(X_tr.loc[m_fva, unc_cols])
            oof_lc[m_fva] = uc.predict(X_tr.loc[m_fva, unc_cols])
            va_lr.append(ur.predict(X_va[unc_cols]))
            va_la.append(ua.predict(X_va[unc_cols]))
            va_lc.append(uc.predict(X_va[unc_cols]))
            unc_folds.append({"ur": ur, "ua": ua, "uc": uc})

        # Smooth damping toward NHC baseline (prevent over-confident collapse)
        c_raw_tr = r_safe_tr * np.clip(np.exp(oof_lr), 0.35, 2.6)
        a_raw_tr = r_safe_tr * np.clip(np.exp(oof_la), 0.30, 2.8)
        b_raw_tr = r_safe_tr * np.clip(np.exp(oof_lc), 0.30, 2.8)

        c_raw_va = r_safe_va * np.clip(np.exp(np.mean(va_lr, axis=0)), 0.35, 2.6)
        a_raw_va = r_safe_va * np.clip(np.exp(np.mean(va_la, axis=0)), 0.30, 2.8)
        b_raw_va = r_safe_va * np.clip(np.exp(np.mean(va_lc, axis=0)), 0.30, 2.8)

        oof_c_raw[:, k] = c_raw_tr
        oof_a_raw[:, k] = a_raw_tr
        oof_b_raw[:, k] = b_raw_tr

        # Nonconformity scores on Train OOF & Val (for causal rolling)
        sc_c_tr = m4_err_tr / np.maximum(c_raw_tr, 10.0)
        sc_e_tr = np.hypot(m4_ea_tr / np.maximum(a_raw_tr, 10.0), m4_ec_tr / np.maximum(b_raw_tr, 10.0))

        m4_err_va = haversine_km(m4_lat_va, m4_lon_va, t_lat_va, t_lon_va)
        m4_ea_va, m4_ec_va = _truth_along_cross_error(m4_lat_va, m4_lon_va, t_lat_va, t_lon_va, ux_va, uy_va)
        valid_va_truth = valid_va & np.isfinite(t_lat_va) & np.isfinite(t_lon_va)
        sc_c_va = m4_err_va / np.maximum(c_raw_va, 10.0)
        sc_e_va = np.hypot(m4_ea_va / np.maximum(a_raw_va, 10.0), m4_ec_va / np.maximum(b_raw_va, 10.0))

        qc_stat, qc_roll = _causal_conformal_scales(sc_c_tr, yrs_tr, valid_tr, sc_c_va, yrs_va, valid_va_truth)
        qe_stat, qe_roll = _causal_conformal_scales(sc_e_tr, yrs_tr, valid_tr, sc_e_va, yrs_va, valid_va_truth)

        oof_cones_static["a"][:, k] = a_raw_tr * qe_stat
        oof_cones_static["b"][:, k] = b_raw_tr * qe_stat

        val_cones["circle_static"]["a"][:, k] = np.where(valid_va, c_raw_va * qc_stat, np.nan)
        val_cones["circle_static"]["b"][:, k] = np.where(valid_va, c_raw_va * qc_stat, np.nan)
        val_cones["ellipse_static"]["a"][:, k] = np.where(valid_va, a_raw_va * qe_stat, np.nan)
        val_cones["ellipse_static"]["b"][:, k] = np.where(valid_va, b_raw_va * qe_stat, np.nan)

        qc_va_arr = np.array([qc_roll[int(y)] for y in yrs_va], dtype=np.float64)
        qe_va_arr = np.array([qe_roll[int(y)] for y in yrs_va], dtype=np.float64)
        val_cones["circle_rolling"]["a"][:, k] = np.where(valid_va, c_raw_va * qc_va_arr, np.nan)
        val_cones["circle_rolling"]["b"][:, k] = np.where(valid_va, c_raw_va * qc_va_arr, np.nan)
        val_cones["ellipse_rolling"]["a"][:, k] = np.where(valid_va, a_raw_va * qe_va_arr, np.nan)
        val_cones["ellipse_rolling"]["b"][:, k] = np.where(valid_va, b_raw_va * qe_va_arr, np.nan)

        ckpts_mem[tau] = {
            "tau": tau,
            "include_satellite": include_satellite,
            "regime_cols": regime_cols,
            "track_cols": track_cols,
            "unc_cols": unc_cols,
            "track_folds": track_folds,
            "alpha_opt": alpha_opt,
            "unc_folds": unc_folds,
            "qc_static": qc_stat,
            "qe_static": qe_stat,
            "sc_c_tr": sc_c_tr[valid_tr],
            "sc_e_tr": sc_e_tr[valid_tr],
            "yrs_tr": yrs_tr[valid_tr],
        }
        meta["leads"][str(tau)] = {
            "alpha_opt": alpha_opt,
            "base_oof_mae_km": round(base_oof_mae, 3),
            "m4_oof_mae_km": round(m4_oof_mae, 3),
            "qc_static": round(qc_stat, 4),
            "qe_static": round(qe_stat, 4),
            "n_regime_cols": len(regime_cols),
            "n_track_cols": len(track_cols),
            "n_unc_cols": len(unc_cols),
        }

    # Pass 2: Calibrated Landfall Probability Models (Any-Landfall & US-Landfall)
    for k, tau in enumerate(LEADS_H):
        L_tr = _build_landfall_features(df_tr, oof_lat, oof_lon, oof_cones_static["a"], oof_cones_static["b"], nhc_r_tr, coast, k)
        L_va = _build_landfall_features(df_va, val_lat, val_lon, val_cones["ellipse_static"]["a"], val_cones["ellipse_static"]["b"], nhc_r_va, coast, k)
        lf_cols = list(L_tr.columns)
        assert_operational_feature_names(lf_cols)

        y_lf_tr = df_tr[f"y_lf_{tau}h"].to_numpy(dtype=np.float64)
        y_us_tr = df_tr[f"y_us_lf_{tau}h"].to_numpy(dtype=np.float64)
        m_lf = np.isfinite(oof_lat[:, k]) & np.isfinite(y_lf_tr)
        m_us = np.isfinite(oof_lat[:, k]) & np.isfinite(y_us_tr)
        valid_va = np.isfinite(val_lat[:, k])

        lf_folds, us_folds = [], []
        va_plf, va_pus = [], []
        for f_idx, val_yrs in enumerate(CHRONO_FOLDS):
            is_fva = np.isin(yrs_tr, val_yrs)
            mf_lf = m_lf & (~is_fva)
            mf_us = m_us & (~is_fva)

            lr_lf = _make_logreg().fit(L_tr.loc[mf_lf, lf_cols], y_lf_tr[mf_lf].astype(int))
            gb_lf = _make_lgbm_clf(seed=800 + tau + f_idx).fit(L_tr.loc[mf_lf, lf_cols], y_lf_tr[mf_lf].astype(int))
            p_lf = 0.5 * lr_lf.predict_proba(L_va[lf_cols])[:, 1] + 0.5 * gb_lf.predict_proba(L_va[lf_cols])[:, 1]
            va_plf.append(p_lf)
            lf_folds.append({"lr": lr_lf, "gb": gb_lf})

            lr_us = _make_logreg().fit(L_tr.loc[mf_us, lf_cols], y_us_tr[mf_us].astype(int))
            gb_us = _make_lgbm_clf(seed=900 + tau + f_idx).fit(L_tr.loc[mf_us, lf_cols], y_us_tr[mf_us].astype(int))
            p_us = 0.5 * lr_us.predict_proba(L_va[lf_cols])[:, 1] + 0.5 * gb_us.predict_proba(L_va[lf_cols])[:, 1]
            va_pus.append(p_us)
            us_folds.append({"lr": lr_us, "gb": gb_us})

        val_prob_lf[:, k] = np.where(valid_va, np.mean(va_plf, axis=0), np.nan)
        val_prob_us[:, k] = np.where(valid_va, np.mean(va_pus, axis=0), np.nan)

        ckpts_mem[tau]["lf_cols"] = lf_cols
        ckpts_mem[tau]["lf_folds"] = lf_folds
        ckpts_mem[tau]["us_folds"] = us_folds

        if save_path is not None:
            joblib.dump(ckpts_mem[tau], save_path / f"v4_live_tau{tau}h.joblib", compress=3)

    val_prob_lf = enforce_monotonic_probs(val_prob_lf)
    val_prob_us = enforce_monotonic_probs(val_prob_us)
    # Physical coherence: P(US landfall <= tau) <= P(Any landfall <= tau)
    both_fin = np.isfinite(val_prob_lf) & np.isfinite(val_prob_us)
    val_prob_us[both_fin] = np.minimum(val_prob_us[both_fin], val_prob_lf[both_fin])

    if save_path is not None and manifest_path is not None:
        manifest = {
            "model_id": "hurricast_v4_live_operational",
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "train_years": [2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016],
            "val_years": [2017, 2018, 2019, 2020],
            "operational_contract": {
                "uses_era5": False,
                "uses_oisst": False,
                "uses_h2_h3_cnn": False,
                "uses_hurdat2_inputs": False,
                "uses_ofcl_inputs": False,
                "uses_hcca_inputs": False,
                "initial_state_source": "CARQ (real-time ATCF A-deck)",
                "f2_verification_truth": "CARQ (real-time ATCF A-deck)",
                "include_satellite": include_satellite,
            },
            "meta": meta,
            "checkpoints": {},
        }
        for tau in LEADS_H:
            p = save_path / f"v4_live_tau{tau}h.joblib"
            manifest["checkpoints"][f"v4_live_tau{tau}h.joblib"] = {
                "path": str(p),
                "bytes": p.stat().st_size,
                "sha256": _sha256_file(p),
            }
        Path(manifest_path).write_text(json.dumps(manifest, indent=2))

    return {
        "val_lat": val_lat,
        "val_lon": val_lon,
        "val_cones": val_cones,
        "val_prob_lf": val_prob_lf,
        "val_prob_us": val_prob_us,
        "meta": meta,
    }


def predict_from_frozen_v4_live(
    bundle: dict,
    split_key: str,
    frozen_dir: str | Path = FROZEN_V4_DIR,
) -> dict[str, Any]:
    """Zero-retraining inference from frozen HurriCast v4-Live checkpoints."""
    frozen_dir = Path(frozen_dir)
    df = bundle[f"df_{split_key}"]
    nhc_r = bundle[f"nhc_r_{split_key}"]
    coast = bundle["coast"]
    n, n_l = len(df), len(LEADS_H)

    pred_lat = np.full((n, n_l), np.nan)
    pred_lon = np.full((n, n_l), np.nan)
    cones = {
        "circle_static": {"a": np.full((n, n_l), np.nan), "b": np.full((n, n_l), np.nan)},
        "ellipse_static": {"a": np.full((n, n_l), np.nan), "b": np.full((n, n_l), np.nan)},
    }
    prob_lf = np.full((n, n_l), np.nan)
    prob_us = np.full((n, n_l), np.nan)

    ckpts = {}
    for k, tau in enumerate(LEADS_H):
        ckpt = joblib.load(frozen_dir / f"v4_live_tau{tau}h.joblib")
        ckpts[tau] = ckpt
        inc_sat = bool(ckpt["include_satellite"])
        X, _, _, _ = build_v4_lead_features(bundle, split_key, tau, include_satellite=inc_sat)
        assert_operational_feature_names(ckpt["track_cols"])

        anc_lat = bundle[f"ext_{split_key}"][tau]["anc_lat"].to_numpy(dtype=np.float64)
        anc_lon = bundle[f"ext_{split_key}"][tau]["anc_lon"].to_numpy(dtype=np.float64)
        ux = bundle[f"ext_{split_key}"][tau]["tvcn_ux"].to_numpy(dtype=np.float64)
        uy = bundle[f"ext_{split_key}"][tau]["tvcn_uy"].to_numpy(dtype=np.float64)
        r_safe = np.maximum(nhc_r[:, k], 30.0)
        valid = np.isfinite(anc_lat) & np.isfinite(anc_lon)

        m2_a = np.mean([f["m2_a"].predict(X[ckpt["regime_cols"]]) for f in ckpt["track_folds"]], axis=0)
        m2_c = np.mean([f["m2_c"].predict(X[ckpt["regime_cols"]]) for f in ckpt["track_folds"]], axis=0)
        m3_a = np.mean([f["m3_a"].predict(X[ckpt["track_cols"]]) for f in ckpt["track_folds"]], axis=0)
        m3_c = np.mean([f["m3_c"].predict(X[ckpt["track_cols"]]) for f in ckpt["track_folds"]], axis=0)
        alpha = float(ckpt["alpha_opt"])
        da = alpha * (0.5 * m2_a + 0.5 * m3_a)
        dc = alpha * (0.5 * m2_c + 0.5 * m3_c)

        pl, plo = _along_cross_to_latlon(anc_lat, anc_lon, ux, uy, da, dc)
        pred_lat[:, k] = np.where(valid, pl, np.nan)
        pred_lon[:, k] = np.where(valid, plo, np.nan)

        lr = np.mean([f["ur"].predict(X[ckpt["unc_cols"]]) for f in ckpt["unc_folds"]], axis=0)
        la = np.mean([f["ua"].predict(X[ckpt["unc_cols"]]) for f in ckpt["unc_folds"]], axis=0)
        lc = np.mean([f["uc"].predict(X[ckpt["unc_cols"]]) for f in ckpt["unc_folds"]], axis=0)

        c_raw = r_safe * np.clip(np.exp(lr), 0.35, 2.6)
        a_raw = r_safe * np.clip(np.exp(la), 0.30, 2.8)
        b_raw = r_safe * np.clip(np.exp(lc), 0.30, 2.8)

        cones["circle_static"]["a"][:, k] = np.where(valid, c_raw * float(ckpt["qc_static"]), np.nan)
        cones["circle_static"]["b"][:, k] = np.where(valid, c_raw * float(ckpt["qc_static"]), np.nan)
        cones["ellipse_static"]["a"][:, k] = np.where(valid, a_raw * float(ckpt["qe_static"]), np.nan)
        cones["ellipse_static"]["b"][:, k] = np.where(valid, b_raw * float(ckpt["qe_static"]), np.nan)

    for k, tau in enumerate(LEADS_H):
        ckpt = ckpts[tau]
        L = _build_landfall_features(
            df, pred_lat, pred_lon, cones["ellipse_static"]["a"], cones["ellipse_static"]["b"], nhc_r, coast, k
        )
        lf_cols = ckpt["lf_cols"]
        valid = np.isfinite(pred_lat[:, k])
        p_lf = np.mean(
            [0.5 * f["lr"].predict_proba(L[lf_cols])[:, 1] + 0.5 * f["gb"].predict_proba(L[lf_cols])[:, 1] for f in ckpt["lf_folds"]],
            axis=0,
        )
        p_us = np.mean(
            [0.5 * f["lr"].predict_proba(L[lf_cols])[:, 1] + 0.5 * f["gb"].predict_proba(L[lf_cols])[:, 1] for f in ckpt["us_folds"]],
            axis=0,
        )
        prob_lf[:, k] = np.where(valid, p_lf, np.nan)
        prob_us[:, k] = np.where(valid, p_us, np.nan)

    prob_lf = enforce_monotonic_probs(prob_lf)
    prob_us = enforce_monotonic_probs(prob_us)
    both_fin = np.isfinite(prob_lf) & np.isfinite(prob_us)
    prob_us[both_fin] = np.minimum(prob_us[both_fin], prob_lf[both_fin])

    return {
        "pred_lat": pred_lat,
        "pred_lon": pred_lon,
        "cones": cones,
        "prob_lf": prob_lf,
        "prob_us": prob_us,
    }
