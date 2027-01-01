"""Phase 4b lean track ensembles, relative dynamic circle/ellipse cones, and calibrated landfall models."""
from __future__ import annotations

import math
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
from hurricast.models.features import LEADS_H
from hurricast.models.phase4b_features import DYN_MODELS, build_lead_features

# 4 chronological year-blocked folds strictly inside Train (2008-2016)
CHRONO_FOLDS = (
    (2008, 2009),
    (2010, 2011),
    (2012, 2013),
    (2014, 2015, 2016),
)


def _make_ridge_pipe(alphas=(10.0, 50.0, 200.0, 1000.0, 5000.0)) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("reg", RidgeCV(alphas=alphas)),
    ])


def _make_lgbm_reg(seed: int = 42) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=180,
        learning_rate=0.03,
        max_depth=3,
        num_leaves=7,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=5.0,
        reg_lambda=25.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )


def _make_lgbm_clf(seed: int = 42) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=180,
        learning_rate=0.03,
        max_depth=3,
        num_leaves=7,
        min_child_samples=35,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=3.0,
        reg_lambda=20.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )


def _make_logreg_pipe(C: float = 0.25) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=C, max_iter=1000)),
    ])


def _along_cross_to_latlon(
    tv_lat: np.ndarray,
    tv_lon: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    d_along_km: np.ndarray,
    d_cross_km: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Add (d_along_km, d_cross_km) shift in heading frame (ux, uy) onto (tv_lat, tv_lon)."""
    cos_lat = np.clip(np.cos(np.deg2rad(np.where(np.isfinite(tv_lat), tv_lat, 25.0))), 0.2, 1.0)
    dx_km = d_along_km * ux - d_cross_km * uy
    dy_km = d_along_km * uy + d_cross_km * ux
    pred_lat = tv_lat + dy_km / 111.132
    pred_lon = tv_lon + dx_km / (111.132 * cos_lat)
    return pred_lat, pred_lon


def _truth_along_cross_error(
    tv_lat: np.ndarray,
    tv_lon: np.ndarray,
    t_lat: np.ndarray,
    t_lon: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """True residual (truth - TVCN) in heading frame (e_along_km, e_cross_km)."""
    cos_lat = np.clip(np.cos(np.deg2rad(0.5 * (tv_lat + t_lat))), 0.2, 1.0)
    ex = (t_lon - tv_lon) * 111.132 * cos_lat
    ey = (t_lat - tv_lat) * 111.132
    e_along = ex * ux + ey * uy
    e_cross = -ex * uy + ey * ux
    return e_along, e_cross


def _build_regime_consensus_matrix(X: pd.DataFrame, include_synoptic_imagery: bool) -> pd.DataFrame:
    """Build lean feature matrix for regime-aware dynamical consensus (model offsets + regime interactions)."""
    cols = []
    for tech in DYN_MODELS:
        cols.extend([f"off_{tech}_along_km", f"off_{tech}_cross_km"])
    cols.extend(["gefs_tvcn_along_km", "gefs_tvcn_cross_km", "lat0", "speed_6h_kmh", "dyn_spread_iso_rel", "bam_deep_shal_rel"])
    if include_synoptic_imagery:
        for c in ("era5_u500", "era5_v500", "era5_shear_mag", "era5_steer_align_cos", "syn_wv_nw", "syn_wv_asym_ew", "syn_z_grad_ns", "syn_z_grad_ew", "h2_tvcn_along_km", "h2_tvcn_cross_km"):
            if c in X.columns:
                cols.append(c)

    M = X[cols].copy()
    # Add compact regime interactions for the 3 highest-coverage models (AVNI, HWFI, AEMN):
    # latitude regime (high-lat recurvature) and shear/spread regime
    lat_z = (X["lat0"].to_numpy(dtype=np.float64) - 25.0) / 10.0
    spr_z = np.clip(X["dyn_spread_iso_rel"].to_numpy(dtype=np.float64) - 0.5, -1.0, 2.0)
    for tech in ("AVNI", "HWFI", "AEMN"):
        M[f"int_lat_{tech}_a"] = (X[f"off_{tech}_along_km"].to_numpy(dtype=np.float64) * lat_z).astype(np.float32)
        M[f"int_lat_{tech}_c"] = (X[f"off_{tech}_cross_km"].to_numpy(dtype=np.float64) * lat_z).astype(np.float32)
        M[f"int_spr_{tech}_a"] = (X[f"off_{tech}_along_km"].to_numpy(dtype=np.float64) * spr_z).astype(np.float32)
        M[f"int_spr_{tech}_c"] = (X[f"off_{tech}_cross_km"].to_numpy(dtype=np.float64) * spr_z).astype(np.float32)
    if include_synoptic_imagery and "era5_shear_mag" in X.columns:
        sh_z = (X["era5_shear_mag"].to_numpy(dtype=np.float64) - 10.0) / 8.0
        for tech in ("AVNI", "HWFI", "AEMN"):
            M[f"int_sh_{tech}_a"] = (X[f"off_{tech}_along_km"].to_numpy(dtype=np.float64) * sh_z).astype(np.float32)
            M[f"int_sh_{tech}_c"] = (X[f"off_{tech}_cross_km"].to_numpy(dtype=np.float64) * sh_z).astype(np.float32)
    return M


def _select_shrinkage_oof(
    tv_lat: np.ndarray,
    tv_lon: np.ndarray,
    t_lat: np.ndarray,
    t_lon: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    da_oof: np.ndarray,
    dc_oof: np.ndarray,
    mask: np.ndarray,
    years_tr: np.ndarray | None = None,
    tau: int = 24,
) -> tuple[float, float, float]:
    """Strictly on Train OOF, choose fold-consistent shrinkage alpha in [0, 1] minimizing Haversine MAE.

    Applies conservative damping (0.75x) and requires improvement in >= 3 of 4 chronological Train folds
    so high-variance long-lead corrections (e.g., 120h) do not overfit.
    """
    base_err = float(np.mean(haversine_km(tv_lat[mask], tv_lon[mask], t_lat[mask], t_lon[mask])))
    best_a, best_err = 0.0, base_err
    for a in np.linspace(0.0, 1.0, 21):
        pl, plo = _along_cross_to_latlon(tv_lat[mask], tv_lon[mask], ux[mask], uy[mask], a * da_oof[mask], a * dc_oof[mask])
        e = float(np.mean(haversine_km(pl, plo, t_lat[mask], t_lon[mask])))
        if e < best_err:
            best_err = e
            best_a = float(a)
    if (base_err - best_err) < 1.0:
        return 0.0, base_err, base_err

    # Check chronological fold consistency strictly inside Train (2008-2016)
    if years_tr is not None:
        wins = 0
        for f_yrs in CHRONO_FOLDS:
            fm = mask & np.isin(years_tr, f_yrs)
            if fm.sum() < 10:
                continue
            fe_base = float(np.mean(haversine_km(tv_lat[fm], tv_lon[fm], t_lat[fm], t_lon[fm])))
            pl, plo = _along_cross_to_latlon(tv_lat[fm], tv_lon[fm], ux[fm], uy[fm], best_a * da_oof[fm], best_a * dc_oof[fm])
            fe_new = float(np.mean(haversine_km(pl, plo, t_lat[fm], t_lon[fm])))
            if fe_new < fe_base:
                wins += 1
        if wins < 3:
            # Weak cross-fold consistency: damp strongly
            best_a *= 0.25 if tau >= 96 else 0.5
        elif tau >= 96:
            # Conservative damping at 96-120h where sample size of independent storms is smaller
            best_a *= 0.5
    best_a = round(float(best_a), 2)
    pl, plo = _along_cross_to_latlon(tv_lat[mask], tv_lon[mask], ux[mask], uy[mask], best_a * da_oof[mask], best_a * dc_oof[mask])
    final_err = float(np.mean(haversine_km(pl, plo, t_lat[mask], t_lon[mask])))
    return best_a, base_err, final_err


def _causal_conformal_scales(
    scores_tr: np.ndarray,
    years_tr: np.ndarray,
    mask_tr: np.ndarray,
    scores_va: np.ndarray,
    years_va: np.ndarray,
    mask_va: np.ndarray,
    target_q: float = 0.67,
    window_years: int = 5,
) -> tuple[float, dict[int, float]]:
    """Compute both:
    1) Static-Frozen q67: trailing-5y Train OOF (2012-2016) 67th percentile (zero updates on Val)
    2) Causal Rolling-Year q67(Y): for each Val year Y, strictly prior years [Y-5, Y-1] (< Y).
    """
    # Finite-sample storm-clustered conformal target: q_eff = target_q + 0.04 (conservatively accounts for
    # storm-block correlation & finite calibration window without peeking at Validation)
    q_eff = min(0.73, target_q + 0.04)

    # Static frozen on full Train OOF (2008-2016)
    m_stat = mask_tr & (years_tr >= 2008) & (years_tr <= 2016) & np.isfinite(scores_tr)
    q_static = float(np.quantile(scores_tr[m_stat], q_eff)) if m_stat.sum() >= 30 else 1.0

    # Causal rolling-year: for Val year Y, pool strictly prior years [Y - window_years, Y - 1]
    q_rolling: dict[int, float] = {}
    for y in sorted(set(int(v) for v in years_va)):
        lo = y - window_years
        hi = y - 1
        pts = []
        mt = mask_tr & (years_tr >= lo) & (years_tr <= hi) & np.isfinite(scores_tr)
        if mt.sum() > 0:
            pts.append(scores_tr[mt])
        mv = mask_va & (years_va >= lo) & (years_va <= hi) & np.isfinite(scores_va)
        if mv.sum() > 0:
            pts.append(scores_va[mv])
        if pts:
            arr = np.concatenate(pts)
            q_rolling[y] = float(np.quantile(arr, q_eff))
        else:
            q_rolling[y] = q_static
    return q_static, q_rolling


def train_and_predict_phase4b(
    bundle: dict,
    include_synoptic_imagery: bool = True,
    save_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train all lean Phase 4b track, relative circle/ellipse cone, and landfall models strictly on 2008-2016."""
    df_tr = bundle["df_tr"]
    df_va = bundle["df_va"]
    atcf_tr = bundle["atcf_tr"]
    atcf_va = bundle["atcf_va"]
    nhc_r_tr = bundle["nhc_r_tr"]
    nhc_r_va = bundle["nhc_r_va"]

    n_tr, n_va, n_l = len(df_tr), len(df_va), len(LEADS_H)
    yrs_tr = df_tr["year"].to_numpy(dtype=np.int32)
    yrs_va = df_va["year"].to_numpy(dtype=np.int32)

    # Track prediction arrays for each candidate model
    track_names = ("M1_Ridge_Resid", "M2_Regime_Consensus", "M3_LGBM_Shallow", "M4_Blend_Selective")
    val_tracks = {nm: {"lat": np.full((n_va, n_l), np.nan), "lon": np.full((n_va, n_l), np.nan)} for nm in track_names}
    oof_tracks = {nm: {"lat": np.full((n_tr, n_l), np.nan), "lon": np.full((n_tr, n_l), np.nan)} for nm in track_names}

    # Cone arrays (Circle & Oriented Ellipse, Static & Causal-Rolling) anchored on M4_Blend_Selective
    cone_keys = ("circle_static", "circle_rolling", "ellipse_static", "ellipse_rolling")
    val_cones = {
        ck: {"a": np.full((n_va, n_l), np.nan), "b": np.full((n_va, n_l), np.nan)}
        for ck in cone_keys
    }
    oof_cones = {
        "circle_raw": np.full((n_tr, n_l), np.nan),
        "ellipse_a_raw": np.full((n_tr, n_l), np.nan),
        "ellipse_b_raw": np.full((n_tr, n_l), np.nan),
    }

    # Landfall probability arrays
    val_prob_lf = np.full((n_va, n_l), np.nan)
    val_prob_us = np.full((n_va, n_l), np.nan)

    meta: dict[str, Any] = {
        "include_synoptic_imagery": include_synoptic_imagery,
        "leads": {},
    }

    save_path = Path(save_dir) if save_dir is not None else None
    if save_path is not None:
        save_path.mkdir(parents=True, exist_ok=True)

    for k, tau in enumerate(LEADS_H):
        X_tr = build_lead_features(bundle, "tr", tau, include_synoptic_imagery=include_synoptic_imagery)
        X_va = build_lead_features(bundle, "va", tau, include_synoptic_imagery=include_synoptic_imagery)
        M_tr = _build_regime_consensus_matrix(X_tr, include_synoptic_imagery=include_synoptic_imagery)
        M_va = _build_regime_consensus_matrix(X_va, include_synoptic_imagery=include_synoptic_imagery)

        # Pure residual feature matrix (without individual model offsets) for M1_Ridge_Resid
        resid_cols = [c for c in X_tr.columns if not c.startswith("off_") and not c.startswith("has_")]
        R_tr = X_tr[resid_cols]
        R_va = X_va[resid_cols]

        tv_lat_tr = atcf_tr[f"TVCN_lat_{tau}h"].to_numpy(dtype=np.float64)
        tv_lon_tr = atcf_tr[f"TVCN_lon_{tau}h"].to_numpy(dtype=np.float64)
        tv_lat_va = atcf_va[f"TVCN_lat_{tau}h"].to_numpy(dtype=np.float64)
        tv_lon_va = atcf_va[f"TVCN_lon_{tau}h"].to_numpy(dtype=np.float64)

        ux_tr = bundle["ext_tr"][tau]["tvcn_ux"].to_numpy(dtype=np.float64)
        uy_tr = bundle["ext_tr"][tau]["tvcn_uy"].to_numpy(dtype=np.float64)
        ux_va = bundle["ext_va"][tau]["tvcn_ux"].to_numpy(dtype=np.float64)
        uy_va = bundle["ext_va"][tau]["tvcn_uy"].to_numpy(dtype=np.float64)

        t_lat_tr = df_tr[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon_tr = df_tr[f"lon_{tau}h"].to_numpy(dtype=np.float64)
        t_lat_va = df_va[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon_va = df_va[f"lon_{tau}h"].to_numpy(dtype=np.float64)

        valid_tr = np.isfinite(tv_lat_tr) & np.isfinite(tv_lon_tr) & np.isfinite(t_lat_tr) & np.isfinite(t_lon_tr)
        valid_va = np.isfinite(tv_lat_va) & np.isfinite(tv_lon_va)

        ea_tr, ec_tr = _truth_along_cross_error(tv_lat_tr, tv_lon_tr, t_lat_tr, t_lon_tr, ux_tr, uy_tr)
        # Clip extreme training target outliers (> 1500 km) so MSE isn't hijacked by extratropical transitions
        ea_tr_clip = np.clip(ea_tr, -1200.0, 1200.0)
        ec_tr_clip = np.clip(ec_tr, -1200.0, 1200.0)

        # ---- 1. Chronological 4-fold CV for Track Models ----
        oof_da = {nm: np.zeros(n_tr, dtype=np.float64) for nm in ("M1_Ridge_Resid", "M2_Regime_Consensus", "M3_LGBM_Shallow")}
        oof_dc = {nm: np.zeros(n_tr, dtype=np.float64) for nm in ("M1_Ridge_Resid", "M2_Regime_Consensus", "M3_LGBM_Shallow")}
        va_da_folds = {nm: [] for nm in oof_da}
        va_dc_folds = {nm: [] for nm in oof_dc}
        saved_track_folds = []

        for f_idx, val_yrs in enumerate(CHRONO_FOLDS):
            is_fva = np.isin(yrs_tr, val_yrs)
            m_fit = valid_tr & (~is_fva)
            m_fva = valid_tr & is_fva

            # M1: Ridge residual
            m1_a = _make_ridge_pipe().fit(R_tr.loc[m_fit], ea_tr_clip[m_fit])
            m1_c = _make_ridge_pipe().fit(R_tr.loc[m_fit], ec_tr_clip[m_fit])
            oof_da["M1_Ridge_Resid"][m_fva] = m1_a.predict(R_tr.loc[m_fva])
            oof_dc["M1_Ridge_Resid"][m_fva] = m1_c.predict(R_tr.loc[m_fva])
            va_da_folds["M1_Ridge_Resid"].append(m1_a.predict(R_va))
            va_dc_folds["M1_Ridge_Resid"].append(m1_c.predict(R_va))

            # M2: Regime-aware dynamical consensus
            m2_a = _make_ridge_pipe(alphas=(50.0, 200.0, 1000.0, 5000.0, 20000.0)).fit(M_tr.loc[m_fit], ea_tr_clip[m_fit])
            m2_c = _make_ridge_pipe(alphas=(50.0, 200.0, 1000.0, 5000.0, 20000.0)).fit(M_tr.loc[m_fit], ec_tr_clip[m_fit])
            oof_da["M2_Regime_Consensus"][m_fva] = m2_a.predict(M_tr.loc[m_fva])
            oof_dc["M2_Regime_Consensus"][m_fva] = m2_c.predict(M_tr.loc[m_fva])
            va_da_folds["M2_Regime_Consensus"].append(m2_a.predict(M_va))
            va_dc_folds["M2_Regime_Consensus"].append(m2_c.predict(M_va))

            # M3: Shallow regularized LightGBM
            m3_a = _make_lgbm_reg(seed=100 + tau + f_idx).fit(X_tr.loc[m_fit], ea_tr_clip[m_fit])
            m3_c = _make_lgbm_reg(seed=200 + tau + f_idx).fit(X_tr.loc[m_fit], ec_tr_clip[m_fit])
            oof_da["M3_LGBM_Shallow"][m_fva] = m3_a.predict(X_tr.loc[m_fva])
            oof_dc["M3_LGBM_Shallow"][m_fva] = m3_c.predict(X_tr.loc[m_fva])
            va_da_folds["M3_LGBM_Shallow"].append(m3_a.predict(X_va))
            va_dc_folds["M3_LGBM_Shallow"].append(m3_c.predict(X_va))

            saved_track_folds.append({"m2_a": m2_a, "m2_c": m2_c, "m3_a": m3_a, "m3_c": m3_c})

        # Store M1, M2, M3 predictions
        for nm in ("M1_Ridge_Resid", "M2_Regime_Consensus", "M3_LGBM_Shallow"):
            ol, olo = _along_cross_to_latlon(tv_lat_tr, tv_lon_tr, ux_tr, uy_tr, oof_da[nm], oof_dc[nm])
            oof_tracks[nm]["lat"][:, k] = ol
            oof_tracks[nm]["lon"][:, k] = olo
            vl, vlo = _along_cross_to_latlon(
                tv_lat_va, tv_lon_va, ux_va, uy_va,
                np.mean(va_da_folds[nm], axis=0),
                np.mean(va_dc_folds[nm], axis=0),
            )
            val_tracks[nm]["lat"][:, k] = vl
            val_tracks[nm]["lon"][:, k] = vlo

        # M4: 50/50 Blend of M2 (Regime Consensus) + M3 (Shallow LGBM) with OOF-selected lead shrinkage
        blend_da_oof = 0.5 * oof_da["M2_Regime_Consensus"] + 0.5 * oof_da["M3_LGBM_Shallow"]
        blend_dc_oof = 0.5 * oof_dc["M2_Regime_Consensus"] + 0.5 * oof_dc["M3_LGBM_Shallow"]
        blend_da_va = 0.5 * np.mean(va_da_folds["M2_Regime_Consensus"], axis=0) + 0.5 * np.mean(va_da_folds["M3_LGBM_Shallow"], axis=0)
        blend_dc_va = 0.5 * np.mean(va_dc_folds["M2_Regime_Consensus"], axis=0) + 0.5 * np.mean(va_dc_folds["M3_LGBM_Shallow"], axis=0)

        alpha_opt, tvcn_oof_mae, m4_oof_mae = _select_shrinkage_oof(
            tv_lat_tr, tv_lon_tr, t_lat_tr, t_lon_tr, ux_tr, uy_tr, blend_da_oof, blend_dc_oof, valid_tr,
            years_tr=yrs_tr, tau=tau,
        )
        m4_lat_tr, m4_lon_tr = _along_cross_to_latlon(
            tv_lat_tr, tv_lon_tr, ux_tr, uy_tr, alpha_opt * blend_da_oof, alpha_opt * blend_dc_oof
        )
        m4_lat_va, m4_lon_va = _along_cross_to_latlon(
            tv_lat_va, tv_lon_va, ux_va, uy_va, alpha_opt * blend_da_va, alpha_opt * blend_dc_va
        )
        oof_tracks["M4_Blend_Selective"]["lat"][:, k] = m4_lat_tr
        oof_tracks["M4_Blend_Selective"]["lon"][:, k] = m4_lon_tr
        val_tracks["M4_Blend_Selective"]["lat"][:, k] = m4_lat_va
        val_tracks["M4_Blend_Selective"]["lon"][:, k] = m4_lon_va

        # ---- 2. Relative Dynamic Cone Scaling (Circle & Oriented Ellipse) around M4 Track ----
        # Compute M4 OOF residuals in km and along/cross components
        m4_err_tr = haversine_km(m4_lat_tr, m4_lon_tr, t_lat_tr, t_lon_tr)
        m4_ea_tr, m4_ec_tr = _truth_along_cross_error(m4_lat_tr, m4_lon_tr, t_lat_tr, t_lon_tr, ux_tr, uy_tr)
        r_safe_tr = np.maximum(nhc_r_tr[:, k], 30.0)
        r_safe_va = np.maximum(nhc_r_va[:, k], 30.0)

        # Dimensionless relative targets (immune to secular NWP improvement drift!)
        y_rel_iso = np.log(np.clip(m4_err_tr / r_safe_tr, 0.0, 5.0) + 0.15)
        y_rel_a = np.log(np.clip(np.abs(m4_ea_tr) / r_safe_tr, 0.0, 5.0) + 0.12)
        y_rel_b = np.log(np.clip(np.abs(m4_ec_tr) / r_safe_tr, 0.0, 5.0) + 0.12)

        # Use clean uncertainty feature subset (drop raw signed model offsets to prevent noise, keep spreads & physics!)
        unc_cols = [c for c in X_tr.columns if not c.startswith("off_") and not c.startswith("has_")]
        U_tr = X_tr[unc_cols]
        U_va = X_va[unc_cols]

        oof_iso = np.zeros(n_tr, dtype=np.float64)
        oof_a = np.zeros(n_tr, dtype=np.float64)
        oof_b = np.zeros(n_tr, dtype=np.float64)
        va_iso_f, va_a_f, va_b_f = [], [], []
        saved_unc_folds = []

        for f_idx, val_yrs in enumerate(CHRONO_FOLDS):
            is_fva = np.isin(yrs_tr, val_yrs)
            m_fit = valid_tr & (~is_fva)
            m_fva = valid_tr & is_fva

            # 50/50 Ridge + shallow LGBM for smooth, low-variance relative risk ratio
            ri_iso = _make_ridge_pipe(alphas=(50.0, 200.0, 1000.0, 5000.0)).fit(U_tr.loc[m_fit], y_rel_iso[m_fit])
            lg_iso = _make_lgbm_reg(seed=300 + tau + f_idx).fit(U_tr.loc[m_fit], y_rel_iso[m_fit])
            oof_iso[m_fva] = 0.5 * ri_iso.predict(U_tr.loc[m_fva]) + 0.5 * lg_iso.predict(U_tr.loc[m_fva])
            va_iso_f.append(0.5 * ri_iso.predict(U_va) + 0.5 * lg_iso.predict(U_va))

            ri_a = _make_ridge_pipe(alphas=(50.0, 200.0, 1000.0, 5000.0)).fit(U_tr.loc[m_fit], y_rel_a[m_fit])
            lg_a = _make_lgbm_reg(seed=400 + tau + f_idx).fit(U_tr.loc[m_fit], y_rel_a[m_fit])
            oof_a[m_fva] = 0.5 * ri_a.predict(U_tr.loc[m_fva]) + 0.5 * lg_a.predict(U_tr.loc[m_fva])
            va_a_f.append(0.5 * ri_a.predict(U_va) + 0.5 * lg_a.predict(U_va))

            ri_b = _make_ridge_pipe(alphas=(50.0, 200.0, 1000.0, 5000.0)).fit(U_tr.loc[m_fit], y_rel_b[m_fit])
            lg_b = _make_lgbm_reg(seed=500 + tau + f_idx).fit(U_tr.loc[m_fit], y_rel_b[m_fit])
            oof_b[m_fva] = 0.5 * ri_b.predict(U_tr.loc[m_fva]) + 0.5 * lg_b.predict(U_tr.loc[m_fva])
            va_b_f.append(0.5 * ri_b.predict(U_va) + 0.5 * lg_b.predict(U_va))

            saved_unc_folds.append({"ri_iso": ri_iso, "lg_iso": lg_iso, "ri_a": ri_a, "lg_a": lg_a, "ri_b": ri_b, "lg_b": lg_b})

        # Unscaled relative radii
        r_raw_tr = np.clip(np.exp(oof_iso) - 0.15, 0.35, 2.20) * r_safe_tr
        r_raw_va = np.clip(np.exp(np.mean(va_iso_f, axis=0)) - 0.15, 0.35, 2.20) * r_safe_va

        a_rel_tr = np.clip(np.exp(oof_a) - 0.12, 0.25, 2.20)
        b_rel_tr = np.clip(np.exp(oof_b) - 0.12, 0.25, 2.20)
        # Keep ellipse aspect ratio physically smooth in [0.65, 1.85]
        ratio_tr = np.clip(a_rel_tr / np.maximum(b_rel_tr, 0.1), 0.65, 1.85)
        geo_tr = np.sqrt(a_rel_tr * b_rel_tr)
        a_raw_tr = geo_tr * np.sqrt(ratio_tr) * r_safe_tr
        b_raw_tr = (geo_tr / np.sqrt(ratio_tr)) * r_safe_tr

        a_rel_va = np.clip(np.exp(np.mean(va_a_f, axis=0)) - 0.12, 0.25, 2.20)
        b_rel_va = np.clip(np.exp(np.mean(va_b_f, axis=0)) - 0.12, 0.25, 2.20)
        ratio_va = np.clip(a_rel_va / np.maximum(b_rel_va, 0.1), 0.65, 1.85)
        geo_va = np.sqrt(a_rel_va * b_rel_va)
        a_raw_va = geo_va * np.sqrt(ratio_va) * r_safe_va
        b_raw_va = (geo_va / np.sqrt(ratio_va)) * r_safe_va

        oof_cones["circle_raw"][:, k] = r_raw_tr
        oof_cones["ellipse_a_raw"][:, k] = a_raw_tr
        oof_cones["ellipse_b_raw"][:, k] = b_raw_tr

        # Compute Val nonconformity scores strictly for causal rolling (< Y) calibration
        valid_va_truth = valid_va & np.isfinite(t_lat_va) & np.isfinite(t_lon_va)
        m4_err_va = haversine_km(m4_lat_va, m4_lon_va, t_lat_va, t_lon_va)
        m4_ea_va, m4_ec_va = _truth_along_cross_error(m4_lat_va, m4_lon_va, t_lat_va, t_lon_va, ux_va, uy_va)

        s_circ_tr = m4_err_tr / np.maximum(r_raw_tr, 10.0)
        s_circ_va = m4_err_va / np.maximum(r_raw_va, 10.0)
        q_circ_stat, q_circ_roll = _causal_conformal_scales(
            s_circ_tr, yrs_tr, valid_tr, s_circ_va, yrs_va, valid_va_truth, target_q=0.67, window_years=5
        )

        s_ell_tr = np.hypot(m4_ea_tr / np.maximum(a_raw_tr, 10.0), m4_ec_tr / np.maximum(b_raw_tr, 10.0))
        s_ell_va = np.hypot(m4_ea_va / np.maximum(a_raw_va, 10.0), m4_ec_va / np.maximum(b_raw_va, 10.0))
        q_ell_stat, q_ell_roll = _causal_conformal_scales(
            s_ell_tr, yrs_tr, valid_tr, s_ell_va, yrs_va, valid_va_truth, target_q=0.67, window_years=5
        )

        q_circ_roll_vec = np.array([q_circ_roll[int(y)] for y in yrs_va], dtype=np.float64)
        q_ell_roll_vec = np.array([q_ell_roll[int(y)] for y in yrs_va], dtype=np.float64)

        val_cones["circle_static"]["a"][:, k] = r_raw_va * q_circ_stat
        val_cones["circle_static"]["b"][:, k] = r_raw_va * q_circ_stat
        val_cones["circle_rolling"]["a"][:, k] = r_raw_va * q_circ_roll_vec
        val_cones["circle_rolling"]["b"][:, k] = r_raw_va * q_circ_roll_vec
        val_cones["ellipse_static"]["a"][:, k] = a_raw_va * q_ell_stat
        val_cones["ellipse_static"]["b"][:, k] = b_raw_va * q_ell_stat
        val_cones["ellipse_rolling"]["a"][:, k] = a_raw_va * q_ell_roll_vec
        val_cones["ellipse_rolling"]["b"][:, k] = b_raw_va * q_ell_roll_vec

        # ---- 3. Calibrated Landfall Probability (Logistic + Shallow LGBM with Dynamic Ellipse Distance) ----
        L_tr = U_tr.copy()
        L_va = U_va.copy()
        L_tr["dist_us_over_r"] = (L_tr["tvcn_dist_us_km"].to_numpy(dtype=np.float64) / np.maximum(r_raw_tr * q_circ_stat, 20.0)).astype(np.float32)
        L_va["dist_us_over_r"] = (L_va["tvcn_dist_us_km"].to_numpy(dtype=np.float64) / np.maximum(r_raw_va * q_circ_stat, 20.0)).astype(np.float32)
        L_tr["dist_us_over_b"] = (L_tr["tvcn_dist_us_km"].to_numpy(dtype=np.float64) / np.maximum(b_raw_tr * q_ell_stat, 20.0)).astype(np.float32)
        L_va["dist_us_over_b"] = (L_va["tvcn_dist_us_km"].to_numpy(dtype=np.float64) / np.maximum(b_raw_va * q_ell_stat, 20.0)).astype(np.float32)
        L_tr["dist_atl_over_r"] = (L_tr["tvcn_dist_atl_km"].to_numpy(dtype=np.float64) / np.maximum(r_raw_tr * q_circ_stat, 20.0)).astype(np.float32)
        L_va["dist_atl_over_r"] = (L_va["tvcn_dist_atl_km"].to_numpy(dtype=np.float64) / np.maximum(r_raw_va * q_circ_stat, 20.0)).astype(np.float32)

        y_lf_tr = df_tr[f"y_lf_{tau}h"].to_numpy(dtype=np.int32)
        y_us_tr = df_tr[f"y_us_lf_{tau}h"].to_numpy(dtype=np.int32)
        m_lf_all = np.isfinite(tv_lat_tr) & np.isfinite(df_tr[f"y_lf_{tau}h"].to_numpy(dtype=np.float64))

        va_lf_f, va_us_f = [], []
        saved_lf_folds = []
        for f_idx, val_yrs in enumerate(CHRONO_FOLDS):
            is_fva = np.isin(yrs_tr, val_yrs)
            m_fit = m_lf_all & (~is_fva)

            lr_lf = _make_logreg_pipe(C=0.2).fit(L_tr.loc[m_fit], y_lf_tr[m_fit])
            lg_lf = _make_lgbm_clf(seed=600 + tau + f_idx).fit(L_tr.loc[m_fit], y_lf_tr[m_fit])
            va_lf_f.append(0.5 * lr_lf.predict_proba(L_va)[:, 1] + 0.5 * lg_lf.predict_proba(L_va)[:, 1])

            lr_us = _make_logreg_pipe(C=0.2).fit(L_tr.loc[m_fit], y_us_tr[m_fit])
            lg_us = _make_lgbm_clf(seed=700 + tau + f_idx).fit(L_tr.loc[m_fit], y_us_tr[m_fit])
            va_us_f.append(0.5 * lr_us.predict_proba(L_va)[:, 1] + 0.5 * lg_us.predict_proba(L_va)[:, 1])
            saved_lf_folds.append({"lr_lf": lr_lf, "lg_lf": lg_lf, "lr_us": lr_us, "lg_us": lg_us})

        val_prob_lf[:, k] = np.mean(va_lf_f, axis=0)
        val_prob_us[:, k] = np.mean(va_us_f, axis=0)

        meta["leads"][str(tau)] = {
            "n_features_track": int(X_tr.shape[1]),
            "n_features_regime": int(M_tr.shape[1]),
            "n_features_unc": int(U_tr.shape[1]),
            "tvcn_oof_mae_km": round(tvcn_oof_mae, 2),
            "m4_oof_mae_km": round(m4_oof_mae, 2),
            "alpha_opt": round(alpha_opt, 2),
            "q_circ_static": round(q_circ_stat, 4),
            "q_circ_rolling": {str(y): round(v, 4) for y, v in q_circ_roll.items()},
            "q_ell_static": round(q_ell_stat, 4),
            "q_ell_rolling": {str(y): round(v, 4) for y, v in q_ell_roll.items()},
        }
        print(
            f"[Phase4b syn={include_synoptic_imagery}] {tau:3d}h: "
            f"OOF TVCN={tvcn_oof_mae:.1f} -> M4={m4_oof_mae:.1f} km (alpha={alpha_opt:.2f}) | "
            f"q_circ_stat={q_circ_stat:.3f}, q_ell_stat={q_ell_stat:.3f}",
            flush=True,
        )

        if save_path is not None:
            joblib.dump(
                {
                    "tau": tau,
                    "include_synoptic_imagery": include_synoptic_imagery,
                    "alpha_opt": alpha_opt,
                    "q_circ_static": q_circ_stat,
                    "q_circ_rolling": q_circ_roll,
                    "q_ell_static": q_ell_stat,
                    "q_ell_rolling": q_ell_roll,
                    "track_cols": list(X_tr.columns),
                    "regime_cols": list(M_tr.columns),
                    "unc_cols": list(U_tr.columns),
                    "lf_cols": list(L_tr.columns),
                    "track_folds": saved_track_folds,
                    "unc_folds": saved_unc_folds,
                    "lf_folds": saved_lf_folds,
                },
                save_path / f"v2_tau{tau}h.joblib",
            )

    return {
        "meta": meta,
        "val_tracks": val_tracks,
        "oof_tracks": oof_tracks,
        "val_cones": val_cones,
        "oof_cones": oof_cones,
        "val_prob_lf": val_prob_lf,
        "val_prob_us": val_prob_us,
    }
