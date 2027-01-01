"""Phase 4c HurriCast v3 training, Train-OOF ablation, and Frozen v2 exact inference loader."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from hurricast.data.geo import haversine_km
from hurricast.eval.phase4b_eval import radial_winkler_score_km
from hurricast.models.features import LEADS_H
from hurricast.models.phase4b_features import build_lead_features as build_v2_lead_features
from hurricast.models.phase4b_lean import (
    CHRONO_FOLDS,
    _along_cross_to_latlon,
    _build_regime_consensus_matrix,
    _causal_conformal_scales,
    _make_lgbm_clf,
    _make_lgbm_reg,
    _make_logreg_pipe,
    _make_ridge_pipe,
    _select_shrinkage_oof,
    _truth_along_cross_error,
)
from hurricast.models.phase4c_features import (
    F1_TRACK_COLS,
    F1_TREND_COLS,
    F1_UNC_COLS,
    F2_SKILL_COLS,
    F2_TRACK_COLS,
    F2_UNC_COLS,
    F3_DEPTH_TROUGH_COLS,
    F3_TRACK_COLS,
    F3_UNC_COLS,
    build_v3_lead_features,
)

FROZEN_V2_DIR = Path("/workspace/hurricast/models/phase4b_v2/hurricast_v2_full")


def _build_v3_regime_matrix(
    X: pd.DataFrame,
    enable_f1: bool,
    enable_f2: bool,
    enable_f3: bool,
) -> pd.DataFrame:
    """Build v3 regime-aware dynamical consensus matrix = v2 regime matrix + enabled v3 track cues."""
    M = _build_regime_consensus_matrix(X, include_synoptic_imagery=True)
    extra_cols: list[str] = []
    if enable_f1:
        extra_cols.extend(F1_TRACK_COLS)
    if enable_f2:
        extra_cols.extend(F2_TRACK_COLS)
    if enable_f3:
        extra_cols.extend(F3_TRACK_COLS)
    for c in extra_cols:
        if c in X.columns and c not in M.columns:
            M[c] = X[c]
    return M


def _build_v3_unc_cols(
    X: pd.DataFrame,
    enable_f1: bool,
    enable_f2: bool,
    enable_f3: bool,
) -> list[str]:
    """Select clean uncertainty & cone-sizing columns (v2 unc cols + enabled v3 uncertainty physics)."""
    all_v3 = set(F1_TREND_COLS) | set(F2_SKILL_COLS) | set(F3_DEPTH_TROUGH_COLS)
    base_unc = [c for c in X.columns if not c.startswith("off_") and not c.startswith("has_") and c not in all_v3]
    extra_unc: list[str] = []
    if enable_f1:
        extra_unc.extend(F1_UNC_COLS)
    if enable_f2:
        extra_unc.extend(F2_UNC_COLS)
    if enable_f3:
        extra_unc.extend(F3_UNC_COLS)
    return base_unc + [c for c in extra_unc if c in X.columns and c not in base_unc]


def predict_from_frozen_v2(
    bundle: dict,
    frozen_dir: str | Path = FROZEN_V2_DIR,
) -> dict[str, Any]:
    """Load untouched Frozen v2 checkpoints from disk and produce exact Validation (2017-2020) predictions."""
    frozen_dir = Path(frozen_dir)
    df_va = bundle["df_va"]
    atcf_va = bundle["atcf_va"]
    nhc_r_va = bundle["nhc_r_va"]
    yrs_va = df_va["year"].to_numpy(dtype=np.int32)
    n_va, n_l = len(df_va), len(LEADS_H)

    val_lat = np.full((n_va, n_l), np.nan)
    val_lon = np.full((n_va, n_l), np.nan)
    cone_keys = ("circle_static", "circle_rolling", "ellipse_static", "ellipse_rolling")
    val_cones = {ck: {"a": np.full((n_va, n_l), np.nan), "b": np.full((n_va, n_l), np.nan)} for ck in cone_keys}
    val_prob_lf = np.full((n_va, n_l), np.nan)
    val_prob_us = np.full((n_va, n_l), np.nan)

    for k, tau in enumerate(LEADS_H):
        ckpt = joblib.load(frozen_dir / f"v2_tau{tau}h.joblib")
        X_va = build_v2_lead_features(bundle, "va", tau, include_synoptic_imagery=True)
        M_va = _build_regime_consensus_matrix(X_va, include_synoptic_imagery=True)[ckpt["regime_cols"]]
        X_va_trk = X_va[ckpt["track_cols"]]
        U_va = X_va[ckpt["unc_cols"]]

        tv_lat_va = atcf_va[f"TVCN_lat_{tau}h"].to_numpy(dtype=np.float64)
        tv_lon_va = atcf_va[f"TVCN_lon_{tau}h"].to_numpy(dtype=np.float64)
        ux_va = bundle["ext_va"][tau]["tvcn_ux"].to_numpy(dtype=np.float64)
        uy_va = bundle["ext_va"][tau]["tvcn_uy"].to_numpy(dtype=np.float64)
        r_safe_va = np.maximum(nhc_r_va[:, k], 30.0)

        m2_a = np.mean([f["m2_a"].predict(M_va) for f in ckpt["track_folds"]], axis=0)
        m2_c = np.mean([f["m2_c"].predict(M_va) for f in ckpt["track_folds"]], axis=0)
        m3_a = np.mean([f["m3_a"].predict(X_va_trk) for f in ckpt["track_folds"]], axis=0)
        m3_c = np.mean([f["m3_c"].predict(X_va_trk) for f in ckpt["track_folds"]], axis=0)
        alpha = float(ckpt["alpha_opt"])
        da = alpha * (0.5 * m2_a + 0.5 * m3_a)
        dc = alpha * (0.5 * m2_c + 0.5 * m3_c)
        pl, plo = _along_cross_to_latlon(tv_lat_va, tv_lon_va, ux_va, uy_va, da, dc)
        val_lat[:, k] = pl
        val_lon[:, k] = plo

        va_iso = np.mean([0.5 * f["ri_iso"].predict(U_va) + 0.5 * f["lg_iso"].predict(U_va) for f in ckpt["unc_folds"]], axis=0)
        va_a = np.mean([0.5 * f["ri_a"].predict(U_va) + 0.5 * f["lg_a"].predict(U_va) for f in ckpt["unc_folds"]], axis=0)
        va_b = np.mean([0.5 * f["ri_b"].predict(U_va) + 0.5 * f["lg_b"].predict(U_va) for f in ckpt["unc_folds"]], axis=0)

        r_raw_va = np.clip(np.exp(va_iso) - 0.15, 0.35, 2.20) * r_safe_va
        a_rel_va = np.clip(np.exp(va_a) - 0.12, 0.25, 2.20)
        b_rel_va = np.clip(np.exp(va_b) - 0.12, 0.25, 2.20)
        ratio_va = np.clip(a_rel_va / np.maximum(b_rel_va, 0.1), 0.65, 1.85)
        geo_va = np.sqrt(a_rel_va * b_rel_va)
        a_raw_va = geo_va * np.sqrt(ratio_va) * r_safe_va
        b_raw_va = (geo_va / np.sqrt(ratio_va)) * r_safe_va

        q_cs = float(ckpt["q_circ_static"])
        q_es = float(ckpt["q_ell_static"])
        q_cr = np.array([ckpt["q_circ_rolling"][int(y)] for y in yrs_va], dtype=np.float64)
        q_er = np.array([ckpt["q_ell_rolling"][int(y)] for y in yrs_va], dtype=np.float64)

        val_cones["circle_static"]["a"][:, k] = r_raw_va * q_cs
        val_cones["circle_static"]["b"][:, k] = r_raw_va * q_cs
        val_cones["circle_rolling"]["a"][:, k] = r_raw_va * q_cr
        val_cones["circle_rolling"]["b"][:, k] = r_raw_va * q_cr
        val_cones["ellipse_static"]["a"][:, k] = a_raw_va * q_es
        val_cones["ellipse_static"]["b"][:, k] = b_raw_va * q_es
        val_cones["ellipse_rolling"]["a"][:, k] = a_raw_va * q_er
        val_cones["ellipse_rolling"]["b"][:, k] = b_raw_va * q_er

        L_va = U_va.copy()
        L_va["dist_us_over_r"] = (L_va["tvcn_dist_us_km"].to_numpy(dtype=np.float64) / np.maximum(r_raw_va * q_cs, 20.0)).astype(np.float32)
        L_va["dist_us_over_b"] = (L_va["tvcn_dist_us_km"].to_numpy(dtype=np.float64) / np.maximum(b_raw_va * q_es, 20.0)).astype(np.float32)
        L_va["dist_atl_over_r"] = (L_va["tvcn_dist_atl_km"].to_numpy(dtype=np.float64) / np.maximum(r_raw_va * q_cs, 20.0)).astype(np.float32)
        L_va = L_va[ckpt["lf_cols"]]

        val_prob_lf[:, k] = np.mean(
            [0.5 * f["lr_lf"].predict_proba(L_va)[:, 1] + 0.5 * f["lg_lf"].predict_proba(L_va)[:, 1] for f in ckpt["lf_folds"]],
            axis=0,
        )
        val_prob_us[:, k] = np.mean(
            [0.5 * f["lr_us"].predict_proba(L_va)[:, 1] + 0.5 * f["lg_us"].predict_proba(L_va)[:, 1] for f in ckpt["lf_folds"]],
            axis=0,
        )

    return {
        "val_lat": val_lat,
        "val_lon": val_lon,
        "val_cones": val_cones,
        "val_prob_lf": val_prob_lf,
        "val_prob_us": val_prob_us,
    }


def train_and_predict_phase4c(
    bundle: dict,
    enable_f1: bool = True,
    enable_f2: bool = True,
    enable_f3: bool = True,
    lean_lf_head: bool = False,
    save_dir: str | Path | None = None,
    tag: str = "v3",
) -> dict[str, Any]:
    """Train HurriCast v3 strictly on Train (2008-2016) with 4 chronological folds and predict on Val (2017-2020).

    Also returns complete Train-OOF track, ellipse Winkler, and landfall Brier metrics so model selection
    and pruning happen strictly on Train OOF before evaluating on Validation.
    """
    df_tr = bundle["df_tr"]
    df_va = bundle["df_va"]
    atcf_tr = bundle["atcf_tr"]
    atcf_va = bundle["atcf_va"]
    nhc_r_tr = bundle["nhc_r_tr"]
    nhc_r_va = bundle["nhc_r_va"]

    n_tr, n_va, n_l = len(df_tr), len(df_va), len(LEADS_H)
    yrs_tr = df_tr["year"].to_numpy(dtype=np.int32)
    yrs_va = df_va["year"].to_numpy(dtype=np.int32)

    oof_lat = np.full((n_tr, n_l), np.nan)
    oof_lon = np.full((n_tr, n_l), np.nan)
    val_lat = np.full((n_va, n_l), np.nan)
    val_lon = np.full((n_va, n_l), np.nan)

    cone_keys = ("circle_static", "circle_rolling", "ellipse_static", "ellipse_rolling")
    val_cones = {ck: {"a": np.full((n_va, n_l), np.nan), "b": np.full((n_va, n_l), np.nan)} for ck in cone_keys}
    oof_cones = {
        "circle_static": np.full((n_tr, n_l), np.nan),
        "ellipse_a_static": np.full((n_tr, n_l), np.nan),
        "ellipse_b_static": np.full((n_tr, n_l), np.nan),
    }

    oof_prob_lf = np.full((n_tr, n_l), np.nan)
    oof_prob_us = np.full((n_tr, n_l), np.nan)
    val_prob_lf = np.full((n_va, n_l), np.nan)
    val_prob_us = np.full((n_va, n_l), np.nan)

    meta: dict[str, Any] = {
        "tag": tag,
        "enable_f1": enable_f1,
        "enable_f2": enable_f2,
        "enable_f3": enable_f3,
        "lean_lf_head": lean_lf_head,
        "leads": {},
    }

    save_path = Path(save_dir) if save_dir is not None else None
    if save_path is not None:
        save_path.mkdir(parents=True, exist_ok=True)

    for k, tau in enumerate(LEADS_H):
        X_tr = build_v3_lead_features(bundle, "tr", tau, enable_f1=enable_f1, enable_f2=enable_f2, enable_f3=enable_f3)
        X_va = build_v3_lead_features(bundle, "va", tau, enable_f1=enable_f1, enable_f2=enable_f2, enable_f3=enable_f3)
        M_tr = _build_v3_regime_matrix(X_tr, enable_f1=enable_f1, enable_f2=enable_f2, enable_f3=enable_f3)
        M_va = _build_v3_regime_matrix(X_va, enable_f1=enable_f1, enable_f2=enable_f2, enable_f3=enable_f3)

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
        ea_tr_clip = np.clip(ea_tr, -1200.0, 1200.0)
        ec_tr_clip = np.clip(ec_tr, -1200.0, 1200.0)

        # ---- 1. Chronological 4-fold CV for Track (M2 Regime Consensus + M3 Shallow LGBM) ----
        oof_m2_a = np.zeros(n_tr, dtype=np.float64)
        oof_m2_c = np.zeros(n_tr, dtype=np.float64)
        oof_m3_a = np.zeros(n_tr, dtype=np.float64)
        oof_m3_c = np.zeros(n_tr, dtype=np.float64)
        va_m2_a, va_m2_c, va_m3_a, va_m3_c = [], [], [], []
        saved_track_folds = []

        for f_idx, val_yrs in enumerate(CHRONO_FOLDS):
            is_fva = np.isin(yrs_tr, val_yrs)
            m_fit = valid_tr & (~is_fva)
            m_fva = valid_tr & is_fva

            m2_a = _make_ridge_pipe(alphas=(50.0, 200.0, 1000.0, 5000.0, 20000.0)).fit(M_tr.loc[m_fit], ea_tr_clip[m_fit])
            m2_c = _make_ridge_pipe(alphas=(50.0, 200.0, 1000.0, 5000.0, 20000.0)).fit(M_tr.loc[m_fit], ec_tr_clip[m_fit])
            oof_m2_a[m_fva] = m2_a.predict(M_tr.loc[m_fva])
            oof_m2_c[m_fva] = m2_c.predict(M_tr.loc[m_fva])
            va_m2_a.append(m2_a.predict(M_va))
            va_m2_c.append(m2_c.predict(M_va))

            m3_a = _make_lgbm_reg(seed=100 + tau + f_idx).fit(X_tr.loc[m_fit], ea_tr_clip[m_fit])
            m3_c = _make_lgbm_reg(seed=200 + tau + f_idx).fit(X_tr.loc[m_fit], ec_tr_clip[m_fit])
            oof_m3_a[m_fva] = m3_a.predict(X_tr.loc[m_fva])
            oof_m3_c[m_fva] = m3_c.predict(X_tr.loc[m_fva])
            va_m3_a.append(m3_a.predict(X_va))
            va_m3_c.append(m3_c.predict(X_va))

            saved_track_folds.append({"m2_a": m2_a, "m2_c": m2_c, "m3_a": m3_a, "m3_c": m3_c})

        blend_da_oof = 0.5 * oof_m2_a + 0.5 * oof_m3_a
        blend_dc_oof = 0.5 * oof_m2_c + 0.5 * oof_m3_c
        blend_da_va = 0.5 * np.mean(va_m2_a, axis=0) + 0.5 * np.mean(va_m3_a, axis=0)
        blend_dc_va = 0.5 * np.mean(va_m2_c, axis=0) + 0.5 * np.mean(va_m3_c, axis=0)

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
        oof_lat[:, k] = m4_lat_tr
        oof_lon[:, k] = m4_lon_tr
        val_lat[:, k] = m4_lat_va
        val_lon[:, k] = m4_lon_va

        # ---- 2. Relative Dynamic Cone Scaling (Circle & Oriented Ellipse) ----
        m4_err_tr = haversine_km(m4_lat_tr, m4_lon_tr, t_lat_tr, t_lon_tr)
        m4_ea_tr, m4_ec_tr = _truth_along_cross_error(m4_lat_tr, m4_lon_tr, t_lat_tr, t_lon_tr, ux_tr, uy_tr)
        r_safe_tr = np.maximum(nhc_r_tr[:, k], 30.0)
        r_safe_va = np.maximum(nhc_r_va[:, k], 30.0)

        y_rel_iso = np.log(np.clip(m4_err_tr / r_safe_tr, 0.0, 5.0) + 0.15)
        y_rel_a = np.log(np.clip(np.abs(m4_ea_tr) / r_safe_tr, 0.0, 5.0) + 0.12)
        y_rel_b = np.log(np.clip(np.abs(m4_ec_tr) / r_safe_tr, 0.0, 5.0) + 0.12)

        unc_cols = _build_v3_unc_cols(X_tr, enable_f1=enable_f1, enable_f2=enable_f2, enable_f3=enable_f3)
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

        r_raw_tr = np.clip(np.exp(oof_iso) - 0.15, 0.35, 2.20) * r_safe_tr
        r_raw_va = np.clip(np.exp(np.mean(va_iso_f, axis=0)) - 0.15, 0.35, 2.20) * r_safe_va

        a_rel_tr = np.clip(np.exp(oof_a) - 0.12, 0.25, 2.20)
        b_rel_tr = np.clip(np.exp(oof_b) - 0.12, 0.25, 2.20)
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

        oof_cones["circle_static"][:, k] = r_raw_tr * q_circ_stat
        oof_cones["ellipse_a_static"][:, k] = a_raw_tr * q_ell_stat
        oof_cones["ellipse_b_static"][:, k] = b_raw_tr * q_ell_stat

        # Compute Train OOF ellipse Winkler score for leak-free model selection
        oof_winks = [
            radial_winkler_score_km(float(ea), float(ec), float(a), float(b))[1]
            for ea, ec, a, b in zip(
                m4_ea_tr[valid_tr], m4_ec_tr[valid_tr],
                (a_raw_tr * q_ell_stat)[valid_tr], (b_raw_tr * q_ell_stat)[valid_tr],
            )
        ]
        oof_ell_winkler = float(np.mean(oof_winks))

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

        # ---- 3. Calibrated Landfall Probability ----
        if lean_lf_head:
            all_v3_cols = set(F1_TREND_COLS) | set(F2_SKILL_COLS) | set(F3_DEPTH_TROUGH_COLS)
            base_lf_cols = [c for c in U_tr.columns if c not in all_v3_cols]
            L_tr = U_tr[base_lf_cols].copy()
            L_va = U_va[base_lf_cols].copy()
        else:
            L_tr = U_tr.copy()
            L_va = U_va.copy()
        L_tr["dist_us_over_r"] = (L_tr["tvcn_dist_us_km"].to_numpy(dtype=np.float64) / np.maximum(r_raw_tr * q_circ_stat, 20.0)).astype(np.float32)
        L_va["dist_us_over_r"] = (L_va["tvcn_dist_us_km"].to_numpy(dtype=np.float64) / np.maximum(r_raw_va * q_circ_stat, 20.0)).astype(np.float32)
        L_tr["dist_us_over_b"] = (L_tr["tvcn_dist_us_km"].to_numpy(dtype=np.float64) / np.maximum(b_raw_tr * q_ell_stat, 20.0)).astype(np.float32)
        L_va["dist_us_over_b"] = (L_va["tvcn_dist_us_km"].to_numpy(dtype=np.float64) / np.maximum(b_raw_va * q_ell_stat, 20.0)).astype(np.float32)
        L_tr["dist_atl_over_r"] = (L_tr["tvcn_dist_atl_km"].to_numpy(dtype=np.float64) / np.maximum(r_raw_tr * q_circ_stat, 20.0)).astype(np.float32)
        L_va["dist_atl_over_r"] = (L_va["tvcn_dist_atl_km"].to_numpy(dtype=np.float64) / np.maximum(r_raw_va * q_circ_stat, 20.0)).astype(np.float32)
        if not lean_lf_head:
            if enable_f1:
                for c in ("trend_svt_along_12h_km", "trend_svt_cross_12h_km"):
                    L_tr[c] = X_tr[c]
                    L_va[c] = X_va[c]
            if enable_f2:
                for c in ("skill_cons_along_km", "skill_cons_cross_km"):
                    L_tr[c] = X_tr[c]
                    L_va[c] = X_va[c]

        y_lf_tr = df_tr[f"y_lf_{tau}h"].to_numpy(dtype=np.int32)
        y_us_tr = df_tr[f"y_us_lf_{tau}h"].to_numpy(dtype=np.int32)
        m_lf_all = np.isfinite(tv_lat_tr) & np.isfinite(df_tr[f"y_lf_{tau}h"].to_numpy(dtype=np.float64))

        va_lf_f, va_us_f = [], []
        saved_lf_folds = []
        for f_idx, val_yrs in enumerate(CHRONO_FOLDS):
            is_fva = np.isin(yrs_tr, val_yrs)
            m_fit = m_lf_all & (~is_fva)
            m_fva = m_lf_all & is_fva

            lr_lf = _make_logreg_pipe(C=0.2).fit(L_tr.loc[m_fit], y_lf_tr[m_fit])
            lg_lf = _make_lgbm_clf(seed=600 + tau + f_idx).fit(L_tr.loc[m_fit], y_lf_tr[m_fit])
            oof_prob_lf[m_fva, k] = 0.5 * lr_lf.predict_proba(L_tr.loc[m_fva])[:, 1] + 0.5 * lg_lf.predict_proba(L_tr.loc[m_fva])[:, 1]
            va_lf_f.append(0.5 * lr_lf.predict_proba(L_va)[:, 1] + 0.5 * lg_lf.predict_proba(L_va)[:, 1])

            lr_us = _make_logreg_pipe(C=0.2).fit(L_tr.loc[m_fit], y_us_tr[m_fit])
            lg_us = _make_lgbm_clf(seed=700 + tau + f_idx).fit(L_tr.loc[m_fit], y_us_tr[m_fit])
            oof_prob_us[m_fva, k] = 0.5 * lr_us.predict_proba(L_tr.loc[m_fva])[:, 1] + 0.5 * lg_us.predict_proba(L_tr.loc[m_fva])[:, 1]
            va_us_f.append(0.5 * lr_us.predict_proba(L_va)[:, 1] + 0.5 * lg_us.predict_proba(L_va)[:, 1])
            saved_lf_folds.append({"lr_lf": lr_lf, "lg_lf": lg_lf, "lr_us": lr_us, "lg_us": lg_us})

        val_prob_lf[:, k] = np.mean(va_lf_f, axis=0)
        val_prob_us[:, k] = np.mean(va_us_f, axis=0)

        oof_bs_lf = float(brier_score_loss(y_lf_tr[m_lf_all], np.clip(oof_prob_lf[m_lf_all, k], 1e-6, 1 - 1e-6)))
        oof_bs_us = float(brier_score_loss(y_us_tr[m_lf_all], np.clip(oof_prob_us[m_lf_all, k], 1e-6, 1 - 1e-6)))

        meta["leads"][str(tau)] = {
            "n_features_track": int(X_tr.shape[1]),
            "n_features_regime": int(M_tr.shape[1]),
            "n_features_unc": int(U_tr.shape[1]),
            "n_features_lf": int(L_tr.shape[1]),
            "tvcn_oof_mae_km": round(tvcn_oof_mae, 2),
            "m4_oof_mae_km": round(m4_oof_mae, 2),
            "oof_ell_winkler_km": round(oof_ell_winkler, 2),
            "oof_brier_lf": round(oof_bs_lf, 5),
            "oof_brier_us": round(oof_bs_us, 5),
            "alpha_opt": round(alpha_opt, 2),
            "q_circ_static": round(q_circ_stat, 4),
            "q_circ_rolling": {str(y): round(v, 4) for y, v in q_circ_roll.items()},
            "q_ell_static": round(q_ell_stat, 4),
            "q_ell_rolling": {str(y): round(v, 4) for y, v in q_ell_roll.items()},
        }

        if save_path is not None:
            joblib.dump(
                {
                    "tau": tau,
                    "tag": tag,
                    "enable_f1": enable_f1,
                    "enable_f2": enable_f2,
                    "enable_f3": enable_f3,
                    "lean_lf_head": lean_lf_head,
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
                save_path / f"v3_tau{tau}h.joblib",
            )

    return {
        "meta": meta,
        "oof_lat": oof_lat,
        "oof_lon": oof_lon,
        "val_lat": val_lat,
        "val_lon": val_lon,
        "oof_cones": oof_cones,
        "val_cones": val_cones,
        "oof_prob_lf": oof_prob_lf,
        "oof_prob_us": oof_prob_us,
        "val_prob_lf": val_prob_lf,
        "val_prob_us": val_prob_us,
    }
