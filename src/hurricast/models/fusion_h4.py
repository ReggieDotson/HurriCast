"""Phase 4 Tier H4: Imagery + Operational Consensus Dynamic-Cone & Landfall Fusion.

Trains LightGBM models strictly inside Train (2008-2016 where TVCN is operational) using
3-fold chronological year-blocked CV (2008-2010, 2011-2013, 2014-2016):
  1. Residual track correction (dlat_res, dlon_res) on top of operational consensus (TVCN/AVNI)
  2. Dynamic uncertainty radius predictor log(track_err_km + 5) -> split-conformal 67% calibration
     fit STRICTLY on Train OOF residuals (never on Val 2017-2020!)
  3. Calibrated All-Basin and US Landfall probability classifiers

Also trains a matched control ablation (H4_spread_only) WITHOUT H3 imagery embeddings or synoptic
physics features to isolate the exact marginal contribution of hemisphere satellite + pressure vision.
"""
from __future__ import annotations

import math
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from hurricast.data.geo import haversine_km
from hurricast.models.features import LEADS_H, STORM_STATE_COLS

H4_YEAR_FOLDS = (
    (2008, 2009, 2010),
    (2011, 2012, 2013),
    (2014, 2015, 2016),
)


def build_h4_feature_matrix(
    df: pd.DataFrame,
    atcf_df: pd.DataFrame,
    syn_df: pd.DataFrame,
    h3_preds: dict[str, np.ndarray],
    tau: int,
    include_imagery: bool = True,
) -> pd.DataFrame:
    """Build strictly causal feature matrix for lead tau."""
    k = LEADS_H.index(tau)
    feats: dict[str, np.ndarray] = {}

    # 1. Causal storm state
    for c in STORM_STATE_COLS:
        feats[c] = df[c].to_numpy(dtype=np.float32)

    # 2. Operational consensus & inter-model spread at lead tau (and shorter leads)
    anc_lat = atcf_df[f"CONS_lat_{tau}h"].to_numpy(dtype=np.float64)
    anc_lon = atcf_df[f"CONS_lon_{tau}h"].to_numpy(dtype=np.float64)
    lat0 = df["lat0"].to_numpy(dtype=np.float64)
    lon0 = df["lon0"].to_numpy(dtype=np.float64)

    feats["cons_dlat"] = (anc_lat - lat0).astype(np.float32)
    feats["cons_dlon"] = (anc_lon - lon0).astype(np.float32)
    feats["cons_lat"] = anc_lat.astype(np.float32)
    feats["cons_lon"] = anc_lon.astype(np.float32)
    feats["cons_has_tvcn"] = atcf_df[f"CONS_has_tvcn_{tau}h"].to_numpy(dtype=np.float32)
    feats["spread_avni_cons"] = atcf_df[f"spread_avni_cons_{tau}h"].to_numpy(dtype=np.float32)
    feats["spread_gfso_cons"] = atcf_df[f"spread_gfso_cons_{tau}h"].to_numpy(dtype=np.float32)
    feats["spread_clp5_cons"] = atcf_df[f"spread_clp5_cons_{tau}h"].to_numpy(dtype=np.float32)
    feats["spread_avni_gfso"] = atcf_df[f"spread_avni_gfso_{tau}h"].to_numpy(dtype=np.float32)
    feats["cons_dist_atl"] = atcf_df[f"CONS_dist_atl_{tau}h"].to_numpy(dtype=np.float32)
    feats["cons_dist_us"] = atcf_df[f"CONS_dist_us_{tau}h"].to_numpy(dtype=np.float32)
    feats["nhc_cone_r"] = atcf_df[f"nhc_cone_r_{tau}h"].to_numpy(dtype=np.float32)

    # Also include min projected coastal distance across leads <= tau (for cumulative landfall!)
    min_atl = np.nanmin(
        np.stack([atcf_df[f"CONS_dist_atl_{t}h"].to_numpy(dtype=np.float32) for t in LEADS_H if t <= tau], axis=1),
        axis=1,
    )
    min_us = np.nanmin(
        np.stack([atcf_df[f"CONS_dist_us_{t}h"].to_numpy(dtype=np.float32) for t in LEADS_H if t <= tau], axis=1),
        axis=1,
    )
    feats["cons_min_dist_atl_upto"] = min_atl
    feats["cons_min_dist_us_upto"] = min_us

    # Mean spread across available operational pairs
    sp_stack = np.stack(
        [feats["spread_avni_cons"], feats["spread_gfso_cons"], feats["spread_avni_gfso"]],
        axis=1,
    )
    with np.errstate(all="ignore"):
        feats["spread_ops_mean"] = np.nanmean(sp_stack, axis=1).astype(np.float32)
        feats["spread_ops_max"] = np.nanmax(sp_stack, axis=1).astype(np.float32)

    if include_imagery:
        # 3. H3 Synoptic-Vision predictions & disagreement with operational consensus
        h3_lat = h3_preds["pred_lat"][:, k].astype(np.float64)
        h3_lon = h3_preds["pred_lon"][:, k].astype(np.float64)
        feats["h3_dlat_vs_cons"] = (h3_lat - anc_lat).astype(np.float32)
        feats["h3_dlon_vs_cons"] = (h3_lon - anc_lon).astype(np.float32)
        m = np.isfinite(anc_lat) & np.isfinite(anc_lon) & np.isfinite(h3_lat) & np.isfinite(h3_lon)
        d_h3_cons = np.full(len(df), np.nan, dtype=np.float32)
        if m.any():
            d_h3_cons[m] = haversine_km(h3_lat[m], h3_lon[m], anc_lat[m], anc_lon[m]).astype(np.float32)
        feats["spread_h3_cons"] = d_h3_cons
        feats["h3_raw_radius"] = h3_preds["raw_radius_km"][:, k].astype(np.float32)
        feats["h3_cal_radius"] = h3_preds["cal_radius_km"][:, k].astype(np.float32)
        feats["h3_prob_lf"] = h3_preds["prob_lf"][:, k].astype(np.float32)
        feats["h3_prob_us_lf"] = h3_preds["prob_us_lf"][:, k].astype(np.float32)

        # H3 32-dim learned hemisphere visual embeddings
        emb = h3_preds["embedding"]
        for j in range(emb.shape[1]):
            feats[f"h3_emb_{j:02d}"] = emb[:, j].astype(np.float32)

        # Interpretable synoptic physics features (z500 steering gradient, WV trough, OISST)
        for c in syn_df.columns:
            feats[c] = syn_df[c].to_numpy(dtype=np.float32)

    return pd.DataFrame(feats, index=df.index)


def train_h4_fusion(
    name: str,
    df_train: pd.DataFrame,
    atcf_train: pd.DataFrame,
    syn_train: pd.DataFrame,
    h3_oof: dict[str, np.ndarray],
    df_val: pd.DataFrame,
    atcf_val: pd.DataFrame,
    syn_val: pd.DataFrame,
    h3_val: dict[str, np.ndarray],
    save_dir: str | Path,
    include_imagery: bool = True,
    target_capture: float = 0.68,
    seed: int = 42,
) -> dict:
    """Train H4 (or H4_spread_only) strictly inside Train 2008-2016 and predict on Val 2017-2020."""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    # Restrict training to 2008-2016 (where TVCN operational consensus exists)
    tr_mask = (df_train["year"] >= 2008).to_numpy()
    df_tr = df_train.loc[tr_mask].reset_index(drop=True)
    atcf_tr = atcf_train.loc[tr_mask].reset_index(drop=True)
    syn_tr = syn_train.loc[tr_mask].reset_index(drop=True)
    h3_tr = {k: v[tr_mask] for k, v in h3_oof.items()}

    n_tr = len(df_tr)
    n_va = len(df_val)
    n_leads = len(LEADS_H)

    oof = {
        "pred_lat": np.full((n_tr, n_leads), np.nan, dtype=np.float32),
        "pred_lon": np.full((n_tr, n_leads), np.nan, dtype=np.float32),
        "raw_radius_km": np.full((n_tr, n_leads), np.nan, dtype=np.float32),
        "cal_radius_km": np.full((n_tr, n_leads), np.nan, dtype=np.float32),
        "prob_lf": np.full((n_tr, n_leads), np.nan, dtype=np.float32),
        "prob_us_lf": np.full((n_tr, n_leads), np.nan, dtype=np.float32),
    }
    val_out = {
        "pred_lat": np.full((n_va, n_leads), np.nan, dtype=np.float32),
        "pred_lon": np.full((n_va, n_leads), np.nan, dtype=np.float32),
        "raw_radius_km": np.full((n_va, n_leads), np.nan, dtype=np.float32),
        "cal_radius_km": np.full((n_va, n_leads), np.nan, dtype=np.float32),
        "prob_lf": np.full((n_va, n_leads), np.nan, dtype=np.float32),
        "prob_us_lf": np.full((n_va, n_leads), np.nan, dtype=np.float32),
    }
    q67_map: dict[int, float] = {}
    artifacts: dict[str, list[str]] = {}

    reg_params = dict(
        n_estimators=220,
        learning_rate=0.035,
        num_leaves=15,
        min_child_samples=35,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=6,
        verbose=-1,
    )
    cls_params = dict(
        n_estimators=220,
        learning_rate=0.035,
        num_leaves=15,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=6,
        verbose=-1,
    )

    for k, tau in enumerate(LEADS_H):
        X_tr = build_h4_feature_matrix(df_tr, atcf_tr, syn_tr, h3_tr, tau, include_imagery=include_imagery)
        X_va = build_h4_feature_matrix(df_val, atcf_val, syn_val, h3_val, tau, include_imagery=include_imagery)

        anc_lat_tr = atcf_tr[f"CONS_lat_{tau}h"].to_numpy(dtype=np.float64)
        anc_lon_tr = atcf_tr[f"CONS_lon_{tau}h"].to_numpy(dtype=np.float64)
        anc_lat_va = atcf_val[f"CONS_lat_{tau}h"].to_numpy(dtype=np.float64)
        anc_lon_va = atcf_val[f"CONS_lon_{tau}h"].to_numpy(dtype=np.float64)

        true_lat_tr = df_tr[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        true_lon_tr = df_tr[f"lon_{tau}h"].to_numpy(dtype=np.float64)
        y_lf_tr = df_tr[f"y_lf_{tau}h"].to_numpy(dtype=np.int32)
        y_us_tr = df_tr[f"y_us_lf_{tau}h"].to_numpy(dtype=np.int32)

        valid_track = np.isfinite(anc_lat_tr) & np.isfinite(anc_lon_tr) & np.isfinite(true_lat_tr) & np.isfinite(true_lon_tr)
        valid_va_cons = np.isfinite(anc_lat_va) & np.isfinite(anc_lon_va)

        # Residual targets relative to consensus anchor
        res_lat_tr = true_lat_tr - anc_lat_tr
        res_lon_tr = true_lon_tr - anc_lon_tr

        val_dlat_folds, val_dlon_folds = [], []
        val_logerr_folds = []
        val_lf_folds, val_us_folds = [], []
        fold_models = []

        # Pass 1: 3-fold chronological year-blocked CV for track residual + landfall classifiers
        for f_idx, oof_years in enumerate(H4_YEAR_FOLDS):
            is_oof = df_tr["year"].isin(oof_years).to_numpy()
            tr_trk = (~is_oof) & valid_track
            oof_trk = is_oof & valid_track

            m_lat = lgb.LGBMRegressor(**{**reg_params, "random_state": seed + f_idx})
            m_lon = lgb.LGBMRegressor(**{**reg_params, "random_state": seed + f_idx + 10})
            m_lat.fit(X_tr.loc[tr_trk], res_lat_tr[tr_trk])
            m_lon.fit(X_tr.loc[tr_trk], res_lon_tr[tr_trk])

            # Conservative shrinkage (0.65) on residual correction to prevent overfitting
            oof["pred_lat"][oof_trk, k] = (anc_lat_tr[oof_trk] + 0.65 * m_lat.predict(X_tr.loc[oof_trk])).astype(np.float32)
            oof["pred_lon"][oof_trk, k] = (anc_lon_tr[oof_trk] + 0.65 * m_lon.predict(X_tr.loc[oof_trk])).astype(np.float32)

            val_dlat_folds.append(0.65 * m_lat.predict(X_va))
            val_dlon_folds.append(0.65 * m_lon.predict(X_va))

            # Landfall classifiers (trained on all cycles with consensus or H3)
            m_lf = lgb.LGBMClassifier(**{**cls_params, "random_state": seed + f_idx + 20})
            m_us = lgb.LGBMClassifier(**{**cls_params, "random_state": seed + f_idx + 30})
            m_lf.fit(X_tr.loc[~is_oof], y_lf_tr[~is_oof])
            m_us.fit(X_tr.loc[~is_oof], y_us_tr[~is_oof])

            oof["prob_lf"][is_oof, k] = m_lf.predict_proba(X_tr.loc[is_oof])[:, 1].astype(np.float32)
            oof["prob_us_lf"][is_oof, k] = m_us.predict_proba(X_tr.loc[is_oof])[:, 1].astype(np.float32)

            val_lf_folds.append(m_lf.predict_proba(X_va)[:, 1])
            val_us_folds.append(m_us.predict_proba(X_va)[:, 1])
            fold_models.append({"lat": m_lat, "lon": m_lon, "lf": m_lf, "us": m_us})

        # Pass 2: Dynamic uncertainty radius predictor trained on OOF track errors (strictly inside Train!)
        oof_err_km = np.full(n_tr, np.nan, dtype=np.float64)
        m_err = valid_track & np.isfinite(oof["pred_lat"][:, k])
        oof_err_km[m_err] = haversine_km(
            oof["pred_lat"][m_err, k], oof["pred_lon"][m_err, k], true_lat_tr[m_err], true_lon_tr[m_err]
        )
        log_err_target = np.log(oof_err_km + 10.0)

        for f_idx, oof_years in enumerate(H4_YEAR_FOLDS):
            is_oof = df_tr["year"].isin(oof_years).to_numpy()
            tr_e = (~is_oof) & m_err
            oof_e = is_oof & m_err
            m_rad = lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=180,
                learning_rate=0.035,
                num_leaves=12,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_alpha=1.5,
                reg_lambda=8.0,
                random_state=seed + f_idx + 50,
                n_jobs=6,
                verbose=-1,
            )
            m_rad.fit(X_tr.loc[tr_e], log_err_target[tr_e])
            oof["raw_radius_km"][oof_e, k] = np.maximum(np.exp(m_rad.predict(X_tr.loc[oof_e])) - 10.0, 15.0).astype(np.float32)
            val_logerr_folds.append(m_rad.predict(X_va))
            fold_models[f_idx]["rad"] = m_rad

        # Strictly Train-OOF split-conformal 67% calibration multiplier
        m_cal = m_err & np.isfinite(oof["raw_radius_km"][:, k]) & (oof["raw_radius_km"][:, k] > 1.0)
        ratios = oof_err_km[m_cal] / np.maximum(oof["raw_radius_km"][m_cal, k], 1.0)
        n_c = len(ratios)
        level = min(1.0, math.ceil((n_c + 1) * target_capture) / max(n_c, 1))
        q67 = float(np.quantile(ratios, level))
        q67_map[int(tau)] = q67

        oof["cal_radius_km"][:, k] = (oof["raw_radius_km"][:, k] * q67).astype(np.float32)

        # Ensemble predictions on Validation (2017-2020)
        val_pred_lat = anc_lat_va + np.mean(val_dlat_folds, axis=0)
        val_pred_lon = anc_lon_va + np.mean(val_dlon_folds, axis=0)
        # Fallback to H3 where operational consensus is missing
        if include_imagery:
            val_pred_lat = np.where(valid_va_cons, val_pred_lat, h3_val["pred_lat"][:, k])
            val_pred_lon = np.where(valid_va_cons, val_pred_lon, h3_val["pred_lon"][:, k])

        val_raw_r = np.maximum(np.exp(np.mean(val_logerr_folds, axis=0)) - 10.0, 15.0)
        val_out["pred_lat"][:, k] = val_pred_lat.astype(np.float32)
        val_out["pred_lon"][:, k] = val_pred_lon.astype(np.float32)
        val_out["raw_radius_km"][:, k] = val_raw_r.astype(np.float32)
        val_out["cal_radius_km"][:, k] = (val_raw_r * q67).astype(np.float32)
        val_out["prob_lf"][:, k] = np.mean(val_lf_folds, axis=0).astype(np.float32)
        val_out["prob_us_lf"][:, k] = np.mean(val_us_folds, axis=0).astype(np.float32)

        art_fp = save_path / f"{name}_tau{tau}h.joblib"
        joblib.dump(
            {
                "name": name,
                "tau": tau,
                "include_imagery": include_imagery,
                "feature_names": list(X_tr.columns),
                "conformal_q67": q67,
                "fold_models": fold_models,
            },
            art_fp,
        )
        artifacts[str(tau)] = [str(art_fp)]

        oof_cap = float(np.mean(oof_err_km[m_cal] <= oof["cal_radius_km"][m_cal, k]))
        print(
            f"[{name}] {tau:3d}h: train_oof_err={oof_err_km[m_cal].mean():.1f}km, "
            f"q67={q67:.3f}, oof_cap={oof_cap*100:.1f}%, oof_mean_r={oof['cal_radius_km'][m_cal, k].mean():.1f}km",
            flush=True,
        )

    np.savez_compressed(save_path / f"{name}_oof.npz", **oof)
    np.savez_compressed(save_path / f"{name}_val.npz", **val_out)
    return {
        "name": name,
        "include_imagery": include_imagery,
        "conformal_q67": q67_map,
        "artifacts": artifacts,
        "oof": oof,
        "val": val_out,
    }
