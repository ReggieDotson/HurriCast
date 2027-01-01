"""Phase 6b: Train, Ablate, Freeze, and Evaluate 100% Operationally Causal HurriCast v4-Live.

- Strictly operational inputs: real-time CARQ + live ATCF/GEFS + CARQ-verified F2 + causal
  satellite-only IR/WV (ZERO ERA5, ZERO OISST, ZERO H2/H3 CNN, ZERO HURDAT2 inputs, ZERO OFCL/HCCA).
- Trains strictly on 2008-2016, ablates ATCF+CARQ-only vs +Satellite on 2017-2020 Validation,
  freezes the winner with SHA-256 checksums, and evaluates on 2021-2025 with B = 5,000 storm-block
  bootstrap, exact paired means, 3-way homogeneous OFCL/TVCN/v4-Live tables, equal-storm-weight
  sensitivity, leave-one-season-out stability, geometry ablation, and landfall reliability/coherence.
- Updates manifests/replay_examples_2021_2025.json with operational v4-Live replay cones.
"""
from __future__ import annotations

import json
import math
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd
from shapely.geometry import mapping
from sklearn.metrics import brier_score_loss, roc_auc_score

from hurricast.data.geo import haversine_km
from hurricast.eval.baselines import paired_storm_bootstrap_diff, polygon_area_km2
from hurricast.eval.phase4b_eval import (
    build_cumulative_ellipse_cone,
    build_reference_cone_cache,
    compute_track_heading_unit,
    project_error_onto_heading,
    radial_winkler_score_km,
)
from hurricast.models.features import LEADS_H, point_coast_dist_km
from hurricast.models.v4_live import (
    FROZEN_V4_DIR,
    predict_from_frozen_v4_live,
    train_and_predict_v4_live,
)
from hurricast.models.v4_live_features import load_v4_live_bundle

REPO_ROOT = Path("/workspace/hurricast/repo")
N_BOOT = 5000
TEST_YEARS = [2021, 2022, 2023, 2024, 2025]


def paired_storm_bootstrap_full(
    sids: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = 42,
    equal_storm_weight: bool = False,
) -> dict[str, Any]:
    """Exact paired storm-block bootstrap returning paired means, diff=a-b, 95% CI, two-sided p, n_cycles, n_storms."""
    m = np.isfinite(a) & np.isfinite(b)
    sids = sids[m]
    a = a[m].astype(np.float64)
    b = b[m].astype(np.float64)
    storms = np.unique(sids)
    n_storms = len(storms)
    n_cycles = len(a)
    if n_storms < 2 or n_cycles == 0:
        return {
            "n_cycles": int(n_cycles),
            "n_storms": int(n_storms),
            "mean_a": float("nan"),
            "mean_b": float("nan"),
            "diff": float("nan"),
            "pct_change": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "p_two_sided": float("nan"),
        }

    # Pre-group by storm
    ga = [a[sids == s] for s in storms]
    gb = [b[sids == s] for s in storms]
    if equal_storm_weight:
        sa = np.array([float(np.mean(x)) for x in ga])
        sb = np.array([float(np.mean(x)) for x in gb])
        mean_a = float(np.mean(sa))
        mean_b = float(np.mean(sb))
        diff = mean_a - mean_b
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_storms, size=(n_boot, n_storms))
        diffs = np.mean(sa[idx] - sb[idx], axis=1)
    else:
        mean_a = float(np.mean(a))
        mean_b = float(np.mean(b))
        diff = mean_a - mean_b
        sum_d = np.array([float(np.sum(ga[i] - gb[i])) for i in range(n_storms)])
        cnt = np.array([len(ga[i]) for i in range(n_storms)], dtype=np.float64)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_storms, size=(n_boot, n_storms))
        diffs = np.sum(sum_d[idx], axis=1) / np.sum(cnt[idx], axis=1)

    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    # Two-sided bootstrap p-value (exact percentile inversion)
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    pct = 100.0 * diff / mean_b if abs(mean_b) > 1e-12 else float("nan")
    return {
        "n_cycles": int(n_cycles),
        "n_storms": int(n_storms),
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "diff": round(diff, 4),
        "pct_change": round(pct, 3),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
        "p_two_sided": round(p_two, 5),
    }


def compute_ofcl_baseline_landfall_probs(
    atcf_df: pd.DataFrame,
    nhc_r: np.ndarray,
    coast,
    prefix: str = "OFCL",
) -> tuple[np.ndarray, np.ndarray]:
    """Reproducible OFCL/TVCN circular-cone Gaussian-tail landfall probability comparator.

    For each forecast cycle i and lead index k:
      1. Compute minimum geodesic distance d_min(i, k) from the forecast points j in {0..k}
         to the Atlantic coastline (all-basin) or US coastline (US-only).
      2. Convert NHC 67% circular cone radius R_k to isotropic Gaussian std sigma_k = R_k / sqrt(-2 ln(1 - 0.67))
         = R_k / 1.4891.
      3. Evaluate P_ref(i, k) = exp(-0.5 * (d_min / sigma_k)^2), which equals 1.0 when the
         forecast track crosses land (d_min = 0) and 0.33 at the exact 67% cone boundary (d_min = R_k).
    """
    n, nl = len(atcf_df), len(LEADS_H)
    lats = np.column_stack([atcf_df[f"{prefix}_lat_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
    lons = np.column_stack([atcf_df[f"{prefix}_lon_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
    p_all = np.full((n, nl), np.nan, dtype=np.float64)
    p_us = np.full((n, nl), np.nan, dtype=np.float64)
    sigma_scale = math.sqrt(-2.0 * math.log(1.0 - 0.67))  # 1.4891

    for i in range(n):
        min_da = float("inf")
        min_du = float("inf")
        for k in range(nl):
            la, lo = lats[i, k], lons[i, k]
            if np.isfinite(la) and np.isfinite(lo) and nhc_r[i, k] > 0:
                da = point_coast_dist_km(coast, float(la), float(lo), us_only=False)
                du = point_coast_dist_km(coast, float(la), float(lo), us_only=True)
                if da < min_da:
                    min_da = da
                if du < min_du:
                    min_du = du
                sig = max(float(nhc_r[i, k]) / sigma_scale, 20.0)
                p_all[i, k] = math.exp(-0.5 * (min_da / sig) ** 2)
                p_us[i, k] = math.exp(-0.5 * (min_du / sig) ** 2)
    return p_all, p_us


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    """Expected Calibration Error + bin-level reliability summary."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (y_prob >= lo) & (y_prob < hi if b < n_bins - 1 else y_prob <= hi)
        cnt = int(m.sum())
        if cnt > 0:
            mp = float(np.mean(y_prob[m]))
            mo = float(np.mean(y_true[m]))
            ece += (cnt / n) * abs(mp - mo)
            bins.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": cnt, "mean_pred": round(mp, 4), "obs_rate": round(mo, 4)})
    return float(ece), bins


def evaluate_split_comprehensive(
    name: str,
    df: pd.DataFrame,
    atcf: pd.DataFrame,
    nhc_r: np.ndarray,
    pred_lat: np.ndarray,
    pred_lon: np.ndarray,
    a_ell: np.ndarray,
    b_ell: np.ndarray,
    a_circ: np.ndarray,
    prob_lf: np.ndarray,
    prob_us: np.ndarray,
    coast,
    ofcl_cone_cache: dict[int, pd.DataFrame],
    ofcl_p_all: np.ndarray,
    ofcl_p_us: np.ndarray,
    n_boot: int = N_BOOT,
    compute_loso: bool = False,
) -> dict[str, Any]:
    """Full peer-review evaluation with exact paired means, 3-way homogeneous table, equal-storm weight, LOSO, geometry ablation & reliability."""
    sids = df["storm_id"].to_numpy()
    yrs = df["year"].to_numpy(dtype=np.int32)
    lat0_carq = df["carq_lat0"].to_numpy(dtype=np.float64)
    lon0_carq = df["carq_lon0"].to_numpy(dtype=np.float64)
    # Recurving storm mask: operational CARQ heading turning NE (ux > 0.2, uy > 0.2) or lat0 >= 25N with eastward motion
    rec_mask = (df["carq_lat0"].to_numpy() >= 25.0) & (df["carq_vx_6h_kmh"].to_numpy() > 5.0) & (df["carq_vy_6h_kmh"].to_numpy() > 5.0)

    out: dict[str, Any] = {
        "model": name,
        "n_cycles_total": int(len(df)),
        "n_storms_total": int(df["storm_id"].nunique()),
        "bootstrap_B": int(n_boot),
        "track_vs_ofcl": {},
        "track_vs_tvcn": {},
        "track_3way_homogeneous": {},
        "track_equal_storm_weight_vs_ofcl": {},
        "cone_ellipse_vs_ofcl": {},
        "cone_circle_vs_ofcl": {},
        "cone_ellipse_vs_circle": {},
        "landfall_all_vs_ofcl": {},
        "landfall_us_vs_ofcl": {},
        "coherence_audit": {},
    }
    if compute_loso:
        out["leave_one_season_out_vs_ofcl"] = {}

    for k, tau in enumerate(LEADS_H):
        t_lat = df[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon = df[f"lon_{tau}h"].to_numpy(dtype=np.float64)
        p_lat = pred_lat[:, k]
        p_lon = pred_lon[:, k]
        o_lat = atcf[f"OFCL_lat_{tau}h"].to_numpy(dtype=np.float64)
        o_lon = atcf[f"OFCL_lon_{tau}h"].to_numpy(dtype=np.float64)
        tv_lat = atcf[f"TVCN_lat_{tau}h"].to_numpy(dtype=np.float64)
        tv_lon = atcf[f"TVCN_lon_{tau}h"].to_numpy(dtype=np.float64)

        m_p = np.isfinite(t_lat) & np.isfinite(t_lon) & np.isfinite(p_lat) & np.isfinite(p_lon)
        m_o = m_p & np.isfinite(o_lat) & np.isfinite(o_lon)
        m_tv = m_p & np.isfinite(tv_lat) & np.isfinite(tv_lon)
        m_3 = m_o & np.isfinite(tv_lat) & np.isfinite(tv_lon)

        err_p = np.full(len(df), np.nan)
        err_o = np.full(len(df), np.nan)
        err_tv = np.full(len(df), np.nan)
        if m_p.any():
            err_p[m_p] = haversine_km(p_lat[m_p], p_lon[m_p], t_lat[m_p], t_lon[m_p])
        if m_o.any():
            err_o[m_o] = haversine_km(o_lat[m_o], o_lon[m_o], t_lat[m_o], t_lon[m_o])
        if m_tv.any():
            err_tv[m_tv] = haversine_km(tv_lat[m_tv], tv_lon[m_tv], t_lat[m_tv], t_lon[m_tv])

        out["track_vs_ofcl"][str(tau)] = paired_storm_bootstrap_full(sids[m_o], err_p[m_o], err_o[m_o], n_boot=n_boot, seed=100 + tau)
        out["track_vs_tvcn"][str(tau)] = paired_storm_bootstrap_full(sids[m_tv], err_p[m_tv], err_tv[m_tv], n_boot=n_boot, seed=200 + tau)
        out["track_equal_storm_weight_vs_ofcl"][str(tau)] = paired_storm_bootstrap_full(
            sids[m_o], err_p[m_o], err_o[m_o], n_boot=n_boot, seed=300 + tau, equal_storm_weight=True
        )

        # Three-way homogeneous OFCL / TVCN / Model
        out["track_3way_homogeneous"][str(tau)] = {
            "n_cycles": int(m_3.sum()),
            "n_storms": int(len(np.unique(sids[m_3]))),
            "ofcl_mae_km": round(float(np.mean(err_o[m_3])), 4) if m_3.any() else float("nan"),
            "tvcn_mae_km": round(float(np.mean(err_tv[m_3])), 4) if m_3.any() else float("nan"),
            "model_mae_km": round(float(np.mean(err_p[m_3])), 4) if m_3.any() else float("nan"),
            "diff_vs_ofcl": paired_storm_bootstrap_full(sids[m_3], err_p[m_3], err_o[m_3], n_boot=n_boot, seed=400 + tau),
            "diff_vs_tvcn": paired_storm_bootstrap_full(sids[m_3], err_p[m_3], err_tv[m_3], n_boot=n_boot, seed=500 + tau),
        }

        # Cone metrics (Ellipse & Circle paired against OFCL cone cache)
        oc = ofcl_cone_cache[tau].set_index("row_idx")
        m_cone = m_o & np.isfinite(a_ell[:, k]) & np.isfinite(b_ell[:, k]) & np.isfinite(a_circ[:, k])
        idxs = [int(i) for i in np.where(m_cone)[0] if int(i) in oc.index]

        ell_cap, ell_wink, ell_us, ell_atl = [], [], [], []
        cir_cap, cir_wink, cir_us = [], [], []
        o_cap, o_wink, o_us, o_atl = [], [], [], []
        c_sids, c_rec, c_yrs = [], [], []

        for idx in idxs:
            ux, uy = compute_track_heading_unit(float(lat0_carq[idx]), float(lon0_carq[idx]), pred_lat[idx], pred_lon[idx], k)
            ea, ec = project_error_onto_heading(float(p_lat[idx]), float(p_lon[idx]), float(t_lat[idx]), float(t_lon[idx]), ux, uy)
            cap_e, wink_e = radial_winkler_score_km(ea, ec, float(a_ell[idx, k]), float(b_ell[idx, k]))
            cap_c, wink_c = radial_winkler_score_km(ea, ec, float(a_circ[idx, k]), float(a_circ[idx, k]))

            poly_e = build_cumulative_ellipse_cone(
                float(lat0_carq[idx]), float(lon0_carq[idx]), pred_lat[idx], pred_lon[idx], a_ell[idx], b_ell[idx], k
            )
            poly_c = build_cumulative_ellipse_cone(
                float(lat0_carq[idx]), float(lon0_carq[idx]), pred_lat[idx], pred_lon[idx], a_circ[idx], a_circ[idx], k
            )
            us_e = float(coast.corridor_coast_span_km(poly_e, us_only=True))
            atl_e = float(coast.corridor_coast_span_km(poly_e, us_only=False))
            us_c = float(coast.corridor_coast_span_km(poly_c, us_only=True))

            orow = oc.loc[idx]
            ell_cap.append(cap_e); ell_wink.append(wink_e); ell_us.append(us_e); ell_atl.append(atl_e)
            cir_cap.append(cap_c); cir_wink.append(wink_c); cir_us.append(us_c)
            o_cap.append(float(orow["captured"])); o_wink.append(float(orow["winkler_km"]))
            o_us.append(float(orow["us_span_km"])); o_atl.append(float(orow["atl_span_km"]))
            c_sids.append(sids[idx]); c_rec.append(bool(rec_mask[idx])); c_yrs.append(int(yrs[idx]))

        c_sids = np.array(c_sids)
        c_rec = np.array(c_rec, dtype=bool)
        c_yrs = np.array(c_yrs, dtype=np.int32)
        ell_cap, ell_wink, ell_us = np.array(ell_cap), np.array(ell_wink), np.array(ell_us)
        cir_cap, cir_wink, cir_us = np.array(cir_cap), np.array(cir_wink), np.array(cir_us)
        o_cap, o_wink, o_us = np.array(o_cap), np.array(o_wink), np.array(o_us)

        # US-threatening subset (where either cone touches US coast)
        m_us_span = (o_us > 0.0) | (ell_us > 0.0)
        out["cone_ellipse_vs_ofcl"][str(tau)] = {
            "n_cycles": int(len(idxs)),
            "n_storms": int(len(np.unique(c_sids))),
            "capture_model": round(float(np.mean(ell_cap)), 4),
            "capture_ofcl": round(float(np.mean(o_cap)), 4),
            "winkler": paired_storm_bootstrap_full(c_sids, ell_wink, o_wink, n_boot=n_boot, seed=600 + tau),
            "us_span_all": paired_storm_bootstrap_full(c_sids, ell_us, o_us, n_boot=n_boot, seed=700 + tau),
            "us_span_touching": paired_storm_bootstrap_full(c_sids[m_us_span], ell_us[m_us_span], o_us[m_us_span], n_boot=n_boot, seed=750 + tau) if m_us_span.sum() >= 10 else {},
            "recurving_capture": {
                "n_cycles": int(c_rec.sum()),
                "n_storms": int(len(np.unique(c_sids[c_rec]))) if c_rec.any() else 0,
                "model": round(float(np.mean(ell_cap[c_rec])), 4) if c_rec.any() else float("nan"),
                "ofcl": round(float(np.mean(o_cap[c_rec])), 4) if c_rec.any() else float("nan"),
            },
        }
        out["cone_circle_vs_ofcl"][str(tau)] = {
            "n_cycles": int(len(idxs)),
            "n_storms": int(len(np.unique(c_sids))),
            "capture_model": round(float(np.mean(cir_cap)), 4),
            "capture_ofcl": round(float(np.mean(o_cap)), 4),
            "winkler": paired_storm_bootstrap_full(c_sids, cir_wink, o_wink, n_boot=n_boot, seed=800 + tau),
            "us_span_all": paired_storm_bootstrap_full(c_sids, cir_us, o_us, n_boot=n_boot, seed=850 + tau),
        }
        out["cone_ellipse_vs_circle"][str(tau)] = {
            "winkler": paired_storm_bootstrap_full(c_sids, ell_wink, cir_wink, n_boot=n_boot, seed=900 + tau),
            "us_span_all": paired_storm_bootstrap_full(c_sids, ell_us, cir_us, n_boot=n_boot, seed=950 + tau),
        }

        # Leave-one-season-out (LOSO) stability for Track MAE and Ellipse Winkler
        if compute_loso:
            loso_tau = {}
            for drop_y in TEST_YEARS:
                mo_y = m_o & (yrs != drop_y)
                mc_y = c_yrs != drop_y
                loso_tau[f"drop_{drop_y}"] = {
                    "track_diff_km": round(float(np.mean(err_p[mo_y] - err_o[mo_y])), 3) if mo_y.any() else float("nan"),
                    "winkler_diff_km": round(float(np.mean(ell_wink[mc_y] - o_wink[mc_y])), 3) if mc_y.any() else float("nan"),
                }
            out["leave_one_season_out_vs_ofcl"][str(tau)] = loso_tau

        # Landfall probability verification (paired against OFCL circular-cone comparator)
        for key, y_col, pm, po in [
            ("landfall_all_vs_ofcl", f"y_lf_{tau}h", prob_lf[:, k], ofcl_p_all[:, k]),
            ("landfall_us_vs_ofcl", f"y_us_lf_{tau}h", prob_us[:, k], ofcl_p_us[:, k]),
        ]:
            y = df[y_col].to_numpy(dtype=np.float64)
            ml = np.isfinite(y) & np.isfinite(pm) & np.isfinite(po)
            ym, pmm, pom = y[ml], pm[ml], po[ml]
            bs_m = (pmm - ym) ** 2
            bs_o = (pom - ym) ** 2
            ece_m, bins_m = compute_ece(ym, pmm)
            ece_o, _ = compute_ece(ym, pom)
            auc_m = float(roc_auc_score(ym, pmm)) if len(np.unique(ym)) == 2 else float("nan")
            auc_o = float(roc_auc_score(ym, pom)) if len(np.unique(ym)) == 2 else float("nan")
            out[key][str(tau)] = {
                "n_cycles": int(ml.sum()),
                "n_storms": int(len(np.unique(sids[ml]))),
                "pos_rate": round(float(np.mean(ym)), 4),
                "brier": paired_storm_bootstrap_full(sids[ml], bs_m, bs_o, n_boot=n_boot, seed=1000 + tau),
                "auc_model": round(auc_m, 4),
                "auc_ofcl": round(auc_o, 4),
                "ece_model": round(ece_m, 4),
                "ece_ofcl": round(ece_o, 4),
                "reliability_bins": bins_m,
            }

    # Physical coherence audit
    mono_all = 0
    mono_us = 0
    us_le_all = 0
    tot_pairs = 0
    for k in range(1, len(LEADS_H)):
        m1 = np.isfinite(prob_lf[:, k - 1]) & np.isfinite(prob_lf[:, k])
        mono_all += int(np.sum(prob_lf[m1, k] + 1e-9 >= prob_lf[m1, k - 1]))
        m2 = np.isfinite(prob_us[:, k - 1]) & np.isfinite(prob_us[:, k])
        mono_us += int(np.sum(prob_us[m2, k] + 1e-9 >= prob_us[m2, k - 1]))
        tot_pairs += int(m1.sum())
    m_both = np.isfinite(prob_lf) & np.isfinite(prob_us)
    us_le_all = int(np.sum(prob_us[m_both] <= prob_lf[m_both] + 1e-9))
    out["coherence_audit"] = {
        "monotonic_any_lf_rate": round(mono_all / max(tot_pairs, 1), 6),
        "monotonic_us_lf_rate": round(mono_us / max(tot_pairs, 1), 6),
        "us_le_any_rate": round(us_le_all / max(int(m_both.sum()), 1), 6),
    }
    return out


def build_operational_replays(
    df_te: pd.DataFrame,
    atcf_te: pd.DataFrame,
    nhc_r_te: np.ndarray,
    pred_te: dict[str, Any],
) -> dict[str, Any]:
    """Generate operational v4-Live replay polygons for 4 major 2021-2025 US landfalling hurricanes."""
    targets = [
        ("AL092022", "2022-09-26 18:00:00+00:00", "al092022_20220926_18z", "HISTORICAL REPLAY — Hurricane Ian (2022) — 48h pre-landfall SW Florida"),
        ("AL092024", "2024-09-25 00:00:00+00:00", "al092024_20240925_00z", "HISTORICAL REPLAY — Hurricane Helene (2024) — 48h pre-landfall Big Bend FL"),
        ("AL142024", "2024-10-08 00:00:00+00:00", "al142024_20241008_00z", "HISTORICAL REPLAY — Hurricane Milton (2024) — 48h pre-landfall Tampa/Sarasota FL"),
        ("AL092021", "2021-08-27 18:00:00+00:00", "al092021_20210827_18z", "HISTORICAL REPLAY — Hurricane Ida (2021) — 48h pre-landfall SE Louisiana"),
    ]
    replays = []
    for sid, ts_str, rid, banner in targets:
        ts = pd.Timestamp(ts_str)
        m = (df_te["storm_id"] == sid) & (df_te["t0_utc"] == ts)
        if not m.any():
            continue
        idx = int(np.where(m)[0][0])
        row = df_te.iloc[idx]
        lat0, lon0 = float(row["carq_lat0"]), float(row["carq_lon0"])

        p_lats = pred_te["pred_lat"][idx]
        p_lons = pred_te["pred_lon"][idx]
        a_arr = pred_te["cones"]["ellipse_static"]["a"][idx]
        b_arr = pred_te["cones"]["ellipse_static"]["b"][idx]
        o_lats = np.array([atcf_te.iloc[idx][f"OFCL_lat_{t}h"] for t in LEADS_H], dtype=np.float64)
        o_lons = np.array([atcf_te.iloc[idx][f"OFCL_lon_{t}h"] for t in LEADS_H], dtype=np.float64)
        o_rads = nhc_r_te[idx]

        # Find max valid lead
        k_max = max([k for k in range(len(LEADS_H)) if np.isfinite(p_lats[k]) and np.isfinite(a_arr[k])], default=0)
        k_max_o = max([k for k in range(len(LEADS_H)) if np.isfinite(o_lats[k]) and o_rads[k] > 0], default=0)

        hc_poly = build_cumulative_ellipse_cone(lat0, lon0, p_lats, p_lons, a_arr, b_arr, k_max)
        ofcl_poly = build_cumulative_ellipse_cone(lat0, lon0, o_lats, o_lons, o_rads, o_rads, k_max_o)

        hc_track = [{"tau_h": 0, "lat": round(lat0, 3), "lon": round(lon0, 3)}]
        ofcl_track = [{"tau_h": 0, "lat": round(lat0, 3), "lon": round(lon0, 3)}]
        actual_track = [{"tau_h": 0, "lat": round(float(row["lat0"]), 3), "lon": round(float(row["lon0"]), 3)}]

        for k, tau in enumerate(LEADS_H):
            if np.isfinite(p_lats[k]):
                ux, uy = compute_track_heading_unit(lat0, lon0, p_lats, p_lons, k)
                hdg = (math.degrees(math.atan2(ux, uy)) + 360.0) % 360.0
                hc_track.append({
                    "tau_h": int(tau),
                    "lat": round(float(p_lats[k]), 3),
                    "lon": round(float(p_lons[k]), 3),
                    "a_along_km": round(float(a_arr[k]), 1),
                    "b_cross_km": round(float(b_arr[k]), 1),
                    "heading_deg": round(hdg, 1),
                    "prob_us_lf": round(float(pred_te["prob_us"][idx, k]), 3),
                    "prob_all_lf": round(float(pred_te["prob_lf"][idx, k]), 3),
                })
            if np.isfinite(o_lats[k]):
                ofcl_track.append({
                    "tau_h": int(tau),
                    "lat": round(float(o_lats[k]), 3),
                    "lon": round(float(o_lons[k]), 3),
                    "radius_km": round(float(o_rads[k]), 1),
                })
            if np.isfinite(row[f"lat_{tau}h"]):
                actual_track.append({
                    "tau_h": int(tau),
                    "lat": round(float(row[f"lat_{tau}h"]), 3),
                    "lon": round(float(row[f"lon_{tau}h"]), 3),
                })

        replays.append({
            "id": rid,
            "is_historical_replay": True,
            "banner_label": banner,
            "storm_id": sid,
            "name": str(row["name"]).title(),
            "year": int(row["year"]),
            "t0_utc": ts.strftime("%Y-%m-%dT%H:%MZ"),
            "initial_state_source": "CARQ (real-time ATCF)",
            "wind0_kt": float(row["carq_wind0_kt"]),
            "pres0_mb": float(row["carq_mslp0_mb"]),
            "max_lead_h": int(LEADS_H[k_max]),
            "hurricast_model": "HurriCast_v4_Live",
            "hurricast_track": hc_track,
            "hurricast_cone_geojson": mapping(hc_poly),
            "ofcl_track": ofcl_track,
            "ofcl_cone_geojson": mapping(ofcl_poly),
            "actual_track_hurdat2": actual_track,
        })

    return {
        "schema_version": "2.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "Operationally causal HurriCast v4-Live (CARQ + live ATCF/GEFS + causal satellite, ZERO ERA5, ZERO HURDAT2 inputs) historical replay cycles from 2021-2025 for off-season /hurricast/live demonstration. Experimental research viewer only — always consult official NHC advisories at hurricanes.gov.",
        "winner_model": "HurriCast_v4_Live",
        "replays": replays,
    }


def main() -> None:
    t0 = time.time()
    print("=== Loading 100% Operationally Causal v4-Live Bundle (CARQ + ATCF + GEFS + Satellite-only) ===")
    bundle = load_v4_live_bundle(include_test=True)
    for sk, label in [("tr", "Train 2008-2016"), ("va", "Val 2017-2020"), ("te", "Test 2021-2025")]:
        d = bundle[f"df_{sk}"]
        print(f"  {label}: {len(d)} cycles, {d['storm_id'].nunique()} storms")

    # Reference cone caches for Validation & Test (built from CARQ lat0/lon0 + OFCL tracks + causal NHC radii)
    def _make_ref_cache(sk: str):
        df_s = bundle[f"df_{sk}"].copy()
        # Use CARQ initial position for operational cone polygon anchor
        df_s["lat0"] = df_s["carq_lat0"]
        df_s["lon0"] = df_s["carq_lon0"]
        atcf_s = bundle[f"atcf_{sk}"]
        ref_lats = np.column_stack([atcf_s[f"OFCL_lat_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
        ref_lons = np.column_stack([atcf_s[f"OFCL_lon_{t}h"].to_numpy(dtype=np.float64) for t in LEADS_H])
        return build_reference_cone_cache(df_s, ref_lats, ref_lons, bundle[f"nhc_r_{sk}"], bundle["coast"])

    print("=== Building OFCL Reference Cone Caches & Landfall Comparators ===")
    ofcl_cache_va = _make_ref_cache("va")
    ofcl_cache_te = _make_ref_cache("te")
    ofcl_p_all_va, ofcl_p_us_va = compute_ofcl_baseline_landfall_probs(bundle["atcf_va"], bundle["nhc_r_va"], bundle["coast"], "OFCL")
    ofcl_p_all_te, ofcl_p_us_te = compute_ofcl_baseline_landfall_probs(bundle["atcf_te"], bundle["nhc_r_te"], bundle["coast"], "OFCL")

    # ---- Step 1: Validation Ablation (ATCF+CARQ-only vs +Satellite) ----
    print("=== Training v4_Live_ATCF_CARQ_Only (no satellite) on 2008-2016 ===")
    res_nosat = train_and_predict_v4_live(bundle, include_satellite=False, save_dir=None)
    eval_va_nosat = evaluate_split_comprehensive(
        "v4_Live_ATCF_CARQ_Only", bundle["df_va"], bundle["atcf_va"], bundle["nhc_r_va"],
        res_nosat["val_lat"], res_nosat["val_lon"],
        res_nosat["val_cones"]["ellipse_static"]["a"], res_nosat["val_cones"]["ellipse_static"]["b"],
        res_nosat["val_cones"]["circle_static"]["a"],
        res_nosat["val_prob_lf"], res_nosat["val_prob_us"],
        bundle["coast"], ofcl_cache_va, ofcl_p_all_va, ofcl_p_us_va, n_boot=2000,
    )

    print("=== Training v4_Live_Full (+ causal satellite IR/WV) on 2008-2016 ===")
    res_sat = train_and_predict_v4_live(bundle, include_satellite=True, save_dir=None)
    eval_va_sat = evaluate_split_comprehensive(
        "v4_Live_Full", bundle["df_va"], bundle["atcf_va"], bundle["nhc_r_va"],
        res_sat["val_lat"], res_sat["val_lon"],
        res_sat["val_cones"]["ellipse_static"]["a"], res_sat["val_cones"]["ellipse_static"]["b"],
        res_sat["val_cones"]["circle_static"]["a"],
        res_sat["val_prob_lf"], res_sat["val_prob_us"],
        bundle["coast"], ofcl_cache_va, ofcl_p_all_va, ofcl_p_us_va, n_boot=2000,
    )

    # Compare on Validation (2017-2020): equal-lead mean Track MAE and Ellipse Radial Winkler
    mae_nosat = float(np.mean([eval_va_nosat["track_vs_ofcl"][str(t)]["mean_a"] for t in LEADS_H]))
    mae_sat = float(np.mean([eval_va_sat["track_vs_ofcl"][str(t)]["mean_a"] for t in LEADS_H]))
    wink_nosat = float(np.mean([eval_va_nosat["cone_ellipse_vs_ofcl"][str(t)]["winkler"]["mean_a"] for t in LEADS_H]))
    wink_sat = float(np.mean([eval_va_sat["cone_ellipse_vs_ofcl"][str(t)]["winkler"]["mean_a"] for t in LEADS_H]))
    print(f"Validation 2017-2020 Ablation:")
    print(f"  v4_Live_ATCF_CARQ_Only: mean MAE={mae_nosat:.2f} km, mean Ellipse Winkler={wink_nosat:.2f} km")
    print(f"  v4_Live_Full (+Sat):    mean MAE={mae_sat:.2f} km, mean Ellipse Winkler={wink_sat:.2f} km")

    # Select winner on Validation (prefer Full if better Winkler or MAE, otherwise cleaner ATCF+CARQ-only)
    winner_inc_sat = (wink_sat < wink_nosat - 0.5) or (mae_sat < mae_nosat - 0.3)
    winner_label = "v4_Live_Full" if winner_inc_sat else "v4_Live_ATCF_CARQ_Only"
    print(f"=== Validation Winner: {winner_label} (include_satellite={winner_inc_sat}) — Freezing Checkpoints ===")

    train_and_predict_v4_live(
        bundle,
        include_satellite=winner_inc_sat,
        save_dir=FROZEN_V4_DIR,
        manifest_path=REPO_ROOT / "manifests" / "frozen_model_v4_live.json",
    )

    # ---- Step 2: Zero-Retraining Evaluation on 2021-2025 with B = 5,000 ----
    print("=== Evaluating Frozen v4-Live on 2021-2025 (B = 5,000 storm-block bootstrap) ===")
    pred_te = predict_from_frozen_v4_live(bundle, "te", frozen_dir=FROZEN_V4_DIR)
    eval_te = evaluate_split_comprehensive(
        winner_label, bundle["df_te"], bundle["atcf_te"], bundle["nhc_r_te"],
        pred_te["pred_lat"], pred_te["pred_lon"],
        pred_te["cones"]["ellipse_static"]["a"], pred_te["cones"]["ellipse_static"]["b"],
        pred_te["cones"]["circle_static"]["a"],
        pred_te["prob_lf"], pred_te["prob_us"],
        bundle["coast"], ofcl_cache_te, ofcl_p_all_te, ofcl_p_us_te,
        n_boot=N_BOOT, compute_loso=True,
    )

    # Print headline table
    print("\n=== HEADLINE 2021-2025 OPERATIONAL v4-Live vs NHC OFCL (B=5,000) ===")
    for tau in LEADS_H:
        t = eval_te["track_vs_ofcl"][str(tau)]
        tv = eval_te["track_vs_tvcn"][str(tau)]
        c = eval_te["cone_ellipse_vs_ofcl"][str(tau)]
        w = c["winkler"]
        us = c["us_span_all"]
        l_us = eval_te["landfall_us_vs_ofcl"][str(tau)]["brier"]
        print(
            f"  {tau:3d}h (n={t['n_cycles']}, S={t['n_storms']}): "
            f"MAE {t['mean_a']:.2f} vs OFCL {t['mean_b']:.2f} (d={t['diff']:+.2f} km, {t['pct_change']:+.1f}%, p={t['p_two_sided']:.4f}) | "
            f"vs TVCN d={tv['diff']:+.2f} km (p={tv['p_two_sided']:.4f}) | "
            f"Cap {100*c['capture_model']:.1f}% vs {100*c['capture_ofcl']:.1f}% | "
            f"Wink d={w['diff']:+.2f} km ({w['pct_change']:+.1f}%, p={w['p_two_sided']:.4f}) | "
            f"US-Span {us['pct_change']:+.1f}% | RecCap {100*c['recurving_capture']['model']:.1f}% vs {100*c['recurving_capture']['ofcl']:.1f}% | "
            f"US-LF Brier {l_us['pct_change']:+.1f}%"
        )

    # Save full results JSON
    results = {
        "phase": "phase6b_v4_live_operational",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "winner_variant": winner_label,
        "include_satellite": winner_inc_sat,
        "bootstrap_B": N_BOOT,
        "operational_contract": {
            "uses_era5": False,
            "uses_oisst": False,
            "uses_h2_h3_cnn": False,
            "uses_hurdat2_inputs": False,
            "uses_ofcl_inputs": False,
            "uses_hcca_inputs": False,
            "initial_state_source": "CARQ",
            "f2_verification_truth": "CARQ",
        },
        "validation_2017_2020_ablation": {
            "v4_Live_ATCF_CARQ_Only": eval_va_nosat,
            "v4_Live_Full": eval_va_sat,
            "selection_summary": {
                "nosat_mean_mae_km": round(mae_nosat, 3),
                "sat_mean_mae_km": round(mae_sat, 3),
                "nosat_mean_winkler_km": round(wink_nosat, 3),
                "sat_mean_winkler_km": round(wink_sat, 3),
                "selected": winner_label,
            },
        },
        "test_2021_2025_v4_live": eval_te,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = REPO_ROOT / "manifests" / "phase6_v4_live_results.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_json} ({out_json.stat().st_size / 1024:.1f} KB)")

    # Save updated operational replays
    replays = build_operational_replays(bundle["df_te"], bundle["atcf_te"], bundle["nhc_r_te"], pred_te)
    replay_path = REPO_ROOT / "manifests" / "replay_examples_2021_2025.json"
    replay_path.write_text(json.dumps(replays, indent=2))
    print(f"Saved {replay_path} ({len(replays['replays'])} operational v4-Live replays)")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
