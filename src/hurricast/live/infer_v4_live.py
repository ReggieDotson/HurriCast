"""Operational 6-hourly live inference engine for HurriCast v4-Live.

Strictly operational: ingests ONLY live 6-hourly ATCF A-deck text (CARQ + early/interpolated
dynamical guidance + GEFS members). ZERO ERA5, ZERO OISST, ZERO HURDAT2, ZERO OFCL/HCCA inputs.

Implements hard input-availability and validity guards (Astra P2.4/P2.6):
  - Verifies SHA-256 checksums of all frozen v4-Live checkpoints on load.
  - Suppresses forecast output with a structured reason if CARQ is absent/invalid,
    storm coordinates are out of Atlantic bounds, or anchor dynamical guidance is missing.
  - Emits JSON matching the vectorworx.io/hurricast/live API schema with explicit
    experimental research-beta labeling and official NHC advisory links.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from shapely.geometry import mapping

from hurricast.data.atcf import parse_atcf_latlon
from hurricast.data.atcf_extended import EXTENDED_TECHS, GEFS_MEMBERS, TARGET_TAUS
from hurricast.data.carq import parse_carq_lines
from hurricast.data.geo import haversine_km
from hurricast.eval.phase4b_eval import (
    build_cumulative_ellipse_cone,
    compute_track_heading_unit,
)
from hurricast.models.features import LEADS_H, default_coast_geometry
from hurricast.models.phase4b_lean import _along_cross_to_latlon
from hurricast.models.v4_live import (
    FROZEN_V4_DIR,
    _build_landfall_features,
    enforce_monotonic_probs,
)
from hurricast.models.v4_live_features import (
    DYN_MODELS,
    assert_operational_feature_names,
    build_v4_lead_features,
    compute_carq_storm_state,
    compute_carq_verified_f2_features,
    join_operational_atcf_and_gefs,
)

DEFAULT_MANIFEST_PATH = Path("/workspace/hurricast/repo/manifests/frozen_model_v4_live.json")
# Default trailing-5-year (2021-2025) operational NHC 67% cone radii in km (used when year > 2025)
DEFAULT_NHC_CONE_RADII_KM = {24: 66.7, 48: 114.8, 72: 177.8, 96: 259.3, 120: 363.0}

EXPERIMENTAL_DISCLAIMER = (
    "EXPERIMENTAL RESEARCH BETA — HurriCast v4-Live is an open-source research model "
    "under live beta evaluation. It is NOT an official forecast. For life-safety decisions "
    "and official warnings, always consult the National Hurricane Center at https://www.nhc.noaa.gov/."
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_atcf_lines_for_live(lines: list[str], storm_id: str, storm_year: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse extended dynamical models, GEFS spread, and optional OFCL (display-only) from raw ATCF lines."""
    model_rows = []
    ofcl_rows = []
    gefs_pts: dict[tuple[datetime, int], list[tuple[float, float]]] = {}
    seen_model = set()
    seen_ofcl = set()
    seen_gefs = set()

    for line in lines:
        p = [c.strip() for c in line.split(",")]
        if len(p) < 10:
            continue
        tech = p[4]
        if tech not in EXTENDED_TECHS and tech not in GEFS_MEMBERS:
            continue
        try:
            tau = int(p[5])
        except ValueError:
            continue
        if tau not in TARGET_TAUS:
            continue
        dt_str = p[2]
        if len(dt_str) != 10:
            continue
        lat = parse_atcf_latlon(p[6])
        lon = parse_atcf_latlon(p[7])
        if lat is None or lon is None or (lat == 0.0 and lon == 0.0):
            continue
        try:
            t0 = datetime(
                int(dt_str[0:4]), int(dt_str[4:6]), int(dt_str[6:8]), int(dt_str[8:10]),
                tzinfo=timezone.utc,
            )
        except ValueError:
            continue

        if tech == "OFCL":
            k = (t0, tau)
            if k not in seen_ofcl:
                seen_ofcl.add(k)
                ofcl_rows.append({"storm_id": storm_id, "t0_utc": t0, "tau_h": tau, "fcst_lat": lat, "fcst_lon": lon})
            continue
        if tech in ("HCCA", "CARQ"):
            continue
        if tech in EXTENDED_TECHS:
            k = (t0, tech, tau)
            if k not in seen_model:
                seen_model.add(k)
                model_rows.append({
                    "storm_id": storm_id, "year": storm_year, "t0_utc": t0,
                    "tech": tech, "tau_h": tau, "fcst_lat": lat, "fcst_lon": lon,
                })
        elif tech in GEFS_MEMBERS:
            k = (t0, tech, tau)
            if k not in seen_gefs:
                seen_gefs.add(k)
                gefs_pts.setdefault((t0, tau), []).append((lat, lon))

    ext_df = pd.DataFrame(model_rows)
    if len(ext_df) > 0:
        ext_df["t0_utc"] = pd.to_datetime(ext_df["t0_utc"], utc=True)
        # Normalize UKMI/EGRI and DEEP/SHAL BAM identically to training
        ext_uk = ext_df[ext_df["tech"].isin(["EGRI", "UKMI"])].copy()
        if len(ext_uk) > 0:
            ext_uk["prio"] = np.where(ext_uk["tech"] == "EGRI", 0, 1)
            ext_uk = ext_uk.sort_values("prio").drop_duplicates(["storm_id", "t0_utc", "tau_h"])
            ext_uk["tech"] = "UKMI_EGRI"
            ext_uk = ext_uk.drop(columns=["prio"])
        ext_deep = ext_df[ext_df["tech"].isin(["TABD", "BAMD"])].copy()
        if len(ext_deep) > 0:
            ext_deep["prio"] = np.where(ext_deep["tech"] == "TABD", 0, 1)
            ext_deep = ext_deep.sort_values("prio").drop_duplicates(["storm_id", "t0_utc", "tau_h"])
            ext_deep["tech"] = "DEEP_BAM"
            ext_deep = ext_deep.drop(columns=["prio"])
        ext_shal = ext_df[ext_df["tech"].isin(["TABS", "BAMS"])].copy()
        if len(ext_shal) > 0:
            ext_shal["prio"] = np.where(ext_shal["tech"] == "TABS", 0, 1)
            ext_shal = ext_shal.sort_values("prio").drop_duplicates(["storm_id", "t0_utc", "tau_h"])
            ext_shal["tech"] = "SHAL_BAM"
            ext_shal = ext_shal.drop(columns=["prio"])
        keep_direct = ["TVCN", "AVNI", "HWFI", "AEMN", "CMCI", "EMXI", "NVGI", "GFSO", "CLP5"]
        ext_df = pd.concat([ext_df[ext_df["tech"].isin(keep_direct)], ext_uk, ext_deep, ext_shal], ignore_index=True)

    gefs_rows = []
    for (t0, tau), pts in gefs_pts.items():
        if len(pts) < 3:
            continue
        lats = np.array([x[0] for x in pts], dtype=np.float64)
        lons = np.array([x[1] for x in pts], dtype=np.float64)
        mlat, mlon = float(np.mean(lats)), float(np.mean(lons))
        cos_m = max(math.cos(math.radians(mlat)), 0.2)
        dx = (lons - mlon) * 111.132 * cos_m
        dy = (lats - mlat) * 111.132
        gefs_rows.append({
            "storm_id": storm_id, "t0_utc": t0, "tau_h": tau,
            "gefs_n": len(pts), "gefs_lat": mlat, "gefs_lon": mlon,
            "gefs_spread_km": float(np.mean(np.hypot(dx, dy))),
            "gefs_std_x_km": float(np.std(dx, ddof=1)),
            "gefs_std_y_km": float(np.std(dy, ddof=1)),
            "gefs_cov_xy_km2": float(np.cov(dx, dy, ddof=1)[0, 1]),
        })
    gefs_df = pd.DataFrame(gefs_rows) if gefs_rows else pd.DataFrame(
        columns=["storm_id", "t0_utc", "tau_h", "gefs_n", "gefs_lat", "gefs_lon", "gefs_spread_km", "gefs_std_x_km", "gefs_std_y_km", "gefs_cov_xy_km2"]
    )
    if len(gefs_df) > 0:
        gefs_df["t0_utc"] = pd.to_datetime(gefs_df["t0_utc"], utc=True)

    ofcl_df = pd.DataFrame(ofcl_rows) if ofcl_rows else pd.DataFrame(columns=["storm_id", "t0_utc", "tau_h", "fcst_lat", "fcst_lon"])
    if len(ofcl_df) > 0:
        ofcl_df["t0_utc"] = pd.to_datetime(ofcl_df["t0_utc"], utc=True)

    return ext_df, gefs_df, ofcl_df


class HurriCastV4LiveEngine:
    """Verified, self-contained operational inference engine for HurriCast v4-Live."""

    def __init__(
        self,
        frozen_dir: str | Path = FROZEN_V4_DIR,
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
        verify_checksums: bool = True,
    ) -> None:
        self.frozen_dir = Path(frozen_dir)
        self.manifest_path = Path(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.coast = default_coast_geometry()
        self.ckpts: dict[int, dict[str, Any]] = {}

        for tau in LEADS_H:
            fname = f"v4_live_tau{tau}h.joblib"
            p = self.frozen_dir / fname
            if not p.exists():
                raise FileNotFoundError(f"Missing frozen v4-Live checkpoint: {p}")
            if verify_checksums:
                expected = self.manifest["checkpoints"][fname]["sha256"]
                actual = _sha256_file(p)
                if actual != expected:
                    raise RuntimeError(f"SHA-256 mismatch for {fname}: {actual} != {expected}")
            ckpt = joblib.load(p)
            assert_operational_feature_names(ckpt["track_cols"])
            self.ckpts[tau] = ckpt

    def forecast_from_atcf_lines(
        self,
        atcf_lines: list[str],
        storm_id: str,
        t0_utc: datetime | str | pd.Timestamp | None = None,
        storm_name: str = "Unknown",
        nhc_cone_radii_km: dict[int, float] | None = None,
    ) -> dict[str, Any]:
        """Run strictly operational 6-hourly inference with hard invalid-input suppression."""
        year = int(storm_id[-4:]) if len(storm_id) >= 4 and storm_id[-4:].isdigit() else datetime.now(timezone.utc).year
        carq_rows = parse_carq_lines(atcf_lines, storm_id, year)
        if not carq_rows:
            return {
                "status": "SUPPRESSED",
                "reason": "Missing real-time CARQ initial state in ATCF A-deck.",
                "storm_id": storm_id,
                "disclaimer": EXPERIMENTAL_DISCLAIMER,
                "official_nhc_url": "https://www.nhc.noaa.gov/",
            }

        carq_df = pd.DataFrame(carq_rows)
        carq_df["t0_utc"] = pd.to_datetime(carq_df["t0_utc"], utc=True)
        carq_df = carq_df.sort_values("t0_utc").reset_index(drop=True)

        if t0_utc is None:
            target_t0 = carq_df["t0_utc"].iloc[-1]
        else:
            target_t0 = pd.Timestamp(t0_utc)
            if target_t0.tzinfo is None:
                target_t0 = target_t0.tz_localize("UTC")
            else:
                target_t0 = target_t0.tz_convert("UTC")

        # Hard operational causality guard: drop any records strictly after target_t0
        carq_df = carq_df[carq_df["t0_utc"] <= target_t0].copy()
        row_df = carq_df[carq_df["t0_utc"] == target_t0].copy()
        if len(row_df) == 0:
            return {
                "status": "SUPPRESSED",
                "reason": f"No CARQ record found at exact cycle {target_t0.isoformat()}.",
                "storm_id": storm_id,
                "t0_utc": target_t0.isoformat(),
                "disclaimer": EXPERIMENTAL_DISCLAIMER,
                "official_nhc_url": "https://www.nhc.noaa.gov/",
            }

        lat0 = float(row_df["carq_lat0"].iloc[0])
        lon0 = float(row_df["carq_lon0"].iloc[0])
        if not (math.isfinite(lat0) and math.isfinite(lon0) and 5.0 <= lat0 <= 65.0 and -110.0 <= lon0 <= 0.0):
            return {
                "status": "SUPPRESSED",
                "reason": f"CARQ position ({lat0}, {lon0}) outside Atlantic operational domain [5..65N, -110..0W].",
                "storm_id": storm_id,
                "t0_utc": target_t0.isoformat(),
                "disclaimer": EXPERIMENTAL_DISCLAIMER,
                "official_nhc_url": "https://www.nhc.noaa.gov/",
            }

        row_df = compute_carq_storm_state(row_df, self.coast)
        ext_df, gefs_df, ofcl_df = _parse_atcf_lines_for_live(atcf_lines, storm_id, year)
        if len(ext_df) > 0:
            ext_df = ext_df[ext_df["t0_utc"] <= target_t0].copy()
        if len(gefs_df) > 0:
            gefs_df = gefs_df[gefs_df["t0_utc"] <= target_t0].copy()
        if len(ofcl_df) > 0:
            ofcl_df = ofcl_df[ofcl_df["t0_utc"] == target_t0].copy()

        if len(ext_df) == 0:
            return {
                "status": "SUPPRESSED",
                "reason": "No operational dynamical guidance (TVCN/AVNI/AEMN) available at cycle t0.",
                "storm_id": storm_id,
                "t0_utc": target_t0.isoformat(),
                "disclaimer": EXPERIMENTAL_DISCLAIMER,
                "official_nhc_url": "https://www.nhc.noaa.gov/",
            }

        radii = nhc_cone_radii_km or DEFAULT_NHC_CONE_RADII_KM
        nhc_r = np.array([[float(radii[t]) for t in LEADS_H]], dtype=np.float64)

        ext_s = join_operational_atcf_and_gefs(row_df, ext_df, gefs_df, self.coast)
        f2_s = compute_carq_verified_f2_features(row_df, ext_s, nhc_r, ext_df)
        sat_empty = pd.DataFrame(index=row_df.index)
        mini_bundle = {
            "df_live": row_df,
            "ext_live": ext_s,
            "f2_live": f2_s,
            "sat_live": sat_empty,
            "nhc_r_live": nhc_r,
            "coast": self.coast,
        }

        n_l = len(LEADS_H)
        pred_lat = np.full((1, n_l), np.nan)
        pred_lon = np.full((1, n_l), np.nan)
        a_arr = np.full((1, n_l), np.nan)
        b_arr = np.full((1, n_l), np.nan)
        prob_lf = np.full((1, n_l), np.nan)
        prob_us = np.full((1, n_l), np.nan)

        for k, tau in enumerate(LEADS_H):
            ckpt = self.ckpts[tau]
            anc_lat = ext_s[tau]["anc_lat"].to_numpy(dtype=np.float64)
            anc_lon = ext_s[tau]["anc_lon"].to_numpy(dtype=np.float64)
            if not (np.isfinite(anc_lat[0]) and np.isfinite(anc_lon[0])):
                continue
            X, _, _, _ = build_v4_lead_features(mini_bundle, "live", tau, include_satellite=bool(ckpt["include_satellite"]))
            ux = ext_s[tau]["tvcn_ux"].to_numpy(dtype=np.float64)
            uy = ext_s[tau]["tvcn_uy"].to_numpy(dtype=np.float64)
            r_safe = max(float(nhc_r[0, k]), 30.0)

            m2_a = np.mean([f["m2_a"].predict(X[ckpt["regime_cols"]]) for f in ckpt["track_folds"]], axis=0)
            m2_c = np.mean([f["m2_c"].predict(X[ckpt["regime_cols"]]) for f in ckpt["track_folds"]], axis=0)
            m3_a = np.mean([f["m3_a"].predict(X[ckpt["track_cols"]]) for f in ckpt["track_folds"]], axis=0)
            m3_c = np.mean([f["m3_c"].predict(X[ckpt["track_cols"]]) for f in ckpt["track_folds"]], axis=0)
            alpha = float(ckpt["alpha_opt"])
            pl, plo = _along_cross_to_latlon(anc_lat, anc_lon, ux, uy, alpha * (0.5 * m2_a + 0.5 * m3_a), alpha * (0.5 * m2_c + 0.5 * m3_c))
            pred_lat[0, k] = pl[0]
            pred_lon[0, k] = plo[0]

            la = np.mean([f["ua"].predict(X[ckpt["unc_cols"]]) for f in ckpt["unc_folds"]], axis=0)
            lc = np.mean([f["uc"].predict(X[ckpt["unc_cols"]]) for f in ckpt["unc_folds"]], axis=0)
            a_arr[0, k] = r_safe * float(np.clip(np.exp(la[0]), 0.30, 2.8)) * float(ckpt["qe_static"])
            b_arr[0, k] = r_safe * float(np.clip(np.exp(lc[0]), 0.30, 2.8)) * float(ckpt["qe_static"])

        valid_leads = [k for k in range(n_l) if np.isfinite(pred_lat[0, k]) and np.isfinite(a_arr[0, k])]
        if not valid_leads:
            return {
                "status": "SUPPRESSED",
                "reason": "Anchor dynamical guidance missing across all 24h-120h leads at cycle t0.",
                "storm_id": storm_id,
                "t0_utc": target_t0.isoformat(),
                "disclaimer": EXPERIMENTAL_DISCLAIMER,
                "official_nhc_url": "https://www.nhc.noaa.gov/",
            }

        for k in valid_leads:
            tau = LEADS_H[k]
            ckpt = self.ckpts[tau]
            L = _build_landfall_features(row_df, pred_lat, pred_lon, a_arr, b_arr, nhc_r, self.coast, k)
            lf_cols = ckpt["lf_cols"]
            prob_lf[0, k] = float(np.mean([0.5 * f["lr"].predict_proba(L[lf_cols])[0, 1] + 0.5 * f["gb"].predict_proba(L[lf_cols])[0, 1] for f in ckpt["lf_folds"]]))
            prob_us[0, k] = float(np.mean([0.5 * f["lr"].predict_proba(L[lf_cols])[0, 1] + 0.5 * f["gb"].predict_proba(L[lf_cols])[0, 1] for f in ckpt["us_folds"]]))

        prob_lf = enforce_monotonic_probs(prob_lf)
        prob_us = enforce_monotonic_probs(prob_us)
        both = np.isfinite(prob_lf) & np.isfinite(prob_us)
        prob_us[both] = np.minimum(prob_us[both], prob_lf[both])

        k_max = max(valid_leads)
        hc_poly = build_cumulative_ellipse_cone(lat0, lon0, pred_lat[0], pred_lon[0], a_arr[0], b_arr[0], k_max)

        hc_track = [{"tau_h": 0, "lat": round(lat0, 3), "lon": round(lon0, 3)}]
        for k in valid_leads:
            tau = LEADS_H[k]
            ux, uy = compute_track_heading_unit(lat0, lon0, pred_lat[0], pred_lon[0], k)
            hdg = (math.degrees(math.atan2(ux, uy)) + 360.0) % 360.0
            hc_track.append({
                "tau_h": int(tau),
                "lat": round(float(pred_lat[0, k]), 3),
                "lon": round(float(pred_lon[0, k]), 3),
                "a_along_km": round(float(a_arr[0, k]), 1),
                "b_cross_km": round(float(b_arr[0, k]), 1),
                "heading_deg": round(hdg, 1),
                "prob_us_lf": round(float(prob_us[0, k]), 3),
                "prob_all_lf": round(float(prob_lf[0, k]), 3),
            })

        # Optional OFCL comparison overlay (display-only, NEVER an input!)
        ofcl_track = None
        ofcl_poly_geojson = None
        if len(ofcl_df) > 0:
            o_lats = np.full(n_l, np.nan)
            o_lons = np.full(n_l, np.nan)
            for k, tau in enumerate(LEADS_H):
                sub = ofcl_df[ofcl_df["tau_h"] == tau]
                if len(sub) > 0:
                    o_lats[k] = float(sub["fcst_lat"].iloc[0])
                    o_lons[k] = float(sub["fcst_lon"].iloc[0])
            o_valid = [k for k in range(n_l) if np.isfinite(o_lats[k])]
            if o_valid:
                ofcl_poly_geojson = mapping(build_cumulative_ellipse_cone(lat0, lon0, o_lats, o_lons, nhc_r[0], nhc_r[0], max(o_valid)))
                ofcl_track = [{"tau_h": 0, "lat": round(lat0, 3), "lon": round(lon0, 3)}]
                for k in o_valid:
                    ofcl_track.append({
                        "tau_h": int(LEADS_H[k]),
                        "lat": round(float(o_lats[k]), 3),
                        "lon": round(float(o_lons[k]), 3),
                        "radius_km": round(float(nhc_r[0, k]), 1),
                    })

        return {
            "status": "OK",
            "schema_version": "2.0",
            "is_experimental_beta": True,
            "disclaimer": EXPERIMENTAL_DISCLAIMER,
            "official_nhc_url": "https://www.nhc.noaa.gov/",
            "model_id": self.manifest["model_id"],
            "storm_id": storm_id,
            "name": storm_name,
            "t0_utc": target_t0.strftime("%Y-%m-%dT%H:%MZ"),
            "initial_state_source": "CARQ (real-time ATCF)",
            "wind0_kt": float(row_df["carq_wind0_kt"].iloc[0]),
            "pres0_mb": float(row_df["carq_mslp0_mb"].iloc[0]),
            "max_lead_h": int(LEADS_H[k_max]),
            "hurricast_track": hc_track,
            "hurricast_cone_geojson": mapping(hc_poly),
            "ofcl_track": ofcl_track,
            "ofcl_cone_geojson": ofcl_poly_geojson,
        }


def forecast_storm_from_atcf_lines(
    atcf_lines: list[str],
    storm_id: str,
    t0_utc: datetime | str | pd.Timestamp | None = None,
    storm_name: str = "Unknown",
) -> dict[str, Any]:
    """Convenience one-shot operational forecast helper."""
    engine = HurriCastV4LiveEngine()
    return engine.forecast_from_atcf_lines(atcf_lines, storm_id=storm_id, t0_utc=t0_utc, storm_name=storm_name)
