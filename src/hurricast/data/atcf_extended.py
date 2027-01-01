"""Extended ATCF dynamical model + GEFS ensemble spread parser (strictly guarded <= 2020)."""
from __future__ import annotations

import gzip
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from hurricast.data.atcf import SEALED_TEST_START_YEAR, parse_atcf_latlon
from hurricast.data.geo import haversine_km

EXTENDED_TECHS = {
    # Official & Consensus benchmarks
    "CARQ", "OFCL", "TVCN", "TVCA", "HCCA", "CLP5", "OCD5",
    # Individual dynamical models
    "AVNI", "GFSO", "HWFI", "HWRF", "AEMN", "EMXI", "EGRI", "UKMI", "CMCI", "NVGI", "CTCI", "HMNI",
    # Vertical steering Beta-and-Advection (deep/med/shallow)
    "BAMD", "BAMM", "BAMS", "TABD", "TABM", "TABS",
}
GEFS_MEMBERS = {"AC00"} | {f"AP{i:02d}" for i in range(1, 21)}
TARGET_TAUS = {0, 12, 24, 36, 48, 60, 72, 96, 120}


def parse_atcf_extended_and_gefs(
    atcf_root: str | Path = "/workspace/hurricast/raw/atcf",
    years: range | list[int] = range(2001, 2021),
    allow_sealed_test: bool = False,
    out_models_path: str | Path = "/workspace/hurricast/processed/atcf_extended_2001_2020.parquet",
    out_gefs_path: str | Path = "/workspace/hurricast/processed/gefs_spread_2001_2020.parquet",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse extended ATCF dynamical models and GEFS 20-member directional spread."""
    years_list = sorted(set(int(y) for y in years))
    if not allow_sealed_test and any(y >= SEALED_TEST_START_YEAR for y in years_list):
        bad = [y for y in years_list if y >= SEALED_TEST_START_YEAR]
        raise ValueError(f"Anti-leakage guard: refusing to parse sealed test years {bad}!")

    years_set = set(years_list)
    atcf_root = Path(atcf_root)

    model_rows = []
    # key: (storm_id, year, t0_utc, tau_h) -> list of (lat, lon)
    gefs_pts: dict[tuple[str, int, datetime, int], list[tuple[float, float]]] = {}

    files = sorted(atcf_root.rglob("aal*.dat.gz"))
    parsed_files = 0
    for fp in files:
        stem = fp.name.replace(".dat.gz", "")
        if len(stem) != 9 or not stem.startswith("aal"):
            continue
        storm_num = int(stem[3:5])
        storm_year = int(stem[5:9])
        if storm_num >= 90 or storm_year not in years_set:
            continue
        storm_id = f"AL{storm_num:02d}{storm_year}"
        parsed_files += 1

        seen_model = set()
        seen_gefs = set()
        with gzip.open(fp, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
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

                if tech in EXTENDED_TECHS:
                    k = (t0, tech, tau)
                    if k in seen_model:
                        continue
                    seen_model.add(k)
                    try:
                        wind = float(p[8]) if p[8] else np.nan
                    except ValueError:
                        wind = np.nan
                    model_rows.append(
                        {
                            "storm_id": storm_id,
                            "year": storm_year,
                            "t0_utc": t0,
                            "tech": tech,
                            "tau_h": tau,
                            "fcst_lat": lat,
                            "fcst_lon": lon,
                            "fcst_wind_kt": wind,
                        }
                    )
                else:
                    gk = (t0, tech, tau)
                    if gk in seen_gefs:
                        continue
                    seen_gefs.add(gk)
                    gefs_pts.setdefault((storm_id, storm_year, t0, tau), []).append((lat, lon))

    df_models = pd.DataFrame(model_rows)
    df_models.to_parquet(out_models_path, index=False)

    # Summarize GEFS ensemble points (mean, isotropic spread, lat/lon cov for directional projection)
    gefs_rows = []
    for (sid, yr, t0, tau), pts in gefs_pts.items():
        if tau not in (24, 48, 72, 96, 120) or len(pts) < 3:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        mlat = float(np.mean(arr[:, 0]))
        mlon = float(np.mean(arr[:, 1]))
        cos_lat = max(math.cos(math.radians(mlat)), 0.2)
        dy_km = (arr[:, 0] - mlat) * 111.132
        dx_km = (arr[:, 1] - mlon) * 111.132 * cos_lat
        dists = np.hypot(dx_km, dy_km)
        gefs_rows.append(
            {
                "storm_id": sid,
                "year": yr,
                "t0_utc": t0,
                "tau_h": tau,
                "gefs_n": len(pts),
                "gefs_lat": mlat,
                "gefs_lon": mlon,
                "gefs_spread_km": float(np.mean(dists)),
                "gefs_std_x_km": float(np.std(dx_km)),
                "gefs_std_y_km": float(np.std(dy_km)),
                "gefs_cov_xy_km2": float(np.mean(dx_km * dy_km)),
            }
        )
    df_gefs = pd.DataFrame(gefs_rows)
    df_gefs.to_parquet(out_gefs_path, index=False)
    print(
        f"[ATCF Extended] parsed {parsed_files} files -> models={len(df_models)} rows, gefs={len(df_gefs)} rows",
        flush=True,
    )
    return df_models, df_gefs
