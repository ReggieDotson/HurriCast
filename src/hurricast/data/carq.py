"""Real-time operational CARQ (NHC Working Best-Track / Operational Analysis) parser.

Parses ONLY real-time ATCF A-deck CARQ records (tau in {0, -6, -12, -18, -24}) available
at forecast initialization time t0_utc. ZERO post-season HURDAT2 data is read or used here.

For each (storm_id, t0_utc), extracts:
  - carq_lat0, carq_lon0, carq_wind0_kt, carq_mslp0_mb, carq_status0 (from tau == 0)
  - carq_lat_m6h, carq_lon_m6h, carq_wind_m6h (from tau == -6, fallback to prior cycle CARQ tau=0)
  - carq_lat_m12h, carq_lon_m12h, carq_wind_m12h (from tau == -12, fallback to prior cycle CARQ tau=0)
  - carq_lat_m24h, carq_lon_m24h, carq_wind_m24h (from tau == -24, fallback to prior cycle CARQ tau=0)
"""
from __future__ import annotations

import gzip
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from hurricast.data.atcf import parse_atcf_latlon

CARQ_TAUS = (0, -6, -12, -18, -24)


def parse_carq_lines(lines: list[str], storm_id: str, storm_year: int) -> list[dict]:
    """Parse CARQ records from raw ATCF A-deck text lines for a single storm."""
    # key: (t0_utc, tau) -> dict
    recs: dict[tuple[datetime, int], dict] = {}
    for line in lines:
        p = [c.strip() for c in line.split(",")]
        if len(p) < 10:
            continue
        if p[4] != "CARQ":
            continue
        try:
            tau = int(p[5])
        except ValueError:
            continue
        if tau not in CARQ_TAUS:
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
        k = (t0, tau)
        if k in recs:
            # Prefer row with valid positive mslp if duplicate wind-radii lines exist
            if np.isnan(recs[k]["mslp_mb"]):
                try:
                    mslp_val = float(p[9]) if p[9] else np.nan
                    if 850.0 <= mslp_val <= 1040.0:
                        recs[k]["mslp_mb"] = mslp_val
                except ValueError:
                    pass
            continue
        try:
            wind = float(p[8]) if p[8] else np.nan
            if wind <= 0.0 or wind > 250.0:
                wind = np.nan
        except ValueError:
            wind = np.nan
        try:
            mslp = float(p[9]) if p[9] else np.nan
            if mslp < 850.0 or mslp > 1040.0:
                mslp = np.nan
        except ValueError:
            mslp = np.nan
        status = p[10].strip() if len(p) > 10 else ""
        recs[k] = {
            "storm_id": storm_id,
            "year": storm_year,
            "t0_utc": t0,
            "tau": tau,
            "lat": float(lat),
            "lon": float(lon),
            "wind_kt": float(wind),
            "mslp_mb": float(mslp),
            "status": status,
        }

    # Assemble one operational row per t0_utc where tau==0 exists
    t0_list = sorted({t0 for (t0, tau) in recs.keys() if tau == 0})
    out_rows = []
    for t0 in t0_list:
        r0 = recs[(t0, 0)]
        row = {
            "storm_id": storm_id,
            "year": storm_year,
            "t0_utc": t0,
            "carq_lat0": r0["lat"],
            "carq_lon0": r0["lon"],
            "carq_wind0_kt": r0["wind_kt"],
            "carq_mslp0_mb": r0["mslp_mb"],
            "carq_status0": r0["status"],
        }
        for lag_h in (6, 12, 24):
            # Primary: CARQ negative-tau history written at cycle t0; fallback: prior cycle CARQ tau=0
            rm = recs.get((t0, -lag_h))
            if rm is None:
                rm = recs.get((t0 - timedelta(hours=lag_h), 0))
            row[f"carq_lat_m{lag_h}h"] = rm["lat"] if rm is not None else np.nan
            row[f"carq_lon_m{lag_h}h"] = rm["lon"] if rm is not None else np.nan
            row[f"carq_wind_m{lag_h}h"] = rm["wind_kt"] if rm is not None else np.nan
        out_rows.append(row)
    return out_rows


def build_carq_operational_table(
    atcf_root: str | Path = "/workspace/hurricast/raw/atcf",
    years: range | list[int] = range(2001, 2026),
    out_path: str | Path = "/workspace/hurricast/processed/carq_operational_2001_2025.parquet",
) -> pd.DataFrame:
    """Parse real-time CARQ operational initial states for all Atlantic storms in years."""
    years_set = set(int(y) for y in years)
    atcf_root = Path(atcf_root)
    all_rows: list[dict] = []

    files = sorted(atcf_root.rglob("aal*.dat.gz"))
    seen_storms: set[str] = set()
    for fp in files:
        stem = fp.name.replace(".dat.gz", "")
        if len(stem) != 9 or not stem.startswith("aal"):
            continue
        storm_num = int(stem[3:5])
        storm_year = int(stem[5:9])
        if storm_num >= 90 or storm_year not in years_set:
            continue
        storm_id = f"AL{storm_num:02d}{storm_year}"
        if storm_id in seen_storms:
            continue
        seen_storms.add(storm_id)
        with gzip.open(fp, "rt", encoding="utf-8", errors="replace") as f:
            lines = [ln for ln in f if ", CARQ," in ln]
        if lines:
            all_rows.extend(parse_carq_lines(lines, storm_id, storm_year))

    df = pd.DataFrame(all_rows)
    if len(df) > 0:
        df["t0_utc"] = pd.to_datetime(df["t0_utc"], utc=True)
        df = df.sort_values(["year", "storm_id", "t0_utc"]).drop_duplicates(["storm_id", "t0_utc"]).reset_index(drop=True)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df


if __name__ == "__main__":
    df = build_carq_operational_table()
    print(f"Built CARQ table: {len(df)} rows, {df['storm_id'].nunique()} storms, years {df['year'].min()}-{df['year'].max()}")
    for col in ("carq_lat0", "carq_wind0_kt", "carq_mslp0_mb", "carq_lat_m6h", "carq_lat_m12h", "carq_lat_m24h"):
        print(f"  {col}: non-null = {df[col].notna().sum()} ({100*df[col].notna().mean():.1f}%)")
