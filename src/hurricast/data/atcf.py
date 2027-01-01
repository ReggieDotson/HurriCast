"""NHC ATCF A-deck parser for operational baselines (strictly guarded against sealed test)."""
from __future__ import annotations

import gzip
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DEFAULT_TECHS = {"CARQ", "OFCL", "TVCN", "AVNI", "GFSO", "GFSI", "EMXI", "CLP5", "OCD5", "HCCA"}
DEFAULT_TAUS = {0, 12, 24, 36, 48, 60, 72, 96, 120}
SEALED_TEST_START_YEAR = 2021


def parse_atcf_latlon(token: str) -> float | None:
    token = token.strip()
    if len(token) < 2:
        return None
    hemi = token[-1]
    if hemi not in ("N", "S", "E", "W"):
        return None
    try:
        val = int(token[:-1]) / 10.0
    except ValueError:
        return None
    return -val if hemi in ("S", "W") else val


def parse_atcf_decks(
    atcf_root: str | Path,
    years: range | list[int] = range(2001, 2021),
    techs: set[str] = DEFAULT_TECHS,
    taus: set[int] = DEFAULT_TAUS,
    allow_sealed_test: bool = False,
    out_path: str | Path | None = None,
) -> pd.DataFrame:
    """Parse ATCF A-deck .dat.gz files for requested years.

    Hard anti-leakage guard: refuses to parse years >= 2021 unless allow_sealed_test=True.
    """
    years_list = sorted(set(int(y) for y in years))
    if not allow_sealed_test and any(y >= SEALED_TEST_START_YEAR for y in years_list):
        bad = [y for y in years_list if y >= SEALED_TEST_START_YEAR]
        raise ValueError(
            f"Anti-leakage guard: refusing to parse sealed test years {bad}. "
            "Keep 2021-2025 untouched until final model freeze."
        )

    atcf_root = Path(atcf_root)
    records = []

    for year in years_list:
        year_dir = atcf_root / str(year)
        if not year_dir.exists():
            continue
        for fp in sorted(year_dir.glob("aal*.dat.gz")):
            stem = fp.name.replace(".dat.gz", "")
            # aal092017 -> AL092017; skip invests (>= 90) or non-matching years
            if len(stem) != 9 or not stem.startswith("aal"):
                continue
            storm_num = int(stem[3:5])
            storm_year = int(stem[5:9])
            if storm_num >= 90 or storm_year != year:
                continue
            storm_id = f"AL{storm_num:02d}{storm_year}"

            seen_keys = set()
            with gzip.open(fp, "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    p = [c.strip() for c in line.split(",")]
                    if len(p) < 10:
                        continue
                    tech = p[4]
                    if tech not in techs:
                        continue
                    try:
                        tau = int(p[5])
                    except ValueError:
                        continue
                    if tau not in taus:
                        continue
                    init_s = p[2]
                    if len(init_s) != 10 or not init_s.isdigit():
                        continue
                    key = (init_s, tech, tau)
                    if key in seen_keys:
                        continue
                    lat = parse_atcf_latlon(p[6])
                    lon = parse_atcf_latlon(p[7])
                    if lat is None or lon is None or (lat == 0.0 and lon == 0.0):
                        continue
                    seen_keys.add(key)
                    try:
                        vmax = int(p[8])
                    except ValueError:
                        vmax = -999
                    try:
                        mslp = int(p[9])
                    except ValueError:
                        mslp = -999
                    status = p[10] if len(p) > 10 else ""
                    init_dt = datetime.strptime(init_s, "%Y%m%d%H").replace(tzinfo=timezone.utc)
                    records.append(
                        {
                            "storm_id": storm_id,
                            "year": year,
                            "t0_utc": init_dt,
                            "tech": tech,
                            "tau_h": tau,
                            "fcst_lat": lat,
                            "fcst_lon": lon,
                            "fcst_wind_kt": vmax,
                            "fcst_mslp_mb": mslp,
                            "fcst_status": status,
                        }
                    )

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(["year", "storm_id", "t0_utc", "tech", "tau_h"]).reset_index(drop=True)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)

    return df


if __name__ == "__main__":
    root = Path("/workspace/hurricast")
    df = parse_atcf_decks(
        atcf_root=root / "raw/atcf/all",
        years=range(2001, 2021),
        allow_sealed_test=False,
        out_path=root / "processed/atcf_forecasts_2001_2020.parquet",
    )
    print(f"Saved atcf_forecasts_2001_2020.parquet: {len(df):,} rows across {df['storm_id'].nunique()} storms")
    print(df[df["year"] >= 2017].groupby(["year", "tech"]).size().unstack(fill_value=0))
