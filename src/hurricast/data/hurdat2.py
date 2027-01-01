"""HURDAT2 causal ground-truth sample & landfall target builder (1991-2025)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from hurricast.data.geo import AtlanticCoastGeometry, haversine_km

LEADS_H = (24, 48, 72, 96, 120)
SYNOPTIC_TIMES = {"0000", "0600", "1200", "1800"}
TROPICAL_STATUSES = {"TD", "TS", "HU", "SD", "SS"}


def parse_latlon(token: str) -> float:
    token = token.strip()
    hemi = token[-1]
    val = float(token[:-1])
    return -val if hemi in ("S", "W") else val


def parse_hurdat_timestamp(date_s: str, time_s: str) -> datetime:
    dt = datetime.strptime(date_s.strip() + time_s.strip().zfill(4), "%Y%m%d%H%M")
    return dt.replace(tzinfo=timezone.utc)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_splits_manifest(manifest_path: str | Path) -> dict:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    # Verify canonical split table hash
    canonical = json.dumps(manifest["storms"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    if digest != manifest["split_table_sha256"]:
        raise ValueError(
            f"Split manifest integrity check failed: expected {manifest['split_table_sha256']}, got {digest}"
        )
    return manifest


def parse_hurdat2_storms(hurdat_path: str | Path) -> list[dict]:
    storms = []
    cur = None
    with Path(hurdat_path).open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts[0]) == 8 and parts[0][:2] == "AL" and parts[0][2:].isdigit():
                cur = {
                    "storm_id": parts[0],
                    "name": parts[1],
                    "year": int(parts[0][4:]),
                    "recs": [],
                }
                storms.append(cur)
                continue
            assert cur is not None
            cur["recs"].append(
                {
                    "time_utc": parse_hurdat_timestamp(parts[0], parts[1]),
                    "time_str": parts[1].zfill(4),
                    "record_id": parts[2],
                    "status": parts[3],
                    "lat": parse_latlon(parts[4]),
                    "lon": parse_latlon(parts[5]),
                    "wind_kt": int(parts[6]),
                    "pres_mb": int(parts[7]),
                }
            )
    return storms


def build_hurdat2_samples(
    hurdat_path: str | Path,
    manifest_path: str | Path,
    ne10_shp_path: str | Path,
    out_path: str | Path | None = None,
) -> pd.DataFrame:
    """Build deterministic 6-hour forecast sample table with strictly causal future targets."""
    hurdat_path = Path(hurdat_path)
    manifest = load_splits_manifest(manifest_path)

    # Verify HURDAT2 file digest matches frozen manifest
    actual_sha = sha256_file(hurdat_path)
    expected_sha = manifest["source_digests"]["hurdat2_sha256"]
    if actual_sha != expected_sha:
        raise ValueError(f"HURDAT2 SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")

    storm_to_split = {s["storm_id"]: s["split"] for s in manifest["storms"]}
    geo = AtlanticCoastGeometry(ne10_shp_path)
    storms = parse_hurdat2_storms(hurdat_path)

    rows = []
    for st in storms:
        sid = st["storm_id"]
        if sid not in storm_to_split:
            continue
        split = storm_to_split[sid]
        recs = st["recs"]

        # Map exact timestamp -> synoptic record (for position/wind verification at t0 + tau)
        by_time = {}
        landfalls = []
        for r in recs:
            t = r["time_utc"]
            if r["time_str"] in SYNOPTIC_TIMES:
                # If duplicate timestamp (e.g., L + regular fix at same synoptic hour), keep latest/regular
                if t not in by_time or r["record_id"] == "":
                    by_time[t] = r
            if r["record_id"] == "L":
                country = geo.nearest_country(r["lat"], r["lon"])
                landfalls.append(
                    {
                        "time_utc": t,
                        "lat": r["lat"],
                        "lon": r["lon"],
                        "wind_kt": r["wind_kt"],
                        "status": r["status"],
                        "country": country,
                        "is_us": country == "United States of America",
                    }
                )
        landfalls.sort(key=lambda x: x["time_utc"])

        # Iterate over 6-hour synoptic fixes
        syn_times = sorted(by_time.keys())
        for t0 in syn_times:
            r0 = by_time[t0]
            lat0, lon0 = r0["lat"], r0["lon"]
            prior_lf = sum(1 for lf in landfalls if lf["time_utc"] <= t0)
            future_lfs = [lf for lf in landfalls if lf["time_utc"] > t0]
            future_us_lfs = [lf for lf in future_lfs if lf["is_us"]]

            row = {
                "storm_id": sid,
                "name": st["name"],
                "year": st["year"],
                "split": split,
                "t0_utc": t0,
                "lat0": lat0,
                "lon0": lon0,
                "wind0_kt": r0["wind_kt"],
                "pres0_mb": r0["pres_mb"],
                "status0": r0["status"],
                "is_tropical_subtropical": r0["status"] in TROPICAL_STATUSES,
                "is_over_land0": geo.is_land(lat0, lon0),
                "prior_landfalls_count": prior_lf,
            }

            # Strictly future targets at each lead
            for tau in LEADS_H:
                t_target = t0 + timedelta(hours=tau)
                assert t_target > t0
                rt = by_time.get(t_target)
                if rt is not None:
                    row[f"target_time_{tau}h"] = t_target
                    row[f"lat_{tau}h"] = rt["lat"]
                    row[f"lon_{tau}h"] = rt["lon"]
                    row[f"wind_{tau}h"] = rt["wind_kt"]
                    row[f"status_{tau}h"] = rt["status"]
                    row[f"dist_km_{tau}h"] = float(haversine_km(lat0, lon0, rt["lat"], rt["lon"]))
                else:
                    row[f"target_time_{tau}h"] = pd.NaT
                    row[f"lat_{tau}h"] = np.nan
                    row[f"lon_{tau}h"] = np.nan
                    row[f"wind_{tau}h"] = np.nan
                    row[f"status_{tau}h"] = None
                    row[f"dist_km_{tau}h"] = np.nan

                # Landfall within strictly future window (t0, t0 + tau]
                row[f"y_lf_{tau}h"] = int(any(lf["time_utc"] <= t_target for lf in future_lfs))
                row[f"y_us_lf_{tau}h"] = int(any(lf["time_utc"] <= t_target for lf in future_us_lfs))

            # First landfall within 120h strictly after t0
            lf120 = [lf for lf in future_lfs if lf["time_utc"] <= t0 + timedelta(hours=120)]
            if lf120:
                first = lf120[0]
                row["first_lf_time_utc"] = first["time_utc"]
                row["first_lf_lead_h"] = (first["time_utc"] - t0).total_seconds() / 3600.0
                row["first_lf_lat"] = first["lat"]
                row["first_lf_lon"] = first["lon"]
                row["first_lf_country"] = first["country"]
                row["first_lf_is_us"] = bool(first["is_us"])
                row["first_lf_wind_kt"] = first["wind_kt"]
            else:
                row["first_lf_time_utc"] = pd.NaT
                row["first_lf_lead_h"] = np.nan
                row["first_lf_lat"] = np.nan
                row["first_lf_lon"] = np.nan
                row["first_lf_country"] = None
                row["first_lf_is_us"] = False
                row["first_lf_wind_kt"] = np.nan

            us120 = [lf for lf in future_us_lfs if lf["time_utc"] <= t0 + timedelta(hours=120)]
            if us120:
                first_us = us120[0]
                row["first_us_lf_time_utc"] = first_us["time_utc"]
                row["first_us_lf_lead_h"] = (first_us["time_utc"] - t0).total_seconds() / 3600.0
                row["first_us_lf_lat"] = first_us["lat"]
                row["first_us_lf_lon"] = first_us["lon"]
            else:
                row["first_us_lf_time_utc"] = pd.NaT
                row["first_us_lf_lead_h"] = np.nan
                row["first_us_lf_lat"] = np.nan
                row["first_us_lf_lon"] = np.nan

            rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values(["year", "storm_id", "t0_utc"]).reset_index(drop=True)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)

    return df


if __name__ == "__main__":
    root = Path("/workspace/hurricast")
    df = build_hurdat2_samples(
        hurdat_path=root / "raw/hurdat2-1851-2025-092326.txt",
        manifest_path=root / "repo/manifests/splits_v1.json",
        ne10_shp_path=root / "raw/geo/ne10/ne_10m_admin_0_countries.shp",
        out_path=root / "processed/hurdat2_samples.parquet",
    )
    print(f"Saved hurdat2_samples.parquet: {len(df)} rows across {df['storm_id'].nunique()} storms")
    print(df.groupby("split").agg(
        storms=("storm_id", "nunique"),
        cycles=("t0_utc", "count"),
        lf_24=("y_lf_24h", "sum"),
        lf_72=("y_lf_72h", "sum"),
        lf_120=("y_lf_120h", "sum"),
    ))
