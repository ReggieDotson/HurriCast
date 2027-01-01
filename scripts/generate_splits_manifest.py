#!/usr/bin/env python3
"""Generate SHA-256 frozen split manifest (manifests/splits_v1.json) for HurriCast.

Strict temporal and storm-isolated splits starting in 1991 (complete HURDAT2 'L' flags):
  - Train:       1991-2016
  - Validation:  2017-2020
  - Sealed Test: 2021-2025 (locked until final model freeze; NEVER evaluated during dev)

2026 provisional IBTrACS storms are held out entirely.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import shapefile
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

RAW_ROOT = Path(os.environ.get("HURRICAST_RAW_ROOT", "/workspace/hurricast/raw"))
HURDAT_PATH = RAW_ROOT / "hurdat2-1851-2025-092326.txt"
NE10_PATH = RAW_ROOT / "geo/ne10/ne_10m_admin_0_countries.shp"
OUT_PATH = Path(__file__).resolve().parents[1] / "manifests/splits_v1.json"

TRAIN_YEARS = (1991, 2016)
VAL_YEARS = (2017, 2020)
TEST_YEARS = (2021, 2025)

SYNOPTIC_TIMES = {"0000", "0600", "1200", "1800"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_latlon(token: str) -> float:
    token = token.strip()
    hemi = token[-1]
    val = float(token[:-1])
    return -val if hemi in ("S", "W") else val


def assign_split(year: int) -> str | None:
    if TRAIN_YEARS[0] <= year <= TRAIN_YEARS[1]:
        return "train"
    if VAL_YEARS[0] <= year <= VAL_YEARS[1]:
        return "val"
    if TEST_YEARS[0] <= year <= TEST_YEARS[1]:
        return "sealed_test"
    return None


def load_country_lookup(shp_path: Path):
    sf = shapefile.Reader(str(shp_path))
    fields = [f[0] for f in sf.fields[1:]]
    geoms = []
    names = []
    for sr in sf.shapeRecords():
        rec = dict(zip(fields, sr.record))
        name = rec.get("ADMIN") or rec.get("NAME") or ""
        geoms.append(shape(sr.shape.__geo_interface__))
        names.append(name)
    tree = STRtree(geoms)

    def nearest_country(lat: float, lon: float) -> str:
        pt = Point(lon, lat)
        idxs = tree.query(pt.buffer(0.5))
        best_name = ""
        best_d = 1e9
        for i in idxs:
            idx = int(i)
            d = geoms[idx].distance(pt)
            if d < best_d:
                best_d = d
                best_name = names[idx]
        if not best_name:
            for idx, g in enumerate(geoms):
                d = g.distance(pt)
                if d < best_d:
                    best_d = d
                    best_name = names[idx]
        return best_name

    return nearest_country


def parse_hurdat2(path: Path) -> list[dict]:
    storms = []
    cur = None
    with path.open("r", encoding="utf-8") as f:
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
                    "n_declared": int(parts[2]),
                    "recs": [],
                }
                storms.append(cur)
                continue
            assert cur is not None
            cur["recs"].append(
                {
                    "date": parts[0],
                    "time": parts[1],
                    "record_id": parts[2],
                    "status": parts[3],
                    "lat": parse_latlon(parts[4]),
                    "lon": parse_latlon(parts[5]),
                    "wind_kt": int(parts[6]),
                    "pres_mb": int(parts[7]),
                }
            )
    return storms


def main() -> None:
    if not HURDAT_PATH.exists():
        raise FileNotFoundError(f"HURDAT2 file not found at {HURDAT_PATH}")
    if not NE10_PATH.exists():
        raise FileNotFoundError(f"Natural Earth 10m shapefile not found at {NE10_PATH}")

    nearest_country = load_country_lookup(NE10_PATH)
    storms = parse_hurdat2(HURDAT_PATH)

    storm_entries = []
    summary = {
        split: {
            "years": list(yrs),
            "systems": 0,
            "storm_strength": 0,
            "hurricanes": 0,
            "major_hurricanes": 0,
            "fixes_6h": 0,
            "landfalls": 0,
            "storms_with_landfall": 0,
            "us_landfalls": 0,
            "us_hurricane_landfalls": 0,
        }
        for split, yrs in [
            ("train", TRAIN_YEARS),
            ("val", VAL_YEARS),
            ("sealed_test", TEST_YEARS),
        ]
    }

    for st in storms:
        split = assign_split(st["year"])
        if split is None:
            continue

        recs = st["recs"]
        winds = [r["wind_kt"] for r in recs if r["wind_kt"] >= 0]
        max_wind = max(winds) if winds else -999
        statuses = {r["status"] for r in recs}

        is_storm_strength = max_wind >= 34
        is_hurricane = ("HU" in statuses) or (max_wind >= 64)
        is_major = max_wind >= 96
        n_fixes_6h = sum(1 for r in recs if r["time"] in SYNOPTIC_TIMES)

        l_recs = [r for r in recs if r["record_id"] == "L"]
        n_lf = len(l_recs)
        n_us_lf = 0
        n_us_hu_lf = 0
        for r in l_recs:
            country = nearest_country(r["lat"], r["lon"])
            if country == "United States of America":
                n_us_lf += 1
                if r["wind_kt"] >= 64 or r["status"] == "HU":
                    n_us_hu_lf += 1

        entry = {
            "storm_id": st["storm_id"],
            "name": st["name"],
            "year": st["year"],
            "split": split,
            "max_wind_kt": max_wind,
            "is_storm_strength": is_storm_strength,
            "is_hurricane": is_hurricane,
            "is_major": is_major,
            "n_records": len(recs),
            "n_fixes_6h": n_fixes_6h,
            "n_landfalls": n_lf,
            "n_us_landfalls": n_us_lf,
            "n_us_hurricane_landfalls": n_us_hu_lf,
        }
        storm_entries.append(entry)

        s = summary[split]
        s["systems"] += 1
        s["storm_strength"] += int(is_storm_strength)
        s["hurricanes"] += int(is_hurricane)
        s["major_hurricanes"] += int(is_major)
        s["fixes_6h"] += n_fixes_6h
        s["landfalls"] += n_lf
        s["storms_with_landfall"] += int(n_lf > 0)
        s["us_landfalls"] += n_us_lf
        s["us_hurricane_landfalls"] += n_us_hu_lf

    storm_entries.sort(key=lambda x: (x["year"], x["storm_id"]))

    # Deterministic SHA-256 of the storm-split assignment table
    canonical_table = json.dumps(storm_entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    split_table_sha256 = hashlib.sha256(canonical_table).hexdigest()

    manifest = {
        "schema_version": "hurricast.splits.v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "policy": {
            "split_unit": "season_year_and_storm_id",
            "train_years": list(TRAIN_YEARS),
            "val_years": list(VAL_YEARS),
            "sealed_test_years": list(TEST_YEARS),
            "excluded_incomplete_l_years": [1980, 1990],
            "prospective_holdout_year": 2026,
            "sealed_test_status": "LOCKED_UNTOUCHED",
            "sealed_test_rule": "NEVER evaluate, tune, inspect errors, or fit statistics on 2021-2025 until final model freeze.",
        },
        "source_digests": {
            "hurdat2_filename": HURDAT_PATH.name,
            "hurdat2_sha256": sha256_file(HURDAT_PATH),
            "hurdat2_bytes": HURDAT_PATH.stat().st_size,
            "ne10_shp_filename": NE10_PATH.name,
            "ne10_shp_sha256": sha256_file(NE10_PATH),
        },
        "split_table_sha256": split_table_sha256,
        "summary": summary,
        "storms": storm_entries,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(storm_entries)} storms)")
    print("HURDAT2 SHA-256:", manifest["source_digests"]["hurdat2_sha256"])
    print("Split table SHA-256:", split_table_sha256)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
