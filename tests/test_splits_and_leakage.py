"""Zero-leakage, causality, and SHA-256 manifest integrity tests for HurriCast."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from hurricast.data.atcf import parse_atcf_decks
from hurricast.data.hurdat2 import load_splits_manifest
from hurricast.data.imagery import (
    CHANNEL_NAMES,
    GRID_H,
    GRID_W,
    causal_era5_times,
    causal_gridsat_times,
    causal_oisst_date,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "manifests/splits_v1.json"
SAMPLES_PATH = Path("/workspace/hurricast/processed/hurdat2_samples.parquet")
ATCF_PATH = Path("/workspace/hurricast/processed/atcf_forecasts_2001_2020.parquet")
PHASE3_PATH = REPO_ROOT / "manifests/phase3_val_baselines.json"


def test_splits_manifest_sha256_integrity():
    manifest = load_splits_manifest(MANIFEST_PATH)
    assert manifest["schema_version"] == "hurricast.splits.v1"
    assert manifest["policy"]["sealed_test_status"] == "LOCKED_UNTOUCHED"

    # Recompute canonical table digest explicitly
    canonical = json.dumps(manifest["storms"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == manifest["split_table_sha256"]

    # Verify exact summary counts against Phase 1 audit
    assert manifest["summary"]["train"]["systems"] == 402
    assert manifest["summary"]["train"]["storm_strength"] == 355
    assert manifest["summary"]["train"]["landfalls"] == 343
    assert manifest["summary"]["train"]["us_landfalls"] == 131

    assert manifest["summary"]["val"]["systems"] == 85
    assert manifest["summary"]["val"]["storm_strength"] == 80
    assert manifest["summary"]["val"]["landfalls"] == 79
    assert manifest["summary"]["val"]["us_landfalls"] == 32

    assert manifest["summary"]["sealed_test"]["systems"] == 89
    assert manifest["summary"]["sealed_test"]["storm_strength"] == 86
    assert manifest["summary"]["sealed_test"]["landfalls"] == 82
    assert manifest["summary"]["sealed_test"]["us_landfalls"] == 29


def test_zero_storm_and_year_overlap_across_splits():
    manifest = load_splits_manifest(MANIFEST_PATH)
    by_split = {"train": [], "val": [], "sealed_test": []}
    for s in manifest["storms"]:
        by_split[s["split"]].append(s)

    train_ids = {s["storm_id"] for s in by_split["train"]}
    val_ids = {s["storm_id"] for s in by_split["val"]}
    test_ids = {s["storm_id"] for s in by_split["sealed_test"]}

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    train_yrs = {s["year"] for s in by_split["train"]}
    val_yrs = {s["year"] for s in by_split["val"]}
    test_yrs = {s["year"] for s in by_split["sealed_test"]}

    assert max(train_yrs) == 2016 and min(train_yrs) == 1991
    assert max(val_yrs) == 2020 and min(val_yrs) == 2017
    assert max(test_yrs) == 2025 and min(test_yrs) == 2021
    assert train_yrs.isdisjoint(val_yrs)
    assert train_yrs.isdisjoint(test_yrs)
    assert val_yrs.isdisjoint(test_yrs)
    assert 2026 not in (train_yrs | val_yrs | test_yrs)


def test_hurdat2_samples_strict_timestamp_causality():
    if not SAMPLES_PATH.exists():
        pytest.skip("Processed hurdat2_samples.parquet not present")
    df = pd.read_parquet(SAMPLES_PATH)

    # Zero storm-ID overlap in sample table
    splits = {sp: set(g["storm_id"].unique()) for sp, g in df.groupby("split")}
    assert splits["train"].isdisjoint(splits["val"])
    assert splits["train"].isdisjoint(splits["sealed_test"])
    assert splits["val"].isdisjoint(splits["sealed_test"])

    # Every target timestamp must be strictly > t0_utc
    for tau in (24, 48, 72, 96, 120):
        col = f"target_time_{tau}h"
        valid = df[col].notna()
        assert (df.loc[valid, col] > df.loc[valid, "t0_utc"]).all()
        assert ((df.loc[valid, col] - df.loc[valid, "t0_utc"]) == pd.Timedelta(hours=tau)).all()

    # First landfall timestamp must be strictly > t0_utc and <= t0_utc + 120h
    lf_valid = df["first_lf_time_utc"].notna()
    assert (df.loc[lf_valid, "first_lf_time_utc"] > df.loc[lf_valid, "t0_utc"]).all()
    assert (df.loc[lf_valid, "first_lf_lead_h"] > 0.0).all()
    assert (df.loc[lf_valid, "first_lf_lead_h"] <= 120.0).all()


def test_atcf_anti_leakage_guard_blocks_sealed_test():
    with pytest.raises(ValueError, match="Anti-leakage guard"):
        parse_atcf_decks("/workspace/hurricast/raw/atcf/all", years=range(2020, 2022), allow_sealed_test=False)

    if ATCF_PATH.exists():
        df = pd.read_parquet(ATCF_PATH)
        assert (df["year"] <= 2020).all(), "ATCF dev table must never contain 2021-2025 sealed test!"


def test_imagery_feature_timestamps_strictly_causal():
    t0 = datetime(2017, 8, 25, 12, 0, tzinfo=timezone.utc)
    gs_times = causal_gridsat_times(t0)
    e5_times = causal_era5_times(t0)
    sst_day = causal_oisst_date(t0)

    assert all(t <= t0 for t in gs_times)
    assert all(t <= t0 for t in e5_times)
    assert sst_day < t0.date()
    assert len(CHANNEL_NAMES) == 11
    assert (GRID_H, GRID_W) == (64, 128)


def test_phase3_baselines_only_evaluated_on_validation():
    if not PHASE3_PATH.exists():
        pytest.skip("Phase 3 baseline manifest not yet generated")
    r = json.loads(PHASE3_PATH.read_text(encoding="utf-8"))
    assert r["split_evaluated"] == "val"
    assert r["years_evaluated"] == [2017, 2018, 2019, 2020]
    assert r["sealed_test_status"] == "LOCKED_UNTOUCHED"
