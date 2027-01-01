"""Phase 4 strict causality, imagery integrity, and zero-leakage unit tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hurricast.data.imagery import CausalImageryExtractor, CHANNEL_NAMES, GRID_H, GRID_W
from hurricast.models.features import YearlyImageryStore, load_dev_samples

IMAGERY_DIR = Path("/workspace/hurricast/processed/imagery_v1")
REPO_ROOT = Path("/workspace/hurricast/repo")


def test_imagery_anti_leakage_guards_block_sealed_test():
    with pytest.raises(ValueError, match="Anti-leakage guard"):
        load_dev_samples(min_year=2017, max_year=2021, allow_sealed_test=False)
    with pytest.raises(ValueError, match="Anti-leakage guard"):
        YearlyImageryStore(IMAGERY_DIR, years=[2020, 2021], allow_sealed_test=False)
    ext = CausalImageryExtractor()
    with pytest.raises(ValueError, match="Anti-leakage guard"):
        ext.build_yearly_archives(pd.DataFrame(), IMAGERY_DIR, years=[2021], allow_sealed_test=False)


def test_imagery_cache_has_zero_sealed_test_and_no_nan_explosion():
    if not (IMAGERY_DIR / "extraction_summary.json").exists():
        pytest.skip("Phase 4 imagery archives not yet built")

    # Prospective 2026 holdout must NEVER exist in imagery_v1
    assert not (IMAGERY_DIR / "hemisphere_2026.npy").exists(), "Prospective 2026 holdout found in imagery_v1!"

    # Before Phase 5 authorized unsealing, 2021-2025 must not exist; after Phase 5,
    # phase5_sealed_test_results.json documents the one-time zero-retraining unsealing.
    phase5_done = (REPO_ROOT / "manifests" / "phase5_sealed_test_results.json").exists()
    if not phase5_done:
        for y in range(2021, 2026):
            assert not (IMAGERY_DIR / f"hemisphere_{y}.npy").exists(), f"Sealed test year {y} found in imagery_v1!"

    summary = json.loads((IMAGERY_DIR / "extraction_summary.json").read_text(encoding="utf-8"))
    assert max(summary["years"]) <= 2020
    assert summary["sealed_test_status"] == "LOCKED_UNTOUCHED"

    for y in (2016, 2020):
        meta = json.loads((IMAGERY_DIR / f"timestamps_{y}.json").read_text(encoding="utf-8"))
        arr = np.load(IMAGERY_DIR / f"hemisphere_{y}.npy")
        assert arr.shape[1:] == (len(CHANNEL_NAMES), GRID_H, GRID_W)
        for c in range(10):
            assert meta["nan_frac_per_channel"][c] < 0.05, f"Channel {CHANNEL_NAMES[c]} NaN explosion in {y}"
        assert meta["nan_frac_per_channel"][10] < 0.35, f"OISST NaN explosion in {y}"


def test_phase4_manifests_strictly_val_only_and_frozen():
    res_fp = REPO_ROOT / "manifests" / "phase4_val_results.json"
    frz_fp = REPO_ROOT / "manifests" / "frozen_model_v1.json"
    if not res_fp.exists():
        pytest.skip("Phase 4 results not yet generated")
    r = json.loads(res_fp.read_text(encoding="utf-8"))
    assert r["split_evaluated"] == "val"
    assert r["years_evaluated"] == [2017, 2018, 2019, 2020]
    assert r["sealed_test_status"] == "LOCKED_UNTOUCHED"
    for m in ("OFCL", "H1", "H2", "H3", "H4_spread_only", "H4"):
        assert m in r["models"]

    f = json.loads(frz_fp.read_text(encoding="utf-8"))
    assert f["sealed_test_status"] == "LOCKED_UNTOUCHED"
    assert len(f["artifacts"]) >= 12
