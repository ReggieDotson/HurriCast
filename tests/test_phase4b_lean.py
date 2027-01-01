"""Zero-leakage and Phase 4b lean refinement unit tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hurricast.data.atcf_extended import parse_atcf_extended_and_gefs
from hurricast.data.era5_steering import extract_era5_steering_for_samples
from hurricast.eval.phase4b_eval import (
    make_oriented_ellipse_polygon,
    radial_winkler_score_km,
)
from hurricast.models.phase4b_lean import _causal_conformal_scales

REPO_ROOT = Path("/workspace/hurricast/repo")


def test_sealed_test_blocked_in_atcf_extended():
    with pytest.raises(ValueError, match="Anti-leakage guard"):
        parse_atcf_extended_and_gefs(years=[2021], allow_sealed_test=False)


def test_sealed_test_blocked_in_era5_steering():
    df_bad = pd.DataFrame({
        "storm_id": ["AL012021"],
        "year": [2021],
        "t0_utc": [pd.Timestamp("2021-08-01T00:00:00Z")],
        "lat0": [20.0],
        "lon0": [-60.0],
    })
    with pytest.raises(ValueError, match="Anti-leakage guard"):
        extract_era5_steering_for_samples(df_bad, allow_sealed_test=False)


def test_processed_phase4b_datasets_have_no_sealed_years_and_no_nans():
    for fn in (
        "/workspace/hurricast/processed/atcf_extended_2001_2020.parquet",
        "/workspace/hurricast/processed/gefs_spread_2001_2020.parquet",
        "/workspace/hurricast/processed/era5_steering_2008_2020.parquet",
    ):
        p = Path(fn)
        assert p.exists(), f"Missing processed file: {fn}"
        df = pd.read_parquet(p)
        assert int(df["year"].max()) <= 2020, f"Sealed test year leaked into {fn}!"
        if "era5_steering" in fn:
            assert not df.isna().any().any(), f"NaNs found in {fn}!"


def test_causal_conformal_rolling_uses_strictly_prior_years():
    # Construct synthetic scores where year 2018 has huge scores (100.0)
    # Year 2017 and 2018 rolling q67 MUST NOT see 2018's scores; only 2019+ can see 2018!
    scores_tr = np.ones(100)
    years_tr = np.full(100, 2015, dtype=np.int32)
    mask_tr = np.ones(100, dtype=bool)

    scores_va = np.array([1.0] * 50 + [100.0] * 100 + [1.0] * 50)
    years_va = np.array([2017] * 50 + [2018] * 100 + [2019] * 50, dtype=np.int32)
    mask_va = np.ones(200, dtype=bool)

    q_stat, q_roll = _causal_conformal_scales(scores_tr, years_tr, mask_tr, scores_va, years_va, mask_va)
    assert abs(q_stat - 1.0) < 1e-6
    assert abs(q_roll[2017] - 1.0) < 1e-6
    assert abs(q_roll[2018] - 1.0) < 1e-6
    assert q_roll[2019] > 1.0  # Now allowed to see strictly prior year 2018


def test_oriented_ellipse_and_winkler_geometry():
    poly = make_oriented_ellipse_polygon(25.0, -80.0, a_along_km=200.0, b_cross_km=100.0, ux=0.0, uy=1.0)
    assert poly.is_valid and poly.area > 0
    cap_in, w_in = radial_winkler_score_km(50.0, 20.0, 200.0, 100.0)
    cap_out, w_out = radial_winkler_score_km(300.0, 0.0, 200.0, 100.0)
    assert cap_in == 1.0 and cap_out == 0.0
    assert w_out > w_in


def test_phase4b_manifests_report_sealed_test_locked():
    for fn in ("manifests/phase4b_val_results.json", "manifests/frozen_model_v2.json"):
        fp = REPO_ROOT / fn
        if fp.exists():
            d = json.loads(fp.read_text(encoding="utf-8"))
            assert d["sealed_test_status"] == "LOCKED_UNTOUCHED"
