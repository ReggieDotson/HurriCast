"""Operational causality, SHA-256 integrity, suppression, and coherence tests for HurriCast v4-Live."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import joblib
import pytest

from hurricast.live import HurriCastV4LiveEngine
from hurricast.models.features import LEADS_H
from hurricast.models.v4_live import FROZEN_V4_DIR
from hurricast.models.v4_live_features import assert_operational_feature_names

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_v4_live_manifest_and_zero_retrospective_inputs():
    m = json.loads((REPO_ROOT / "manifests" / "frozen_model_v4_live.json").read_text())
    contract = m["operational_contract"]
    assert contract["uses_era5"] is False
    assert contract["uses_oisst"] is False
    assert contract["uses_h2_h3_cnn"] is False
    assert contract["uses_hurdat2_inputs"] is False
    assert contract["uses_ofcl_inputs"] is False
    assert contract["uses_hcca_inputs"] is False
    assert contract["initial_state_source"].startswith("CARQ")
    assert contract["f2_verification_truth"].startswith("CARQ")

    for tau in LEADS_H:
        ckpt = joblib.load(FROZEN_V4_DIR / f"v4_live_tau{tau}h.joblib")
        assert_operational_feature_names(ckpt["regime_cols"])
        assert_operational_feature_names(ckpt["track_cols"])
        assert_operational_feature_names(ckpt["unc_cols"])
        assert_operational_feature_names(ckpt["lf_cols"])


def test_assert_operational_feature_names_blocks_forbidden():
    for bad in ("era5_u500", "oisst_anom", "h2_prob_us", "OFCL_lat_24h", "HCCA_lon_48h", "hurdat_lat0"):
        with pytest.raises(ValueError):
            assert_operational_feature_names(["carq_lat0", bad])


def test_live_engine_sha256_and_hard_suppression():
    eng = HurriCastV4LiveEngine(verify_checksums=True)

    # Empty input -> SUPPRESSED
    r_empty = eng.forecast_from_atcf_lines([], storm_id="AL992026")
    assert r_empty["status"] == "SUPPRESSED"
    assert "nhc.noaa.gov" in r_empty["official_nhc_url"]

    # Out-of-bounds CARQ (Pacific / South Hemisphere) -> SUPPRESSED
    oob_line = "AL, 99, 2026090100, 01, CARQ,   0, 150S,  800W,  35, 1005, TS,  34, NEQ, 0, 0, 0, 0"
    r_oob = eng.forecast_from_atcf_lines([oob_line], storm_id="AL992026", t0_utc="2026-09-01T00:00:00Z")
    assert r_oob["status"] == "SUPPRESSED"
    assert "outside Atlantic" in r_oob["reason"]


def test_live_engine_strict_temporal_causality_and_coherence():
    eng = HurriCastV4LiveEngine(verify_checksums=True)
    fp = Path("/workspace/hurricast/raw/atcf/all/2024/aal142024.dat.gz")
    if not fp.exists():
        pytest.skip("Local raw ATCF archive not present")

    with gzip.open(fp, "rt") as f:
        all_lines = f.readlines()

    # Run with full storm file (contains future cycles after 2024-10-08T00Z)
    res_full = eng.forecast_from_atcf_lines(all_lines, storm_id="AL142024", t0_utc="2024-10-08T00:00:00Z", storm_name="Milton")
    # Run with strictly truncated file (lines with date <= 2024100800 only)
    trunc_lines = [ln for ln in all_lines if len(ln.split(",")) > 2 and ln.split(",")[2].strip() <= "2024100800"]
    res_trunc = eng.forecast_from_atcf_lines(trunc_lines, storm_id="AL142024", t0_utc="2024-10-08T00:00:00Z", storm_name="Milton")

    assert res_full["status"] == "OK"
    assert res_trunc["status"] == "OK"
    assert res_full["hurricast_track"] == res_trunc["hurricast_track"]

    # Check monotonic landfall probabilities and US <= Any coherence
    pts = res_full["hurricast_track"][1:]
    for i in range(len(pts)):
        assert pts[i]["prob_us_lf"] <= pts[i]["prob_all_lf"] + 1e-6
        if i > 0:
            assert pts[i]["prob_us_lf"] >= pts[i - 1]["prob_us_lf"] - 1e-6
            assert pts[i]["prob_all_lf"] >= pts[i - 1]["prob_all_lf"] - 1e-6


def test_phase6_paired_arithmetic_and_coherence_manifest():
    p6 = json.loads((REPO_ROOT / "manifests" / "phase6_v4_live_results.json").read_text())
    te = p6["test_2021_2025_v4_live"]
    assert p6["bootstrap_B"] == 5000
    assert te["coherence_audit"]["monotonic_any_lf_rate"] == 1.0
    assert te["coherence_audit"]["monotonic_us_lf_rate"] == 1.0
    assert te["coherence_audit"]["us_le_any_rate"] == 1.0

    for tau in ("24", "48", "72", "96", "120"):
        row = te["track_vs_ofcl"][tau]
        assert abs((row["mean_a"] - row["mean_b"]) - row["diff"]) < 1e-3
        w = te["cone_ellipse_vs_ofcl"][tau]["winkler"]
        assert abs((w["mean_a"] - w["mean_b"]) - w["diff"]) < 1e-3
