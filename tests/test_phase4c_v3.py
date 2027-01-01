"""Strict causality, anti-leakage, and Frozen v2/v3 SHA-256 integrity tests for Phase 4c."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hurricast.models.phase4c_features import (
    F1_TREND_COLS,
    F2_SKILL_COLS,
    F3_DEPTH_TROUGH_COLS,
    compute_v3_extra_features_for_split,
    load_phase4c_bundle,
)

REPO_ROOT = Path("/workspace/hurricast/repo")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_phase4c_blocks_sealed_test_flag():
    with pytest.raises(ValueError, match="NEVER touch Sealed Test"):
        load_phase4c_bundle(allow_sealed_test=True)


def test_phase4c_blocks_sealed_test_rows_in_feature_builder():
    df_bad = pd.DataFrame({
        "storm_id": ["AL012021"],
        "year": [2021],
        "t0_utc": [pd.Timestamp("2021-08-01T00:00:00Z")],
        "lat0": [20.0],
        "lon0": [-60.0],
        "wind0_kt": [65.0],
    })
    with pytest.raises(ValueError, match="Anti-leakage guard"):
        compute_v3_extra_features_for_split(
            df_bad, {}, np.ones((1, 5)), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        )


def test_v3_features_strict_causality_invariant_to_future_perturbation():
    """Perturbing ANY ATCF forecast, GEFS row, or synoptic imagery row with timestamp > t0_utc
    MUST NOT change a single F1, F2, or F3 feature computed at t0_utc."""
    t_m24 = pd.Timestamp("2019-09-01T00:00:00Z")
    t_m12 = pd.Timestamp("2019-09-01T12:00:00Z")
    t_m6 = pd.Timestamp("2019-09-01T18:00:00Z")
    t_now = pd.Timestamp("2019-09-02T00:00:00Z")
    t_fut6 = pd.Timestamp("2019-09-02T06:00:00Z")
    t_fut12 = pd.Timestamp("2019-09-02T12:00:00Z")

    df = pd.DataFrame({
        "storm_id": ["AL052019"],
        "year": [2019],
        "t0_utc": [t_now],
        "lat0": [26.5],
        "lon0": [-78.0],
        "wind0_kt": [120.0],
    })
    nhc_r = np.array([[70.0, 120.0, 180.0, 240.0, 320.0]])
    era5 = pd.DataFrame({"era5_shear_mag": [8.5]})

    # Synthetic ext_per_lead for t_now
    ext_per_lead = {}
    for tau in (24, 48, 72, 96, 120):
        d = {
            "tvcn_ux": [0.0],
            "tvcn_uy": [1.0],
            "bam_deep_shal_km": [110.0],
        }
        for m in ("AVNI", "HWFI", "AEMN", "CMCI", "UKMI_EGRI", "EMXI", "NVGI"):
            d[f"off_{m}_along_km"] = [15.0]
            d[f"off_{m}_cross_km"] = [-10.0]
            d[f"has_{m}"] = [1.0]
        ext_per_lead[tau] = pd.DataFrame(d)

    def _make_atcf_gefs_syn(future_bias: float):
        rows = []
        for ts, base_lat in [(t_m24, 25.0), (t_m12, 25.8), (t_m6, 26.2), (t_now, 26.5), (t_fut6, 27.0 + future_bias), (t_fut12, 27.5 + future_bias)]:
            for tech in ("TVCN", "AVNI", "HWFI", "EMXI", "DEEP_BAM", "SHAL_BAM"):
                for tau in (12, 24, 36, 48, 60, 72, 96, 120):
                    rows.append({
                        "storm_id": "AL052019",
                        "year": 2019,
                        "t0_utc": ts,
                        "tech": tech,
                        "tau_h": tau,
                        "fcst_lat": base_lat + 0.05 * tau + (0.2 if tech == "DEEP_BAM" else 0.0),
                        "fcst_lon": -78.0 - 0.02 * tau,
                    })
        ext_all = pd.DataFrame(rows)

        g_rows = []
        for ts, sp in [(t_m12, 100.0), (t_now, 90.0), (t_fut6, 90.0 + future_bias * 50.0)]:
            for tau in (24, 48, 72, 96, 120):
                g_rows.append({"storm_id": "AL052019", "year": 2019, "t0_utc": ts, "tau_h": tau, "gefs_spread_km": sp})
        gefs_df = pd.DataFrame(g_rows)

        syn_rows = [
            {"storm_id": "AL052019", "t0_utc": t_m12, "syn_wv_nw": 240.0, "syn_z_grad_ns": 12.0, "syn_z_grad_ew": -4.0, "syn_p_grad_ns": 3.0},
            {"storm_id": "AL052019", "t0_utc": t_now, "syn_wv_nw": 236.0, "syn_z_grad_ns": 15.0, "syn_z_grad_ew": -2.0, "syn_p_grad_ns": 4.0},
            {"storm_id": "AL052019", "t0_utc": t_fut12, "syn_wv_nw": 230.0 + future_bias * 100.0, "syn_z_grad_ns": 18.0 + future_bias * 100.0, "syn_z_grad_ew": future_bias * 50.0, "syn_p_grad_ns": future_bias * 50.0},
        ]
        syn_df = pd.DataFrame(syn_rows).set_index(["storm_id", "t0_utc"])
        return ext_all, gefs_df, syn_df

    e1, g1, s1 = _make_atcf_gefs_syn(future_bias=0.0)
    e2, g2, s2 = _make_atcf_gefs_syn(future_bias=99.0)

    out1 = compute_v3_extra_features_for_split(df, ext_per_lead, nhc_r, e1, g1, s1, era5)
    out2 = compute_v3_extra_features_for_split(df, ext_per_lead, nhc_r, e2, g2, s2, era5)

    all_cols = list(F1_TREND_COLS) + list(F2_SKILL_COLS) + list(F3_DEPTH_TROUGH_COLS)
    for tau in (24, 48, 72, 96, 120):
        for c in all_cols:
            v1 = float(out1[tau][c].iloc[0])
            v2 = float(out2[tau][c].iloc[0])
            if np.isnan(v1):
                assert np.isnan(v2), f"Future perturbation altered NaN in {c} at {tau}h"
            else:
                assert v1 == pytest.approx(v2, abs=0.0), f"CAUSALITY LEAK in {c} at {tau}h: {v1} vs {v2}"


def test_frozen_v2_and_v3_manifests_sha256_and_sealed_test_locked():
    for fn in ("manifests/frozen_model_v2.json", "manifests/frozen_model_v3.json"):
        fp = REPO_ROOT / fn
        assert fp.exists(), f"Missing manifest: {fn}"
        d = json.loads(fp.read_text(encoding="utf-8"))
        assert d["sealed_test_status"] == "LOCKED_UNTOUCHED"
        for name, info in d["checkpoints"].items():
            p = Path(info["path"])
            assert p.exists(), f"Missing checkpoint {p}"
            assert _sha256(p) == info["sha256"], f"SHA-256 mismatch for {fn}:{name}!"

    res = json.loads((REPO_ROOT / "manifests" / "phase4c_val_results.json").read_text(encoding="utf-8"))
    assert res["sealed_test_status"] == "LOCKED_UNTOUCHED"
    assert res["evaluated_split"] == "val_2017_2020_only"
