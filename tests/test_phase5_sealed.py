"""Phase 5 sealed out-of-sample test integrity, SHA-256 checksum, and schema tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path("/workspace/hurricast/repo")
P5_RESULTS_FP = REPO_ROOT / "manifests" / "phase5_sealed_test_results.json"
REPLAY_FP = REPO_ROOT / "manifests" / "replay_examples_2021_2025.json"
FROZEN_V2_FP = REPO_ROOT / "manifests" / "frozen_model_v2.json"
FROZEN_V3_FP = REPO_ROOT / "manifests" / "frozen_model_v3.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_phase5_zero_retraining_and_schema():
    data = json.loads(P5_RESULTS_FP.read_text(encoding="utf-8"))
    assert data["retraining_performed"] is False
    assert data["sealed_years"] == [2021, 2022, 2023, 2024, 2025]
    assert data["bootstrap_B"] == 2000

    required_models = {
        "NHC_OFCL",
        "TVCN",
        "HurriCast_v2_static",
        "HurriCast_v2_rolling",
        "HurriCast_v3_static",
        "HurriCast_v3_rolling",
    }
    assert required_models.issubset(set(data["models"].keys()))

    for m in required_models:
        for section in ("track", "cone", "landfall_all", "landfall_us"):
            assert section in data["models"][m]
            for lead in ("24", "48", "72", "96", "120"):
                assert lead in data["models"][m][section]

    wd = data["winner_decision"]
    assert wd["winner"] == "HurriCast_v3"
    assert wd["v3_track_leads_won_of_5"] == 5
    assert wd["v3_winkler_leads_won_of_5"] == 5
    assert wd["mean_track_delta_v3_minus_v2_km"] < 0
    assert wd["mean_winkler_delta_v3_minus_v2_km"] < 0

    assert "forensic_data_quality_audit" in data
    assert "yearly_breakdown" in data
    assert set(data["yearly_breakdown"].keys()) == {"2021", "2022", "2023", "2024", "2025"}
    assert len(data["major_storm_case_studies"]) >= 9


def test_phase5_frozen_v2_and_v3_sha256_match_on_disk():
    p5 = json.loads(P5_RESULTS_FP.read_text(encoding="utf-8"))
    audit = p5["checksum_audit"]["checkpoints"]

    for label, manifest_fp, prefix in (
        ("v2", FROZEN_V2_FP, "v2"),
        ("v3", FROZEN_V3_FP, "v3"),
    ):
        m = json.loads(manifest_fp.read_text(encoding="utf-8"))
        assert len(m["checkpoints"]) == 5
        for fname, meta in m["checkpoints"].items():
            fp = Path(meta["path"])
            assert fp.exists(), f"Missing frozen {label} checkpoint: {fp}"
            actual = _sha256(fp)
            assert actual == meta["sha256"], f"SHA-256 mismatch on disk for {fname}"
            audit_key = f"{prefix}/{fname}"
            assert audit_key in audit
            assert audit[audit_key]["verified"] is True
            assert audit[audit_key]["sha256"] == actual


def test_replay_examples_2021_2025_schema():
    rep = json.loads(REPLAY_FP.read_text(encoding="utf-8"))
    assert rep["winner_model"] in ("HurriCast_v3", "HurriCast_v4_Live")
    assert isinstance(rep["replays"], list) and len(rep["replays"]) >= 3
    required_keys = {
        "id",
        "is_historical_replay",
        "banner_label",
        "storm_id",
        "name",
        "year",
        "t0_utc",
        "hurricast_track",
        "hurricast_cone_rings",
        "ofcl_track",
        "ofcl_cone_rings",
        "observed_future_track",
    }
    for item in rep["replays"]:
        assert required_keys.issubset(set(item.keys()))
        assert item["is_historical_replay"] is True
        assert 2021 <= int(item["year"]) <= 2025
