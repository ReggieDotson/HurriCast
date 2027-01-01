"""Bulk causal hemisphere imagery extraction for HurriCast Phase 4 (Train 2001-2016 + Val 2017-2020).

Strictly excludes Sealed Test (2021-2025). Resumable per year.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hurricast.data.imagery import CausalImageryExtractor

SAMPLES_PATH = Path("/workspace/hurricast/processed/hurdat2_samples.parquet")
OUT_DIR = Path("/workspace/hurricast/processed/imagery_v1")
DEV_YEARS = list(range(2001, 2021))  # 2001-2016 Train + 2017-2020 Val; 2021-2025 SEALED


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(SAMPLES_PATH)
    # Hard anti-leakage assertion
    dev = df[df["year"].isin(DEV_YEARS)].copy()
    assert not (dev["split"] == "sealed_test").any(), "Sealed test rows leaked into dev extraction!"
    assert dev["year"].max() == 2020, "Max dev year must be 2020!"

    ext = CausalImageryExtractor()
    summary = ext.build_yearly_archives(
        samples_df=dev,
        out_dir=OUT_DIR,
        years=DEV_YEARS,
        allow_sealed_test=False,
        max_workers=24,
    )
    total_sec = time.time() - t0
    total_bytes = sum(v["bytes"] for v in summary.values())
    manifest = {
        "years": DEV_YEARS,
        "train_years": list(range(2001, 2017)),
        "val_years": list(range(2017, 2021)),
        "sealed_test_status": "LOCKED_UNTOUCHED",
        "total_bytes": total_bytes,
        "total_elapsed_sec": round(total_sec, 1),
        "per_year": summary,
    }
    (OUT_DIR / "extraction_summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DONE: {len(DEV_YEARS)} years, {total_bytes / 1e9:.2f} GB in {total_sec:.1f}s", flush=True)


if __name__ == "__main__":
    main()
