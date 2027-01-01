"""Train-OOF (2008-2016) ablation of HurriCast v3 feature families (F1, F2, F3) before Validation evaluation."""
from __future__ import annotations

import time
import numpy as np

from hurricast.data.geo import haversine_km
from hurricast.models.features import LEADS_H
from hurricast.models.phase4c_features import (
    F1_TREND_COLS,
    F2_SKILL_COLS,
    F3_DEPTH_TROUGH_COLS,
    load_phase4c_bundle,
)
from hurricast.models.phase4c_v3 import predict_from_frozen_v2, train_and_predict_phase4c


def main() -> None:
    t0 = time.time()
    bundle = load_phase4c_bundle(allow_sealed_test=False)
    print(f"Loaded Phase 4c bundle in {time.time() - t0:.1f}s | tr={len(bundle['df_tr'])}, va={len(bundle['df_va'])}", flush=True)

    # Check feature coverage on Train 72h
    ex72 = bundle["v3_tr"][72]
    print("\n=== Train 72h v3 Feature Coverage (finite %, nonzero %, std) ===")
    for fam, cols in [("F1", F1_TREND_COLS), ("F2", F2_SKILL_COLS), ("F3", F3_DEPTH_TROUGH_COLS)]:
        for c in cols:
            v = ex72[c].to_numpy()
            nn = 100.0 * np.isfinite(v).mean()
            nz = 100.0 * (np.isfinite(v) & (v != 0)).mean()
            print(f"  {fam} {c:30s}: finite={nn:5.1f}%, nonzero={nz:5.1f}%, std={np.nanstd(v):.3f}")

    # Verify exact parity between frozen v2 checkpoints and v2 reproduction
    v2_frozen = predict_from_frozen_v2(bundle)
    v2_repro = train_and_predict_phase4c(bundle, enable_f1=False, enable_f2=False, enable_f3=False, tag="v2_repro")
    max_lat_diff = float(np.nanmax(np.abs(v2_frozen["val_lat"] - v2_repro["val_lat"])))
    max_a_diff = float(np.nanmax(np.abs(v2_frozen["val_cones"]["ellipse_rolling"]["a"] - v2_repro["val_cones"]["ellipse_rolling"]["a"])))
    max_us_diff = float(np.nanmax(np.abs(v2_frozen["val_prob_us"] - v2_repro["val_prob_us"])))
    print(f"\nFrozen v2 parity check: max_lat_diff={max_lat_diff:.2e}, max_a_diff={max_a_diff:.2e}, max_us_diff={max_us_diff:.2e}", flush=True)

    configs = [
        ("v2_Base",   False, False, False),
        ("v2+F1",     True,  False, False),
        ("v2+F2",     False, True,  False),
        ("v2+F3",     False, False, True),
        ("v2+F1+F2",  True,  True,  False),
        ("v2+F1+F3",  True,  False, True),
        ("v2+F2+F3",  False, True,  True),
        ("v3_Full",   True,  True,  True),
    ]
    runs = {"v2_Base": v2_repro}
    for name, f1, f2, f3 in configs[1:]:
        runs[name] = train_and_predict_phase4c(bundle, enable_f1=f1, enable_f2=f2, enable_f3=f3, tag=name)

    # Also test 50/50 OOF track blend of v2_Base + v3_Full
    df_tr = bundle["df_tr"]
    blend_trks = []
    for k, tau in enumerate(LEADS_H):
        bl_lat = 0.5 * runs["v2_Base"]["oof_lat"][:, k] + 0.5 * runs["v3_Full"]["oof_lat"][:, k]
        bl_lon = 0.5 * runs["v2_Base"]["oof_lon"][:, k] + 0.5 * runs["v3_Full"]["oof_lon"][:, k]
        t_lat = df_tr[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        t_lon = df_tr[f"lon_{tau}h"].to_numpy(dtype=np.float64)
        m = np.isfinite(bl_lat) & np.isfinite(t_lat)
        blend_trks.append(float(np.mean(haversine_km(bl_lat[m], bl_lon[m], t_lat[m], t_lon[m]))))

    print("\n=== TRAIN OOF (2008-2016) TRACK MAE (km) ===")
    print(f"{'Model':12s} | {'24h':>7s} {'48h':>7s} {'72h':>7s} {'96h':>7s} {'120h':>7s} | {'Mean':>7s} | {'d_vs_v2':>8s}")
    base_trks = [runs["v2_Base"]["meta"]["leads"][str(t)]["m4_oof_mae_km"] for t in LEADS_H]
    base_mean = float(np.mean(base_trks))
    for name, _, _, _ in configs:
        vals = [runs[name]["meta"]["leads"][str(t)]["m4_oof_mae_km"] for t in LEADS_H]
        m = float(np.mean(vals))
        print(f"{name:12s} | {vals[0]:7.2f} {vals[1]:7.2f} {vals[2]:7.2f} {vals[3]:7.2f} {vals[4]:7.2f} | {m:7.2f} | {m - base_mean:+8.2f}")
    bm = float(np.mean(blend_trks))
    print(f"{'v2+v3_Blend':12s} | {blend_trks[0]:7.2f} {blend_trks[1]:7.2f} {blend_trks[2]:7.2f} {blend_trks[3]:7.2f} {blend_trks[4]:7.2f} | {bm:7.2f} | {bm - base_mean:+8.2f}")

    print("\n=== TRAIN OOF (2008-2016) ELLIPSE WINKLER (km) ===")
    print(f"{'Model':12s} | {'24h':>7s} {'48h':>7s} {'72h':>7s} {'96h':>7s} {'120h':>7s} | {'Mean':>7s} | {'d_vs_v2':>8s}")
    base_w = [runs["v2_Base"]["meta"]["leads"][str(t)]["oof_ell_winkler_km"] for t in LEADS_H]
    base_wm = float(np.mean(base_w))
    for name, _, _, _ in configs:
        vals = [runs[name]["meta"]["leads"][str(t)]["oof_ell_winkler_km"] for t in LEADS_H]
        m = float(np.mean(vals))
        print(f"{name:12s} | {vals[0]:7.2f} {vals[1]:7.2f} {vals[2]:7.2f} {vals[3]:7.2f} {vals[4]:7.2f} | {m:7.2f} | {m - base_wm:+8.2f}")

    print("\n=== TRAIN OOF (2008-2016) US LANDFALL BRIER ===")
    print(f"{'Model':12s} | {'24h':>7s} {'48h':>7s} {'72h':>7s} {'96h':>7s} {'120h':>7s} | {'Mean':>7s} | {'d_vs_v2':>8s}")
    base_b = [runs["v2_Base"]["meta"]["leads"][str(t)]["oof_brier_us"] for t in LEADS_H]
    base_bm = float(np.mean(base_b))
    for name, _, _, _ in configs:
        vals = [runs[name]["meta"]["leads"][str(t)]["oof_brier_us"] for t in LEADS_H]
        m = float(np.mean(vals))
        print(f"{name:12s} | {vals[0]:7.5f} {vals[1]:7.5f} {vals[2]:7.5f} {vals[3]:7.5f} {vals[4]:7.5f} | {m:7.5f} | {m - base_bm:+8.5f}")

    print("\n=== TRAIN OOF (2008-2016) ALL-BASIN LANDFALL BRIER ===")
    print(f"{'Model':12s} | {'24h':>7s} {'48h':>7s} {'72h':>7s} {'96h':>7s} {'120h':>7s} | {'Mean':>7s} | {'d_vs_v2':>8s}")
    base_ba = [runs["v2_Base"]["meta"]["leads"][str(t)]["oof_brier_lf"] for t in LEADS_H]
    base_bam = float(np.mean(base_ba))
    for name, _, _, _ in configs:
        vals = [runs[name]["meta"]["leads"][str(t)]["oof_brier_lf"] for t in LEADS_H]
        m = float(np.mean(vals))
        print(f"{name:12s} | {vals[0]:7.5f} {vals[1]:7.5f} {vals[2]:7.5f} {vals[3]:7.5f} {vals[4]:7.5f} | {m:7.5f} | {m - base_bam:+8.5f}")


if __name__ == "__main__":
    main()
