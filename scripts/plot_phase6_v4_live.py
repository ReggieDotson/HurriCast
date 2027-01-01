"""Generate publication-grade Phase 6b figures for HurriCast v4-Live monograph."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path("/workspace/hurricast/repo")
FIG_DIR = REPO / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

p6 = json.loads((REPO / "manifests" / "phase6_v4_live_results.json").read_text())
replays = json.loads((REPO / "manifests" / "replay_examples_2021_2025.json").read_text())["replays"]
te = p6["test_2021_2025_v4_live"]
leads = [24, 48, 72, 96, 120]
x = np.arange(len(leads))

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
})

# ---- Figure 1: 4-Panel Operational Summary (2021-2025, B=5,000) ----
fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8), dpi=180)

# Panel A: Track MAE delta vs OFCL and TVCN with 95% CI
ax = axes[0, 0]
d_ofcl = [te["track_3way_homogeneous"][str(t)]["diff_vs_ofcl"]["diff"] for t in leads]
lo_o = [te["track_3way_homogeneous"][str(t)]["diff_vs_ofcl"]["ci95_low"] for t in leads]
hi_o = [te["track_3way_homogeneous"][str(t)]["diff_vs_ofcl"]["ci95_high"] for t in leads]
d_tvcn = [te["track_3way_homogeneous"][str(t)]["diff_vs_tvcn"]["diff"] for t in leads]
lo_t = [te["track_3way_homogeneous"][str(t)]["diff_vs_tvcn"]["ci95_low"] for t in leads]
hi_t = [te["track_3way_homogeneous"][str(t)]["diff_vs_tvcn"]["ci95_high"] for t in leads]

w = 0.34
ax.axhline(0, color="#333", lw=1.0, ls="--")
ax.bar(x - w/2, d_ofcl, width=w, color="#1d4ed8", alpha=0.88, label="v4-Live minus NHC OFCL")
ax.errorbar(x - w/2, d_ofcl, yerr=[np.array(d_ofcl)-np.array(lo_o), np.array(hi_o)-np.array(d_ofcl)], fmt="none", ecolor="#0f172a", capsize=3, lw=1.1)
ax.bar(x + w/2, d_tvcn, width=w, color="#0d9488", alpha=0.88, label="v4-Live minus TVCN")
ax.errorbar(x + w/2, d_tvcn, yerr=[np.array(d_tvcn)-np.array(lo_t), np.array(hi_t)-np.array(d_tvcn)], fmt="none", ecolor="#0f172a", capsize=3, lw=1.1)
ax.set_xticks(x); ax.set_xticklabels([f"{t}h" for t in leads])
ax.set_ylabel("Paired Track MAE Difference (km; < 0 better)")
ax.set_title("(a) 3-Way Homogeneous Track MAE Delta (2021-2025)")
ax.legend(frameon=True, fontsize=8.5, loc="lower left")

# Panel B: Oriented Ellipse Radial Winkler % Reduction vs OFCL & Circle Ablation
ax = axes[0, 1]
w_ell = [te["cone_ellipse_vs_ofcl"][str(t)]["winkler"]["pct_change"] for t in leads]
w_cir = [te["cone_circle_vs_ofcl"][str(t)]["winkler"]["pct_change"] for t in leads]
ax.axhline(0, color="#333", lw=1.0, ls="--")
ax.bar(x - w/2, w_ell, width=w, color="#7c3aed", alpha=0.9, label="v4-Live Oriented Ellipse vs OFCL")
ax.bar(x + w/2, w_cir, width=w, color="#94a3b8", alpha=0.85, label="v4-Live Isotropic Circle vs OFCL")
for i, v in enumerate(w_ell):
    ax.text(x[i] - w/2, v - 1.2, f"{v:.1f}%", ha="center", va="top", fontsize=8, fontweight="bold", color="#4c1d95")
ax.set_xticks(x); ax.set_xticklabels([f"{t}h" for t in leads])
ax.set_ylabel("Radial Winkler Change vs OFCL (%; < 0 better)")
ax.set_title("(b) Dynamic Cone Skill: Oriented Ellipse vs Circle")
ax.set_ylim(-22, 3)
ax.legend(frameon=True, fontsize=8.5, loc="lower right")

# Panel C: Recurving-Storm Capture (v4-Live vs OFCL) + US Coastal Span Reduction
ax = axes[1, 0]
rc_v4 = [100 * te["cone_ellipse_vs_ofcl"][str(t)]["recurving_capture"]["model"] for t in leads]
rc_of = [100 * te["cone_ellipse_vs_ofcl"][str(t)]["recurving_capture"]["ofcl"] for t in leads]
ax.axhline(67.0, color="#dc2626", lw=1.1, ls=":", label="67% Target Capture")
ax.plot(leads, rc_v4, "o-", color="#1d4ed8", lw=2.2, ms=6, label="v4-Live Oriented Ellipse")
ax.plot(leads, rc_of, "s--", color="#ea580c", lw=2.0, ms=6, label="NHC OFCL Circular Cone")
for t, a_v, b_v in zip(leads, rc_v4, rc_of):
    ax.text(t, a_v + 1.6, f"{a_v:.1f}%", ha="center", fontsize=8, color="#1d4ed8", fontweight="bold")
    ax.text(t, b_v - 3.2, f"{b_v:.1f}%", ha="center", fontsize=8, color="#c2410c")
ax.set_xticks(leads); ax.set_xticklabels([f"{t}h" for t in leads])
ax.set_ylim(38, 82)
ax.set_ylabel("Capture Rate on Recurving Storms (%)")
ax.set_title("(c) Recurving-Storm 67% Cone Capture (2021-2025)")
ax.legend(frameon=True, fontsize=8.5, loc="lower left")

# Panel D: Landfall Brier Skill Reduction (US & Any-Basin)
ax = axes[1, 1]
b_us = [te["landfall_us_vs_ofcl"][str(t)]["brier"]["pct_change"] for t in leads]
b_all = [te["landfall_all_vs_ofcl"][str(t)]["brier"]["pct_change"] for t in leads]
ax.axhline(0, color="#333", lw=1.0, ls="--")
ax.bar(x - w/2, b_us, width=w, color="#059669", alpha=0.9, label="US Landfall Brier vs OFCL")
ax.bar(x + w/2, b_all, width=w, color="#0284c7", alpha=0.85, label="Any-Basin Landfall Brier vs OFCL")
for i, v in enumerate(b_us):
    ax.text(x[i] - w/2, v - 1.5, f"{v:.0f}%", ha="center", va="top", fontsize=8, color="#065f46", fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels([f"{t}h" for t in leads])
ax.set_ylabel("Brier Score Change vs OFCL Comparator (%; < 0 better)")
ax.set_title("(d) Monotonic Landfall Probability Skill (100% Coherent)")
ax.set_ylim(-52, 5)
ax.legend(frameon=True, fontsize=8.5, loc="lower left")

fig.suptitle("HurriCast v4-Live (100% Operational: CARQ + Live ATCF/GEFS, ZERO ERA5/HURDAT2) — 2021-2025 Evaluation (B = 5,000)", fontsize=11.5, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.965])
fig.savefig(FIG_DIR / "phase6_v4_live_summary.png", dpi=180)
plt.close(fig)

# ---- Figure 2: Leave-One-Season-Out Stability + Operational Replay Tracks (Ian & Milton) ----
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=180)

# Panel A: LOSO Winkler Delta Heatmap
ax = axes[0]
years = [2021, 2022, 2023, 2024, 2025]
mat = np.zeros((len(years), len(leads)))
for i, y in enumerate(years):
    for j, t in enumerate(leads):
        mat[i, j] = te["leave_one_season_out_vs_ofcl"][str(t)][f"drop_{y}"]["winkler_diff_km"]
im = ax.imshow(mat, cmap="YlGnBu_r", aspect="auto")
ax.set_xticks(range(len(leads))); ax.set_xticklabels([f"{t}h" for t in leads])
ax.set_yticks(range(len(years))); ax.set_yticklabels([f"Drop {y}" for y in years])
for i in range(len(years)):
    for j in range(len(leads)):
        ax.text(j, i, f"{mat[i, j]:+.1f}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")
ax.set_title("(a) Leave-One-Season-Out Ellipse Winkler Delta vs OFCL (km)")
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Delta Winkler (km; < 0 better)")

# Panel B: Operational v4-Live Replay — Hurricane Ian (2022) & Hurricane Milton (2024)
ax = axes[1]
colors = {"Ian": ("#1d4ed8", "#93c5fd"), "Milton": ("#7c3aed", "#c4b5fd")}
for rep in replays:
    nm = rep["name"]
    if nm not in colors:
        continue
    c_main, c_fill = colors[nm]
    # Plot HurriCast v4-Live cone polygon
    geom = rep["hurricast_cone_geojson"]
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    for poly in polys:
        ring = np.array(poly[0])
        ax.fill(ring[:, 0], ring[:, 1], color=c_fill, alpha=0.35, edgecolor=c_main, lw=1.4, label=f"{nm}: v4-Live Cone" if poly is polys[0] else None)
    # Plot OFCL cone outline
    ogeom = rep["ofcl_cone_geojson"]
    opolys = [ogeom["coordinates"]] if ogeom["type"] == "Polygon" else ogeom["coordinates"]
    for poly in opolys:
        ring = np.array(poly[0])
        ax.plot(ring[:, 0], ring[:, 1], color="#ea580c", lw=1.1, ls="--", alpha=0.85, label=f"{nm}: NHC OFCL Cone" if (nm == "Ian" and poly is opolys[0]) else None)
    # Actual HURDAT2 track
    act = rep["actual_track_hurdat2"]
    ax.plot([p["lon"] for p in act], [p["lat"] for p in act], "k-o", lw=1.6, ms=3.5, label="Verified HURDAT2 Track" if nm == "Ian" else None)

ax.set_xlabel("Longitude (deg E)")
ax.set_ylabel("Latitude (deg N)")
ax.set_title("(b) Operational v4-Live vs OFCL Cones: Ian (2022) & Milton (2024)")
ax.legend(frameon=True, fontsize=7.8, loc="upper left")

plt.tight_layout()
fig.savefig(FIG_DIR / "phase6_v4_live_stability_and_cases.png", dpi=180)
plt.close(fig)
print("Saved phase6_v4_live_summary.png and phase6_v4_live_stability_and_cases.png")
