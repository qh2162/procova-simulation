#!/usr/bin/env python3
"""Figures from results/simulation_results.json (run after simulation)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def main() -> None:
    """Write figures/power_curves.png and figures/required_n.png."""
    res = json.loads((ROOT / "results" / "simulation_results.json").read_text())
    (ROOT / "figures").mkdir(exist_ok=True)

    LABELS = {
        "unadjusted": "Unadjusted",
        "clinical_adjusted": "Clinical-score adjusted",
        "combined_adjusted": "Clinical+imaging adjusted (PROCOVA)",
        "enrich_unadjusted": "Enrichment (top-50% risk), unadjusted",
        "enrich_adjusted": "Enrichment + adjusted",
    }
    COLORS = {"unadjusted": "#666666", "clinical_adjusted": "#4C78A8",
              "combined_adjusted": "#E45756", "enrich_unadjusted": "#54A24B",
              "enrich_adjusted": "#B279A2"}

    # Power curves, main scenario
    by_n = res["scenarios"]["main"]["by_n"]
    sizes = sorted(int(n) for n in by_n)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for m, label in LABELS.items():
        p = [by_n[str(n)][m]["rejection_rate"] for n in sizes]
        se = [by_n[str(n)][m]["rejection_mc_se"] for n in sizes]
        ax.errorbar(sizes, p, yerr=1.96 * np.array(se), marker="o", ms=4,
                    capsize=2, color=COLORS[m], label=label)
    ax.axhline(0.80, ls="--", lw=1, color="black")
    ax.axhline(0.05, ls=":", lw=1, color="black")
    ax.set_xlabel("Enrolled patients (1:1 randomization)")
    ax.set_ylabel("Power (two-sided alpha = 0.05)")
    ax.set_title("Power by analysis method, true HR 0.75\n"
                 "plasmode simulation, 5,000 replicates per point")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "power_curves.png", dpi=200)

    # Required N for 80% power
    req = res["required_n_80pct_main"]
    methods = [m for m in LABELS if req.get(m)]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    vals = [req[m] for m in methods]
    bars = ax.barh([LABELS[m] for m in methods], vals,
                   color=[COLORS[m] for m in methods])
    for bar, v in zip(bars, vals, strict=True):
        ax.text(v + 8, bar.get_y() + bar.get_height() / 2, f"{v:.0f}",
                va="center", fontsize=9)
    ax.set_xlabel("Enrolled patients required for 80% power (HR 0.75, interpolated)")
    ax.set_title("Effective sample size by method")
    ax.set_xlim(0, max(vals) * 1.18)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "required_n.png", dpi=200)
    print("figures written")


if __name__ == "__main__":
    main()
