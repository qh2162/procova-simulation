"""PROCOVA v2 hero figure from the committed aggregate results.

Reads results/procova_v2_summary.csv, estimates required enrolled N
for 80% power at HR 0.75 by probit(power) vs log(N) interpolation
(the method stated in docs/PROCOVA_V2.md), and compares the main
scenario with the no-incremental-imaging scenario for strategies
P0 (unadjusted), P3 (clinical + log-volume), and P4 (clinical +
46-feature radiomics). No required-N values are hard-coded.
"""

import csv
import math
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results" / "procova_v2_summary.csv"
SCENARIOS = [
    ("main_strong_volume", "Main scenario"),
    ("no_incremental_imaging", "No incremental imaging"),
]
STRATEGIES = [
    ("P0_unadjusted", "Unadjusted (P0)", "#5a6b7a"),
    ("P3_clinical_logvolume", "Clinical + log-volume (P3)", "#9db8b2"),
    ("P4_clinical_custom46", "Clinical + radiomics (P4)", "#14635a"),
]
TARGET_POWER = 0.80
HR = "0.75"


def required_n(rows, scenario, strategy):
    """Interpolate required N at TARGET_POWER on probit/log(N) scale."""
    points = sorted(
        (int(r["n"]), float(r["rejection_rate"]))
        for r in rows
        if r["scenario"] == scenario
        and r["strategy"] == strategy
        and r["hr"] == HR
    )
    if not points:
        raise ValueError(f"no rows for {scenario} / {strategy}")
    z_target = NormalDist().inv_cdf(TARGET_POWER)
    for (n_lo, p_lo), (n_hi, p_hi) in zip(points, points[1:], strict=False):
        if p_lo <= TARGET_POWER <= p_hi:
            z_lo = NormalDist().inv_cdf(p_lo)
            z_hi = NormalDist().inv_cdf(p_hi)
            frac = (z_target - z_lo) / (z_hi - z_lo)
            log_n = math.log(n_lo) + frac * (math.log(n_hi) - math.log(n_lo))
            return round(math.exp(log_n))
    raise ValueError(
        f"target power not bracketed for {scenario} / {strategy}: {points}"
    )


def main():
    with CSV_PATH.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    values = {
        (scenario, strategy): required_n(rows, scenario, strategy)
        for scenario, _ in SCENARIOS
        for strategy, _, _ in STRATEGIES
    }

    fig, ax = plt.subplots(figsize=(10, 4.2))
    width = 0.24
    for i, (strategy, label, color) in enumerate(STRATEGIES):
        xs = [j + (i - 1) * width for j in range(len(SCENARIOS))]
        ns = [values[(scenario, strategy)] for scenario, _ in SCENARIOS]
        bars = ax.bar(xs, ns, width=width, label=label, color=color)
        for bar, n in zip(bars, ns, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                n + 12,
                str(n),
                ha="center",
                va="bottom",
                fontsize=10,
                weight="bold",
            )
    ax.set_xticks(range(len(SCENARIOS)))
    ax.set_xticklabels([label for _, label in SCENARIOS], fontsize=11)
    ax.set_ylim(0, 800)
    ax.set_ylabel("Enrolled patients required for 80% power (HR 0.75)")
    ax.set_title(
        "PROCOVA v2: estimated required N, main vs no-increment scenario",
        fontsize=12,
        weight="bold",
        loc="left",
    )
    ax.legend(
        frameon=False,
        fontsize=9.5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.14),
        ncol=3,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.01,
        -0.02,
        "Conditional simulation estimates from results/procova_v2_summary.csv "
        "(2,000 replicates per cell;\nprobit(power) vs log(N) interpolation). "
        "Not demonstrated clinical-trial benefits.",
        fontsize=8.5,
        color="#555555",
    )
    fig.tight_layout()
    out = ROOT / "figures" / "hero.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("wrote", out)
    for (scenario, strategy), n in sorted(values.items()):
        print(scenario, strategy, n)


if __name__ == "__main__":
    main()
