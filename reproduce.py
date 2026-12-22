#!/usr/bin/env python3
"""One-command reproduction.

Default (smoke) mode, ~1 minute, writes nothing into the repository:
runs the test suite, then the continuous-endpoint simulation at low
replicate count into a temporary directory, and checks that the
headline numbers in the committed results JSON files are internally
consistent (required-N savings recomputed from the stored values).

Full mode (``--full``) regenerates the committed outputs in place:
the continuous-endpoint simulation at 5,000 replicates (~15 s) and the
figures. The survival simulation (~11 min) additionally needs the
cohort feature table, which is not redistributed here; pass
``--data PATH`` to also rerun it (see README "Data availability").
Full mode overwrites ``results/`` and ``figures/``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def check_committed_results() -> None:
    """Recompute headline savings from the committed JSON; assert match."""
    surv = json.loads((ROOT / "results" / "simulation_results.json").read_text())
    req = surv["required_n_80pct_main"]
    saving = 1 - req["combined_adjusted"] / req["unadjusted"]
    stored = surv["effective_sample_size_saving_vs_unadjusted"]
    assert abs(saving - stored["combined_adjusted"]) < 1e-9
    assert round(req["unadjusted"]) == 614 and round(req["combined_adjusted"]) == 569
    cont = json.loads((ROOT / "results" / "continuous_results.json").read_text())
    anchored = cont["scenarios"]["combined_rho030"]
    assert round(anchored["required_n_80pct"]["unadjusted"]) == 507
    assert round(anchored["required_n_80pct"]["combined_adjusted"]) == 458
    print(f"committed results consistent: survival saving "
          f"{100 * saving:.1f}% (614 -> 569), continuous anchored "
          f"{100 * anchored['saving_fraction']:.1f}% (507 -> 458)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true",
                    help="regenerate committed results/ and figures/ in place")
    ap.add_argument("--data", default=None,
                    help="cohort CSV; with --full, also rerun the "
                         "11-minute survival simulation")
    args = ap.parse_args()

    if not args.full:
        run([sys.executable, "-m", "pytest", "-q"])
        with tempfile.TemporaryDirectory() as tmp:
            run([sys.executable, "run_continuous_simulation.py",
                 "--reps", "500", "--out-dir", tmp])
            out = Path(tmp) / "results" / "continuous_results.json"
            assert out.exists(), "smoke run produced no results JSON"
        check_committed_results()
        print("smoke reproduction passed")
        return

    if args.data:
        run([sys.executable, "run_simulation.py", "--data", args.data])
        run([sys.executable, "make_figures.py"])
    else:
        print("note: skipping survival simulation (no --data cohort CSV); "
              "committed results/simulation_results.json kept as is")
    run([sys.executable, "run_continuous_simulation.py"])
    check_committed_results()
    print("full reproduction done")


if __name__ == "__main__":
    main()
