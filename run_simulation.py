#!/usr/bin/env python3
"""Run the prespecified PROCOVA simulation scenarios and save results.

Scenarios (fixed before running; see README for rationale):
  main            DGP score = clinical+imaging, HR 0.75,
                  N in {200,300,400,600,800,1000}, 5000 reps each
  null            DGP score = clinical+imaging, HR 1.00 (type I error),
                  N in {400, 800}, 5000 reps
  hr070           DGP score = clinical+imaging, HR 0.70,
                  N in {200,300,400,600}, 2000 reps
  clinical_dgp    negative control: DGP score = clinical only, HR 0.75,
                  N in {400, 800}, 2000 reps. Imaging adjustment should
                  add nothing beyond clinical adjustment here.
  strong_score    sensitivity: gamma multiplied by 1.5 (a better future
                  prognostic model), HR 0.75, N in {300,400,600}, 2000 reps

Usage: python3 run_simulation.py [--data PATH]
Default data path is the piece-#1 cohort table in the sibling directory;
external users should point --data at their own features+clinical CSV
with the same columns (see https://github.com/qh2162/oncology-agent).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from procova_sim.scores import cross_fitted_scores
from procova_sim.simulate import METHODS, OutcomeModel, run_scenario

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = (ROOT.parent / "nsclc-radiomics" / "output"
                / "features_merged_clinical.csv")


def required_n(sizes: list[int], powers: list[float],
               target: float = 0.80) -> float | None:
    """Interpolate N for target power on probit(power) vs log(N)."""
    sizes = np.asarray(sizes, dtype=float)
    p = np.clip(np.asarray(powers, dtype=float), 1e-4, 1 - 1e-4)
    z = stats.norm.ppf(p)
    if z.max() < stats.norm.ppf(target):
        return None
    coef = np.polyfit(np.log(sizes), z, 1)
    return float(np.exp((stats.norm.ppf(target) - coef[1]) / coef[0]))


def main() -> None:
    """Run all prespecified scenarios; write results/ JSON and CSV."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    args = ap.parse_args()
    t0 = time.time()

    df = pd.read_csv(args.data)
    scores, score_info = cross_fitted_scores(df)
    (ROOT / "results").mkdir(exist_ok=True)
    scores.to_csv(ROOT / "results" / "oof_scores.csv", index=False)
    print("cross-fitted scores:", json.dumps(score_info, indent=1))

    models = {name: OutcomeModel(scores, name)
              for name in ("score_combined", "score_clinical")}
    for name, m in models.items():
        print(name, "gamma per SD =", round(m.gamma, 3),
              "+/-", round(m.gamma_se, 3))

    scenarios = [
        # label, model, gamma scale, hr, sizes, reps, seed base
        ("main", "score_combined", 1.0, 0.75,
         [200, 300, 400, 600, 800, 1000], 5000, 1000),
        ("null", "score_combined", 1.0, 1.00, [400, 800], 5000, 2000),
        ("hr070", "score_combined", 1.0, 0.70,
         [200, 300, 400, 600], 2000, 3000),
        ("clinical_dgp", "score_clinical", 1.0, 0.75, [400, 800], 2000, 4000),
        ("strong_score", "score_combined", 1.5, 0.75,
         [300, 400, 600], 2000, 5000),
    ]
    results = {"score_info": score_info,
               "gamma": {k: {"gamma": m.gamma, "se": m.gamma_se}
                         for k, m in models.items()},
               "scenarios": {}}
    rows = []
    for label, model_name, gscale, hr, sizes, reps, seed0 in scenarios:
        model = models[model_name]
        orig_gamma = model.gamma
        model.gamma = orig_gamma * gscale
        results["scenarios"][label] = {
            "dgp_score": model_name, "gamma_scale": gscale, "hr": hr,
            "reps": reps, "by_n": {}}
        for i, n in enumerate(sizes):
            s = run_scenario(scores, model, n, hr, reps, seed=seed0 + i)
            results["scenarios"][label]["by_n"][str(n)] = s
            for method in METHODS:
                r = {"scenario": label, "hr": hr, "n": n, "method": method,
                     **{k: v for k, v in s[method].items()},
                     "mean_events": s["_events"][
                         "mean_events_enrich" if method.startswith("enrich")
                         else "mean_events"]}
                rows.append(r)
            print(label, "N", n,
                  {m: round(s[m]["rejection_rate"], 3) for m in METHODS},
                  "events", round(s["_events"]["mean_events"], 1),
                  round(s["_events"]["mean_events_enrich"], 1))
        model.gamma = orig_gamma

    # Required N for 80% power in the main scenario + effective savings.
    main_by_n = results["scenarios"]["main"]["by_n"]
    sizes = sorted(int(n) for n in main_by_n)
    req = {}
    for method in METHODS:
        powers = [main_by_n[str(n)][method]["rejection_rate"] for n in sizes]
        req[method] = required_n(sizes, powers)
    base = req["unadjusted"]
    savings = {m: (None if req[m] is None or base is None
                   else 1 - req[m] / base) for m in METHODS}
    results["required_n_80pct_main"] = req
    results["effective_sample_size_saving_vs_unadjusted"] = savings
    print("required N (80% power, HR 0.75):",
          {k: None if v is None else round(v) for k, v in req.items()})
    print("savings vs unadjusted:",
          {k: None if v is None else round(v, 3) for k, v in savings.items()})

    with open(ROOT / "results" / "simulation_results.json", "w") as f:
        json.dump(results, f, indent=1)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "simulation_summary.csv",
                              index=False)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
