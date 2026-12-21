"""Smoke tests: Cox fitter recovers known effects; simulations run."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from procova_sim.cox import fit_cox, wald_p
from procova_sim.simulate import OutcomeModel, run_scenario
from run_continuous_simulation import implied_rho, simulate


def test_cox_recovers_hr():
    rng = np.random.default_rng(0)
    n = 4000
    treat = rng.integers(0, 2, n).astype(float)
    t = rng.exponential(1.0 / np.exp(np.log(0.7) * treat))
    cens = rng.exponential(3.0, n)
    times, events = np.minimum(t, cens), (t <= cens).astype(int)
    fit = fit_cox(treat[:, None], times, events)
    assert abs(fit["beta"][0] - np.log(0.7)) < 0.12
    assert wald_p(fit["beta"][0], fit["se"][0]) < 0.001


def test_simulation_smoke():
    rng = np.random.default_rng(1)
    n = 300
    scores = pd.DataFrame({
        "PatientID": [f"P{i}" for i in range(n)],
        "time": rng.exponential(700, n),
        "event": rng.integers(0, 2, n),
        "score_clinical": rng.normal(0, 0.2, n),
        "score_combined": rng.normal(0, 0.25, n),
    })
    model = OutcomeModel(scores, "score_combined")
    out = run_scenario(scores, model, 200, 1.0, 30, seed=3)
    for m in ("unadjusted", "combined_adjusted", "enrich_adjusted"):
        assert 0.0 <= out[m]["rejection_rate"] <= 1.0
    assert out["_events"]["mean_events"] > 0


def test_continuous_ancova():
    # Anchors: gamma 0.280 -> implied rho ~0.33; gamma 0.166 -> ~0.20.
    assert abs(implied_rho(0.280)["implied_rho"] - 0.329) < 0.01
    assert abs(implied_rho(0.166)["implied_rho"] - 0.202) < 0.01
    rng = np.random.default_rng(2)
    z = rng.normal(size=422)
    scores_z = {"score_combined": z, "score_clinical": 0.3 * z
                + np.sqrt(1 - 0.09) * rng.normal(size=422)}
    out = simulate(scores_z, "score_combined", 0.5, 400, 0.25, 500, seed=4)
    # ANCOVA at rho=0.5: residual variance ~0.75, SE shrinks, power up,
    # estimate stays at the true -0.25 (same estimand as unadjusted).
    assert abs(out["combined_adjusted"]["mean_residual_variance"] - 0.75) < 0.05
    assert out["combined_adjusted"]["mean_se"] < out["unadjusted"]["mean_se"]
    assert out["combined_adjusted"]["rejection_rate"] > \
        out["unadjusted"]["rejection_rate"]
    assert abs(out["combined_adjusted"]["mean_estimate"] + 0.25) < 0.03
    null = simulate(scores_z, "score_combined", 0.5, 400, 0.0, 500, seed=5)
    assert null["combined_adjusted"]["rejection_rate"] < 0.10


if __name__ == "__main__":
    test_cox_recovers_hr()
    test_simulation_smoke()
    test_continuous_ancova()
    print("smoke tests passed")
