"""Unit tests for the core simulation and statistics functions."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from procova_sim.cox import fit_cox, fit_ridge_cox, harrell_c_index, wald_p
from procova_sim.scores import _design, _prep_apply, _prep_fit, _stratified_folds
from procova_sim.simulate import METHODS, OutcomeModel, run_scenario
from run_continuous_simulation import (
    _ols_treat,
    analytic_required_n,
    implied_rho,
    simulate,
)
from run_continuous_simulation import required_n as required_n_cont
from run_simulation import required_n as required_n_surv

# --- Cox utilities -----------------------------------------------------

def test_wald_p_known_values():
    assert wald_p(0.0, 1.0) == pytest.approx(1.0)
    assert wald_p(1.959964, 1.0) == pytest.approx(0.05, abs=1e-4)
    assert wald_p(-3.0, 1.0) == pytest.approx(wald_p(3.0, 1.0))


def test_harrell_c_index_extremes_and_ties():
    times = np.array([1.0, 2.0, 3.0, 4.0])
    events = np.ones(4, dtype=int)
    assert harrell_c_index(times, events, [4, 3, 2, 1]) == 1.0
    assert harrell_c_index(times, events, [1, 2, 3, 4]) == 0.0
    assert harrell_c_index(times, events, [1, 1, 1, 1]) == 0.5
    # No comparable pairs (all censored) -> NaN.
    assert np.isnan(harrell_c_index(times, np.zeros(4, dtype=int), [1, 2, 3, 4]))


def test_fit_cox_null_covariate():
    rng = np.random.default_rng(7)
    n = 3000
    x = rng.normal(size=n)
    t = rng.exponential(1.0, n)  # independent of x
    cens = rng.exponential(2.0, n)
    fit = fit_cox(x, np.minimum(t, cens), (t <= cens).astype(int))
    assert fit["converged"]
    assert abs(fit["beta"][0]) < 3 * fit["se"][0]
    assert fit["se"][0] > 0


def test_ridge_shrinks_toward_zero():
    rng = np.random.default_rng(8)
    n = 800
    X = rng.normal(size=(n, 5))
    t = rng.exponential(1.0 / np.exp(X @ np.array([0.5, 0, 0, 0, 0])))
    cens = rng.exponential(3.0, n)
    times, events = np.minimum(t, cens), (t <= cens).astype(int)
    weak = fit_ridge_cox(X, times, events, lam=0.1)
    strong = fit_ridge_cox(X, times, events, lam=1000.0)
    assert np.linalg.norm(strong) < np.linalg.norm(weak)
    assert weak[0] == pytest.approx(0.5, abs=0.2)


# --- Score construction helpers ----------------------------------------

def test_stratified_folds_partition_and_balance():
    events = np.array([0] * 50 + [1] * 50)
    folds = _stratified_folds(events, 5, np.random.default_rng(0))
    assert sorted(np.concatenate(folds).tolist()) == list(range(100))
    for f in folds:
        assert events[f].sum() == 10  # stratified: 10 events per fold


def test_prep_imputes_clips_standardizes():
    X = np.array([[1.0, np.nan], [2.0, 4.0], [3.0, 6.0], [100.0, 8.0]])
    prep = _prep_fit(X)
    out = _prep_apply(X, prep)
    assert np.isfinite(out).all()
    assert out[:, 0].max() < 3  # 100 clipped to the 99th percentile


def test_design_binarizes_m_stage_and_sex():
    df = pd.DataFrame({"Clinical.M.Stage": [0, 1, 2],
                       "gender": ["male", "female", "male"], "age": [50, 60, 70]})
    X = _design(df, ["age", "Clinical.M.Stage", "gender"])
    assert X[:, 1].tolist() == [0.0, 1.0, 1.0]
    assert X[:, 2].tolist() == [1.0, 0.0, 1.0]


# --- Plasmode outcome model and scenario runner -------------------------

def _toy_scores(n=300, seed=1):
    rng = np.random.default_rng(seed)
    combined = rng.normal(0, 0.25, n)
    return pd.DataFrame({
        "PatientID": [f"P{i}" for i in range(n)],
        "time": rng.exponential(700, n),
        "event": rng.integers(0, 2, n),
        "score_clinical": 0.3 * combined + rng.normal(0, 0.2, n),
        "score_combined": combined,
    })


def test_outcome_model_hazards_and_draws():
    scores = _toy_scores()
    model = OutcomeModel(scores, "score_combined")
    assert (model.hazards >= 0).all() and model.hazards.sum() > 0
    rng = np.random.default_rng(0)
    z = np.zeros(20000)
    t_ctrl = model.draw_event_times(z, np.zeros(20000), 1.0, rng)
    t_trt = model.draw_event_times(z, np.ones(20000), 0.5, rng)
    assert (t_ctrl > 0).all()
    # HR 0.5 doubles the median event time under proportional hazards.
    assert np.median(t_trt) > 1.5 * np.median(t_ctrl)


def test_run_scenario_deterministic_and_complete():
    scores = _toy_scores()
    model = OutcomeModel(scores, "score_combined")
    a = run_scenario(scores, model, 200, 0.75, 25, seed=11)
    b = run_scenario(scores, model, 200, 0.75, 25, seed=11)
    for m in METHODS:
        assert a[m]["rejection_rate"] == b[m]["rejection_rate"]
        assert 0.0 <= a[m]["rejection_rate"] <= 1.0
        assert a[m]["mean_se"] > 0
    assert "paired_diff_vs_unadjusted" in a["combined_adjusted"]
    assert 0 < a["_events"]["event_fraction"] < 1


# --- Required-N interpolation and analytic benchmarks -------------------

def test_required_n_survival_recovers_known_point():
    # probit(power) linear in log(N) by construction, 80% at N=500.
    sizes = [200, 400, 800]
    powers = stats.norm.cdf(2.0 * (np.log(sizes) - np.log(500))
                             + stats.norm.ppf(0.8))
    assert required_n_surv(sizes, list(powers)) == pytest.approx(500, rel=0.01)
    assert required_n_surv(sizes, [0.1, 0.2, 0.3]) is None


def test_required_n_continuous_and_analytic():
    sizes = [100, 200, 400, 600]
    powers = stats.norm.cdf(0.1 * (np.sqrt(sizes) - np.sqrt(450))
                            + stats.norm.ppf(0.8))
    assert required_n_cont(sizes, list(powers)) == pytest.approx(450, rel=0.01)
    # ANCOVA theory: required N scales by (1 - rho^2).
    ratio = analytic_required_n(0.5) / analytic_required_n(0.0)
    assert ratio == pytest.approx(0.75)
    assert analytic_required_n(0.0) == pytest.approx(502.3, abs=1.0)


def test_implied_rho_anchors():
    assert implied_rho(0.0)["implied_rho"] == 0.0
    assert implied_rho(0.280)["R2_D"] == pytest.approx(0.108, abs=0.002)
    assert implied_rho(0.166)["implied_rho"] == pytest.approx(0.202, abs=0.002)


# --- Continuous-endpoint OLS / ANCOVA -----------------------------------

def test_ols_treat_matches_lstsq():
    rng = np.random.default_rng(3)
    reps, n = 4, 120
    treat = (rng.random((reps, n)) < 0.5).astype(float)
    z = rng.normal(size=(reps, n))
    y = 0.3 * z - 0.25 * treat + rng.normal(size=(reps, n))
    beta, se, tstat, df, s2 = _ols_treat(y, treat, z)
    for r in range(reps):
        X = np.column_stack([np.ones(n), treat[r], z[r]])
        coef, *_ = np.linalg.lstsq(X, y[r], rcond=None)
        resid = y[r] - X @ coef
        cov = (resid @ resid) / (n - 3) * np.linalg.inv(X.T @ X)
        assert beta[r] == pytest.approx(coef[1], abs=1e-10)
        assert se[r] == pytest.approx(np.sqrt(cov[1, 1]), abs=1e-10)
    assert df == n - 3


def test_simulate_continuous_deterministic():
    rng = np.random.default_rng(2)
    z = rng.normal(size=422)
    scores_z = {"score_combined": z,
                "score_clinical": 0.3 * z + np.sqrt(0.91) * rng.normal(size=422)}
    a = simulate(scores_z, "score_combined", 0.3, 300, 0.25, 300, seed=5)
    b = simulate(scores_z, "score_combined", 0.3, 300, 0.25, 300, seed=5)
    assert a["combined_adjusted"]["rejection_rate"] == \
        b["combined_adjusted"]["rejection_rate"]
    # Residual variance after ANCOVA at rho=0.3 is ~1 - 0.09 = 0.91.
    assert a["combined_adjusted"]["mean_residual_variance"] == \
        pytest.approx(0.91, abs=0.03)
