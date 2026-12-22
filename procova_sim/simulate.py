"""Plasmode trial simulation for prognostic covariate adjustment (PROCOVA).

Data-generating mechanism (prespecified):
- Patient pool: the 422 NSCLC-Radiomics patients with cross-fitted
  prognostic scores (clinical-only and clinical+imaging).
- Outcome model: piecewise-exponential proportional hazards. The log
  hazard of patient i is log h0(t) + gamma * z_i + log(HR) * treat_i,
  where z_i is the standardized cross-fitted score named by `dgp_score`
  ("combined" for the main scenario, "clinical" for a negative-control
  scenario) and gamma + interval baseline hazards h0 are estimated from
  the cohort (gamma by Cox regression on the score; h0 by Breslow
  increments aggregated over intervals). Using the *estimated* gamma
  (the calibration slope of the out-of-fold score, typically < the
  in-sample value) keeps the simulated prognostic strength honest.
- Each replicate: bootstrap-resample N patients with replacement,
  randomize 1:1, draw event times from the outcome model, apply
  administrative censoring at `followup_days` plus independent
  exponential loss-to-follow-up.
- Enrichment replicates resample only from patients whose combined score
  is in the top `enrich_fraction` of the cohort; enrolled N is the same,
  so the screening burden is 1/enrich_fraction times larger.

Analysis methods (Wald test of treatment, two-sided alpha=0.05):
  unadjusted          Cox: treat
  clinical_adjusted   Cox: treat + clinical score
  combined_adjusted   Cox: treat + combined score   (the PROCOVA arm)
  enrich_unadjusted   enrichment enrollment, Cox: treat
  enrich_adjusted     enrichment enrollment, Cox: treat + combined score
Scores enter analyses standardized by cohort mean/sd (locked constants).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .cox import fit_cox, wald_p

INTERVALS = np.array([0, 182, 365, 730, 1095, 1825, np.inf], dtype=float)
METHODS = ["unadjusted", "clinical_adjusted", "combined_adjusted",
           "enrich_unadjusted", "enrich_adjusted"]


class OutcomeModel:
    """Piecewise-exponential PH model calibrated to the cohort."""

    def __init__(self, scores_df: pd.DataFrame,
                 dgp_score: str = "score_combined") -> None:
        """Calibrate gamma and interval baseline hazards to the cohort.

        ``scores_df`` needs ``time``, ``event`` and the ``dgp_score``
        column of cross-fitted scores.
        """
        self.dgp_score = dgp_score
        s = scores_df[dgp_score].to_numpy(dtype=float)
        self.mu, self.sd = s.mean(), s.std()
        z = (s - self.mu) / self.sd
        times = scores_df["time"].to_numpy(dtype=float)
        events = scores_df["event"].to_numpy(dtype=int)
        fit = fit_cox(z[:, None], times, events)
        self.gamma = float(fit["beta"][0])
        self.gamma_se = float(fit["se"][0])
        # Breslow baseline cumulative-hazard increments, aggregated by
        # interval, divided by interval length -> piecewise hazards.
        eta = self.gamma * z
        order = np.argsort(times)
        t_sorted, e_sorted = times[order], events[order]
        risk_w = np.exp(eta[order])
        # suffix sums of weights = risk-set weight at each time
        suffix = np.cumsum(risk_w[::-1])[::-1]
        incr = np.where(e_sorted == 1, 1.0 / suffix, 0.0)
        self.hazards = []
        for a, b in zip(INTERVALS[:-1], INTERVALS[1:], strict=True):
            width = (b - a) if np.isfinite(b) else 1825.0
            # exposure-based rate: increments in interval / width is the
            # average baseline hazard over the interval
            m = (t_sorted >= a) & (t_sorted < b)
            self.hazards.append(incr[m].sum() / width)
        self.hazards = np.array(self.hazards)
        # cumulative baseline hazard at interval starts
        widths = np.diff(np.where(np.isfinite(INTERVALS), INTERVALS, 3650.0))
        self.cum_at_start = np.concatenate(
            [[0.0], np.cumsum(self.hazards * widths)])[:-1]
        self.widths = widths

    def draw_event_times(self, z: NDArray[np.float64],
                         treat: NDArray[np.float64], hr: float,
                         rng: np.random.Generator) -> NDArray[np.float64]:
        """Inverse-CDF draw under PH with piecewise-constant baseline."""
        lin = np.exp(self.gamma * z + np.log(hr) * treat)
        target = -np.log(rng.random(len(z))) / lin  # required H0(T)
        # locate interval
        idx = np.searchsorted(self.cum_at_start, target, side="right") - 1
        idx = np.clip(idx, 0, len(self.hazards) - 1)
        t = (INTERVALS[idx]
             + (target - self.cum_at_start[idx]) / self.hazards[idx])
        return t


def _analyze(treat: NDArray[np.float64], z_clin: NDArray[np.float64],
             z_comb: NDArray[np.float64], times: NDArray[np.float64],
             events: NDArray[np.int64]) -> dict[str, tuple[float, float, float]]:
    """Fit the three Cox analysis models; return (beta, se, p) each."""
    out = {}
    designs = {
        "unadjusted": treat[:, None],
        "clinical_adjusted": np.column_stack([treat, z_clin]),
        "combined_adjusted": np.column_stack([treat, z_comb]),
    }
    for name, X in designs.items():
        fit = fit_cox(X, times, events)
        out[name] = (fit["beta"][0], fit["se"][0],
                     wald_p(fit["beta"][0], fit["se"][0]))
    return out


def run_scenario(scores_df: pd.DataFrame, model: OutcomeModel,
                 n_patients: int, hr: float, n_reps: int, seed: int,
                 followup_days: float = 1095.0,
                 loss_rate_per_year: float = 0.02,
                 enrich_fraction: float = 0.5) -> dict:
    """Run one simulation scenario and summarize rejection rates.

    Each replicate bootstrap-resamples ``n_patients`` from the cohort,
    randomizes 1:1, draws event times at true hazard ratio ``hr`` from
    ``model``, and applies administrative censoring at
    ``followup_days`` plus exponential loss to follow-up. The same
    replicate stream also runs the enrichment arm (resampling only the
    top ``enrich_fraction`` of the combined score). ``seed`` fully
    determines the result.

    Returns a dict keyed by method (see ``METHODS``) with rejection
    rate, Monte Carlo SE, mean log-HR/HR/SE, and paired
    rejection-rate differences vs the matching unadjusted analysis,
    plus an ``_events`` entry with mean event counts.
    """
    rng = np.random.default_rng(seed)
    s_clin = scores_df["score_clinical"].to_numpy(dtype=float)
    s_comb = scores_df["score_combined"].to_numpy(dtype=float)
    z_clin_all = (s_clin - s_clin.mean()) / s_clin.std()
    z_comb_all = (s_comb - s_comb.mean()) / s_comb.std()
    z_dgp_all = (scores_df[model.dgp_score].to_numpy(dtype=float)
                 - model.mu) / model.sd
    cutoff = np.quantile(z_comb_all, 1 - enrich_fraction)
    enrich_pool = np.where(z_comb_all >= cutoff)[0]
    n_cohort = len(scores_df)

    records = {m: [] for m in METHODS}
    event_counts, enrich_event_counts = [], []
    for _ in range(n_reps):
        for pool, prefix in ((np.arange(n_cohort), ""),
                             (enrich_pool, "enrich_")):
            idx = rng.choice(pool, size=n_patients, replace=True)
            treat = np.zeros(n_patients)
            treat[: n_patients // 2] = 1.0
            rng.shuffle(treat)
            t_event = model.draw_event_times(z_dgp_all[idx], treat, hr, rng)
            t_loss = rng.exponential(365.25 / loss_rate_per_year,
                                     size=n_patients)
            t_cens = np.minimum(followup_days, t_loss)
            times = np.minimum(t_event, t_cens)
            events = (t_event <= t_cens).astype(int)
            res = _analyze(treat, z_clin_all[idx], z_comb_all[idx],
                           times, events)
            if prefix == "":
                event_counts.append(events.sum())
                for m in ("unadjusted", "clinical_adjusted",
                          "combined_adjusted"):
                    records[m].append(res[m])
            else:
                enrich_event_counts.append(events.sum())
                records["enrich_unadjusted"].append(res["unadjusted"])
                records["enrich_adjusted"].append(res["combined_adjusted"])
    summary = {}
    for m in METHODS:
        arr = np.array(records[m])  # beta, se, p
        power = float(np.mean(arr[:, 2] < 0.05))
        summary[m] = {
            "rejection_rate": power,
            "rejection_mc_se": float(np.sqrt(power * (1 - power) / n_reps)),
            "mean_log_hr": float(arr[:, 0].mean()),
            "mean_hr": float(np.exp(arr[:, 0].mean())),
            "empirical_sd_log_hr": float(arr[:, 0].std(ddof=1)),
            "mean_se": float(arr[:, 1].mean()),
        }
    # Paired rejection-rate differences vs the relevant unadjusted
    # analysis on the same replicates (McNemar-style SE).
    base = {"clinical_adjusted": "unadjusted",
            "combined_adjusted": "unadjusted",
            "enrich_adjusted": "enrich_unadjusted"}
    for m, b in base.items():
        d = (np.array(records[m])[:, 2] < 0.05).astype(float) - \
            (np.array(records[b])[:, 2] < 0.05).astype(float)
        summary[m]["paired_diff_vs_" + b] = float(d.mean())
        summary[m]["paired_diff_se"] = float(d.std(ddof=1) / np.sqrt(n_reps))
    summary["_events"] = {
        "mean_events": float(np.mean(event_counts)),
        "mean_events_enrich": float(np.mean(enrich_event_counts)),
        "event_fraction": float(np.mean(event_counts) / n_patients),
        "event_fraction_enrich": float(
            np.mean(enrich_event_counts) / n_patients),
    }
    return summary
