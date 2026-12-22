#!/usr/bin/env python3
"""Continuous-endpoint companion to the survival PROCOVA simulation.

Question: if the same locked prognostic score were used as an ANCOVA
covariate for a *continuous* endpoint (e.g. log tumor-volume change, or a
PRO-like score), how much sample size would adjustment save, and how does
that compare with the ~7% found for the Cox/survival endpoint?

Design (fixed before running):
  - Scores: the saved cross-fitted out-of-fold scores for the 422 NSCLC
    patients (results/oof_scores.csv), standardized by locked cohort
    mean/SD. Each replicate bootstrap-resamples N patients, randomizes
    1:1, and generates
        Y = rho * z_dgp - delta * treat + sqrt(1 - rho^2) * eps,
    eps ~ N(0, 1), so Var(Y | treat) = 1, corr(Y, z_dgp | treat) = rho,
    and the standardized treatment effect is delta = 0.25 SD (benefit is
    a reduction, as for log tumor-volume change). delta = 0.25 puts
    unadjusted 80% power near N = 500, inside the N grid.
  - Anchoring rho to evidence. The score's survival prognostic strength
    is gamma = 0.280/SD (combined) and 0.166/SD (clinical), the
    calibration slopes from the survival simulation. Under the
    Royston-Sauerbrei explained-variation measure for Cox models,
    D = gamma * sqrt(8/pi) and R^2_D = D^2 / (D^2 + pi^2/6), giving
    R^2_D = 0.108 (combined) and 0.041 (clinical), i.e. implied
    correlations rho = sqrt(R^2_D) = 0.33 and 0.20. Cross-checks agree:
    the binormal separation implied by the OOF C-indices (0.592/0.549)
    is 0.33/0.17, and corr(z_combined, log survival time) = -0.26
    despite censoring attenuation. So:
      rho = 0.3  combined score -- empirically anchored (slightly
                 conservative rounding of 0.33);
      rho = 0.4, 0.5  combined score -- hypothetical: a stronger future
                 model, or an endpoint intrinsically more predictable
                 from baseline (e.g. a PRO with a strong baseline
                 component) than survival is;
      rho = 0.2  clinical-only score -- empirically anchored for the
                 clinical score (DGP driven by z_clinical).
    In the combined-DGP scenarios we also fit ANCOVA adjusting for the
    clinical score only; its effective correlation with Y is then
    rho * corr(z_clinical, z_combined) = rho * 0.30, a within-scenario
    contrast. In the clinical-DGP scenario we likewise also adjust for
    the combined score (effective rho = 0.2 * 0.30 = 0.06).
  - Analysis: two-sided alpha = 0.05 Wald/t test of treatment from
    (a) unadjusted OLS (= two-sample t-test), (b) ANCOVA + combined
    score, (c) ANCOVA + clinical score. Same replicates for all methods
    (paired comparison).
  - Grid: N in {100, 200, 300, 400, 500, 600}, 5,000 replicates per
    scenario/size; null (delta = 0, rho = 0.3 and 0.5) at N in
    {200, 400} for type I error. Monte Carlo SE of power <= 0.007.
  - Required N for 80% power interpolated on probit(power) vs sqrt(N)
    (the noncentrality parameter is proportional to sqrt(N) for a
    continuous endpoint; probit-vs-log(N), used for the survival
    simulation, visibly biases required N here), and compared with the
    (1 - rho^2)
    ANCOVA theory and the closed-form normal approximation
    N_total = 4 (z_{1-alpha/2} + z_{0.80})^2 (1 - rho^2) / delta^2.

This is a plasmode-style simulation with a *simulated* continuous
outcome: no continuous endpoint was observed in the cohort, so rho is an
assumption anchored to the score's survival prognostic strength, not a
measurement on any real continuous endpoint. No missing data, no
non-normality, no treatment-by-score interaction, no site effects.

Usage: python3 run_continuous_simulation.py [--scores PATH] [--reps N]
       [--out-dir DIR]  (default: repository root; use a scratch
       directory for smoke runs so committed results are untouched)
Outputs: results/continuous_results.json, results/continuous_summary.csv,
figures/continuous_power_curves.png
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
DELTA = 0.25          # standardized treatment effect (SD units, benefit)
ALPHA = 0.05
SIZES = [100, 200, 300, 400, 500, 600]
# Calibration slopes (per SD) from the survival simulation (README/STATUS).
GAMMA = {"combined": 0.280, "clinical": 0.166}
SCENARIOS = [
    # name, DGP score column, rho, label
    ("combined_rho030", "score_combined", 0.3, "empirically anchored"),
    ("combined_rho040", "score_combined", 0.4, "hypothetical"),
    ("combined_rho050", "score_combined", 0.5, "hypothetical"),
    ("clinical_rho020", "score_clinical", 0.2, "empirically anchored"),
]
METHODS = ("unadjusted", "combined_adjusted", "clinical_adjusted")


def implied_rho(gamma: float) -> dict:
    """Royston-Sauerbrei R^2_D for a Cox prognostic index with SD=gamma."""
    d = gamma * np.sqrt(8.0 / np.pi)
    r2 = d**2 / (d**2 + np.pi**2 / 6.0)
    return {"gamma_per_sd": gamma, "D": float(d), "R2_D": float(r2),
            "implied_rho": float(np.sqrt(r2))}


def _ols_treat(y: np.ndarray, treat: np.ndarray,
               z: np.ndarray | None = None) -> tuple:
    """Vectorized OLS treatment coef/SE/t over replicates (rows).

    y, treat: (reps, N); z: optional (reps, N) covariate. Frisch-Waugh:
    residualize y and treat on [1] or [1, z], then regress.
    """
    reps, n = y.shape
    if z is None:
        yr = y - y.mean(axis=1, keepdims=True)
        tr = treat - treat.mean(axis=1, keepdims=True)
        df = n - 2
    else:
        zc = z - z.mean(axis=1, keepdims=True)
        zz = np.einsum("ij,ij->i", zc, zc)
        yc = y - y.mean(axis=1, keepdims=True)
        tc = treat - treat.mean(axis=1, keepdims=True)
        yr = yc - zc * (np.einsum("ij,ij->i", zc, yc) / zz)[:, None]
        tr = tc - zc * (np.einsum("ij,ij->i", zc, tc) / zz)[:, None]
        df = n - 3
    tt = np.einsum("ij,ij->i", tr, tr)
    beta = np.einsum("ij,ij->i", tr, yr) / tt
    resid = yr - tr * beta[:, None]
    s2 = np.einsum("ij,ij->i", resid, resid) / df
    se = np.sqrt(s2 / tt)
    return beta, se, beta / se, df, s2


def simulate(scores_z: dict, dgp: str, rho: float, n: int, delta: float,
             reps: int, seed: int) -> dict:
    """One scenario/size: paired unadjusted vs ANCOVA analyses."""
    rng = np.random.default_rng(seed)
    m = len(scores_z[dgp])
    idx = rng.integers(0, m, size=(reps, n))
    z_dgp = scores_z[dgp][idx]
    # Exactly balanced 1:1 randomization within each replicate.
    treat = np.zeros((reps, n))
    treat[:, : n // 2] = 1.0
    treat = np.take_along_axis(
        treat, np.argsort(rng.random((reps, n)), axis=1), axis=1)
    y = (rho * z_dgp - delta * treat
         + np.sqrt(1.0 - rho**2) * rng.standard_normal((reps, n)))
    crit_cache = {}
    out = {}
    for method in METHODS:
        z = None
        if method == "combined_adjusted":
            z = scores_z["score_combined"][idx]
        elif method == "clinical_adjusted":
            z = scores_z["score_clinical"][idx]
        beta, se, tstat, df, s2 = _ols_treat(y, treat, z)
        if df not in crit_cache:
            crit_cache[df] = stats.t.ppf(1 - ALPHA / 2, df)
        reject = np.abs(tstat) > crit_cache[df]
        out[method] = {
            "rejection_rate": float(reject.mean()),
            "mc_se": float(np.sqrt(reject.mean() * (1 - reject.mean()) / reps)),
            "mean_estimate": float(beta.mean()),
            "mean_se": float(se.mean()),
            "mean_residual_variance": float(s2.mean()),
            "_reject": reject,
        }
    # Paired power differences vs unadjusted (same replicates).
    for method in METHODS[1:]:
        diff = out[method]["_reject"].astype(float) - out["unadjusted"]["_reject"]
        out[method]["paired_diff_vs_unadjusted"] = float(diff.mean())
        out[method]["paired_diff_se"] = float(diff.std(ddof=1) / np.sqrt(reps))
    for method in METHODS:
        del out[method]["_reject"]
    return out


def required_n(sizes: list[int], powers: list[float],
               target: float = 0.80) -> float | None:
    """Interpolate N for target power on probit(power) vs sqrt(N)."""
    sizes = np.asarray(sizes, dtype=float)
    p = np.clip(np.asarray(powers, dtype=float), 1e-4, 1 - 1e-4)
    z = stats.norm.ppf(p)
    if z.max() < stats.norm.ppf(target):
        return None
    coef = np.polyfit(np.sqrt(sizes), z, 1)
    return float(((stats.norm.ppf(target) - coef[1]) / coef[0]) ** 2)


def analytic_required_n(rho: float, delta: float = DELTA) -> float:
    """Normal-approximation total N for 80% power, ANCOVA residual var."""
    z = stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(0.80)
    return float(4 * z**2 * (1 - rho**2) / delta**2)


def load_scores(path: Path) -> tuple[dict, dict]:
    """Load OOF scores and standardize by locked cohort mean/SD."""
    df = pd.read_csv(path)
    z, info = {}, {"n_patients": int(len(df))}
    for col in ("score_clinical", "score_combined"):
        mu, sd = df[col].mean(), df[col].std(ddof=1)
        z[col] = ((df[col] - mu) / sd).to_numpy()
        info[col] = {"locked_mean": float(mu), "locked_sd": float(sd)}
    info["corr_clinical_combined"] = float(
        np.corrcoef(z["score_clinical"], z["score_combined"])[0, 1])
    return z, info


def make_figure(results: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    styles = {
        "combined_rho030": ("C0", "ANCOVA combined, rho=0.3 (anchored)"),
        "combined_rho040": ("C1", "ANCOVA combined, rho=0.4 (hypothetical)"),
        "combined_rho050": ("C2", "ANCOVA combined, rho=0.5 (hypothetical)"),
        "clinical_rho020": ("C3", "ANCOVA clinical, rho=0.2 (anchored)"),
    }
    # Unadjusted curve is scenario-independent in expectation; show the
    # rho=0.3 scenario's unadjusted arm as the reference.
    ref = results["scenarios"]["combined_rho030"]["by_n"]
    ax1.plot(SIZES, [ref[str(n)]["unadjusted"]["rejection_rate"] for n in SIZES],
             "k--o", ms=4, label="Unadjusted (t-test / OLS)")
    for name, (color, label) in styles.items():
        by_n = results["scenarios"][name]["by_n"]
        method = ("clinical_adjusted" if name.startswith("clinical")
                  else "combined_adjusted")
        ax1.plot(SIZES, [by_n[str(n)][method]["rejection_rate"] for n in SIZES],
                 "-o", ms=4, color=color, label=label)
    ax1.axhline(0.80, color="grey", lw=0.8, ls=":")
    ax1.set_xlabel("Total sample size N")
    ax1.set_ylabel("Power (delta = 0.25 SD, alpha = 0.05)")
    ax1.set_title("Continuous endpoint: power by N")
    ax1.set_ylim(0, 1.02)
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(alpha=0.3)

    labels, sim_saving, theory_saving = [], [], []
    for name, rho in [("clinical_rho020", 0.2), ("combined_rho030", 0.3),
                      ("combined_rho040", 0.4), ("combined_rho050", 0.5)]:
        sc = results["scenarios"][name]
        labels.append(f"rho={rho:g}\n{sc['dgp_score'].replace('score_', '')}")
        sim_saving.append(100 * sc["saving_fraction"])
        theory_saving.append(100 * rho**2)
    x = np.arange(len(labels))
    ax2.bar(x - 0.2, sim_saving, 0.4, label="Simulated saving")
    ax2.bar(x + 0.2, theory_saving, 0.4, label="Theory: rho^2  [= 1-(1-rho^2)]")
    ax2.axhline(7.4, color="k", ls="--", lw=1,
                label="Survival endpoint saving (~7.4%)")
    for xi, v in zip(x - 0.2, sim_saving, strict=True):
        ax2.text(xi, v + 0.5, f"{v:.1f}%", ha="center", fontsize=8)
    ax2.set_xticks(x, labels, fontsize=8)
    ax2.set_ylabel("Required-N saving vs unadjusted (%)")
    ax2.set_title("Effective sample-size saving, 80% power")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Run all scenarios; write results JSON/CSV and the figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=str(ROOT / "results" / "oof_scores.csv"))
    ap.add_argument("--reps", type=int, default=5000)
    ap.add_argument("--out-dir", default=str(ROOT),
                    help="write results/ and figures/ under this directory")
    args = ap.parse_args()
    out_root = Path(args.out_dir)
    t0 = time.time()

    scores_z, score_info = load_scores(Path(args.scores))
    anchors = {k: implied_rho(g) for k, g in GAMMA.items()}
    corr_cc = score_info["corr_clinical_combined"]

    results = {
        "design": {
            "delta_sd": DELTA, "alpha": ALPHA, "sizes": SIZES,
            "reps_per_scenario_size": args.reps,
            "outcome": "Y = rho*z_dgp - delta*treat + sqrt(1-rho^2)*eps; "
                       "Var(Y|treat)=1, corr(Y,z_dgp|treat)=rho",
            "randomization": "1:1 exactly balanced, bootstrap resample of "
                             "422 cross-fitted scores",
            "analysis": "two-sided t test of treatment: unadjusted OLS vs "
                        "ANCOVA + score (standardized by locked constants)",
        },
        "score_info": score_info,
        "rho_anchors_royston_sauerbrei": anchors,
        "scenarios": {},
        "null_type1": {},
    }

    seed = 20261221
    rows = []
    for name, dgp, rho, label in SCENARIOS:
        by_n = {}
        for n in SIZES:
            seed += 1
            by_n[str(n)] = simulate(scores_z, dgp, rho, n, DELTA,
                                    args.reps, seed)
            for method in METHODS:
                r = by_n[str(n)][method]
                rows.append({"scenario": name, "dgp_score": dgp, "rho": rho,
                             "rho_label": label, "n": n, "method": method,
                             "power": r["rejection_rate"], "mc_se": r["mc_se"],
                             "mean_estimate": r["mean_estimate"],
                             "mean_se": r["mean_se"],
                             "mean_residual_variance":
                                 r["mean_residual_variance"]})
        adj = ("clinical_adjusted" if dgp == "score_clinical"
               else "combined_adjusted")
        req = {m: required_n(SIZES, [by_n[str(n)][m]["rejection_rate"]
                                     for n in SIZES]) for m in METHODS}
        results["scenarios"][name] = {
            "dgp_score": dgp, "rho": rho, "rho_label": label,
            "adjusted_method": adj,
            "effective_rho_other_score": float(rho * corr_cc),
            "by_n": by_n,
            "required_n_80pct": req,
            "saving_fraction": float(1 - req[adj] / req["unadjusted"]),
            "theory_saving_fraction_rho2": float(rho**2),
            "analytic_required_n": {
                "unadjusted": analytic_required_n(0.0),
                "adjusted": analytic_required_n(rho)},
        }
        print(f"{name}: required N unadj {req['unadjusted']:.0f} -> "
              f"adj {req[adj]:.0f} "
              f"(saving {100 * results['scenarios'][name]['saving_fraction']:.1f}%, "
              f"theory {100 * rho**2:.0f}%)")

    for rho in (0.3, 0.5):
        for n in (200, 400):
            seed += 1
            out = simulate(scores_z, "score_combined", rho, n, 0.0,
                           args.reps, seed)
            results["null_type1"][f"rho{rho:g}_n{n}"] = {
                m: {"rejection_rate": out[m]["rejection_rate"],
                    "mc_se": out[m]["mc_se"]} for m in METHODS}
            print(f"null rho={rho} N={n}: " + ", ".join(
                f"{m} {out[m]['rejection_rate']:.3f}" for m in METHODS))

    results["runtime_seconds"] = round(time.time() - t0, 1)
    (out_root / "results").mkdir(parents=True, exist_ok=True)
    with open(out_root / "results" / "continuous_results.json", "w") as f:
        json.dump(results, f, indent=2)
    pd.DataFrame(rows).to_csv(
        out_root / "results" / "continuous_summary.csv", index=False)
    make_figure(results, out_root / "figures" / "continuous_power_curves.png")
    print(f"done in {results['runtime_seconds']}s")


if __name__ == "__main__":
    main()
