# PROCOVA-Style Prognostic Covariate Adjustment: Trial Simulation

[![CI](https://github.com/qh2162/procova-simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/qh2162/procova-simulation/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Author: Qiao Huang ([qh2162](https://github.com/qh2162))

![Grouped bars of conditional simulation estimates of enrolled patients required for 80% power at HR 0.75 in the PROCOVA v2 component-based simulation. Main scenario: unadjusted 656, clinical plus log-volume 618, clinical plus radiomics 602. No-incremental-imaging scenario: unadjusted 642, clinical plus log-volume 604, clinical plus radiomics 603.](figures/hero.png)

*PROCOVA v2 conditional simulation estimates (see the v2 addendum below): the estimated radiomics advantage over clinical + log-volume is 16 patients under the main scenario and 1 patient when imaging carries no increment beyond volume. Historical v1 results are reported separately below and are unchanged.*

## Contents

- [Headline result](#headline-result)
- [Where this fits](#where-this-fits)
- [Background: covariate adjustment and PROCOVA](#background-covariate-adjustment-and-procova)
- [Methods (prespecified)](#methods-prespecified)
- [Parameter and sensitivity summary](#parameter-and-sensitivity-summary)
- [Results](#results)
- [Why the saving is smaller than (1 − ρ²)](#why-the-saving-is-smaller-than-1--ρ²)
- [Continuous-endpoint companion simulation (ANCOVA)](#continuous-endpoint-companion-simulation-ancova)
- [PROCOVA v2: component-based simulation (2026-12-29 addendum)](#procova-v2-component-based-simulation-2026-12-29-addendum)
- [Assumptions and limitations](#assumptions-and-limitations)
- [Installation and quickstart](#installation-and-quickstart)
- [Reproducibility](#reproducibility)
- [Data availability, ethics, and intended use](#data-availability-ethics-and-intended-use)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [License](#license)

## Headline result (historical v1)

The headline result in this section is the historical v1 plasmode
simulation, preserved unchanged. The later component-based v2
simulation is reported separately in the
[PROCOVA v2 addendum](#procova-v2-component-based-simulation-2026-12-29-addendum)
below; v1 and v2 estimates should not be mixed.

How much sample size does an imaging-enhanced prognostic score actually
save in a randomized survival trial? This repository answers with a
prespecified plasmode simulation built on the TCIA NSCLC-Radiomics cohort
(422 patients), using the prognostic models from [oncology-agent](https://github.com/qh2162/oncology-agent).

**Headline result.** Adjusting the Cox analysis for a locked
clinical+imaging prognostic score (cross-fitted C-index 0.606 pooled
out-of-fold; fold-mean 0.608 in oncology-agent) raises power by about
+1.7 to +4.9 percentage points across N = 200–1000 at true HR 0.75,
equivalent to an **effective sample-size saving of ~9%** (626 → 568
patients for 80% power). Clinical-score adjustment alone saves ~1%.
Enrichment (enrolling only the top-50% risk half) saves ~16% of enrolled
patients, and enrichment plus adjustment ~20% — at the cost of screening
twice as many patients and narrowing the enrolled population. Type I
error stays at the nominal 5% for every method.

That is a modest, honest number — not the 25–36% sometimes quoted from
the (1 − ρ²) formula for continuous endpoints. Section "Why the saving
is smaller than (1 − ρ²)" explains the mechanism, and the
continuous-endpoint companion simulation below runs the ANCOVA version
head-to-head: at the score's empirically anchored correlation
(ρ ≈ 0.3) it saves ~10%, reaching ~25% only at a hypothetical ρ = 0.5.

Research simulation on public data. **Not clinical advice, not a trial
design recommendation for any specific study.**

## Where this fits

This repository completes a chain:

1. **Model + agent** — [oncology-agent](https://github.com/qh2162/oncology-agent):
   radiomics + clinical Cox prognostic models (C-index 0.554 clinical,
   0.608 clinical+imaging) driven by an LLM function-calling agent;
   external validation showed the imaging gain does not transport to an
   early-stage surgical cohort.
2. **VLM evaluation** — [medical-vlm-eval](https://github.com/qh2162/medical-vlm-eval):
   a vision-language model perceives tumor size/risk poorly in absolute
   terms but reports structured numbers faithfully — *the trained model
   calculates, the VLM communicates*. The companion fine-tuning study is
   [medical-vlm-finetune](https://github.com/qh2162/medical-vlm-finetune).
3. **This piece — trial design**: given that locked prognostic model,
   what is it worth inside a randomized trial, in power and patients?

Concretely, the imaging-enhanced risk score from oncology-agent
(clinical+imaging C-index 0.608, n = 422; pooled out-of-fold C-index
0.606 for the cross-fitted scores used here) is the single input reused
in two trial-design roles. First, standardized by locked cohort
constants, it enters the Cox analysis as the prespecified baseline
prognostic covariate — the PROCOVA adjustment. Second, the same score
is the risk-stratification variable for enrichment: only patients in
its top-50% risk half are enrolled, alone or combined with the
covariate adjustment. Both uses assume the score transports to the
trial population; oncology-agent's external validation found that the
imaging gain did not transport to an early-stage surgical cohort, so
the savings below are conditional on case-mix match (and, in a real
trial, on score lock and recalibration), not a property of the score
in any population.

## Background: covariate adjustment and PROCOVA

Adjusting a randomized-trial analysis for prespecified baseline
prognostic covariates is a regulator-recognized efficiency tool: the FDA
final guidance *Adjusting for Covariates in Randomized Clinical Trials
for Drugs and Biological Products* (June 2023) describes covariate
adjustment (including with model-derived prognostic scores) provided the
covariates and model are prespecified, the score is derived from
external/historical data rather than the trial's own outcomes, and type I
error is preserved. The guidance describes covariate adjustment
generally; it does not validate this score or this simulation.
PROCOVA (prognostic covariate adjustment, commercialized by Unlearn.AI)
is the best-known implementation: a model trained on historical control
data predicts each participant's outcome under control, and that
prediction enters the primary analysis as a covariate. The randomized
comparison stays intact; nothing replaces the control arm.

Most PROCOVA literature and marketing uses continuous endpoints, where
ANCOVA residual variance scales by roughly (1 − ρ²). Oncology trials
usually have survival endpoints analyzed by Cox regression, where the
arithmetic is different (see below). This simulation quantifies the
survival case for a real, modest-strength imaging score.

## Methods (prespecified)

### Prognostic scores, cross-fitted

Clinical-only (5 features: age, T, N, M, sex) and clinical+imaging
(+46 radiomics) ridge-Cox scores were computed **out-of-fold** for all
422 patients: 5-fold cross-fitting, lambda by inner-CV, preprocessing fit
on training folds only (`procova_sim/scores.py`, same protocol as piece
#1). No patient's score comes from a model that saw that patient's
outcome — mirroring a locked model applied to future trial patients.
Pooled out-of-fold C-index: clinical 0.550, clinical+imaging 0.606,
matching oncology-agent's pooled OOF values under the identical
protocol (outer seed 42, inner lambda-selection seed fixed at 123).

### Data-generating mechanism (plasmode)

- Outcome model: piecewise-exponential proportional hazards,
  log hazard = log h₀(t) + γ·z + log(HR)·treat, where z is the
  standardized cross-fitted score and γ is its estimated calibration
  slope in the cohort (combined score: γ = 0.313 ± 0.056 per SD;
  clinical: 0.166 ± 0.055). Interval baseline hazards come from Breslow
  increments aggregated over [0, 6mo, 1y, 2y, 3y, 5y, ∞). Simulated
  control-arm survival matches the cohort Kaplan–Meier closely
  (1y 0.641 vs 0.647; 2y 0.396 vs 0.403; 3y 0.307 vs 0.313).
- Each replicate bootstrap-resamples N patients from the 422, randomizes
  1:1, draws event times, applies administrative censoring at 3 years
  plus 2%/year exponential loss to follow-up (~62.9% events observed).
- Enrichment replicates resample only from the top-50% combined-score
  half (~71.2% events); enrolled N is unchanged, screening burden doubles.

### Analysis methods

Wald test of treatment (two-sided α = 0.05) from Cox models:
unadjusted; + clinical score; + combined score (the PROCOVA arm);
enrichment enrollment unadjusted; enrichment + combined-score adjusted.
Scores enter standardized by locked cohort constants.

### Scenarios

| Scenario | DGP score | HR | N | Replicates |
|---|---|---|---|---|
| main | clinical+imaging | 0.75 | 200–1000 (6 sizes) | 5,000 each |
| null (type I error) | clinical+imaging | 1.00 | 400, 800 | 5,000 |
| hr070 | clinical+imaging | 0.70 | 200–600 | 2,000 |
| clinical_dgp (negative control) | clinical only | 0.75 | 400, 800 | 2,000 |
| strong_score (sensitivity) | clinical+imaging, γ×1.5 | 0.75 | 300–600 | 2,000 |

Required N for 80% power is interpolated on probit(power) vs log(N).
Monte Carlo SE of a power estimate at 5,000 reps is ≤ 0.007; paired
differences between methods on identical replicates have smaller SEs
(reported in `results/simulation_results.json`).

## Parameter and sensitivity summary

All values below are taken from the committed configs and results
(`run_simulation.py`, `run_continuous_simulation.py`,
`procova_sim/simulate.py`, `results/simulation_results.json`,
`results/continuous_results.json`); anything the configs do not set is
marked "not specified" rather than assumed.

| Parameter | Value used | Sensitivity / note |
|---|---|---|
| True treatment effect (survival) | HR 0.75 (main) | HR 0.70 scenario; HR 1.00 null for type I error |
| Significance level | α = 0.05, two-sided Wald test | Same α in the continuous companion (t-test) |
| Power target | 80% | Required N interpolated on probit(power) vs log(N) (survival) / vs √N (continuous) |
| Required enrolled N at 80% power, HR 0.75 | Unadjusted 626; clinical-adjusted 622; combined-adjusted 568; enrichment 526; enrichment + adjusted 501 | Interpolated values 625.7 / 622.1 / 567.6 / 525.9 / 500.7 in `results/simulation_results.json` |
| Randomization / N grid | 1:1; survival N = 200–1000 (6 sizes), continuous N = 100–600 | Bootstrap resampling from the 422-patient cohort each replicate |
| Censoring | Administrative censoring at 3 years (1,095 days) plus independent exponential loss to follow-up at 2%/year | Instant accrual; no stratification factors, interim analyses, or competing risks modeled |
| Events observed | ~62.9% of enrolled in the main scenario; ~71.2% under enrichment | Mean event fractions across the N grid in `results/simulation_results.json` |
| Monte Carlo replicates | 5,000 per size (main, null, continuous); 2,000 per size (hr070, clinical_dgp, strong_score) | Power MC SE ≤ 0.007 at 5,000 reps; paired method differences on identical replicates |
| Type I error (null) | 0.046–0.055 across methods at N = 400/800 (HR 1.00, 5,000 reps) | Continuous companion null: 0.048–0.053; nominal level 0.05 |
| Prognostic strength (survival) | Calibration slope γ = 0.313 ± 0.056 per SD (combined score); 0.166 ± 0.055 per SD (clinical score) | Strong-score sensitivity γ×1.5 (0.47/SD); clinical-only DGP as negative control |
| Prognostic strength (continuous) | Implied ρ ≈ 0.36 (combined) and ≈ 0.20 (clinical) from γ via Royston–Sauerbrei R²_D | Scenarios ρ = 0.3 anchored, ρ = 0.4/0.5 hypothetical, clinical ρ = 0.2; effect δ = 0.25 SD |
| Outcome-model assumptions | Piecewise-exponential proportional hazards; constant HR; log hazard linear in the standardized score; baseline hazards over [0, 6mo, 1y, 2y, 3y, 5y, ∞); no treatment-by-score interaction | Non-proportional hazards and differently shaped score effects are not simulated |
| Enrichment | Top-50% combined-score risk half enrolled; screening ~1,052 patients to enroll 526 (enrichment) or ~1,002 to enroll 501 (enrichment + adjusted) | Screening failures or eligibility criteria beyond the score cutoff: not specified in the configs |
| Score missingness / accrual rate in a real trial | Not specified | No missing-score or accrual-rate parameter exists in the simulation configs |

## Results

### Power (main scenario, HR 0.75)

| N | Unadjusted | Clinical-adj | Combined-adj (PROCOVA) | Enrichment | Enrich + adj |
|---|---|---|---|---|---|
| 200 | 0.340 | 0.339 | 0.364 | 0.387 | 0.405 |
| 300 | 0.462 | 0.460 | 0.500 | 0.525 | 0.548 |
| 400 | 0.577 | 0.578 | 0.626 | 0.659 | 0.679 |
| 600 | 0.762 | 0.765 | 0.796 | 0.826 | 0.841 |
| 800 | 0.877 | 0.879 | 0.898 | 0.917 | 0.930 |
| 1000 | 0.933 | 0.934 | 0.950 | 0.961 | 0.966 |

![Line chart of power versus enrolled patients (N = 200–1000) for five analysis methods at true HR 0.75; enrichment plus adjustment is highest and unadjusted lowest at every N, with 95% Monte Carlo error bars.](figures/power_curves.png)

*Figure 1. Power by analysis method, main scenario (true HR 0.75,
5,000 replicates per point; error bars are ±1.96 Monte Carlo SEs).
Dashed line: 80% power. Data: `results/simulation_results.json`.*

Paired power gain of combined-score adjustment over unadjusted:
+0.049 at N=400, +0.034 at N=600, +0.021 at N=800 (paired SEs ≈ 0.004).
Clinical-score adjustment gains ≤ +0.004 — the clinical score is too
weak (γ = 0.17/SD) to matter; essentially all of the adjustment benefit
comes from the imaging component.

### Effective sample size (80% power, HR 0.75)

| Method | Required enrolled N | Saving vs unadjusted |
|---|---|---|
| Unadjusted | 626 | — |
| Clinical-adjusted | 622 | 0.6% |
| Combined-adjusted (PROCOVA) | 568 | **9.3%** |
| Enrichment (top-50% risk) | 526 | 15.9% (screen ~1,052) |
| Enrichment + adjusted | 501 | 20.0% (screen ~1,002) |

![Horizontal bar chart of enrolled patients required for 80% power: unadjusted 626, clinical-adjusted 622, clinical+imaging adjusted 568, enrichment 526, enrichment plus adjusted 501.](figures/required_n.png)

*Figure 2. Required enrolled N for 80% power at HR 0.75, interpolated
on probit(power) vs log(N). Enrichment arms additionally screen twice
as many patients as they enroll.*

At oncology per-patient costs, 58 fewer enrolled patients (626 → 568)
is still real money and time; it is just not a third of the trial.
Enrichment's larger saving must be weighed against doubled screening,
slower accrual per screened patient, and a label/generalizability
question: the estimated effect applies to the high-risk half.

### Type I error (HR 1.00, 5,000 reps)

| N | Unadjusted | Clinical-adj | Combined-adj | Enrichment | Enrich + adj |
|---|---|---|---|---|---|
| 400 | 0.050 | 0.049 | 0.052 | 0.055 | 0.054 |
| 800 | 0.046 | 0.046 | 0.048 | 0.049 | 0.050 |

All methods hold the nominal 5% (MC SE ≈ 0.003). Adjustment with a
locked, externally derived score does not inflate false positives —
the key regulatory requirement.

### Negative control and sensitivities

- **Clinical-only DGP** (imaging carries no true signal): combined
  adjustment (0.612 at N=400) no longer beats clinical adjustment
  (0.617), and enrichment by the combined score adds nothing beyond
  the clinical signal (enrichment 0.605, enrich+adj 0.603, vs
  unadjusted 0.606 at N=400). The simulation does not manufacture an
  imaging benefit where none exists.
- **HR 0.70**: same ordering; combined adjustment +0.041 at N=400
  (0.798 vs 0.757).
- **Stronger future score (γ×1.5, i.e. 0.47/SD)**: combined adjustment
  gain grows to +0.076 at N=400 (0.629 vs 0.553) and enrichment+adjustment
  reaches 0.714 — better prognostic models are worth materially more,
  which is the quantitative case for investing in model quality.

## Why the saving is smaller than (1 − ρ²)

For a continuous endpoint, ANCOVA adjustment shrinks residual variance
by (1 − ρ²) and the standard error with it. In a Cox model that is not
what happens. In these simulations the treatment-effect standard error
is essentially unchanged by adjustment (mean SE at N=600: 0.1035
unadjusted vs 0.1037 combined-adjusted). The power gain instead comes
from the estimand: the unadjusted Cox model estimates a *marginal*
hazard ratio attenuated toward 1 by unmodeled heterogeneity
(mean HR 0.759 when the true conditional HR is 0.75), while the adjusted
model recovers the *conditional* HR (mean 0.750). A slightly larger
effect estimate at the same SE is a slightly larger z-statistic.

Two implications. First, survival-endpoint PROCOVA savings are
intrinsically smaller than continuous-endpoint savings for the same
prognostic strength; quoting (1 − ρ²) for a Cox analysis overpromises.
Second, adjusted and unadjusted analyses estimate different quantities
(conditional vs marginal HR); a trial using adjustment should prespecify
which estimand it wants and say so in the statistical analysis plan.

## Continuous-endpoint companion simulation (ANCOVA)

The survival result above raises an obvious question: what would the
*same* locked score save if the endpoint were continuous — log
tumor-volume change, a PRO-like score — and analyzed by ANCOVA, the
setting most PROCOVA material describes? `run_continuous_simulation.py`
answers with a companion simulation reusing the saved cross-fitted
scores (`results/oof_scores.csv`; no refitting, no leakage).

### Design and anchoring rho

Each replicate bootstrap-resamples N patients from the 422, randomizes
1:1, and generates a standardized continuous outcome
Y = ρ·z − 0.25·treat + √(1−ρ²)·ε, where z is the standardized
cross-fitted score. So corr(Y, z | treat) = ρ, Var(Y | treat) = 1, and
the treatment effect is δ = 0.25 SD (a reduction, as for log
tumor-volume change; δ sets the absolute N — unadjusted 80% power near
N ≈ 500 — but cancels out of the *percentage* saving). Analysis is the
two-sided α = 0.05 t-test of treatment from unadjusted OLS (= two-sample
t-test) vs ANCOVA adjusting for the score, on identical replicates,
N = 100–600, 5,000 replicates per scenario/size (power MC SE ≤ 0.007).

ρ is anchored to the score's measured prognostic strength, not picked
freely. The calibration slopes from the survival simulation are
γ = 0.313/SD (combined) and 0.166/SD (clinical). Under the
Royston–Sauerbrei explained-variation measure for Cox models,
D = γ√(8/π) and R²_D = D²/(D² + π²/6): combined R²_D = 0.132, clinical
R²_D = 0.041, i.e. **implied ρ = √R²_D ≈ 0.36 (combined) and ≈ 0.20
(clinical)**. Cross-checks agree: the binormal separation implied by the
OOF C-indices (0.606/0.550) is 0.38/0.18, and corr(z_combined, log
survival time) = −0.30 despite censoring attenuation. Scenarios:

- **ρ = 0.3, combined score — empirically anchored** (conservative
  rounding down from 0.36);
- **ρ = 0.4 and ρ = 0.5, combined score — hypothetical**: a stronger
  future model, or an endpoint intrinsically more predictable from
  baseline than survival is (e.g. a PRO with a strong baseline
  component). Nothing in this cohort shows ρ that large;
- **ρ = 0.2, clinical-only score — empirically anchored** for the
  clinical score (outcome driven by z_clinical).

Within the combined-ρ scenarios we also fit clinical-score-only ANCOVA;
since corr(z_clinical, z_combined) = 0.30, its effective correlation
with Y is only 0.30ρ.

### Results

Required total N for 80% power (interpolated on probit(power) vs √N;
closed-form normal approximation in parentheses):

| Scenario | Unadjusted | ANCOVA-adjusted | Saving | (1−ρ²) theory |
|---|---|---|---|---|
| Clinical, ρ = 0.2 (anchored) | 508 | 483 (482) | **4.9%** | 4% |
| Combined, ρ = 0.3 (anchored) | 506 | 458 (457) | **9.5%** | 9% |
| Combined, ρ = 0.4 (hypothetical) | 510 | 424 (422) | **16.9%** | 16% |
| Combined, ρ = 0.5 (hypothetical) | 496 | 376 (377) | **24.1%** | 25% |

![Two-panel chart. Left: ANCOVA power versus total N for rho = 0.2, 0.3, 0.4, 0.5 against the unadjusted curve. Right: simulated required-N savings of about 5, 10, 16, and 25 percent beside the rho-squared theory bars, with a dashed line at the 9.3 percent survival-endpoint saving.](figures/continuous_power_curves.png)

*Figure 3. Continuous-endpoint companion simulation. Left: power by N
(δ = 0.25 SD, 5,000 replicates per point). Right: effective
sample-size saving at 80% power vs the (1 − ρ²) theory; dashed line is
the survival-endpoint saving from Figure 2. Data:
`results/continuous_results.json`.*

The simulation reproduces the textbook arithmetic almost exactly, as it
should: residual variance falls to 1 − ρ² (0.91 at ρ = 0.3, 0.75 at
ρ = 0.5), the treatment-effect SE shrinks by √(1−ρ²) (mean SE at
N = 400: 0.0999 unadjusted → 0.0955 at ρ = 0.3, 0.0866 at ρ = 0.5),
and power at N = 400 rises from ~0.70 unadjusted to 0.748 (ρ = 0.3),
0.783 (ρ = 0.4), 0.827 (ρ = 0.5) — gains of about +4.7, +8.6, and
+10.7 percentage points against each scenario's unadjusted arm. The clinical-only scenario gains +1.9 pp at
N = 400 (0.711 → 0.730); and adjusting for the clinical score when the
outcome is driven by the combined score (effective ρ = 0.089 at
ρ = 0.3) saves almost nothing (required N 505 vs 506) — the imaging
component carries the adjustment value here too. Under the null
(δ = 0; ρ = 0.3 and 0.5, N = 200/400, 5,000 reps) type I error is
0.048–0.053 for every method, at the nominal 5%.

### Survival (~9%) vs continuous (~10% anchored): why

At the empirically anchored strength, the continuous-endpoint saving
(~10%, theory 9% at ρ = 0.3, 13.2% at the exact implied ρ = 0.36) is
the same order of magnitude as the survival saving (9.3%) — modestly
larger, not the 25%+ of ρ = 0.5 marketing arithmetic. The mechanisms
differ, and that is the point of running both:

- **Continuous/ANCOVA: variance reduction, same estimand.** Adjustment
  removes the ρ² share of outcome variance the score explains, the SE
  shrinks by √(1−ρ²), required N scales by (1−ρ²), and both analyses
  estimate the same mean difference (mean estimate −0.25 either way in
  every scenario). The saving is a direct, predictable function of ρ.
- **Survival/Cox: no variance reduction, different estimand.** The SE
  was unchanged by adjustment (0.1035 vs 0.1037 at N = 600); the gain
  came from de-attenuation — the adjusted model recovers the conditional
  HR (0.750) where the unadjusted model estimates a marginal HR pulled
  toward 1 (0.759) by unmodeled heterogeneity (non-collapsibility).
  Information is capped by the number of events and censoring, so the
  same prognostic strength buys less.

So quoting (1−ρ²) for a Cox analysis overpromises, and quoting a
ρ = 0.5 continuous-endpoint saving for *this* score overpromises twice:
the endpoint arithmetic and the correlation are both more favorable
than the evidence supports. A defensible planning number for this score
is ~9% (survival) to ~10% (continuous), with 16–25% available only if a
future model — or a more baseline-predictable endpoint — actually
delivers ρ = 0.4–0.5, which would need to be demonstrated, not assumed.

### Assumptions and limitations (continuous companion)

- **The continuous outcome is simulated; none was observed in this
  cohort.** ρ is an assumption anchored to the score's *survival*
  prognostic strength. A score trained to predict survival may correlate
  less (or more) with tumor-volume change or a PRO; the anchored
  scenarios are a principled guess, not a measurement.
- Linear, normal, homoscedastic outcome; constant additive effect; no
  treatment-by-score interaction; one prespecified covariate; no
  missing data. Real oncology continuous endpoints face truncation by
  death/progression and informative missingness, which change the
  estimand and can erode ANCOVA gains — none of that is modeled.
- Bootstrap resampling from the same single 422-patient cohort, with
  the same transportability caveat as the survival simulation: if the
  score does not transport to the trial population, ρ — and the saving
  — shrink toward zero.
- Monte Carlo error as before: required-N savings are ≈5%, ≈10%, ≈16%,
  ≈25%, not exact constants (they track ρ² theory within ~1 pp).

## PROCOVA v2: component-based simulation (2026-12-29 addendum)

Separately versioned addendum; the historical v1 results above are
unchanged and are distinct from the v2 estimates in this section.
Full tables: [`docs/PROCOVA_V2.md`](docs/PROCOVA_V2.md);
per-cell aggregate results: `results/procova_v2_summary.csv`. The
complete v2 simulation implementation is not yet published; this
addendum publishes the design summary and aggregate results only, so
full v2 code reproducibility is not claimed.

The v1 plasmode DGP generates outcomes from the combined candidate
score itself, which favors that score by construction. V2 instead
generates outcomes from measured components (clinical, log-volume
residual, radiomics residual; coefficients 0.182 / 0.238 / 0.151 per
SD), so no candidate score is the true outcome model. Strategies
P0-P5 (unadjusted; clinical; log-volume; clinical+log-volume;
clinical+46-feature radiomics; clinical+PyRadiomics) share common
simulated datasets within each replicate; 2,000 replicates per cell;
required N for 80% power by probit(power) vs log(N) interpolation.

| Scenario | P0 unadjusted | P3 clinical+log-volume | P4 clinical+radiomics | P4 advantage over P3 |
|---|---:|---:|---:|---:|
| Main (strong volume) | 656 | 618 | 602 | 16 patients |
| Weak imaging | 642 | 630 | 631 | -1 patient |
| No incremental imaging | 642 | 604 | 603 | 1 patient |
| Attenuated external | 606 | 600 | 598 | 2 patients |
| Score miscalibration | 658 | 644 | 644 | 0 patients |
| Non-proportional hazards | 791 | 774 | 762 | 12 patients |

**Reading.** All sample-size reductions in this section are
conditional simulation estimates under the stated DGPs. Under the
main DGP the estimated required N is 16 patients lower with the
radiomics score than with clinical+log-volume alone (602 vs 618).
In the no-incremental-imaging scenario that estimated advantage is
1 patient (603 vs 604): if imaging adds nothing beyond volume, no
material adjustment saving beyond volume is estimated. These are
conditional simulation results only — not demonstrated
clinical-trial benefits. Estimated savings are read from simulated
required N, never inferred from C-index differences, and would
require score transport and case-mix match to the trial population. A plasmode-favoring diagnostic quantifies
the v1 bias direction: generating outcomes from the P4 score itself
widens the P4-vs-P3 power gap at N=600 from +0.014 to +0.028.

## Assumptions and limitations

These are simulation assumptions for a methods comparison, **not
regulatory advice** and not a design recommendation for any specific
study: whether a prognostic-score adjustment or enrichment strategy is
acceptable in a real trial depends on the locked model, the prespecified
estimand, and alignment with the relevant regulator for the target
population. The one-command check of everything reported here is
`python3 reproduce.py` (see Reproducibility below).

- **Plasmode DGP favors the score by construction, partially.** The main
  scenario assumes true log-hazard is linear in the combined
  cross-fitted score with the estimated slope γ = 0.313/SD. If the true
  prognostic signal is weaker, differently shaped, or the score is
  miscalibrated in the trial population, gains shrink toward the
  clinical-DGP negative control. The γ×1.5 scenario brackets the upside.
- **Single-cohort resampling.** Bootstrap patients come from one
  422-patient advanced-NSCLC radiotherapy cohort. The oncology-agent project showed the
  imaging score does not transport to an early-stage surgical cohort;
  a trial enrolling a different case-mix could see little or no benefit.
  Score lock, recalibration, and case-mix match are prerequisites, not
  details.
- **Proportional hazards and constant HR** are assumed in both DGP and
  analysis; non-PH treatment effects (e.g. delayed immunotherapy
  benefit) would change absolute power for all methods.
- Instant accrual, 3-year administrative censoring, 2%/year loss;
  no stratification factors, interim analyses, or competing risks.
- Enrichment cutoff (top 50%) is illustrative; optimal cutoffs trade
  event rate against screening burden and generalizability, and
  enrichment changes the target population/estimand.
- Custom radiomics features (not PyRadiomics) underlie the score;
  oncology-agent verified standard features give the same C-index, so this
  should not materially change the simulation conclusions.
- Monte Carlo error: power MC SE ≤ 0.007 (main/null); required-N
  interpolation adds further uncertainty of a few patients. Savings
  percentages should be read as ≈9%, ≈16%, ≈20%, not exact constants.

## Installation and quickstart

Requires Python 3.10+. The pinned environment that produced the
committed results is in `requirements.txt` (Python 3.12;
`pyproject.toml` carries compatible ranges for other versions).

```bash
git clone https://github.com/qh2162/procova-simulation.git
cd procova-simulation
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 reproduce.py                 # smoke check, ~1 min, writes nothing
python3 -m pytest -q                 # unit + smoke tests (needs pytest)
python3 run_continuous_simulation.py # ~15 s; reuses results/oof_scores.csv
python3 run_simulation.py --data PATH  # ~11 min; needs the cohort CSV
python3 make_figures.py              # redraw Figures 1-2 from results JSON
```

`run_simulation.py` defaults to a sibling checkout's cohort table
(`../nsclc-radiomics/output/features_merged_clinical.csv`); pass
`--data PATH` for another copy with the same columns (see
[oncology-agent](https://github.com/qh2162/oncology-agent) for how the
feature table is built). No DICOM and no credentials are included in
this repository.

## Reproducibility

- **One command:** `python3 reproduce.py` runs the tests, a
  low-replicate continuous-endpoint run into a temporary directory,
  and an internal-consistency check of the committed headline numbers,
  without touching `results/`. `python3 reproduce.py --full`
  regenerates the committed continuous results and figure in place;
  add `--data PATH` to also rerun the 11-minute survival simulation.
- **Seeds (all fixed in code):** cross-fitting outer folds seed 42,
  inner lambda-selection folds fixed seed 123 for every outer fold,
  matching oncology-agent (`procova_sim/scores.py`); survival scenarios use seed bases
  1000/2000/3000/4000/5000 (main/null/hr070/clinical_dgp/strong_score)
  plus the size index (`run_simulation.py`); the continuous companion
  starts at seed 20261221 and increments per scenario/size
  (`run_continuous_simulation.py`). Every scenario result is a
  deterministic function of its seed.
- **Environment:** exact package versions are pinned in
  `requirements.txt`; CI (`.github/workflows/ci.yml`) runs ruff, the
  test suite, and the smoke reproduction on Python 3.11 and 3.12.
- **Numbers:** every figure and table value in this README is taken
  from `results/simulation_results.json` and
  `results/continuous_results.json`; `reproduce.py` re-derives the
  headline savings (626 → 568, ~9.3%; 506 → 458, ~9.5%) from those
  files and fails if they drift.

## Data availability, ethics, and intended use

- **Source cohort:** the public TCIA NSCLC-Radiomics collection
  (422 patients; Aerts et al., *Nature Communications* 2014;
  TCIA collection doi:10.7937/K9/TCIA.2015.PF0M9REI, CC BY-NC 3.0). The
  imaging and clinical source data are distributed by TCIA under its
  own terms and are **not** redistributed here; only the derived
  cross-fitted prognostic scores (`results/oof_scores.csv`, keyed by
  the public TCIA patient IDs) and simulation outputs are committed.
- **No new human-subjects data** were collected and no patient was
  contacted; all trial data in this repository are simulated from the
  plasmode model described above. The continuous endpoint is entirely
  simulated — no such outcome was observed in the cohort.
- **Intended use:** methods research and trial-design education. This
  is not clinical advice and not a design recommendation for any
  specific study; a real PROCOVA-style analysis needs a locked,
  externally validated model, a prespecified estimand, and regulatory
  alignment for the target population (see Assumptions and
  limitations).

## Repository layout

```
reproduce.py             one-command smoke check / full regeneration
run_simulation.py        prespecified survival scenarios -> results/
make_figures.py          Figures 1-2 from results/simulation_results.json
run_continuous_simulation.py  continuous-endpoint ANCOVA companion -> results/ + Figure 3
procova_sim/
  cox.py                 Cox fitters (unpenalized Newton; ridge L-BFGS-B), C-index
  scores.py              cross-fitted prognostic scores
  simulate.py            plasmode DGP + analysis methods
results/
  oof_scores.csv         cross-fitted scores for 422 patients
  simulation_results.json  full results incl. paired differences
  simulation_summary.csv   tidy summary table
  continuous_results.json  continuous-endpoint results incl. rho anchors
  continuous_summary.csv   tidy summary table
  procova_v2_summary.csv   v2 per-cell results (aggregate only)
figures/                 hero.png, power_curves.png, required_n.png,
                         continuous_power_curves.png
docs/PROCOVA_V2.md       v2 component-based simulation addendum
scripts/make_hero_figure.py  v2 hero figure from results/procova_v2_summary.csv
tests/                   unit tests (test_core.py) + smoke tests (test_smoke.py)
.github/workflows/ci.yml lint + tests + smoke reproduction
pyproject.toml           package metadata, ruff and pytest config
requirements.txt         pinned environment for the committed results
CITATION.cff             citation metadata
CONTRIBUTING.md          development and contribution guide
```

## Citation

```bibtex
@software{huang2026procova,
  author  = {Huang, Qiao},
  title   = {{PROCOVA-Style Prognostic Covariate Adjustment:
              Trial Simulation}},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/qh2162/procova-simulation},
  license = {MIT}
}
```

## License

MIT — see [LICENSE](LICENSE). The TCIA source data remain under
TCIA's own terms (see Data availability above).
