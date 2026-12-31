# PROCOVA v2: component-based simulation

Addendum dated 2026-12-29. Historical v1 results in the README are
unchanged and distinct from the v2 estimates here; this document
versions the v2 analysis separately. The complete v2 simulation
implementation is not yet published: this addendum provides the
design summary and aggregate results only, and full v2 code
reproducibility is not claimed.

## Design

- Outcome DGP: component-based (clinical, log-volume residual,
  radiomics residual), coefficients 0.182 (SE 0.055), 0.238
  (SE 0.055), 0.151 (SE 0.057) per SD, measured from the cohort.
  No candidate score generates the outcome.
- Candidate-score calibration slopes (gamma): clinical 0.166,
  volume 0.243, clinical+volume 0.283, clinical+46-feature
  radiomics 0.313, clinical+PyRadiomics 0.236.
- Strategies: P0 unadjusted, P1 clinical, P2 log-volume,
  P3 clinical+log-volume, P4 clinical+46-feature radiomics,
  P5 clinical+PyRadiomics. Common simulated datasets across
  strategies within each replicate (paired comparisons).
- 2,000 replicates per cell; Monte Carlo SEs in
  `results/procova_v2_summary.csv`. Required N at 80% power by
  probit(power) vs log(N) interpolation, only when bracketed.
- Fast Cox implementation validated against the repository Cox
  fitter (maximum beta difference 0 in validation checks).

## Required enrolled N for 80% power (conditional simulation estimates)

All required-N values and sample-size reductions below are
conditional simulation estimates under the stated DGPs, not
demonstrated clinical-trial benefits.

| Scenario | P0 | P1 | P2 | P3 | P4 | P5 |
|---|---:|---:|---:|---:|---:|---:|
| Main (strong volume) | 656 | 633 | 634 | 618 | 602 | 616 |
| Weak imaging | 642 | 630 | 637 | 630 | 631 | 632 |
| No incremental imaging | 642 | 627 | 611 | 604 | 603 | 611 |
| Attenuated external | 606 | 598 | 592 | 600 | 598 | 592 |
| Score miscalibration | 658 | 655 | 640 | 644 | 644 | 636 |
| Non-proportional hazards | 791 | 776 | 765 | 774 | 762 | 767 |

Key contrast (conditional simulation estimates): P4 vs P3 is
602 vs 618 (an estimated 16-patient reduction) under the main DGP
and 603 vs 604 (an estimated 1-patient reduction) when imaging
carries no increment beyond volume. At N=600 in the main scenario, power is 0.758 (P0),
0.785 (P3), 0.799 (P4), MC SE about 0.009-0.010; type I error at
HR=1 is 0.049-0.053 across strategies in that scenario. In the
no-increment scenario, power at N=600 is 0.775 (P0), 0.798 (P3),
0.798 (P4).

## Plasmode-favoring diagnostic

Generating outcomes from the P4 candidate score itself (the v1-style
self-favoring DGP) widens the P4-vs-P3 power gap at N=600, HR 0.75,
from +0.014 (component DGP: 0.799 vs 0.785) to +0.028
(self-favoring: 0.796 vs 0.768). V1 savings should be read with
that bias direction in mind.

## Limitations

- Conditional simulation findings under prespecified DGPs; not
  demonstrated clinical-trial benefits and not a design
  recommendation for any specific study.
- Estimated savings come from simulated required N only; they are
  never inferred from C-index differences, and every sample-size
  reduction reported here is a conditional simulation estimate.
- Score transport and case-mix match are required. External
  validation of the underlying imaging score did not replicate the
  imaging gain in an early-stage surgical cohort, so a trial with a
  different case-mix could see little or no benefit (see the
  attenuated-external and no-increment scenarios).
- Single 422-patient cohort calibration; component coefficients and
  gammas carry estimation uncertainty not propagated as a posterior
  over DGPs. Required-N interpolation adds uncertainty of a few
  patients; a 1-patient difference is indistinguishable from zero.
- Regulatory context: FDA final guidance *Adjusting for Covariates
  in Randomized Clinical Trials for Drugs and Biological Products*
  (June 2023) describes prespecified covariate adjustment generally;
  it does not validate this score or this simulation.
- Aggregate simulation outputs only are committed here; no
  participant-level artifacts are included in the v2 addendum.

## License note

Code and documentation in this repository: MIT (see `LICENSE`).
Calibration used the TCIA NSCLC-Radiomics collection
(doi:10.7937/K9/TCIA.2015.PF0M9REI), which is distributed by TCIA
under CC BY-NC 3.0; that collection's imaging and clinical source
data are not redistributed here. No other TCIA collection's data are
used or redistributed in this v2 addendum; only aggregate simulation
outputs are committed.
