"""Cross-fitted (out-of-fold) prognostic scores for the 422-patient cohort.

Same protocol as oncology-agent: ridge Cox,
lambda chosen by inner 5-fold CV pooled C-index from {0.1,...,1000},
preprocessing (median imputation, 1/99% clipping, standardization) fit on
training folds only, outer folds stratified by event status, seed 42.

The simulation consumes these out-of-fold scores, so no patient's score
was produced by a model that saw that patient's outcome. This mirrors the
real PROCOVA setting, where the prognostic model is locked before the
trial and applied to new patients.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .cox import fit_ridge_cox, harrell_c_index

CLINICAL_COLS = ["age", "clinical.T.Stage", "Clinical.N.Stage",
                 "Clinical.M.Stage", "gender"]
IMAGE_PREFIXES = ("shape_", "fo_", "glcm_")
LAMBDA_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]


def _stratified_folds(events: NDArray[np.int64], n_splits: int,
                      rng: np.random.Generator) -> list[NDArray[np.int64]]:
    """Event-stratified fold index arrays (shuffled within strata)."""
    folds = [[] for _ in range(n_splits)]
    for ev in (0, 1):
        idx = np.where(events == ev)[0]
        rng.shuffle(idx)
        for k, chunk in enumerate(np.array_split(idx, n_splits)):
            folds[k].extend(chunk.tolist())
    return [np.array(sorted(f)) for f in folds]


def _prep_fit(X: NDArray[np.float64]) -> tuple[NDArray[np.float64], ...]:
    """Fit median imputation, 1/99% clipping, standardization on X."""
    med = np.nanmedian(X, axis=0)
    Xf = np.where(np.isnan(X), med, X)
    lo, hi = np.nanpercentile(Xf, [1, 99], axis=0)
    Xc = np.clip(Xf, lo, hi)
    mu, sd = Xc.mean(axis=0), Xc.std(axis=0)
    sd[sd == 0] = 1.0
    return med, lo, hi, mu, sd


def _prep_apply(X: NDArray[np.float64],
                prep: tuple[NDArray[np.float64], ...]) -> NDArray[np.float64]:
    """Apply preprocessing parameters fitted by :func:`_prep_fit`."""
    med, lo, hi, mu, sd = prep
    Xf = np.where(np.isnan(X), med, X)
    return (np.clip(Xf, lo, hi) - mu) / sd


def _design(df: pd.DataFrame, cols: list[str]) -> NDArray[np.float64]:
    """Numeric design matrix; M stage and sex binarized."""
    X = df[cols].copy()
    if "Clinical.M.Stage" in cols:
        X["Clinical.M.Stage"] = (X["Clinical.M.Stage"] > 0).astype(float)
    if "gender" in cols:
        X["gender"] = (X["gender"] == "male").astype(float)
    return X.to_numpy(dtype=float)


def _choose_lambda(X: NDArray[np.float64], times: NDArray[np.float64],
                   events: NDArray[np.int64],
                   rng: np.random.Generator) -> float:
    """Pick the ridge lambda maximizing inner-CV pooled OOF C-index.

    Ties break toward the larger (more regularized) lambda.
    """
    folds = _stratified_folds(events, 5, rng)
    best_lam, best_c = None, -np.inf
    for lam in LAMBDA_GRID:
        oof = np.full(len(times), np.nan)
        for k in range(5):
            te = folds[k]
            tr = np.setdiff1d(np.arange(len(times)), te)
            prep = _prep_fit(X[tr])
            beta = fit_ridge_cox(_prep_apply(X[tr], prep), times[tr],
                                 events[tr], lam)
            oof[te] = _prep_apply(X[te], prep) @ beta
        c = harrell_c_index(times, events, oof)
        if c > best_c + 1e-12 or (abs(c - best_c) <= 1e-12 and lam > best_lam):
            best_c, best_lam = c, lam
    return best_lam


def cross_fitted_scores(df: pd.DataFrame,
                        seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """Compute cross-fitted clinical and clinical+imaging scores.

    Args:
        df: Cohort table with ``PatientID``, ``Survival.time``,
            ``deadstatus.event``, the clinical columns in
            ``CLINICAL_COLS``, and imaging features prefixed by
            ``IMAGE_PREFIXES``.
        seed: Seed for the outer event-stratified 5-fold split (inner
            lambda-selection folds use the fixed seed 123 for every
            outer fold, matching the oncology-agent protocol).

    Returns:
        ``(scores, info)`` where ``scores`` has one row per patient with
        ``PatientID``, ``time``, ``event``, ``score_clinical`` and
        ``score_combined`` out-of-fold scores, and ``info`` records the
        feature count, chosen lambdas, and pooled OOF C-index per score.
    """
    times = df["Survival.time"].to_numpy(dtype=float)
    events = df["deadstatus.event"].to_numpy(dtype=int)
    img_cols = [c for c in df.columns if c.startswith(IMAGE_PREFIXES)]
    sets = {
        "score_clinical": CLINICAL_COLS,
        "score_combined": CLINICAL_COLS + img_cols,
    }
    out = pd.DataFrame({"PatientID": df["PatientID"].values,
                        "time": times, "event": events})
    info = {}
    rng = np.random.default_rng(seed)
    outer = _stratified_folds(events, 5, rng)
    for name, cols in sets.items():
        X = _design(df, cols)
        oof = np.full(len(df), np.nan)
        chosen = []
        for k in range(5):
            te = outer[k]
            tr = np.setdiff1d(np.arange(len(df)), te)
            lam = _choose_lambda(X[tr], times[tr], events[tr],
                                 np.random.default_rng(123))
            chosen.append(lam)
            prep = _prep_fit(X[tr])
            beta = fit_ridge_cox(_prep_apply(X[tr], prep), times[tr],
                                 events[tr], lam)
            oof[te] = _prep_apply(X[te], prep) @ beta
        out[name] = oof
        info[name] = {
            "n_features": len(cols),
            "chosen_lambdas": chosen,
            "oof_c_index": harrell_c_index(times, events, oof),
        }
    return out, info
