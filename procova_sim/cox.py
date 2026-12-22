"""Cox proportional-hazards utilities (Breslow ties), no external survival libs.

Two fitters:
- fit_cox: unpenalized, Newton-Raphson, returns coefficients + standard
  errors from the observed information. Used for trial analysis models
  (1-2 covariates) inside the simulation loop, so it is kept lean.
- fit_ridge_cox: L2-penalized, L-BFGS-B with analytic gradient. Used to
  train prognostic-score models (up to 51 covariates) in cross-fitting.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats
from scipy.optimize import minimize


def _sorted(X: NDArray[np.float64], times: NDArray[np.float64],
            events: NDArray[np.int64]) -> tuple[NDArray[np.float64],
                                                NDArray[np.float64],
                                                NDArray[np.int64]]:
    """Sort subjects by descending time (risk sets become prefixes)."""
    order = np.argsort(-times, kind="stable")
    return X[order], times[order], events[order]


def _block_ends(times_desc: NDArray[np.float64]) -> NDArray[np.int64]:
    """End index of each tied-time block in descending-sorted times."""
    n = len(times_desc)
    ends = np.empty(n, dtype=int)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and times_desc[j + 1] == times_desc[i]:
            j += 1
        ends[i:j + 1] = j
        i = j + 1
    return ends


def _loglik_grad_hess(beta: NDArray[np.float64], X: NDArray[np.float64],
                      times: NDArray[np.float64],
                      events: NDArray[np.int64],
                      ends: NDArray[np.int64]) -> tuple[float,
                                                         NDArray[np.float64],
                                                         NDArray[np.float64]]:
    """Breslow partial log-likelihood, gradient, Hessian (X/times/events
    pre-sorted by descending time; ends = tied-block end indices)."""
    eta = X @ beta
    shift = eta.max()
    w = np.exp(eta - shift)
    cum_w = np.cumsum(w)
    cum_wx = np.cumsum(X * w[:, None], axis=0)
    # risk-set sums at each subject's event time (end of tied block)
    S0 = cum_w[ends]
    S1 = cum_wx[ends]
    mean_x = S1 / S0[:, None]
    ev = events == 1
    loglik = np.sum(eta[ev] - shift - np.log(S0[ev]))
    grad = np.sum(X[ev] - mean_x[ev], axis=0)
    # Hessian: -sum over events of risk-set covariance of X.
    # Cov = S2/S0 - mean mean^T; build S2 only for event rows via
    # cumulative sums of outer products (p is small in analysis models;
    # for ridge training we use gradient only, see fit_ridge_cox).
    p = X.shape[1]
    hess = np.zeros((p, p))
    Xw = X * w[:, None]
    for a in range(p):
        for b in range(a, p):
            cum = np.cumsum(Xw[:, a] * X[:, b])
            s2 = cum[ends][ev] / S0[ev]
            cov = s2 - mean_x[ev, a] * mean_x[ev, b]
            hess[a, b] = hess[b, a] = -np.sum(cov)
    return loglik, grad, hess


def fit_cox(X: ArrayLike, times: ArrayLike, events: ArrayLike,
            max_iter: int = 50, tol: float = 1e-9) -> dict:
    """Fit an unpenalized Cox proportional-hazards model (Breslow ties).

    Args:
        X: Covariate matrix, shape (n, p); a 1-D array is one covariate.
        times: Observed times (event or censoring), shape (n,).
        events: Event indicators (1 = event, 0 = censored), shape (n,).
        max_iter: Maximum Newton-Raphson iterations.
        tol: Convergence tolerance on the largest coefficient step.

    Returns:
        Dict with ``beta`` and ``se`` arrays (shape (p,)), the maximized
        partial ``loglik``, and a ``converged`` flag.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    Xs, ts, es = _sorted(X, times, events)
    ends = _block_ends(ts)
    beta = np.zeros(X.shape[1])
    converged = False
    for _ in range(max_iter):
        ll, grad, hess = _loglik_grad_hess(beta, Xs, ts, es, ends)
        try:
            step = np.linalg.solve(-hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(-hess, grad, rcond=None)[0]
        # step-halving to guarantee log-likelihood increase
        scale = 1.0
        for _ in range(30):
            cand = beta + scale * step
            ll_c, _, _ = _loglik_grad_hess(cand, Xs, ts, es, ends)
            if ll_c >= ll - 1e-10:
                break
            scale *= 0.5
        beta = beta + scale * step
        if np.max(np.abs(scale * step)) < tol:
            converged = True
            break
    ll, grad, hess = _loglik_grad_hess(beta, Xs, ts, es, ends)
    cov = np.linalg.inv(-hess)
    se = np.sqrt(np.diag(cov))
    return {"beta": beta, "se": se, "loglik": ll, "converged": converged}


def wald_p(beta: float, se: float) -> float:
    """Two-sided Wald p-value for a coefficient estimate and its SE."""
    z = beta / se
    return float(2 * stats.norm.sf(abs(z)))


def fit_ridge_cox(X: ArrayLike, times: ArrayLike, events: ArrayLike,
                  lam: float) -> NDArray[np.float64]:
    """Fit a ridge-penalized Cox model.

    Minimizes ``-loglik + lam / 2 * ||beta||^2`` by L-BFGS-B with an
    analytic gradient. Returns the coefficient array, shape (p,).
    """
    X = np.asarray(X, dtype=float)
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    Xs, ts, es = _sorted(X, times, events)
    ends = _block_ends(ts)
    ev = es == 1

    def neg_obj(beta):
        eta = Xs @ beta
        shift = eta.max()
        w = np.exp(eta - shift)
        cum_w = np.cumsum(w)
        cum_wx = np.cumsum(Xs * w[:, None], axis=0)
        S0 = cum_w[ends]
        mean_x = cum_wx[ends] / S0[:, None]
        loglik = np.sum(eta[ev] - shift - np.log(S0[ev]))
        grad = np.sum(Xs[ev] - mean_x[ev], axis=0)
        return -loglik + 0.5 * lam * beta @ beta, -grad + lam * beta

    res = minimize(neg_obj, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 500})
    return res.x


def harrell_c_index(times: ArrayLike, events: ArrayLike,
                    risk: ArrayLike) -> float:
    """Harrell's concordance index of a risk score (higher = riskier).

    A pair is comparable when the earlier time is an event; tied risk
    scores count one half. Returns NaN when no pair is comparable.
    """
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    risk = np.asarray(risk, dtype=float)
    concordant = 0.0
    comparable = 0
    for i in range(len(times)):
        if events[i] != 1:
            continue
        mask = (times > times[i]) | ((times == times[i]) & (events == 0))
        if not mask.any():
            continue
        comparable += int(mask.sum())
        concordant += float(np.sum(risk[mask] < risk[i]))
        concordant += 0.5 * float(np.sum(risk[mask] == risk[i]))
    return concordant / comparable if comparable else float("nan")
