"""Pooled and class-wise (weighted) conformal prediction sets."""
from __future__ import annotations
import numpy as np


def scores_from_proba(proba, y):
    return 1.0 - proba[np.arange(len(y)), y]


def quantile(scores, alpha, weights=None):
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        return np.inf
    if weights is None:
        weights = np.ones(n)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(scores)
    s, w = scores[order], weights[order]
    # include infinite test-point mass of weight 1
    cw = np.cumsum(w)
    total = cw[-1] + 1.0
    target = (1 - alpha) * total
    idx = np.searchsorted(cw, target, side="left")
    if idx >= n:
        return np.inf
    return float(s[idx])


def predict_sets(proba, q_pooled=None, q_class=None):
    """Return boolean matrix (n, K) of included labels."""
    n, K = proba.shape
    S = np.zeros((n, K), dtype=bool)
    for k in range(K):
        sc = 1.0 - proba[:, k]
        if q_class is not None:
            thr = q_class[k]
        else:
            thr = q_pooled
        S[:, k] = sc <= thr
    return S


def metrics(S, y, positive=1):
    covered = S[np.arange(len(y)), y]
    size = S.sum(1)
    referred = size != 1
    auto = ~referred
    # unstable called stable: singleton predicting 0 while true is 1
    pred = np.where(S.sum(1) == 1, S.argmax(1), -1)
    unsafe = ((pred == 0) & (y == positive)).mean()
    out = {
        "coverage": float(covered.mean()),
        "coverage_stable": float(covered[y == 0].mean()) if (y == 0).any() else None,
        "coverage_unstable": float(covered[y == 1].mean()) if (y == 1).any() else None,
        "referred": float(referred.mean()),
        "unstable_called_stable": float(unsafe),
        "mean_size": float(size.mean()),
    }
    return out
