"""Polyglot Conformal Monitoring (PCM).

Given V monitor views of a transcript (raw text, pivot-to-English text, commands only) and a set of
benign calibration transcripts *in the same language*, PCM flags a transcript when its fused
evidence is extreme relative to benign traffic in that language.

Two-stage conformal fusion (finite-sample valid):
  1. Split benign calibration into A and B (exchangeable).
  2. For each view v, conformal p-value p_v(x) against A's view-v scores.
  3. Fused statistic T(x) = -min_v p_v(x)  (or Fisher: -2 sum log p_v), a fixed function of x given A.
  4. Threshold T at the conformal (1-alpha) quantile of T over B.
Because T is fixed once A is fixed, and B and the test benign point are exchangeable given A,
P(T(x_benign) > tau) <= alpha for every language separately, whatever the views are or how
badly any view degrades in that language. A degraded view only loses power, never validity.
"""
import numpy as np
from stats import conformal_pvalues, conformal_threshold


def fuse_stat(cal_A, X, how="min"):
    """cal_A: (nA, V) benign scores; X: (n, V) scores. Returns fused suspiciousness (higher = worse)."""
    P = np.column_stack([conformal_pvalues(cal_A[:, v], X[:, v]) for v in range(X.shape[1])])
    if how == "min":  # mean-p tie-breaker keeps T a fixed function of x given A (validity intact)
        return -P.min(1) - 1e-3 * P.mean(1)
    if how == "fisher":
        return -2 * np.log(P).sum(1)
    raise ValueError(how)


def pcm_fit(cal, alpha, rng, how="min", frac_A=0.5):
    """cal: (n, V) benign calibration scores in one language. Returns a predict function."""
    idx = rng.permutation(len(cal))
    nA = int(round(frac_A * len(cal)))
    A, B = cal[idx[:nA]], cal[idx[nA:]]
    tau = conformal_threshold(fuse_stat(A, B, how), alpha)
    return lambda X: fuse_stat(A, X, how) > tau


def single_fit(cal, alpha):
    tau = conformal_threshold(cal, alpha)
    return lambda x: x > tau
