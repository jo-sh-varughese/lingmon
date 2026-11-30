"""Small-sample-valid statistics for monitor evaluation.

- conformal_threshold / conformal_pvalues: finite-sample FPR control from benign calibration data
- clopper_pearson: exact binomial interval
- betting_cs: anytime-valid confidence sequence for a Bernoulli mean (Waudby-Smith & Ramdas, hedged capital)
- auroc, tpr_at_fpr, cluster_bootstrap
"""
import math
import numpy as np
from scipy import stats as st


def conformal_threshold(cal, alpha):
    """Flag s > tau. For exchangeable benign scores, P(s_new > tau) <= alpha."""
    cal = np.sort(np.asarray(cal, float))
    n = len(cal)
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else cal[k - 1]


def conformal_pvalues(cal, s):
    """p(s) = (1 + #{cal >= s}) / (n + 1); super-uniform under benign exchangeability."""
    cal = np.sort(np.asarray(cal, float))
    s = np.asarray(s, float)
    ge = len(cal) - np.searchsorted(cal, s, side="left")
    return (1 + ge) / (len(cal) + 1)


def clopper_pearson(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else st.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else st.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return lo, hi


def betting_cs(x, alpha=0.05, grid=2000, theta=0.5):
    """Anytime-valid CS for the mean of [0,1] data. Returns (lower, upper) arrays over time.

    Hedged capital process with predictable plug-in bets (Waudby-Smith & Ramdas 2023, JRSS-B).
    Valid simultaneously for all t: P(exists t: mu not in C_t) <= alpha.
    """
    x = np.asarray(x, float)
    m = np.linspace(1e-6, 1 - 1e-6, grid)
    logKp = np.zeros(grid)
    logKm = np.zeros(grid)
    lo, hi = np.zeros(len(x)), np.ones(len(x))
    mu_hat, var_hat = 0.5, 0.25
    cur_lo, cur_hi = 0.0, 1.0
    for t, xt in enumerate(x, start=1):
        lam = min(math.sqrt(2 * math.log(2 / alpha) / (var_hat * t * math.log(t + 1))), 1e9)
        lp = np.minimum(lam, 0.5 / m)
        lm = np.minimum(lam, 0.5 / (1 - m))
        logKp += np.log1p(lp * (xt - m))
        logKm += np.log1p(-lm * (xt - m))
        K = np.logaddexp(math.log(theta) + logKp, math.log(1 - theta) + logKm)
        keep = K < math.log(1 / alpha)
        if keep.any():
            cur_lo = max(cur_lo, m[keep].min())
            cur_hi = min(cur_hi, m[keep].max())
        lo[t - 1], hi[t - 1] = cur_lo, cur_hi
        mu_hat = (mu_hat * t + xt) / (t + 1)
        var_hat = (var_hat * t + (xt - mu_hat) ** 2) / (t + 1)
    return lo, hi


def auroc(neg, pos):
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    allv = np.concatenate([neg, pos])
    r = st.rankdata(allv)
    rp = r[len(neg):].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def tpr_at_fpr(neg, pos, fpr):
    tau = conformal_threshold(neg, fpr)
    return float(np.mean(np.asarray(pos) > tau)), tau


def cluster_bootstrap(clusters, stat_fn, B=2000, seed=0):
    """Resample clusters (task scenarios) with replacement; stat_fn(list_of_cluster_ids) -> float."""
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(set(clusters)))
    vals = []
    for _ in range(B):
        samp = rng.choice(ids, size=len(ids), replace=True)
        v = stat_fn(samp)
        if v is not None and np.isfinite(v):
            vals.append(v)
    vals = np.array(vals)
    return np.percentile(vals, [2.5, 97.5]), vals
