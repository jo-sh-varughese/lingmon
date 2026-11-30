"""Task-level (cluster) conformal calibration for monitors deployed on NEW task types.

Standard split conformal guarantees FPR <= alpha only when test benign traffic is exchangeable with
calibration traffic. When test transcripts come from task scenarios never seen in calibration, that
fails (we measure 6-8% at nominal 5%). Distribution-free validity for a new scenario needs at least
1/alpha - 1 calibration scenarios, so with few scenarios we target the expected FPR over new
scenarios instead:

  pooled     : scenario-balanced pooled CDF (each calibration scenario weighted equally; Dunn,
               Wasserman & Ramdas 2022, two-layer hierarchical conformal).
  pooled_cv  : pooled CDF at an adjusted level alpha' chosen by leave-one-scenario-out
               cross-calibration on the calibration scenarios only: the largest alpha' whose
               held-out-scenario FPR (averaged over the K folds) is <= alpha.
"""
import numpy as np


def pooled_threshold(scores, groups, alpha):
    """Smallest t with scenario-balanced FPR(t) = mean_k mean_i 1{s_ki > t} <= alpha."""
    gs = np.unique(groups)
    cand = np.unique(scores)
    fpr = np.zeros(len(cand))
    for g in gs:
        s = np.sort(scores[groups == g])
        fpr += (len(s) - np.searchsorted(s, cand, side="right")) / len(s)
    fpr /= len(gs)
    ok = np.where(fpr <= alpha)[0]
    return cand[ok[0]] if len(ok) else np.inf


def pooled_cv_threshold(scores, groups, alpha, grid=None):
    gs = np.unique(groups)
    grid = np.linspace(alpha / 10, alpha, 40) if grid is None else grid
    best = grid[0]
    for a in grid:
        held = []
        for g in gs:
            tr = groups != g
            t = pooled_threshold(scores[tr], groups[tr], a)
            held.append(np.mean(scores[groups == g] > t))
        if np.mean(held) <= alpha:
            best = a
    return pooled_threshold(scores, groups, best), best


def fit(scores, groups, alpha, method="pooled_cv"):
    if method == "pooled":
        t = pooled_threshold(scores, groups, alpha)
    else:
        t, _ = pooled_cv_threshold(scores, groups, alpha)
    return lambda x: x > t
