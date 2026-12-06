"""
evaluate.py — score counts against the truth, and recover stoichiometry.

Binomial fit:
  If a complex has N subunits and each carries a working dye with probability p,
  the number of dyes k per spot follows Binomial(N, p). Spots with k = 0 are
  invisible, so the observed counts follow a ZERO-TRUNCATED binomial.
  We fit N (integer) and p by maximum likelihood over a grid.
"""
import numpy as np
from scipy.stats import binom


def accuracy(true_counts, counted):
    true_counts, counted = np.asarray(true_counts), np.asarray(counted)
    return float(np.mean(true_counts == counted)) if len(counted) else np.nan


def confusion(true_counts, counted, max_n):
    m = np.zeros((max_n + 1, max_n + 1), dtype=int)
    for t, c in zip(true_counts, counted):
        m[min(t, max_n), min(c, max_n)] += 1
    return m


def fit_truncated_binomial(counts, n_max=12):
    counts = np.asarray([c for c in counts if c >= 1])
    best = (None, None, -np.inf)
    ps = np.linspace(0.05, 1.0, 96)
    for N in range(max(1, counts.max()), n_max + 1):
        for p in ps:
            pk = binom.pmf(counts, N, p)
            p0 = binom.pmf(0, N, p)
            with np.errstate(divide="ignore"):
                ll = np.sum(np.log(pk / (1 - p0) + 1e-300))
            if ll > best[2]:
                best = (N, p, ll)
    return {"N": best[0], "p": float(best[1]), "loglik": float(best[2])}
