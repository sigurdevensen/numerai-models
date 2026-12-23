"""Turns raw model output into a submission. Shared by backtests and the exported pickle.

Compute has an old numerai-tools, so nothing here may import it.
"""
import pandas as pd
from scipy.stats import norm


def gaussian_rank(x):
    """Rank a Series and map it to a standard normal."""
    return norm.ppf((x.rank(method="average") - 0.5) / len(x))


def postprocess(raw, benchmark, benchmark_removal=0.0):
    """Ranks one date's predictions to (0, 1), after removing a share of the benchmark."""
    p = gaussian_rank(raw)
    if benchmark_removal:
        b = gaussian_rank(benchmark)
        p = p - benchmark_removal * b * (p @ b) / (b @ b)
    return pd.Series(p, index=raw.index).rank(method="average", pct=True)
