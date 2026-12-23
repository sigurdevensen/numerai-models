"""NCORR, NBMC and churn per date, built from numerai-tools' own functions.

numerai-tools neutralizes again for every metric. Here each date is neutralized once for
all candidates and the benchmark together; tests check the results match the library.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from numerai_tools.scoring import (
    center, contribution_scores, gaussian, neutralize, orthogonalize, tie_kept_rank,
)

from .data import BENCHMARK, KEYS, TARGET

BLOCK_WEEKS = 13


def _residuals(frame, neutralizers, columns):
    # numerai-tools requires a sorted index.
    frame = frame.set_index("numerai_ticker").sort_index()
    if len(frame) != len(neutralizers) or not frame.index.isin(neutralizers.index).all():
        raise ValueError("predictions must cover the full neutralizer universe")
    neutralizers = neutralizers.loc[frame.index]
    return neutralize(gaussian(tie_kept_rank(frame[columns + [BENCHMARK]])), neutralizers), frame[TARGET]


def _score_date(residuals, target, columns):
    ok = target.notna()
    if not ok.all():
        raise ValueError("only score dates with matured targets")
    p, m = residuals[columns], residuals[BENCHMARK].to_numpy()
    ncorr = p.corrwith(center(target))
    nbmc = contribution_scores(orthogonalize(p.to_numpy(), m), target, p)
    return ncorr, nbmc


def score(frame, neutralizers, columns, threads=4):
    """Scores prediction `columns`; returns a DataFrame indexed by (date, model).

    `frame` needs KEYS, TARGET, BENCHMARK and `columns`; `neutralizers` maps date to a
    function reading that date's matrix. churn is against the previous scored week.
    """
    groups = dict(list(frame[KEYS + [TARGET, BENCHMARK] + columns].groupby("date")))
    dates = sorted(groups)

    def work(d):
        residuals, target = _residuals(groups[d], neutralizers[d](), columns)
        return residuals[columns], _score_date(residuals, target, columns)

    rows, previous, previous_date = [], None, None
    with ThreadPoolExecutor(threads) as pool:
        for d, (residuals, (ncorr, nbmc)) in zip(dates, pool.map(work, dates)):
            churn = pd.Series(np.nan, index=columns)
            if previous is not None and (pd.Timestamp(d) - pd.Timestamp(previous_date)).days == 7:
                shared = residuals.index.intersection(previous.index)
                churn = 1 - residuals.loc[shared].corrwith(previous.loc[shared], method="spearman")
            rows.append(pd.DataFrame({"date": d, "ncorr": ncorr, "nbmc": nbmc, "churn": churn}))
            previous, previous_date = residuals, d
    return pd.concat(rows).rename_axis("model").reset_index().set_index(["date", "model"])


def block_bootstrap(series, n=5000, block=BLOCK_WEEKS, level=0.9, seed=0):
    """Confidence interval for the mean of a weekly series, resampling circular blocks.

    For a paired comparison, pass the per-date difference between two models.
    """
    x = np.asarray(series, dtype=float)
    starts = np.random.default_rng(seed).integers(0, len(x), (n, int(np.ceil(len(x) / block))))
    index = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, : len(x)] % len(x)
    tail = (1 - level) / 2
    return tuple(np.quantile(x[index].mean(axis=1), [tail, 1 - tail]))


def summarize(scores):
    """One row per model: mean metrics and the 90% interval for mean NBMC."""
    out = scores.groupby("model", sort=False).mean()
    intervals = scores["nbmc"].groupby("model", sort=False).apply(lambda s: block_bootstrap(s))
    out["nbmc_low"], out["nbmc_high"] = zip(*intervals.loc[out.index])
    out["weeks"] = scores.groupby("model", sort=False).size()
    return out


def paired(scores, reference):
    """Mean NBMC difference from `reference`, with a 90% interval from paired weeks."""
    nbmc = scores["nbmc"].unstack("model")
    diff = nbmc.drop(columns=reference).sub(nbmc[reference], axis=0)
    rows = {m: (diff[m].mean(), *block_bootstrap(diff[m])) for m in diff}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["mean", "low", "high"])
