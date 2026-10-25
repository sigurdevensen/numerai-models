"""Per-era CORR validation using Numerai's own scoring implementation.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from numerai_tools.scoring import correlation_contribution, numerai_corr

REPO_ROOT = Path(__file__).resolve().parent.parent
META_MODEL_PATH = REPO_ROOT / "data" / "v5.3" / "meta_model.parquet"

# Payout = stake * clip(PAYOUT_FACTOR * (3 * CORR60 + 15 * MMC60), +-PAYOUT_CLIP), per round.
# `target` in v5.3 is target_ender_60, so CORR against it is CORR60. PAYOUT_FACTOR
# depends on total NMR staked and changes over time; 1.0 reports the raw multiplier score.
CORR_MULTIPLIER = 3.0
MMC_MULTIPLIER = 15.0
PAYOUT_FACTOR = 1.0
PAYOUT_CLIP = 0.05


def load_meta_model():
    """Numerai's meta-model predictions as a Series indexed by id, or None if not downloaded."""
    if not META_MODEL_PATH.exists():
        return None
    return pd.read_parquet(META_MODEL_PATH)["numerai_meta_model"]


def per_era_corr_series(predictions, targets, eras):
    """Returns a pandas Series of Numerai CORR, indexed by era, one value per era."""
    df = pd.DataFrame(
        {
            "era": np.asarray(eras),
            "prediction": np.asarray(predictions, dtype=np.float64),
            "target": np.asarray(targets, dtype=np.float64),
        }
    )
    return df.groupby("era").apply(
        lambda e: numerai_corr(e[["prediction"]], e["target"]).iloc[0],
        include_groups=False,
    )


def per_era_mmc_series(predictions, meta_model, targets, eras):
    """Returns a pandas Series of MMC (contribution to the meta model's CORR), indexed by era."""
    df = pd.DataFrame(
        {
            "era": np.asarray(eras),
            "prediction": np.asarray(predictions, dtype=np.float64),
            "meta_model": np.asarray(meta_model, dtype=np.float64),
            "target": np.asarray(targets, dtype=np.float64),
        }
    )
    return df.groupby("era").apply(
        lambda e: correlation_contribution(e[["prediction"]], e["meta_model"], e["target"]).iloc[0],
        include_groups=False,
    )


def payout_summary(corr_series, mmc_series):
    """Per-round return under CORR_MULTIPLIER * CORR60 + MMC_MULTIPLIER * MMC60.

    Each era is treated as one resolved round. `score` is the unclipped multiplier
    score; `return` applies PAYOUT_FACTOR and the +-PAYOUT_CLIP cap Numerai uses, so
    `total_return` is the summed (not compounded) return on a fixed stake.
    """
    score = CORR_MULTIPLIER * corr_series + MMC_MULTIPLIER * mmc_series
    returns = (PAYOUT_FACTOR * score).clip(-PAYOUT_CLIP, PAYOUT_CLIP)
    cumulative = returns.cumsum()
    std = float(returns.std(ddof=0))
    return {
        "corr": float(corr_series.mean()),
        "mmc": float(mmc_series.mean()),
        "score": float(score.mean()),
        "return": float(returns.mean()),
        "return_sharpe": float(returns.mean()) / std if std > 0 else 0.0,
        "total_return": float(cumulative.iloc[-1]),
        "max_drawdown": float((cumulative.cummax().clip(lower=0) - cumulative).max()),
        "n_eras": int(len(returns)),
    }


def per_era_corr(predictions, targets, eras, min_mean=0.0, min_sharpe=0.0):
    """Returns {mean, std, sharpe, n_eras, passed} for holdout predictions, era by era.

    `passed` gates whether src/train.mojo proceeds to export/submit: mean CORR
    must beat `min_mean` and the Sharpe (mean/std across eras) must beat
    `min_sharpe`, i.e. the signal must be both positive and not noise-sized.
    """
    corrs = per_era_corr_series(predictions, targets, eras)
    mean = float(corrs.mean())
    std = float(corrs.std(ddof=0))
    sharpe = mean / std if std > 0 else 0.0
    return {
        "mean": mean,
        "std": std,
        "sharpe": sharpe,
        "n_eras": int(len(corrs)),
        "passed": bool(mean > min_mean and sharpe > min_sharpe),
    }
