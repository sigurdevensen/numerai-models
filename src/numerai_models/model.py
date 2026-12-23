"""The LightGBM model."""
import lightgbm as lgb
import pandas as pd
import pyarrow as pa

from . import data
from .predict import gaussian_rank

RESIDUAL = "residual"

PARAMS = dict(
    objective="l2",
    learning_rate=0.01,
    max_depth=5,
    num_leaves=32,
    feature_fraction=0.1,
    # Most features have 5 distinct values; the extra bins are for the 22 continuous ones.
    max_bin=32,
    # With 10% of 1,039 columns sampled per tree, col-wise is about 18x faster than xgboost.
    force_col_wise=True,
    feature_pre_filter=False,  # so runs can change min_data_in_leaf
    deterministic=True,
    seed=0,
    verbose=-1,
)


def matrix(dates, features):
    """Binned features for `dates`, in the row order of data.load. Reusable across targets.

    Built from arrow, so features stay int8 and the full float matrix never sits in memory.
    """
    table = pa.concat_tables(t.select(features) for t in data.tables(dates, features))
    return lgb.Dataset(table, params=PARAMS).construct()


def benchmark_residual(frame):
    """The target minus its per-date least-squares fit on the benchmark's gaussian ranks.

    NaN on dates without a benchmark (before 2006).
    """
    def residual(g):
        b = gaussian_rank(g[data.BENCHMARK])
        y = g[data.TARGET] - g[data.TARGET].mean()
        return y - b * (b @ y) / (b @ b)

    return pd.concat(residual(g) for _, g in frame.groupby("date")).loc[frame.index]


def labels(dates, target):
    """Training labels for `dates`, in the row order of data.load."""
    if target != RESIDUAL:
        return data.load(dates, [target])[target]
    frame = data.load(dates, [data.TARGET])
    return benchmark_residual(frame.merge(data.load_benchmark(), on=data.KEYS, how="left", validate="one_to_one"))


def train(matrix, label, rounds=2000, params=None):
    """Fits on a dataset from `matrix`. Rows with a NaN label get zero weight."""
    matrix.set_label(label.fillna(0).to_numpy())
    matrix.set_weight(label.notna().to_numpy("float32"))
    return lgb.train({**PARAMS, **(params or {})}, matrix, rounds)
