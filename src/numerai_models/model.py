"""The XGBoost model."""
import xgboost as xgb

from . import data

PARAMS = dict(
    learning_rate=0.01,
    max_depth=5,
    colsample_bytree=0.1,
    # Most features have 5 distinct values; the extra bins are for the 22 continuous ones.
    max_bin=32,
    tree_method="hist",
    objective="reg:squarederror",
    seed=0,
)


class Batches(xgb.DataIter):
    """Streams training rows into xgboost, so the full float matrix never sits in memory."""

    def __init__(self, dates, features, target):
        super().__init__()
        self.args = dates, features + [target]
        self.features, self.target = features, target
        self.reset()

    def reset(self):
        self.tables = data.tables(*self.args)

    def next(self, input_data):
        table = next(self.tables, None)
        if table is None:
            return 0
        frame = table.to_pandas().dropna(subset=[self.target])
        input_data(data=frame[self.features], label=frame[self.target])
        return 1


def fit(dates, features, target=data.TARGET, rounds=2000, params=None):
    params = {**PARAMS, **(params or {})}
    matrix = xgb.QuantileDMatrix(Batches(dates, features, target), max_bin=params["max_bin"])
    return xgb.train(params, matrix, rounds)
