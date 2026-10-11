"""Simple XGBoost baseline for Numerai."""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from numerai_data import load_split
from validate import per_era_corr, per_era_corr_series

from visualize import plot_corr
from serialization import generate_model_json, generate_pkl

def predict(live_features: pd.DataFrame, model, feature_set: list, mean: float, std: float) -> pd.DataFrame:
    # Must mirror scripts/numerai_data.py's preprocessing exactly: scale
    # raw [0, 4] features to [0, 1], then standardize with the fit-time
    # mean/std baked in at export time.
    x = live_features[feature_set].to_numpy(dtype=np.float32) / 4.0
    x = (x - mean) / std
    preds = model.predict(x)
    return pd.Series(preds, index=live_features.index).to_frame("prediction")

def pick_device(requested: str) -> str:
    """Resolve --device: "auto" uses the GPU if this xgboost build has CUDA and a GPU is usable."""
    if requested != "auto":
        return requested
    if not xgboost.build_info().get("USE_CUDA"):
        return "cpu"
    try:
        XGBRegressor(n_estimators=1, device="cuda").fit(np.zeros((2, 1)), np.zeros(2))
    except xgboost.core.XGBoostError:
        return "cpu"
    return "cuda"

def train(device: str):
    print(f"training on {device}")
    feature_set, fit_X, fit_y, holdout_X, holdout_y, holdout_eras, mean, std = load_split(
        feature_set_name="small"
    )

    model = XGBRegressor(
        n_estimators=2000,
        learning_rate=0.01,
        max_depth=5,
        colsample_bytree=0.1,
        tree_method="hist",
        device=device,
    )
    model.fit(fit_X, fit_y)
    # Numerai Compute runs the pickle on CPU, so the exported model must not
    # carry device="cuda". Predicting numpy input on the GPU would also just
    # fall back to CPU with a device-mismatch warning.
    model.set_params(device="cpu")

    predictions = model.predict(holdout_X)
    metrics = per_era_corr(predictions, holdout_y, holdout_eras, min_mean=0.0, min_sharpe=0.3)
    print(metrics)

    if metrics["passed"]:
        generate_pkl(model.predict)
        generate_model_json(model)
    else:
        print(
            f"holdout check failed (mean CORR {metrics['mean']:.4f} <= 0.0 or "
            f"sharpe {metrics['sharpe']:.4f} <= 0.3) -- skipping submission pickle."
        )

    plot_corr(predictions, holdout_y, holdout_eras)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    train(pick_device(parser.parse_args().device))