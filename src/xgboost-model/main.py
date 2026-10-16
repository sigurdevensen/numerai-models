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

from numerai_tools.scoring import neutralize

from visualize import plot_corr
from serialization import generate_model_json, generate_pkl
from neutralization import neutralize_per_era

NEUTRALIZATION_PROPORTION = 0.5
NEUTRALIZATION_SWEEP = [0.0, 0.25, 0.5, 0.75, 1.0]

def make_predict(model, feature_set: list, mean, std, proportion: float):
    """Returns the predict(live_features) closure Numerai Compute calls."""
    def predict(live_features: pd.DataFrame) -> pd.DataFrame:
        # Must mirror scripts/numerai_data.py's preprocessing exactly: scale
        # raw [0, 4] features to [0, 1], then standardize with the fit-time
        # mean/std baked in at export time.
        x = live_features[feature_set].to_numpy(dtype=np.float32) / 4.0
        x = (x - mean) / std
        preds = pd.DataFrame({"prediction": model.predict(x)}, index=live_features.index)
        # Live data is a single era, so neutralize the whole frame at once.
        neutral = neutralize(preds, pd.DataFrame(x, index=live_features.index), proportion)
        return neutral["prediction"].rank(pct=True).to_frame("prediction")
    return predict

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

    raw_predictions = model.predict(holdout_X)
    for proportion in NEUTRALIZATION_SWEEP:
        swept = neutralize_per_era(raw_predictions, holdout_X, holdout_eras, proportion)
        m = per_era_corr(swept, holdout_y, holdout_eras)
        print(f"neutralization {proportion:.2f}: mean {m['mean']:.4f} std {m['std']:.4f} sharpe {m['sharpe']:.4f}")

    predictions = neutralize_per_era(raw_predictions, holdout_X, holdout_eras, NEUTRALIZATION_PROPORTION)
    metrics = per_era_corr(predictions, holdout_y, holdout_eras, min_mean=0.0, min_sharpe=0.3)
    print(metrics)

    if metrics["passed"]:
        generate_pkl(make_predict(model, feature_set, mean, std, NEUTRALIZATION_PROPORTION))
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