"""Simple XGBoost baseline for Numerai."""
import argparse
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from numerai_data import load_frame, scale_features, standardize, walk_forward_folds
from validate import load_meta_model, payout_summary, per_era_corr, per_era_corr_series, per_era_mmc_series

from numerai_tools.scoring import neutralize

from visualize import plot_corr
from serialization import generate_model_json, generate_pkl
from neutralization import neutralize_per_era

FEATURE_SET = "small"
NEUTRALIZATION_SWEEP = [0.0, 0.25, 0.5, 0.75, 1.0]
MODEL_PARAMS = dict(
    n_estimators=2000,
    learning_rate=0.01,
    max_depth=5,
    colsample_bytree=0.1,
    tree_method="hist",
)

# Stand-in meta model for MMC when data/v5.3/meta_model.parquet doesn't cover an era:
# Numerai's example-model recipe on the broader "medium" feature set, trained on
# every 4th era like Numerai's example notebook (adjacent eras' targets overlap).
# It's only a proxy -- the real meta model is a stake-weighted ensemble of thousands
# of models -- so proxy MMC is a rough guide, not what Numerai would pay.
PROXY_FEATURE_SET = "medium"
PROXY_ERA_STRIDE = 4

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
    # Without a visible GPU, xgboost warns and silently trains on CPU instead of raising.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            XGBRegressor(n_estimators=1, device="cuda").fit(np.zeros((2, 1)), np.zeros(2))
        except xgboost.core.XGBoostError:
            return "cpu"
    if any("GPU" in str(w.message) for w in caught):
        return "cpu"
    return "cuda"

def fit_model(X, y, device):
    model = XGBRegressor(**MODEL_PARAMS, device=device)
    model.fit(X, y)
    # Numerai Compute runs the pickle on CPU, so the exported model must not
    # carry device="cuda". Predicting numpy input on the GPU would also just
    # fall back to CPU with a device-mismatch warning.
    model.set_params(device="cpu")
    return model

def meta_model_for(df, fit_eras, test_df, proxy_features, real_meta_model, device):
    """Meta-model predictions for test_df's rows, plus the number of eras that used the real one.

    An era uses Numerai's meta model only if it covers every row; otherwise the whole
    era falls back to the proxy, so one era's MMC never mixes the two.
    """
    real = real_meta_model.reindex(test_df.index) if real_meta_model is not None else None
    covered = (
        real.notna().groupby(test_df["era"]).transform("all").to_numpy()
        if real is not None
        else np.zeros(len(test_df), dtype=bool)
    )
    mm = np.empty(len(test_df))
    if covered.any():
        mm[covered] = real.to_numpy()[covered]
    if not covered.all():
        proxy_eras = sorted(fit_eras)[::PROXY_ERA_STRIDE]
        proxy_df = df[df["era"].isin(proxy_eras)]
        proxy = fit_model(scale_features(proxy_df, proxy_features), proxy_df["target"].to_numpy(), device)
        mm[~covered] = proxy.predict(scale_features(test_df[~covered], proxy_features))
    return mm, int(test_df.loc[covered, "era"].nunique())

def run_split(df, feature_set, proxy_features, real_meta_model, fit_eras, test_eras, device):
    """Fits on fit_eras and returns everything needed to score test_eras at any neutralization."""
    fit_df = df[df["era"].isin(fit_eras)]
    test_df = df[df["era"].isin(test_eras)]
    _, _, fit_X, test_X = standardize(scale_features(fit_df, feature_set), scale_features(test_df, feature_set))
    model = fit_model(fit_X, fit_df["target"].to_numpy(), device)
    mm, real_eras = meta_model_for(df, fit_eras, test_df, proxy_features, real_meta_model, device)
    return {
        "raw": model.predict(test_X),
        "X": test_X,
        "y": test_df["target"].to_numpy(),
        "eras": test_df["era"].to_numpy(),
        "meta_model": mm,
        "real_eras": real_eras,
    }

def score(split, proportion):
    """Neutralizes at `proportion`; returns (predictions, corr series, payout summary)."""
    preds = neutralize_per_era(split["raw"], split["X"], split["eras"], proportion)
    corr = per_era_corr_series(preds, split["y"], split["eras"])
    mmc = per_era_mmc_series(preds, split["meta_model"], split["y"], split["eras"])
    return preds, corr, payout_summary(corr, mmc)

def print_summary(label, s):
    print(
        f"{label}: CORR60 {s['corr']:.4f}  MMC60 {s['mmc']:.4f}  score {s['score']:.4f}  "
        f"return/round {s['return']:.4f} (sharpe {s['return_sharpe']:.2f})  "
        f"total {s['total_return']:.3f} over {s['n_eras']} eras  max DD {s['max_drawdown']:.3f}"
    )

def concat_splits(splits):
    out = {k: np.concatenate([s[k] for s in splits]) for k in ("raw", "y", "eras", "meta_model")}
    out["X"] = np.concatenate([s["X"] for s in splits])
    out["real_eras"] = sum(s["real_eras"] for s in splits)
    return out

def train(device: str):
    print(f"training on {device}")
    sets, df = load_frame((FEATURE_SET, PROXY_FEATURE_SET))
    feature_set, proxy_features = sets[FEATURE_SET], sets[PROXY_FEATURE_SET]
    real_meta_model = load_meta_model()
    print(f"meta model: {'data/v5.3/meta_model.parquet' if real_meta_model is not None else 'not found, proxy only'}")

    folds, (final_fit_eras, holdout_eras) = walk_forward_folds(df["era"].unique())

    # 1. Walk-forward CV: choose the neutralization proportion on out-of-fold eras only,
    #    so the holdout below stays untouched until the final check.
    splits = []
    for i, (fit_eras, test_eras) in enumerate(folds):
        print(f"fold {i + 1}/{len(folds)}: fit eras {min(fit_eras)}-{max(fit_eras)}, test eras {min(test_eras)}-{max(test_eras)}")
        splits.append(run_split(df, feature_set, proxy_features, real_meta_model, fit_eras, test_eras, device))
    cv = concat_splits(splits)
    print(f"CV MMC uses the real meta model on {cv['real_eras']} of {len(np.unique(cv['eras']))} eras")

    results = {}
    for proportion in NEUTRALIZATION_SWEEP:
        _, _, results[proportion] = score(cv, proportion)
        print_summary(f"CV neutralization {proportion:.2f}", results[proportion])
    # Pick on the unclipped score: with the payout clip binding most rounds, clipped
    # return mostly measures how often a variant hits the cap.
    proportion = max(results, key=lambda p: results[p]["score"])
    print(f"chosen neutralization proportion: {proportion:.2f}")

    # 2. Final holdout, scored once with the CV-chosen proportion.
    print(f"holdout: fit eras {min(final_fit_eras)}-{max(final_fit_eras)}, holdout eras {min(holdout_eras)}-{max(holdout_eras)}")
    holdout = run_split(df, feature_set, proxy_features, real_meta_model, final_fit_eras, holdout_eras, device)
    predictions, _, summary = score(holdout, proportion)
    print(f"holdout MMC uses the real meta model on {holdout['real_eras']} of {len(holdout_eras)} eras")
    print_summary("holdout", summary)
    metrics = per_era_corr(predictions, holdout["y"], holdout["eras"], min_mean=0.0, min_sharpe=0.3)
    print(metrics)

    # 3. Export: the holdout validated the recipe, so refit it on every era (including
    #    the most recent ones) for the submitted model.
    if metrics["passed"]:
        print("refitting on all eras for export")
        mean, std, all_X = standardize(scale_features(df, feature_set))
        model = fit_model(all_X, df["target"].to_numpy(), device)
        generate_pkl(make_predict(model, feature_set, mean, std, proportion))
        generate_model_json(model)
    else:
        print(
            f"holdout check failed (mean CORR {metrics['mean']:.4f} <= 0.0 or "
            f"sharpe {metrics['sharpe']:.4f} <= 0.3) -- skipping submission pickle."
        )

    plot_corr(predictions, holdout["y"], holdout["eras"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    train(pick_device(parser.parse_args().device))
