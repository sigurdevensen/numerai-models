# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Models for the Numerai tournament. There is currently one model track:

- `src/xgboost-model/` — an XGBoost regressor with era-based holdout validation and partial
  feature neutralization, exported as a Numerai Compute pickle.

The user writes most of the code themselves; help with debugging and speed-ups, and match
the existing style rather than restructuring.

An earlier Mojo ridge-regression track (`src/claude-model/`) and the pixi environment were
removed (`ff1d734`, `9016b1f`). Some leftovers still reference them — see Gotchas.

## Environment

Plain Python on Windows, using the system Python (3.11, matching Numerai Compute's
`Python 3.11` docker image — keep these in sync, a mismatch fails at pickle-execution time on
Numerai's side, not at upload). No pixi/WSL anymore.

Dependencies: `numpy`, `pandas`, `pyarrow`, `xgboost`, `numerai-tools`, `numerapi`,
`cloudpickle`, `matplotlib`. `.vscode/settings.json` adds `./scripts` to the analysis path
because the model code imports from `scripts/` via `sys.path`.

## Commands

```bash
python scripts/pull_data.py                       # downloads features.json + train.parquet (~3GB)
python src/xgboost-model/main.py                  # train -> validate -> export (--device auto|cuda|cpu)
python scripts/numerai_data.py                    # smoke-test data loading and print shapes
```

There are no tests or linters configured.

## Architecture

`src/xgboost-model/main.py::train` orchestrates:

1. `scripts/numerai_data.py::load_frame` — reads `data/v5.3/train.parquet` (era, `target`,
   and the union of the `"small"` model features and `"medium"` proxy features, kept as raw
   int8). `target` is `target_ender_60`, so CORR against it is CORR60.
2. `walk_forward_folds` — the most recent 60 eras are the final holdout, 13 embargoed eras
   before it; the 4×52 eras before that are walk-forward CV test blocks, each fitted on all
   earlier eras minus a 13-era embargo. Per split, features are scaled `/4` and standardized
   with mean/std from that split's fit eras only (`scale_features`, `standardize`).
3. `fit_model` — `XGBRegressor(**MODEL_PARAMS)` (`n_estimators=2000, lr=0.01, max_depth=5,
   colsample_bytree=0.1`, `hist`), then switched to `device="cpu"` because Numerai Compute
   runs on CPU. `pick_device` uses CUDA only if a GPU is actually visible (xgboost otherwise
   warns and silently falls back to CPU).
4. MMC needs meta-model predictions: `validate.py::load_meta_model` uses
   `data/v5.3/meta_model.parquet` if present (an era uses it only if it covers every row);
   otherwise `meta_model_for` trains a **proxy** (same recipe on `"medium"` features, every 4th
   fit era). Proxy MMC is a rough guide, not real MMC. The run prints which was used.
5. CV: out-of-fold predictions are neutralized per era (`neutralization.py`) at each
   `NEUTRALIZATION_SWEEP` proportion and scored by `validate.py::payout_summary`
   (`3×CORR60 + 15×MMC60` per era, then `PAYOUT_FACTOR` and the ±5% clip). The proportion with
   the best mean unclipped score is chosen — the holdout is never used for selection.
6. **Holdout gate**: the final split is scored once with the chosen proportion; only if mean
   CORR > 0 and Sharpe > 0.3 is the model **refit on all eras** and written to
   `artifacts/xgboost_model.pkl` (`serialization.py::generate_pkl`) and
   `artifacts/xgboost_model.json`. A failing run writes nothing.
7. `visualize.py::plot_corr` — per-era and cumulative holdout CORR plots (blocks on `plt.show()`).

### Submission pickle

Numerai Compute runs a cloudpickled `predict(live_features) -> DataFrame` callable.
`main.py::make_predict` builds it as a closure over the model, feature set, mean/std and
neutralization proportion. It **must mirror training preprocessing step for step**: `/4.0`,
standardize with the baked-in fit-time mean/std, predict, neutralize (live data is one era,
so the whole frame at once), then rank to `[0,1]`. Any change to `scale_features`/`standardize`
or to the neutralization must be reflected here.

## Gotchas

- `scripts/pull_data.py` saves to `data/train.parquet`, but `load_split` reads
  `data/v5.3/train.parquet`. Move the file (or fix the script) after pulling.
- `scripts/submit.py` and `scripts/export_artifacts.py` are leftovers from the Mojo model:
  `submit.py package`/`upload` builds and uploads `artifacts/model.pkl` from
  `weights.npy`/`model_meta.json`, **not** the XGBoost pickle. Don't use it for the XGBoost
  model without updating it. Docstrings in `numerai_data.py`/`validate.py` also still mention
  Mojo.
- `requirements.txt` is empty (a UTF-16 BOM only), so `pip install -r requirements.txt`
  installs nothing.
- `.gitattributes` and `.gitignore` still have pixi entries.

Uploading to Numerai is a real, live change to the user's model — never do it unless asked.

## Data & artifacts

- `data/features.json` is committed; `data/v5.3/train.parquet` is gitignored.
- `artifacts/` is gitignored except `.gitkeep`. It may contain stale Mojo outputs
  (`weights.npy`, `model.pkl`, ...) alongside `xgboost_model.{pkl,json}`.
- `example-scripts/` (if present) is a vendored clone of Numerai's example-scripts repo,
  gitignored — reference only.
- `docs/superpowers/` holds the spec/plan for the XGBoost submission pickle.
