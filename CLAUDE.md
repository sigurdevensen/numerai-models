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

1. `scripts/numerai_data.py::load_split` — reads `data/v5.3/train.parquet` with the given
   feature set from `data/features.json` (`"small"`), holds out the most recent 60 eras,
   embargoes the 13 before them (the target looks ~13 weekly eras ahead), scales raw `[0,4]`
   features to `[0,1]`, then standardizes with mean/std from the fit split only. Returns
   mean/std so the exported predictor can apply the identical transform.
2. `XGBRegressor` fit (`n_estimators=2000, lr=0.01, max_depth=5, colsample_bytree=0.1`,
   `hist`). `pick_device` uses CUDA if the xgboost build supports it and a GPU works; after
   fitting the model is switched to `device="cpu"` because Numerai Compute runs on CPU.
3. `neutralization.py::neutralize_per_era` — neutralizes holdout predictions against the
   features within each era via `numerai_tools.scoring.neutralize`. A sweep over
   `NEUTRALIZATION_SWEEP` is printed for comparison; `NEUTRALIZATION_PROPORTION` (0.5) is
   the one actually used.
4. `scripts/validate.py::per_era_corr` — per-era Numerai CORR (`numerai_corr`), returning
   mean/std/sharpe/passed.
5. **Holdout gate**: only if mean CORR > 0 and Sharpe > 0.3 does it write
   `artifacts/xgboost_model.pkl` (`serialization.py::generate_pkl`) and
   `artifacts/xgboost_model.json`. A failing run writes nothing.
6. `visualize.py::plot_corr` — per-era and cumulative CORR plots (blocks on `plt.show()`).

### Submission pickle

Numerai Compute runs a cloudpickled `predict(live_features) -> DataFrame` callable.
`main.py::make_predict` builds it as a closure over the model, feature set, mean/std and
neutralization proportion. It **must mirror training preprocessing step for step**: `/4.0`,
standardize with the baked-in fit-time mean/std, predict, neutralize (live data is one era,
so the whole frame at once), then rank to `[0,1]`. Any change to `load_split`'s preprocessing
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
