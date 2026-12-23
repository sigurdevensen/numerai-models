# Numer.ai Models

Models for the [Numerai](https://numer.ai) tournament, being rebuilt for the v6.0 dataset. There is no submittable model yet.

The current model is LightGBM trained on `target_jupiter_60`. It is judged on NBMC, its contribution beyond Numerai's own benchmark model, using purged walk-forward validation. The [rework plan](docs/superpowers/plans/2026-12-22-numerai-v6-rework.md) has the reasoning and next steps.

## Structure

```bash
src/numerai_models/  data loading, splits, model, scoring and the command line
tests/               tests on synthetic data
experiments.csv      log of experiment results
data/                downloaded datasets (gitignored)
artifacts/           models and predictions (gitignored)
```

## Running it

Needs Python 3.11, to match the Numerai Compute versions pinned in `requirements.txt`. On Windows:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install --no-deps -e .

.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m numerai_models.cli download                      # 8.4 GB
.venv/Scripts/python -m numerai_models.cli experiment --features medium
```

## Current status

Mean scores over 283 weekly dates, January 2019 to May 2024:

| Model | NCORR | NBMC | 90% interval for NBMC | Weekly churn |
| --- | --- | --- | --- | --- |
| Numerai benchmark | 0.0442 | 0 | - | 0.068 |
| XGBoost, small features (101) | 0.0175 | -0.0035 | -0.0069 to 0.0000 | 0.058 |
| XGBoost, medium features (350) | 0.0342 | 0.0012 | -0.0007 to 0.0032 | 0.067 |
| XGBoost, all features (1,039) | 0.0419 | 0.0049 | 0.0031 to 0.0065 | 0.074 |
| LightGBM, all features | 0.0411 | 0.0045 | 0.0026 to 0.0063 | 0.074 |
| LightGBM, all features, half the benchmark removed | 0.0326 | 0.0062 | 0.0036 to 0.0088 | 0.089 |

Using all features is the only change so far with a clear gain. Training on the benchmark residual or on `target_irina_60` did not beat the main target. These are development scores: the holdout has not been opened, and contribution beyond the Meta Model (NMMC) cannot be backtested.
