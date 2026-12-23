# Numer.ai Models

Models for the [Numerai](https://numer.ai) tournament, being rebuilt for the v6.0 dataset. There is no submittable model yet.

The current model is XGBoost trained on `target_jupiter_60`. It is judged on NBMC, its contribution beyond Numerai's own benchmark model, using purged walk-forward validation. The [rework plan](docs/superpowers/plans/2026-12-22-numerai-v6-rework.md) has the reasoning and next steps.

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
| XGBoost, small features | 0.0175 | -0.0035 | -0.0069 to 0.0000 | 0.058 |
| XGBoost, medium features | 0.0342 | 0.0012 | -0.0007 to 0.0032 | 0.067 |

No model has a proven edge beyond the benchmark yet.
