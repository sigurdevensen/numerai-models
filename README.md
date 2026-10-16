# Numer.ai Models

Models for [Numerai](https://numer.ai). The code is mostly written by me, though I don't mind using Claude for debugging and to speed up development.

The current model is an XGBoost regressor (`src/xgboost-model/`) trained on Numerai's v5.3 data with the `small` feature set, era-aware holdout validation, and partial feature neutralization.

## Structure

```bash
scripts/             shared data loading, per-era CORR scoring, Numerai upload
src/xgboost-model/   XGBoost model: training, neutralization, pickling, plots
data/                pulled datasets (gitignored except features.json)
artifacts/           trained model outputs (gitignored)
```

## Running it

Plain Python, run with the system Python (3.11, to match Numerai Compute's `Python 3.11` image).
Dependencies: `numpy`, `pandas`, `pyarrow`, `xgboost`, `numerai-tools`, `numerapi`, `cloudpickle`, `matplotlib`.

**Get the data:**

```bash
python scripts/pull_data.py
```

The training loader expects the parquet at `data/v5.3/train.parquet`, but `pull_data.py` currently writes it to `data/train.parquet` - move it into `data/v5.3/` after downloading.

**Train:**

```bash
python src/xgboost-model/main.py              # --device auto (default) | cuda | cpu
```

This trains on the GPU if one is usable, prints holdout CORR for a sweep of neutralization proportions, and, if the holdout check passes (mean CORR > 0 and Sharpe > 0.3), writes `artifacts/xgboost_model.pkl` (the Numerai Compute submission) and `artifacts/xgboost_model.json`. It then shows per-era and cumulative CORR plots.

**Submit to Numerai Compute:**

```python
from numerapi import NumerAPI
napi = NumerAPI(public_id="...", secret_key="...")   # key needs the upload_submission scope
napi.model_upload("artifacts/xgboost_model.pkl", model_id="<your-model-uuid>",
                  docker_image="Python 3.11", data_version="v5.3")
```

## Current status

Latest validation diagnostics for the xgboost model (run 2026-09-27, before feature neutralization was added):

| Metric | Value |
| --- | --- |
| Validation CORR (mean) | 0.0421 |
| Validation CORR (std) | 0.0530 |
| Validation Sharpe | 0.795 |
| Feature-neutral CORR v3 (mean) | 0.0363 |
| Corr to example predictions | 0.649 |
