# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status: being rebuilt for Numerai v6

The plan is `docs/superpowers/plans/2026-12-22-numerai-v6-rework.md`. Update this section,
Commands and Layout as each step lands.

- Done: environment, data, splits, scoring, walk-forward `experiment` command.
- In progress: baselines and one-lever-at-a-time tests. Results are in `experiments.csv`.
- Not built: `holdout`, `export` and `upload`. There is no submittable model yet.

The old v5.3 pipeline was deleted; don't bring it back from git history. Keep the code plain:
small modules and functions, no framework.

## Tournament facts (checked 2026-12-22)

These change often. Re-check the [scoring](https://docs.numer.ai/numerai-tournament/scoring) and
[staking](https://docs.numer.ai/numerai-tournament/staking) docs before relying on them.

- Payout by round:
  - 1393 onwards: `8×NCORR + 32×NMMC`, return clipped to -100%..+200%.
  - 1433 onwards (planned 1 Jan 2027): `16×NBMC + 32×NMMC`, same clip.
- All scores use `target_jupiter_60`: 60 business days, after a 2-day lag.
- **NCORR**: correlation of the neutralized prediction with the target. **NMMC** / **NBMC**: its
  contribution beyond the Meta Model / the `lgbm_jupiter_60` benchmark. Copying the benchmark
  earns no NBMC.
- **Churn**: since round 1399, mean neutral churn above 0.1 against the five preceding rounds
  reduces positive payouts.

## Data: v6.0

- Rows are keyed by `date` + `numerai_ticker`. There is no `id` or `era` column, and the parquet
  index is a plain RangeIndex.
- Dates are weekly: train is 2003-01-03 to 2018-12-28, validation starts 2019-01-04. Live rounds
  are daily, so weekly churn is only a proxy for live churn.
- Validation rows with `data_type == "test"` have no matured target. Drop them.
- Use `target_jupiter_60` explicitly. `target` is only an alias and can change.
- 1,017 features are int8 bins 0-4. Another 22 are floats that can be NaN. `feature_country` is
  text: exclude it.
- Neutralizers are separate files with 300 columns and one parquet row group per date. Read them
  a date at a time. Skip `train_neutralizer.parquet` (7.4 GB): scoring starts in 2019.
- No historical Meta Model file is published, so NMMC **cannot be backtested**. Never label a
  benchmark-based score as NMMC or as payout.

## Validation rules

- Split by date only, never by random rows. Purge 16 weeks before every test block.
- Use walk-forward folds from 2019. The holdout is pinned to 2024-09-27..2026-09-18 so it can't
  drift as new targets mature. Open it once, for a frozen recipe, and never use it to choose
  anything.
- Select on mean NBMC. Always report NCORR and churn next to it.
- 60-day targets overlap, so weekly scores are not independent. Compare models with a paired
  bootstrap on blocks of at least 13 weeks, not a plain Sharpe.
- Score with `numerai-tools`; don't reimplement the metrics without a parity test.
- Log every run, including the losers.
- Reference: over the 283 development weeks the benchmark has NCORR 0.0442 and weekly churn 0.068.

## Submission pickle

Compute calls a cloudpickled `predict(live_features, live_benchmark_models) -> DataFrame`.

- Limits: 1 CPU, 4 GB RAM, 10 minutes, no internet. Neutralizers are not passed in.
- Return a `prediction` column between 0 and 1, no NaN, with the input's row index unchanged.
- Preprocessing must match training exactly, including feature order.
- Pickle our own package by value (`cloudpickle.register_pickle_by_value`). Compute doesn't have
  it installed.
- Don't import `numerai_tools` inside `predict`: Compute has 0.4.0, which lacks the v6 metrics.
- Test every pickle with `predict.py` from
  [numerai-predict](https://github.com/numerai/numerai-predict) before calling it done.

Uploading to Numerai is a real, live change to the user's model, and staking risks real money.
Never do either unless asked.

## Environment

Windows, Python 3.11, CPU only (32 GB RAM, limited disk space). `.venv` holds `requirements.txt`,
which pins Compute's Python 3.11 versions. The system Python has newer versions, so don't train or
export with it. `numerai-tools` is the exception: 0.7.2 locally for scoring, 0.4.0 on Compute.

Training streams data into xgboost in batches (`model.Batches`). Don't load the full feature
matrix instead: with all features it ran the machine out of memory.

## Commands

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install --no-deps -e .

.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m numerai_models.cli download                     # 8.4 GB
.venv/Scripts/python -m numerai_models.cli experiment --features medium # about 25 min
```

`experiment` options: `--benchmark-removal 0 0.5 1` scores variants, `--reuse` rescores saved
predictions without training, `--resume` continues an interrupted run. Run one at a time.

## Layout

- `src/numerai_models/`: `data.py` (download, streaming reads), `splits.py` (purged folds, pinned
  holdout), `model.py` (XGBoost), `scoring.py` (NCORR, NBMC, churn, bootstrap), `predict.py`
  (postprocessing shared by backtests and the future pickle), `cli.py`.
- `tests/`: synthetic data only; includes score parity with `numerai-tools`.
- `experiments.csv`: committed log of every run. `data/` and `artifacts/` are gitignored.

## Git

Use conventional commits, subject line only, with no commit message body.
