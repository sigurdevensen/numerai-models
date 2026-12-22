# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status: being rebuilt for Numerai v6

The plan is `docs/superpowers/plans/2026-12-22-numerai-v6-rework.md`. **None of its steps are
implemented yet.** Update this section, Commands and Layout as each step lands.

Everything in `src/xgboost-model/` and `scripts/` is the old v5.3 pipeline. It is obsolete and
will be deleted:

- v5.3 and v6.0 share no feature names, and Compute accepts only v6.0 models, so nothing it
  exports can run on live data.
- It optimises a payout formula that ended with round 1392.
- `scripts/submit.py` packages and uploads an even older Mojo model. Never run it.

Don't patch, extend or use the old code as a reference. During the rework, restructure freely,
but keep the result plain: small modules and functions, no framework.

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
- Numerai deleted v5.x from its servers. Don't delete a local v5.3 file without asking.

## Validation rules

- Split by date only, never by random rows. Purge 16 weeks before every test block.
- Use walk-forward folds from 2019. The last 104 labelled weeks are the holdout: open it once,
  for a frozen recipe, and never use it to choose anything.
- Select on mean NBMC. Always report NCORR and churn next to it.
- 60-day targets overlap, so weekly scores are not independent. Compare models with a paired
  bootstrap on blocks of at least 13 weeks, not a plain Sharpe.
- Score with `numerai-tools`; don't reimplement the metrics without a parity test.
- Log every run, including the losers.
- Sanity reference: on 24 sampled weeks the benchmark had NCORR 0.043 and weekly churn 0.071.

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

Windows, Python 3.11, CPU only (32 GB RAM, limited disk space). Compute's 3.11 image pins
`xgboost==3.0.2`, `numpy==2.1.3`, `pandas==2.3.1` and `cloudpickle==3.1.1`. The system Python has
newer versions, so train and export from a venv with the pinned ones (plan step 1, not created
yet). `numerai-tools` is the exception: use 0.7.2 locally for scoring.

`requirements.txt` is currently empty.

## Commands

No v6 commands, tests or linters exist yet. The planned entry point is a CLI with `download`,
`experiment`, `holdout`, `export` and `upload`.

## Layout

- `src/numerai_models/` (planned): `data.py`, `splits.py`, `model.py`, `scoring.py`,
  `predict.py`, `cli.py`.
- `data/features.json` is committed but is still the v5.3 version. Parquet data is not committed.
- `artifacts/` is gitignored except `.gitkeep`. Its current contents are obsolete v5.3 and Mojo
  models.
- `docs/superpowers/` holds specs and plans. The 2026-09-27 ones describe the old pipeline.

## Git

Use conventional commits, subject line only, with no commit message body.
