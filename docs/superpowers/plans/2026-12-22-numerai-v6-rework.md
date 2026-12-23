# Rework: rebuild for Numerai v6 and the payout that starts in January

**Verdict:** the current pipeline is obsolete, so replace it. It trains on v5.3, and Compute has accepted only v6.0 models since 6 Nov 2026. The two versions share no feature names, so the existing pickle cannot run on live data.

## What is wrong today
- **Wrong objective:** the code optimises `3×CORR60 + 15×MMC60` on Ender with a ±5% clip. Rounds since 1393 pay `8×NCORR + 32×NMMC` on Jupiter-60, capped at +200% / −100%. From round 1433 (planned 1 Jan 2027) it becomes `16×NBMC + 32×NMMC`.
- **Copying the benchmark will stop paying:** NBMC and NMMC pay only for signal beyond the benchmark and the Meta Model.
- **Churn is ignored:** since round 1399, mean neutral churn above 0.1 cuts positive payouts.
- **Weak evidence:** 60-day targets overlap, so weekly scores are not independent. The "mean CORR > 0, Sharpe > 0.3" gate ignores this.
- **Environment drift:** this machine has xgboost 3.2.0, numpy 2.4 and pandas 3.0. Compute's Python 3.11 image has 3.0.2, 2.1.3 and 2.3.1. `requirements.txt` is empty.
- **Dead weight:** Mojo scripts, a submit script that uploads the wrong model, a downloader that saves to the wrong path, `sys.path` hacks, and CUDA code with no usable NVIDIA GPU found here.

## Design
- **Approach:** keep XGBoost and rebuild everything around it. Patching v5.3 code is pointless, and a big ensemble is premature until one model beats zero NBMC.
- **Layout:** one package, `src/numerai_models/`, with `data.py`, `splits.py`, `model.py`, `scoring.py`, `predict.py` and a `cli.py` offering `download`, `experiment`, `holdout`, `export` and `upload`.
- **Data:** v6.0 is keyed by `date` + `numerai_ticker`. Train on explicit `target_jupiter_60`, drop unlabelled `test` rows and text `feature_country`, and keep NaNs for XGBoost.
- **Disk:** download train, validation and only the validation neutralizer, about 8.4 GB of the 14.7 GB free. Skip the 7.4 GB train neutralizer and score only 2019 onwards.
- **Splits:** three walk-forward folds from 2019, a 16-week purge, and the last 104 labelled weeks as a holdout opened once. Fit on every 4th week to limit overlap and laptop load.
- **Scoring:** use `numerai-tools` 0.7.2 for NCORR, NBMC and churn. Score all candidates in one pass over the neutralizer. Compare them with a paired bootstrap on blocks of at least 13 weeks.
- **Missing Meta Model:** v6.0 lists no history for it, so NMMC cannot be backtested. Select on mean NBMC and never label it NMMC or payout.
- **Reference point:** on 24 sampled weeks the official benchmark scored NCORR 0.043 (std 0.014), with week-to-week churn of 0.071.

## Steps
1. Create a Python 3.11 venv pinned to Compute's versions, then remove the old code, old docs and pixi/Mojo leftovers.
2. Build data, splits and scoring. Test purge gaps, ticker alignment and score parity with `numerai-tools`, and reproduce the reference point above.
3. Time one small-feature fit, then run the baseline: small (101), medium (351) and all numeric features (1,039).
4. Test one lever at a time: removing the benchmark from predictions (0–1), feature neutralization (0–1), a benchmark-residual target, then a second 60-day target. Use the residual target only if the train-period benchmark predictions prove out-of-sample.
5. Log every run, including losers, to `experiments.csv` with its config, commit, NBMC, NCORR, churn and interval.
6. Freeze one recipe and open the holdout. Export only if the dev NBMC interval is above zero, holdout NBMC is positive and churn is at most 0.1. The holdout spans only about 8 independent periods, so it is a sanity check, not proof.
7. Refit on all labelled dates and export `predict(live_features, live_benchmark_models)`. Pickle our package by value, and do not import `numerai_tools`, because Compute has 0.4.0.
8. Run the pickle through Numerai's own `predict.py` on live v6 data, within 1 CPU, 4 GB and 10 minutes.
9. Keep `CLAUDE.md` in step: it was rewritten with this plan, so update its status, commands and layout as each step lands. Update the README to match and drop its v5.3 results.

## Open decisions
- Delete `data/v5.3/train.parquet` (3.3 GB)? Numerai no longer serves v5.x, so this is permanent. Recommended, but the plan fits without it.
- Uploading and staking stay out of scope until explicitly requested.

Sources: [scoring](https://docs.numer.ai/numerai-tournament/scoring), [staking](https://docs.numer.ai/numerai-tournament/staking), [data](https://docs.numer.ai/numerai-tournament/data), [model uploads](https://docs.numer.ai/numerai-tournament/submissions/model-uploads), [Unity release](https://forum.numer.ai/t/the-unity-data-release/8367), [Compute runner](https://github.com/numerai/numerai-predict)

## Next session (written 2026-12-23, evening)
**Where it stands:** steps 1–3 are done and step 4 is partly done. Best development recipe: LightGBM, all features, `target_jupiter_60`, half the benchmark removed. NBMC 0.0062 (90% interval 0.0036 to 0.0088), NCORR 0.0326, weekly churn 0.089. The holdout is unopened.

**Settled:**
- All features beat medium by 0.0037 NBMC (0.0017 to 0.0056).
- LightGBM replaced xgboost: same score within noise, over 10x faster.
- The benchmark-residual and `target_irina_60` targets did not beat the main target.
- Removing half the benchmark adds 0.0017 NBMC (0.0010 to 0.0025) but raises churn. Removing all of it puts weekly churn at 0.114, over the 0.1 penalty line.

**To do, in order:**
1. Commit the uncommitted work from 23 December.
2. Run the three capacity tests one at a time. They were stopped before the first fold finished, so start them fresh, without `--resume`. Rough guess: 2 hours in total.
   ```bash
   .venv/Scripts/python -m numerai_models.cli experiment --features all --benchmark-removal 0 0.5 --name lgbm-step2 --step 2
   .venv/Scripts/python -m numerai_models.cli experiment --features all --benchmark-removal 0 0.5 --name lgbm-depth6 --params '{"max_depth": 6, "num_leaves": 64}'
   .venv/Scripts/python -m numerai_models.cli experiment --features all --benchmark-removal 0 0.5 --name lgbm-rounds5000 --rounds 5000
   .venv/Scripts/python -m numerai_models.cli blend lgbm-all/target_jupiter_60 lgbm-step2/target_jupiter_60 lgbm-depth6/target_jupiter_60 lgbm-rounds5000/target_jupiter_60 --name blend-capacity --benchmark-removal 0 0.5
   ```
   Quotes are for Git Bash. Watch memory on `lgbm-step2`: it loads twice the rows.
3. Keep a change only if its paired NBMC interval against `lgbm-all` is above zero.
4. Test feature neutralization (0–1), the last untested lever in step 4.
5. If churn is still near 0.1, try averaging models. Averaging xgboost, LightGBM and the irina model gave churn 0.076 at the same 0.0062 NBMC.
6. Freeze one recipe, then ask the user before opening the holdout. It can be used only once.
7. Build `holdout` and `export` (steps 6–8). Re-check the scoring docs around 1 January, when the switch to `16×NBMC + 32×NMMC` is planned.
