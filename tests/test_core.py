from datetime import date, timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from numerai_tools.scoring import neutral_contribution, neutral_correlation
from numerai_tools.signals import neutral_churn

from numerai_models import model, scoring, splits
from numerai_models.data import BENCHMARK, TARGET
from numerai_models.predict import blend, gaussian_rank, postprocess

DATES = [(date(2003, 1, 3) + timedelta(weeks=i)).isoformat() for i in range(1238)]


def test_dates_match_real_layout():
    assert DATES[-1] == splits.HOLDOUT_END and splits.FIRST_TEST_DATE in DATES


def test_folds_are_purged_and_never_touch_holdout():
    tests = []
    for fit, test in splits.folds(DATES):
        skipped = [d for d in DATES if fit[-1] < d < test[0]]
        assert len(skipped) == splits.PURGE_WEEKS
        tests += test
    assert len(tests) == len(set(tests)) == 283
    fit, hold = splits.holdout(DATES)
    assert len(hold) == 104 and max(tests) == fit[-1]
    assert len([d for d in DATES if fit[-1] < d < hold[0]]) == splits.PURGE_WEEKS


def test_new_dates_do_not_move_the_splits():
    later = DATES + [(date(2026, 9, 25) + timedelta(weeks=i)).isoformat() for i in range(30)]
    assert splits.folds(later) == splits.folds(DATES)
    assert splits.holdout(later) == splits.holdout(DATES)


@pytest.fixture
def world():
    rng = np.random.default_rng(1)
    frames, neutral = [], {}
    for k, d in enumerate(["2020-01-03", "2020-01-10", "2020-01-24"]):
        ids = [f"T{i}" for i in range(k * 5, 400 + k * 5)]
        neutral[d] = pd.DataFrame(rng.normal(size=(400, 12)), index=ids)
        f = pd.DataFrame(rng.normal(size=(400, 3)), columns=["a", "b", BENCHMARK])
        f["a"] += neutral[d][0].to_numpy()
        f[TARGET] = rng.integers(0, 5, 400) / 4
        f.insert(0, "numerai_ticker", ids)
        f.insert(0, "date", d)
        frames.append(f.sample(frac=1, random_state=k))  # order must not matter
    return pd.concat(frames, ignore_index=True), neutral


def test_scores_match_numerai_tools(world):
    frame, neutral = world
    got = scoring.score(frame, {d: (lambda n=n: n) for d, n in neutral.items()}, ["a", "b"])
    by_date = {d: g.set_index("numerai_ticker") for d, g in frame.groupby("date")}
    for d, g in by_date.items():
        corr = neutral_correlation(g[["a", "b"]], neutral[d], g[TARGET])
        contribution = neutral_contribution(g[["a", "b"]], g[BENCHMARK], neutral[d], g[TARGET])
        for m in ("a", "b"):
            assert got.loc[(d, m), "ncorr"] == pytest.approx(corr[m], abs=1e-9)
            assert got.loc[(d, m), "nbmc"] == pytest.approx(contribution[m], abs=1e-9)
    d0, d1, d2 = by_date
    expected = neutral_churn(*[x[d].sort_index() for x in ({k: g["a"] for k, g in by_date.items()}, neutral)
                               for d in (d0, d1)])
    assert got.loc[(d1, "a"), "churn"] == pytest.approx(expected, abs=1e-9)
    assert np.isnan(got.loc[(d0, "a"), "churn"]) and np.isnan(got.loc[(d2, "a"), "churn"])


def test_incomplete_universe_is_rejected(world):
    frame, neutral = world
    with pytest.raises(ValueError):
        scoring.score(frame.iloc[1:], {d: (lambda n=n: n) for d, n in neutral.items()}, ["a"])


def test_bootstrap_widens_for_overlapping_series():
    noise = np.random.default_rng(0).normal(size=300)
    smooth = np.convolve(noise, np.ones(13) / 13, "same")
    low, high = scoring.block_bootstrap(smooth)
    low1, high1 = scoring.block_bootstrap(smooth, block=1)
    assert low < smooth.mean() < high and high - low > 1.5 * (high1 - low1)


def test_postprocess_removes_benchmark_and_keeps_index():
    rng = np.random.default_rng(2)
    b = pd.Series(rng.normal(size=500), index=range(1000, 1500))
    raw = b + pd.Series(rng.normal(size=500), index=b.index)
    out = postprocess(raw, b, 1.0)
    assert out.index.equals(raw.index) and out.between(0, 1).all()
    assert abs(out.corr(b, method="spearman")) < 0.05
    assert postprocess(raw, b, 0.0).corr(raw, method="spearman") == pytest.approx(1)


def test_benchmark_residual_is_uncorrelated_with_benchmark_per_date():
    rng = np.random.default_rng(3)
    n = 600
    frame = pd.DataFrame({"date": np.repeat(["a", "b", "c"], n // 3), BENCHMARK: rng.normal(size=n)})
    frame[TARGET] = 0.5 + 0.1 * frame[BENCHMARK] + rng.normal(size=n)
    frame.loc[frame["date"] == "c", BENCHMARK] = np.nan  # dates before the benchmark starts
    out = model.benchmark_residual(frame)
    assert out.index.equals(frame.index) and out[frame["date"] == "c"].isna().all()
    for d in ("a", "b"):
        rows = frame["date"] == d
        assert abs(np.corrcoef(out[rows], gaussian_rank(frame.loc[rows, BENCHMARK]))[0, 1]) < 1e-9
        assert out[rows].corr(frame.loc[rows, TARGET]) > 0.9


def test_missing_labels_do_not_affect_the_fit():
    rng = np.random.default_rng(4)
    x = pd.DataFrame(rng.integers(0, 5, (2000, 6)), columns=list("uvwxyz")).astype("float32")
    y = pd.Series(x["u"] + rng.normal(size=2000))
    y[1000:] = np.nan
    params = {"feature_fraction": 1.0, "learning_rate": 0.1, "min_data_in_leaf": 1}
    got = model.train(lgb.Dataset(x, params=model.PARAMS).construct(), y, rounds=20, params=params)
    want = model.train(lgb.Dataset(x[:1000], params=model.PARAMS).construct(), y[:1000], rounds=20, params=params)
    np.testing.assert_allclose(got.predict(x), want.predict(x), atol=1e-4)


def test_one_matrix_can_be_refitted_to_another_target():
    rng = np.random.default_rng(7)
    x = pd.DataFrame(rng.integers(0, 5, (2000, 6)), columns=list("uvwxyz")).astype("float32")
    params = {"feature_fraction": 1.0, "learning_rate": 0.1}
    shared = lgb.Dataset(x, params=model.PARAMS).construct()
    model.train(shared, x["u"], rounds=20, params=params)
    got = model.train(shared, x["v"], rounds=20, params=params)
    want = model.train(lgb.Dataset(x, params=model.PARAMS).construct(), x["v"], rounds=20, params=params)
    np.testing.assert_allclose(got.predict(x), want.predict(x))


def test_blend_weights_members_equally_whatever_their_scale():
    rng = np.random.default_rng(5)
    a, b = pd.Series(rng.normal(size=500)), pd.Series(rng.normal(size=500))
    mixed = blend(pd.DataFrame({"a": a, "b": 1000 * b}))
    assert mixed.corr(a) == pytest.approx(mixed.corr(b), abs=0.05)


def test_paired_difference_against_reference():
    index = pd.MultiIndex.from_product([range(100), ["a", "b"]], names=["date", "model"])
    noise = np.repeat(np.random.default_rng(6).normal(size=100), 2)
    scores = pd.DataFrame({"nbmc": noise + np.tile([0, 0.01], 100)}, index=index)
    assert scoring.paired(scores, "a").loc["b"].to_numpy() == pytest.approx([0.01] * 3)
