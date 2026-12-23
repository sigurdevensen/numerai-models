"""Date splits: purged walk-forward folds plus a pinned final holdout."""
from datetime import date

import numpy as np

# The 60 business day target plus its 2 day lag spans about 12.4 weeks; 16 leaves a margin.
PURGE_WEEKS = 16
FIRST_TEST_DATE = "2019-01-04"

# Pinned, not "the last 104 weeks": as new targets mature a moving holdout would slide
# forward, and weeks already held out would leak into model selection.
HOLDOUT_START = "2024-09-27"
HOLDOUT_END = "2026-09-18"


def weeks_between(a, b):
    return (date.fromisoformat(b) - date.fromisoformat(a)).days / 7


def purged_before(dates, start):
    """Dates with at least PURGE_WEEKS full weeks between them and `start`."""
    return [d for d in dates if weeks_between(d, start) > PURGE_WEEKS]


def folds(dates, n_folds=3):
    """[(fit_dates, test_dates)], each fitted only on dates purged before its test block."""
    dates = sorted(dates)
    dev = [d for d in purged_before(dates, HOLDOUT_START) if d >= FIRST_TEST_DATE]
    blocks = [list(map(str, b)) for b in np.array_split(dev, n_folds)]
    return [(purged_before(dates, b[0]), b) for b in blocks]


def holdout(dates):
    """(fit_dates, holdout_dates). Score this once, with a frozen recipe."""
    dates = sorted(dates)
    return purged_before(dates, HOLDOUT_START), [d for d in dates if HOLDOUT_START <= d <= HOLDOUT_END]


def thin(dates, step=4):
    """Every `step`-th date, counted from the most recent, since weekly targets overlap."""
    return sorted(dates)[::-1][::step][::-1]
