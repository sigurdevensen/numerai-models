"""Downloads and reads the Numerai v6.0 dataset."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "v6.0"
KEYS = ["date", "numerai_ticker"]
TARGET = "target_jupiter_60"
BENCHMARK = "lgbm_jupiter_60"

# train_neutralizer.parquet (7.4 GB) is left out on purpose: scoring starts in 2019.
FILES = [
    "features.json",
    "train.parquet",
    "validation.parquet",
    "validation_neutralizer.parquet",
    "train_benchmark_models.parquet",
    "validation_benchmark_models.parquet",
    "live.parquet",
    "live_benchmark_models.parquet",
]


def download(files=FILES):
    from numerapi import NumerAPI

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        NumerAPI().download_dataset(f"v6.0/{name}", str(DATA_DIR / name))

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, files))


def feature_set(name):
    """Numeric feature names; feature_country is text, so it is never included."""
    meta = json.loads((DATA_DIR / "features.json").read_text())
    return [f for f in meta["feature_sets"][name] if f != "feature_country"]


def labelled_dates():
    """Sorted dates (ISO strings) whose 60-day target has matured."""
    dates = set()
    for name in ("train", "validation"):
        t = pq.read_table(DATA_DIR / f"{name}.parquet", columns=["date", TARGET])
        dates.update(pc.unique(t.filter(pc.is_valid(t[TARGET]))["date"]).to_pylist())
    return sorted(dates)


def tables(dates, columns):
    """Yields KEYS + `columns` for `dates`, one row group at a time to limit memory.

    Rows without a target are kept: the live universe has no targets either.
    """
    wanted = pa.array(sorted(dates), pa.string())
    for name in ("train", "validation"):
        file = pq.ParquetFile(DATA_DIR / f"{name}.parquet")
        for i in range(file.num_row_groups):
            keep = pc.is_in(file.read_row_group(i, columns=["date"])["date"], wanted)
            if pc.any(keep).as_py():
                yield file.read_row_group(i, columns=KEYS + columns).filter(keep)


def load(dates, columns):
    return pa.concat_tables(tables(dates, columns)).to_pandas()


def load_benchmark():
    """Benchmark predictions from 2006 onwards.

    The train-period ones score like the validation ones (rank correlation about 0.04 in
    both), so they look out-of-sample and are safe to build training labels from.
    """
    return pd.concat([
        pd.read_parquet(DATA_DIR / f"{name}_benchmark_models.parquet", columns=KEYS + [BENCHMARK])
        for name in ("train", "validation")
    ])


def neutralizer_reader():
    """Returns {date: function that reads that date's neutralizers, indexed by ticker}."""
    path = DATA_DIR / "validation_neutralizer.parquet"
    meta = pq.read_metadata(path)
    names = pq.read_schema(path).names
    columns = [c for c in names if c.startswith("neutralizer_")]
    date_column = names.index("date")

    def reader(group):
        def read():
            # A handle per call, because ParquetFile is not safe to share between threads.
            t = pq.ParquetFile(path).read_row_group(group, columns=["numerai_ticker"] + columns)
            return t.to_pandas().set_index("numerai_ticker").astype("float64")
        return read

    out = {}
    for i in range(meta.num_row_groups):
        stats = meta.row_group(i).column(date_column).statistics
        if stats.min != stats.max or stats.min in out:
            raise ValueError("expected exactly one neutralizer row group per date")
        out[stats.min] = reader(i)
    return out
