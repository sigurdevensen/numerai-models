"""Command line: python -m numerai_models.cli download | experiment"""
import argparse
import json
import subprocess
import time

import pandas as pd

from . import data, model, scoring, splits
from .predict import postprocess

RESULTS = data.REPO_ROOT / "experiments.csv"
OOF_DIR = data.REPO_ROOT / "artifacts" / "oof"


def out_of_fold(name, features, rounds, step, resume):
    """Raw walk-forward predictions with the target and benchmark attached.

    Each fold is saved when done; `resume` keeps the saved ones, so only use it to
    continue an interrupted run with unchanged settings.
    """
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, (fit_dates, test_dates) in enumerate(splits.folds(data.labelled_dates())):
        start = time.time()
        paths.append(OOF_DIR / f"{name}.fold{i + 1}.parquet")
        if resume and paths[-1].exists():
            continue
        fit_dates = splits.thin(fit_dates, step)
        booster = model.fit(fit_dates, features, rounds=rounds)
        test = data.load(test_dates, features + [data.TARGET])
        raw = booster.inplace_predict(test[features])
        test[data.KEYS + [data.TARGET]].assign(raw=raw).to_parquet(paths[-1])
        print(f"fold {i + 1}: fit {len(fit_dates)} weeks to {fit_dates[-1]}, test {test_dates[0]}..{test_dates[-1]}, "
              f"{time.time() - start:.0f}s", flush=True)
    frame = pd.concat(map(pd.read_parquet, paths)).merge(data.load_benchmark(), on=data.KEYS, validate="one_to_one")
    frame.to_parquet(OOF_DIR / f"{name}.parquet")
    for path in paths:
        path.unlink()
    return frame


def log(summary, config):
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True,
                            cwd=data.REPO_ROOT).stdout.strip()
    rows = summary.reset_index()
    rows.insert(0, "commit", commit)
    rows["config"] = json.dumps(config, sort_keys=True)
    rows.round(5).to_csv(RESULTS, mode="a", header=not RESULTS.exists(), index=False)


def experiment(args):
    name = args.name or args.features
    path = OOF_DIR / f"{name}.parquet"
    config = dict(features=args.features, rounds=args.rounds, step=args.step, params=model.PARAMS)
    if args.reuse:
        frame = pd.read_parquet(path)
    else:
        frame = out_of_fold(name, data.feature_set(args.features), args.rounds, args.step, args.resume)

    columns = []
    for removal in args.benchmark_removal:
        column = f"{name}/bench-{removal:g}"
        frame[column] = pd.concat(
            postprocess(g["raw"], g[data.BENCHMARK], removal) for _, g in frame.groupby("date")
        )
        columns.append(column)
    summary = scoring.summarize(scoring.score(frame, data.neutralizer_reader(), columns))
    log(summary, config)
    print(summary.round(4).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download")
    p = sub.add_parser("experiment", help="walk-forward run on the development dates")
    p.add_argument("--features", default="small", choices=["small", "medium", "all"])
    p.add_argument("--name")
    p.add_argument("--rounds", type=int, default=2000)
    p.add_argument("--step", type=int, default=4, help="fit on every n-th week")
    p.add_argument("--benchmark-removal", type=float, nargs="+", default=[0.0])
    p.add_argument("--reuse", action="store_true", help="rescore saved out-of-fold predictions")
    p.add_argument("--resume", action="store_true", help="keep folds saved by an interrupted run")
    args = parser.parse_args()
    data.download() if args.command == "download" else experiment(args)


if __name__ == "__main__":
    main()
