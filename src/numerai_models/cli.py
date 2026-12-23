"""Command line: python -m numerai_models.cli download | experiment | blend"""
import argparse
import json
import subprocess
import time

import pandas as pd

from . import data, model, scoring, splits
from .predict import blend, postprocess

RESULTS = data.REPO_ROOT / "experiments.csv"
OOF_DIR = data.REPO_ROOT / "artifacts" / "oof"


def out_of_fold(name, features, targets, rounds, step, params, resume):
    """Walk-forward predictions, one `raw/<target>` column per training target.

    The scoring target and the benchmark are attached. Each fold is saved when done;
    `resume` keeps the saved ones, so only use it to continue an interrupted run with
    unchanged settings.
    """
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, (fit_dates, test_dates) in enumerate(splits.folds(data.labelled_dates())):
        start = time.time()
        paths.append(OOF_DIR / f"{name}.fold{i + 1}.parquet")
        if resume and paths[-1].exists():
            continue
        fit_dates = splits.thin(fit_dates, step)
        matrix = model.matrix(fit_dates, features)
        boosters = {t: model.train(matrix, model.labels(fit_dates, t), rounds, params) for t in targets}
        del matrix
        test = data.load(test_dates, features + [data.TARGET])
        raw = {f"raw/{t}": b.predict(test[features]) for t, b in boosters.items()}
        test[data.KEYS + [data.TARGET]].assign(**raw).to_parquet(paths[-1])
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


def report(frame, raw_columns, removals, config):
    """Scores each {label: raw column} at each benchmark removal, logs and prints it."""
    columns = []
    for label, raw in raw_columns.items():
        for removal in removals:
            columns.append(f"{label}/bench-{removal:g}")
            frame[columns[-1]] = pd.concat(
                postprocess(g[raw], g[data.BENCHMARK], removal) for _, g in frame.groupby("date")
            )
    scores = scoring.score(frame, data.neutralizer_reader(), columns)
    summary = scoring.summarize(scores)
    log(summary, config)
    print(summary.round(4).to_string())
    if len(columns) > 1:
        print(f"\nNBMC minus {columns[0]}, paired:")
        print(scoring.paired(scores, columns[0]).round(4).to_string())


def experiment(args):
    name = args.name or args.features
    params = {**model.PARAMS, **args.params}
    if args.reuse:
        frame = pd.read_parquet(OOF_DIR / f"{name}.parquet")
    else:
        frame = out_of_fold(name, data.feature_set(args.features), args.targets, args.rounds, args.step, params,
                            args.resume)
    config = dict(features=args.features, targets=args.targets, rounds=args.rounds, step=args.step, params=params)
    report(frame, {f"{name}/{t}": f"raw/{t}" for t in args.targets}, args.benchmark_removal, config)


def blend_saved(args):
    """Scores the equal-weight blend of saved predictions next to its members."""
    frame = None
    for member in args.members:
        name, target = member.split("/")
        part = pd.read_parquet(OOF_DIR / f"{name}.parquet").rename(columns={f"raw/{target}": member})
        if frame is None:
            frame = part[data.KEYS + [data.TARGET, data.BENCHMARK, member]]
        else:
            frame = frame.merge(part[data.KEYS + [member]], on=data.KEYS, validate="one_to_one")
    frame["blend"] = pd.concat(blend(g[args.members]) for _, g in frame.groupby("date"))
    labels = {m: m for m in args.members} | {args.name: "blend"}
    report(frame, labels, args.benchmark_removal, dict(blend=args.members))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download")
    p = sub.add_parser("experiment", help="walk-forward run on the development dates")
    p.add_argument("--features", default="small", choices=["small", "medium", "all"])
    p.add_argument("--name")
    p.add_argument("--targets", nargs="+", default=[data.TARGET], help=f"target columns, or '{model.RESIDUAL}'")
    p.add_argument("--params", type=json.loads, default={}, help="JSON overrides for model.PARAMS")
    p.add_argument("--rounds", type=int, default=2000)
    p.add_argument("--step", type=int, default=4, help="fit on every n-th week")
    p.add_argument("--benchmark-removal", type=float, nargs="+", default=[0.0])
    p.add_argument("--reuse", action="store_true", help="rescore saved out-of-fold predictions")
    p.add_argument("--resume", action="store_true", help="keep folds saved by an interrupted run")
    p = sub.add_parser("blend", help="score an equal-weight blend of saved predictions")
    p.add_argument("members", nargs="+", metavar="NAME/TARGET")
    p.add_argument("--name", required=True)
    p.add_argument("--benchmark-removal", type=float, nargs="+", default=[0.0])
    args = parser.parse_args()
    {"download": lambda _: data.download(), "experiment": experiment, "blend": blend_saved}[args.command](args)


if __name__ == "__main__":
    main()
