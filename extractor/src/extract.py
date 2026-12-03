"""Batch feature extraction CLI."""

import argparse
import csv
import multiprocessing
import os
import sys
from numbers import Integral, Real
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.features.base import FEATURE_GROUPS, extract_features
from src.features.meta_features import MetaClient


_EXTENSIONS = (".tar.gz", ".tgz", ".whl", ".gem", ".zip")
_FAILURE_COLUMNS = ("archive_path", "package_name", "ecosystem", "reason")
_WORKER = {}


def _parser():
    parser = argparse.ArgumentParser(description="Extract package features to parquet.")
    parser.add_argument("--benign", action="append", default=[], metavar="DIR")
    parser.add_argument("--malicious", action="append", default=[], metavar="DIR")
    parser.add_argument("--ecosystem", choices=("pypi", "gem", "npm", "auto"), default="auto")
    parser.add_argument("--out", default="features.parquet")
    parser.add_argument("--failures", default="failures.csv")
    parser.add_argument("--groups", default=",".join(FEATURE_GROUPS))
    parser.add_argument("--popular-names")
    parser.add_argument("--meta-cache", default="meta_cache.sqlite")
    parser.add_argument("--no-meta-fetch", action="store_true")
    parser.add_argument("--dynamic-results")
    parser.add_argument("--dynamic-dir")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    return parser


def _infer_ecosystem(path):
    name = Path(path).name.lower()
    if name.endswith((".whl", ".tar.gz", ".zip")):
        return "pypi"
    if name.endswith(".gem"):
        return "gem"
    return "npm"


def _collect(directories, label, ecosystem):
    archives = []
    for directory in directories:
        root = Path(directory)
        archives.extend(
            (str(path), ecosystem if ecosystem != "auto" else _infer_ecosystem(path), label)
            for path in root.rglob("*")
            if path.is_file() and path.name.lower().endswith(_EXTENSIONS)
        )
    return archives


def _read_popular_names(path):
    if not path:
        return None
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _init_worker(groups, popular_names, meta_cache, meta_fetch, dynamic_dir):
    client = None
    if "meta" in groups and meta_fetch:
        client = MetaClient(meta_cache)
    _WORKER.update(
        groups=groups,
        popular_names=popular_names,
        meta_client=client,
        dynamic_dir=dynamic_dir,
    )


def _worker(task):
    path, ecosystem, label = task
    try:
        row = extract_features(
            path,
            ecosystem,
            groups=_WORKER["groups"],
            label=label,
            popular_names=_WORKER["popular_names"],
            meta_client=_WORKER["meta_client"],
            dynamic_dir=_WORKER["dynamic_dir"],
        )
        row["archive_name"] = os.path.abspath(path)
        return path, ecosystem, row
    except Exception as exc:
        return path, ecosystem, {"error": str(exc), "package_name": Path(path).name}


def _nullable_frame(rows):
    frame = pd.DataFrame(rows, dtype=object)
    for column in frame.columns:
        values = [value for value in frame[column] if pd.notna(value)]
        if values and all(isinstance(value, bool) for value in values):
            frame[column] = frame[column].astype("boolean")
        elif values and all(isinstance(value, Integral) and not isinstance(value, bool) for value in values):
            frame[column] = frame[column].astype("Int64")
        elif values and all(isinstance(value, Real) and not isinstance(value, bool) for value in values):
            frame[column] = frame[column].astype("Float64")
    return frame


def _parquet_files(out, parts):
    files = []
    if out.exists():
        files.append(out)
    if parts.exists():
        files.extend(sorted(parts.glob("part-*.parquet")))
    return files


def _processed_keys(out, parts):
    keys = set()
    for path in _parquet_files(out, parts):
        frame = pd.read_parquet(path)
        if "archive_name" in frame and "ecosystem" in frame:
            keys.update(zip(frame["ecosystem"], frame["archive_name"]))
    return keys


def _next_part_number(parts):
    numbers = [int(path.stem.split("-")[-1]) for path in parts.glob("part-*.parquet")]
    return max(numbers, default=0) + 1


def _flush(rows, parts, number):
    if not rows:
        return number
    parts.mkdir(parents=True, exist_ok=True)
    _nullable_frame(rows).to_parquet(parts / f"part-{number:04d}.parquet", index=False)
    rows.clear()
    return number + 1


def _write_failures(path, failures):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_FAILURE_COLUMNS)
        writer.writeheader()
        writer.writerows(failures)


def _combine(out, parts):
    frames = [pd.read_parquet(path) for path in _parquet_files(out, parts)]
    if frames:
        frame = pd.concat(frames, ignore_index=True, sort=False)
        if {"ecosystem", "archive_name"}.issubset(frame.columns):
            frame = frame.drop_duplicates(["ecosystem", "archive_name"], keep="last")
        frame = _nullable_frame(frame.to_dict("records"))
        # PyPI names are case-insensitive and treat hyphens/underscores equivalently; npm names are lowercase.
        normalized_names = frame["package_name"].astype("string").str.lower().str.replace("-", "_", regex=False)
        group_keys = pd.MultiIndex.from_arrays([frame["ecosystem"], normalized_names])
        frame["group_id"] = pd.Series(pd.factorize(group_keys)[0], index=frame.index, dtype="Int64")
    else:
        frame = pd.DataFrame(columns=("ecosystem", "package_name", "version", "sha256", "group_id"))
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.benign and not args.malicious:
        parser.error("at least one of --benign or --malicious is required")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")

    groups = tuple(group.strip() for group in args.groups.split(",") if group.strip())
    unknown = [group for group in groups if group not in FEATURE_GROUPS]
    if unknown:
        parser.error(f"unknown feature groups: {', '.join(unknown)}")
    dynamic_dir = args.dynamic_results or args.dynamic_dir
    if "dynamic" in groups and not dynamic_dir:
        print("warning: dynamic features requested without --dynamic-results/--dynamic-dir", file=sys.stderr)

    out = Path(args.out)
    parts = Path(f"{out}.parts")
    tasks = _collect(args.benign, 0, args.ecosystem) + _collect(args.malicious, 1, args.ecosystem)
    tasks.sort(key=lambda task: (task[1], Path(task[0]).name.lower(), task[0].lower()))
    if args.resume:
        done = _processed_keys(out, parts)
        tasks = [task for task in tasks if (task[1], os.path.abspath(task[0])) not in done]
    if args.limit is not None:
        tasks = tasks[: args.limit]

    popular_names = _read_popular_names(args.popular_names)
    Path(args.meta_cache).parent.mkdir(parents=True, exist_ok=True)
    buffered = []
    failures = []
    part_number = _next_part_number(parts)
    interrupted = False
    pool = multiprocessing.Pool(
        args.workers,
        initializer=_init_worker,
        initargs=(groups, popular_names, args.meta_cache, not args.no_meta_fetch, dynamic_dir),
    )
    try:
        results = pool.imap_unordered(_worker, tasks)
        for archive_path, ecosystem, row in tqdm(results, total=len(tasks), unit="archive"):
            if "error" in row:
                failures.append({
                    "archive_path": archive_path,
                    "package_name": row.get("package_name", Path(archive_path).name),
                    "ecosystem": ecosystem,
                    "reason": row["error"],
                })
            else:
                buffered.append(row)
                if len(buffered) == 500:
                    part_number = _flush(buffered, parts, part_number)
        pool.close()
    except KeyboardInterrupt:
        interrupted = True
        pool.terminate()
    finally:
        pool.join()
        _flush(buffered, parts, part_number)
        _write_failures(Path(args.failures), failures)

    _combine(out, parts)
    if interrupted:
        raise KeyboardInterrupt
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
