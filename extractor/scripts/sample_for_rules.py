"""Dump code file contents from top-ranked archives for manual YARA rule writing."""
import argparse
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

from src.archive import open_archive


CODE_SUFFIXES = (".py", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".rb", ".gemspec", ".rake",
                  ".json", ".cfg", ".toml")
BY_COLUMNS = {
    "exec_eval": "static_exec_eval_count",
    "b64": "static_b64_blob_count",
    "entropy": "static_entropy_max",
}
MAX_FILES_PER_ARCHIVE = 5
MAX_LINES_PER_FILE = 200
MAX_LINE_CHARS = 200


def _read(path):
    return pd.read_csv(path) if str(path).lower().endswith(".csv") else pd.read_parquet(path)


def _count(row, column):
    value = row.get(column)
    return "NA" if pd.isna(value) else str(int(value))


def _entropy(row, column):
    value = row.get(column)
    return "NA" if pd.isna(value) else f"{float(value):.2f}"


def _header(criterion, row):
    filename = Path(str(row.get("archive_name", ""))).name
    return (f"=== [{criterion}] {row.get('ecosystem')} {row.get('package_name')} "
            f"{row.get('version')} | exec_eval={_count(row, 'static_exec_eval_count')} "
            f"b64={_count(row, 'static_b64_blob_count')} "
            f"entropy={_entropy(row, 'static_entropy_max')} | {filename} ===")


def _dump_archive(path):
    with open_archive(path) as ar:
        names = [n for n in ar.names() if n.lower().endswith(CODE_SUFFIXES)]
        for name in names[:MAX_FILES_PER_ARCHIVE]:
            data = ar.read(name)
            if data is None:
                continue
            text = data.decode("utf-8", errors="replace")
            lines = text.splitlines()
            print(f"--- {name} ({len(lines)}줄, {len(data)} bytes) ---")
            for line in lines[:MAX_LINES_PER_FILE]:
                if len(line) > MAX_LINE_CHARS:
                    print(f"{line[:MAX_LINE_CHARS]} …(잘림)")
                else:
                    print(line)


def _process(criterion, row):
    print(_header(criterion, row))
    archive_name = row.get("archive_name")
    missing = pd.isna(archive_name) or not str(archive_name).strip()
    if missing or not Path(str(archive_name)).exists():
        reason = "archive_name 없음" if missing else f"파일 없음: {archive_name}"
        print(f"skip: {reason}")
        return
    try:
        _dump_archive(archive_name)
    except Exception as exc:
        print(f"skip: 아카이브 열기 실패 ({exc})")


def _selections(frame, by, top):
    criteria = list(BY_COLUMNS) if by == "all" else [by]
    seen = set()
    selected = []
    for criterion in criteria:
        column = BY_COLUMNS[criterion]
        if column not in frame.columns:
            continue
        for eco, group in frame.groupby("ecosystem", dropna=False):
            ranked = group.dropna(subset=[column]).sort_values(column, ascending=False).head(top)
            for _, row in ranked.iterrows():
                key = (eco, row.get("archive_name"))
                if key in seen:
                    continue
                seen.add(key)
                selected.append((criterion, row))
    return selected


def _run(args):
    frame = _read(args.input)
    if args.ecosystem:
        ecos = {e.strip() for e in args.ecosystem.split(",") if e.strip()}
        frame = frame[frame["ecosystem"].astype(str).isin(ecos)]
    for criterion, row in _selections(frame, args.by, args.top):
        _process(criterion, row)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Dump source of top-ranked archives for manual YARA rule writing")
    parser.add_argument("--input", required=True)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--by", choices=["exec_eval", "b64", "entropy", "all"], default="all")
    parser.add_argument("--ecosystem")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as stream, redirect_stdout(stream):
            _run(args)
    else:
        _run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
