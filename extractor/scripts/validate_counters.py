"""Print static counters beside relevant source lines from package archives."""
import argparse
import random
import re
from contextlib import redirect_stdout
from pathlib import Path

from src.archive import open_archive
from src.features.base import extract_features


ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".whl", ".gem", ".zip")
CODE_SUFFIXES = (".py", ".js", ".mjs", ".cjs", ".rb")
PATTERNS = {
    "static_exec_eval_count": re.compile(r"\b(?:exec|eval)\b", re.I),
    "static_subprocess_count": re.compile(r"\b(?:spawn|system|child_process|subprocess|popen|backtick)\b|`", re.I),
    "static_network_api_count": re.compile(r"\b(?:fetch|https?|urllib|requests?)\b", re.I),
    "static_decode_api_count": re.compile(r"\b(?:Base64|Buffer\.from|atob|Marshal|b64decode|fromhex)\b", re.I),
    "static_dynamic_import_count": re.compile(r"\b(?:require|import_module|__import__)\b", re.I),
}


def _archives(root, ecosystem):
    base = Path(root) / ecosystem
    if not base.exists():
        return []
    return sorted((p for p in base.rglob("*") if p.is_file() and
                   any(str(p).lower().endswith(s) for s in ARCHIVE_SUFFIXES)), key=lambda p: str(p))


def _hits(path):
    found = {key: [] for key in PATTERNS}
    with open_archive(path) as archive:
        for name in archive.names():
            if not name.lower().endswith(CODE_SUFFIXES):
                continue
            data = archive.read(name)
            if data is None:
                continue
            text = data.decode("utf-8", errors="replace")
            for number, line in enumerate(text.splitlines(), 1):
                clipped = line[:200]
                for counter, pattern in PATTERNS.items():
                    if pattern.search(line):
                        found[counter].append((name, number, clipped))
    return found


def _dump(path, ecosystem):
    print(f"\n=== {ecosystem}: {path} ===")
    features = extract_features(path, ecosystem, groups=("static",))
    if features.get("error"):
        print(f"error: {features['error']}")
    hits = _hits(path)
    for counter, lines in hits.items():
        value = features.get(counter)
        print(f"{counter} = {value}")
        for name, number, line in lines[:40]:
            print(f"  {name}:{number}  {line}")
        match = "일치" if isinstance(value, (int, float)) and value == len(lines) else "불일치"
        print(f"  -> grep 히트 {len(lines)}줄 / 카운터 {value}  ({match} 추정)")


def _run(args):
    rng = random.Random(args.seed)
    ecosystems = [part.strip() for part in args.ecosystem.split(",") if part.strip()]
    print("grep 기반 일치/불일치는 추정치이며 최종 판단은 사람이 해야 합니다.")
    for ecosystem in ecosystems:
        choices = _archives(args.samples, ecosystem)
        selected = rng.sample(choices, min(args.per_eco, len(choices)))
        for path in selected:
            _dump(path, ecosystem)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Manually compare static counters with source lines")
    parser.add_argument("--samples", required=True)
    parser.add_argument("--per-eco", type=int, default=5)
    parser.add_argument("--ecosystem", default="pypi,npm,gem")
    parser.add_argument("--seed", type=int, default=0)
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
