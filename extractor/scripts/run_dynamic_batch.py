#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import shutil
import signal
import subprocess
import threading

from tqdm import tqdm


CHUNK_SIZE = 1024 * 1024
ARCHIVE_SUFFIXES = (".whl", ".tar.gz", ".gem", ".tgz")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as archive:
        for chunk in iter(lambda: archive.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_archive_name(path):
    filename = path.name
    lower = filename.lower()
    if lower.endswith(".whl"):
        parts = filename[:-4].split("-")
        if len(parts) < 2:
            raise ValueError("wheel filename has no name/version")
        return "pypi", parts[0], parts[1]

    suffix_to_ecosystem = ((".tar.gz", "pypi"), (".gem", "gem"), (".tgz", "npm"))
    for suffix, ecosystem in suffix_to_ecosystem:
        if lower.endswith(suffix):
            stem = filename[: -len(suffix)]
            if "-" not in stem:
                raise ValueError("archive filename has no name/version")
            name, version = stem.rsplit("-", 1)
            if not name or not version:
                raise ValueError("archive filename has no name/version")
            return ecosystem, name, version
    raise ValueError("unsupported archive extension")


def discover_archives(directory):
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.name.lower().endswith(ARCHIVE_SUFFIXES)
    )


def kill_process_tree(process):
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError:
            process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            process.kill()


def result_files(directory):
    return {path: path.stat().st_mtime_ns for path in directory.rglob("*.json") if path.is_file()}


def find_result(directory, before, name, version):
    after = result_files(directory)
    candidates = [path for path, mtime in after.items() if before.get(path) != mtime]
    if not candidates and len(after) == 1:
        candidates = list(after)
    if not candidates:
        return None

    matching = [path for path in candidates if name.lower() in str(path).lower() and version.lower() in str(path).lower()]
    choices = matching or candidates
    return max(choices, key=lambda path: after[path])


def run_archive(archive, args, record_failure, move_lock):
    package_name = ""
    ecosystem = ""
    try:
        ecosystem, package_name, version = parse_archive_name(archive)
        digest = sha256_file(archive)
        output = args.out / f"{ecosystem}__{package_name}__{version}__{digest[:12]}.json"
        if args.resume and output.exists():
            return "skipped"

        before = result_files(args.results_dir)
        popen_options = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
        }
        if os.name == "nt":
            popen_options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_options["start_new_session"] = True

        process = subprocess.Popen(
            [str(args.analysis_script), "-local", str(archive), "-ecosystem", ecosystem],
            **popen_options,
        )
        with args.process_lock:
            args.active_processes.add(process)
        try:
            try:
                _, stderr = process.communicate(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                kill_process_tree(process)
                process.communicate()
                record_failure(archive, package_name, ecosystem, f"timeout after {args.timeout:g}s")
                return "failed"
        finally:
            with args.process_lock:
                args.active_processes.discard(process)

        if process.returncode != 0:
            detail = (stderr or "").strip().replace("\n", " ")[:160]
            record_failure(archive, package_name, ecosystem, f"crash exit {process.returncode}: {detail}".rstrip())
            return "failed"

        with move_lock:
            result = find_result(args.results_dir, before, package_name, version)
            if result is None:
                record_failure(archive, package_name, ecosystem, "parse_error result JSON not found")
                return "failed"
            try:
                with result.open("r", encoding="utf-8") as result_file:
                    json.load(result_file)
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                record_failure(archive, package_name, ecosystem, f"parse_error invalid JSON: {exc}")
                return "failed"
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(result), str(output))
        return "completed"
    except Exception as exc:
        record_failure(archive, package_name, ecosystem, f"crash {type(exc).__name__}: {exc}")
        return "failed"


def build_parser():
    parser = argparse.ArgumentParser(description="Run OSSF Package Analysis over archives")
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--analysis-script", type=Path, default=Path("scripts/run_analysis.sh"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--failures", type=Path, default=Path("dynamic_failures.csv"))
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.analysis_script.is_file():
        parser.error(f"analysis script not found: {args.analysis_script}")
    if not args.archives.is_dir():
        parser.error(f"archives directory not found: {args.archives}")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")

    args.out.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    archives = discover_archives(args.archives)
    if args.limit is not None:
        archives = archives[: args.limit]

    args.failures.parent.mkdir(parents=True, exist_ok=True)
    csv_lock = threading.Lock()
    move_lock = threading.Lock()
    args.process_lock = threading.Lock()
    args.active_processes = set()
    failure_file = args.failures.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(
        failure_file,
        fieldnames=["archive_path", "package_name", "ecosystem", "reason"],
    )
    if args.failures.stat().st_size == 0:
        writer.writeheader()
        failure_file.flush()

    def record_failure(archive, package_name, ecosystem, reason):
        with csv_lock:
            writer.writerow({
                "archive_path": str(archive),
                "package_name": package_name,
                "ecosystem": ecosystem,
                "reason": reason,
            })
            failure_file.flush()

    executor = ThreadPoolExecutor(max_workers=args.workers)
    futures = [executor.submit(run_archive, archive, args, record_failure, move_lock) for archive in archives]
    try:
        for future in tqdm(as_completed(futures), total=len(futures), unit="archive"):
            future.result()
    except KeyboardInterrupt:
        for future in futures:
            future.cancel()
        with args.process_lock:
            active_processes = list(args.active_processes)
        for process in active_processes:
            kill_process_tree(process)
        executor.shutdown(wait=True, cancel_futures=True)
        return 130
    finally:
        failure_file.flush()
        failure_file.close()
    executor.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
