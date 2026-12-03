import csv
import hashlib
import importlib.util
from pathlib import Path
import subprocess


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "run_dynamic_batch.py"


def load_module():
    spec = importlib.util.spec_from_file_location("run_dynamic_batch", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def base_args(tmp_path, archive):
    script = tmp_path / "run_analysis.sh"
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    results = tmp_path / "results"
    results.mkdir()
    return [
        "--archives", str(archive.parent),
        "--out", str(tmp_path / "out"),
        "--analysis-script", str(script),
        "--results-dir", str(results),
        "--failures", str(tmp_path / "failures.csv"),
        "--workers", "1",
    ], results


def test_success_uses_exact_output_filename(tmp_path, monkeypatch):
    module = load_module()
    archive = tmp_path / "demo-1.2.3-py3-none-any.whl"
    archive.write_bytes(b"wheel bytes")
    args, results = base_args(tmp_path, archive)

    class SuccessfulProcess:
        returncode = 0
        pid = 123

        def __init__(self, command, **kwargs):
            self.command = command

        def communicate(self, timeout=None):
            (results / "analysis.json").write_text('{"ok": true}', encoding="utf-8")
            return "", ""

    monkeypatch.setattr(module.subprocess, "Popen", SuccessfulProcess)
    assert module.main(args) == 0

    digest = hashlib.sha256(b"wheel bytes").hexdigest()[:12]
    expected = tmp_path / "out" / f"pypi__demo__1.2.3__{digest}.json"
    assert expected.read_text(encoding="utf-8") == '{"ok": true}'


def test_resume_skips_existing_output(tmp_path, monkeypatch):
    module = load_module()
    archive = tmp_path / "sample-2.0.gem"
    archive.write_bytes(b"gem")
    args, _ = base_args(tmp_path, archive)
    digest = hashlib.sha256(b"gem").hexdigest()[:12]
    output = tmp_path / "out" / f"gem__sample__2.0__{digest}.json"
    output.parent.mkdir()
    output.write_text("existing", encoding="utf-8")

    def unexpected_popen(*args, **kwargs):
        raise AssertionError("resume should not launch analysis")

    monkeypatch.setattr(module.subprocess, "Popen", unexpected_popen)
    assert module.main([*args, "--resume"]) == 0
    assert output.read_text(encoding="utf-8") == "existing"


def test_timeout_is_written_to_failures(tmp_path, monkeypatch):
    module = load_module()
    archive = tmp_path / "slow-1.0.tgz"
    archive.write_bytes(b"npm")
    args, _ = base_args(tmp_path, archive)

    class TimedOutProcess:
        returncode = None
        pid = 456
        calls = 0

        def __init__(self, command, **kwargs):
            pass

        def communicate(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("analysis", timeout)
            return "", ""

        def kill(self):
            self.returncode = -9

    monkeypatch.setattr(module.subprocess, "Popen", TimedOutProcess)
    monkeypatch.setattr(module, "kill_process_tree", lambda process: process.kill())
    assert module.main([*args, "--timeout", "0.01"]) == 0

    rows = list(csv.DictReader((tmp_path / "failures.csv").open(encoding="utf-8")))
    assert rows[0]["package_name"] == "slow"
    assert rows[0]["ecosystem"] == "npm"
    assert rows[0]["reason"].startswith("timeout")


def test_missing_result_is_parse_error(tmp_path, monkeypatch):
    module = load_module()
    archive = tmp_path / "broken-3.1.tar.gz"
    archive.write_bytes(b"sdist")
    args, _ = base_args(tmp_path, archive)

    class NoResultProcess:
        returncode = 0
        pid = 789

        def __init__(self, command, **kwargs):
            pass

        def communicate(self, timeout=None):
            return "", ""

    monkeypatch.setattr(module.subprocess, "Popen", NoResultProcess)
    assert module.main(args) == 0

    rows = list(csv.DictReader((tmp_path / "failures.csv").open(encoding="utf-8")))
    assert rows[0]["archive_path"] == str(archive)
    assert rows[0]["reason"].startswith("parse_error")
