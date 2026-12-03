import io
import tarfile

import pandas as pd

from scripts.feature_sanity import main as sanity_main
from scripts.sample_for_rules import main as sample_main
from scripts.validate_counters import main as counters_main


def test_feature_sanity_reports_missing_and_compare_delta(tmp_path, capsys):
    before = pd.DataFrame({
        "ecosystem": ["npm", "npm"],
        "package_name": ["a", "b"],
        "static_eval_count": pd.Series([0, None], dtype="Int64"),
        "static_entropy_mean": pd.Series([0.0, None], dtype="Float64"),
        "static_yara_available": pd.Series([False, None], dtype="boolean"),
        "static_parse_method": pd.Series(["regex", None], dtype="string"),
    })
    after = before.copy()
    after["static_eval_count"] = pd.Series([1, None], dtype="Int64")
    before_path, after_path = tmp_path / "before.parquet", tmp_path / "after.parquet"
    before.to_parquet(before_path)
    after.to_parquet(after_path)
    report = tmp_path / "report.csv"

    assert sanity_main(["--input", str(after_path), "--compare", str(before_path),
                        "--out", str(report)]) == 0

    output = capsys.readouterr().out
    saved = pd.read_csv(report)
    row = saved[saved["feature"] == "static_eval_count"].iloc[0]
    assert row["npm__after_pct"] == 50.0
    assert row["npm__before_pct"] == 0.0
    assert row["npm__delta_pct"] == 50.0
    assert row["npm__missing_pct"] == 50.0
    assert "static_parse_method=regex" in output


def test_validate_counters_reads_archive_text_without_executing_it(tmp_path, capsys):
    archive_dir = tmp_path / "npm" / "demo" / "1.0.0"
    archive_dir.mkdir(parents=True)
    archive = archive_dir / "demo-1.0.0.tgz"
    source = b"const cp = require('child_process');\ncp.exec('echo never-run');\n"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("package/index.js")
        info.size = len(source)
        tar.addfile(info, io.BytesIO(source))

    assert counters_main(["--samples", str(tmp_path), "--per-eco", "1",
                          "--ecosystem", "npm", "--seed", "0"]) == 0

    output = capsys.readouterr().out
    assert "demo-1.0.0.tgz" in output
    assert "package/index.js:1" in output
    assert "require('child_process')" in output
    assert "최종 판단은 사람이" in output


def test_sample_for_rules_dumps_top_archives_and_survives_missing_archive(tmp_path):
    archive1 = tmp_path / "pkgone-1.0.0.tgz"
    long_line = "x" * 250
    source1 = ("eval(atob('bGF3bA=='));\n" + long_line + "\n").encode()
    with tarfile.open(archive1, "w:gz") as tar:
        info = tarfile.TarInfo("package/index.js")
        info.size = len(source1)
        tar.addfile(info, io.BytesIO(source1))

    archive2 = tmp_path / "pkgtwo-2.0.0.tgz"
    source2 = b"console.log('benign');\n"
    with tarfile.open(archive2, "w:gz") as tar:
        info = tarfile.TarInfo("package/index.js")
        info.size = len(source2)
        tar.addfile(info, io.BytesIO(source2))

    table = pd.DataFrame({
        "ecosystem": ["npm", "npm", "npm"],
        "package_name": ["pkgone", "pkgtwo", "pkgmissing"],
        "version": ["1.0.0", "2.0.0", "9.9.9"],
        "archive_name": [str(archive1), str(archive2), str(tmp_path / "does-not-exist.tgz")],
        "static_exec_eval_count": pd.Series([5, 1, 3], dtype="Int64"),
        "static_b64_blob_count": pd.Series([2, 0, 1], dtype="Int64"),
        "static_entropy_max": pd.Series([4.5, 1.0, 6.0], dtype="Float64"),
    })
    table_path = tmp_path / "features.parquet"
    table.to_parquet(table_path)
    outfile = tmp_path / "dump.txt"

    assert sample_main(["--input", str(table_path), "--top", "1", "--out", str(outfile)]) == 0

    output = outfile.read_text(encoding="utf-8")
    assert "pkgone" in output
    assert "package/index.js" in output
    assert "eval(atob(" in output
    assert "…(잘림)" in output
    assert "x" * 200 in output
    assert "x" * 201 not in output
    assert "pkgmissing" in output
    assert "skip:" in output
