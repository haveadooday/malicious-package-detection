import io
import tarfile

import pandas as pd

from src.extract import main


def _archive(path, module="value = 1\n"):
    data = module.encode()
    package = path.name.removesuffix(".tar.gz")
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo(f"{package}/package/__init__.py")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))


def _args(benign, malicious, out, failures):
    return [
        "--benign", str(benign),
        "--malicious", str(malicious),
        "--out", str(out),
        "--failures", str(failures),
        "--groups", "static",
        "--no-meta-fetch",
        "--workers", "1",
    ]


def test_cli_writes_parquet_with_directory_labels(tmp_path):
    benign = tmp_path / "benign"
    malicious = tmp_path / "malicious"
    benign.mkdir()
    malicious.mkdir()
    _archive(benign / "good-1.0.tar.gz")
    _archive(malicious / "bad-2.0.tar.gz", "eval('1 + 1')\n")
    out = tmp_path / "features.parquet"
    failures = tmp_path / "failures.csv"

    assert main(_args(benign, malicious, out, failures)) == 0

    frame = pd.read_parquet(out)
    assert len(frame) == 2
    assert set(frame["label"].tolist()) == {0, 1}
    assert set(frame["package_name"].tolist()) == {"good", "bad"}


def test_broken_archive_goes_to_failures_and_good_archive_continues(tmp_path):
    benign = tmp_path / "benign"
    malicious = tmp_path / "malicious"
    benign.mkdir()
    malicious.mkdir()
    _archive(benign / "good-1.0.tar.gz")
    (malicious / "broken-2.0.tar.gz").write_bytes(b"not an archive")
    out = tmp_path / "features.parquet"
    failures = tmp_path / "failures.csv"

    assert main(_args(benign, malicious, out, failures)) == 0

    frame = pd.read_parquet(out)
    failed = pd.read_csv(failures)
    assert len(frame) == 1
    assert frame.iloc[0]["package_name"] == "good"
    assert len(failed) == 1
    assert failed.iloc[0]["archive_path"].endswith("broken-2.0.tar.gz")
    assert failed.iloc[0]["ecosystem"] == "pypi"


def test_resume_does_not_duplicate_rows(tmp_path):
    benign = tmp_path / "benign"
    malicious = tmp_path / "malicious"
    benign.mkdir()
    malicious.mkdir()
    _archive(benign / "good-1.0.tar.gz")
    _archive(malicious / "bad-2.0.tar.gz")
    out = tmp_path / "features.parquet"
    failures = tmp_path / "failures.csv"
    args = _args(benign, malicious, out, failures)

    assert main(args) == 0
    assert main([*args, "--resume"]) == 0

    frame = pd.read_parquet(out)
    assert len(frame) == 2


def test_resume_distinguishes_archives_with_same_basename(tmp_path):
    mal_a = tmp_path / "mal" / "a"
    mal_b = tmp_path / "mal" / "b"
    mal_a.mkdir(parents=True)
    mal_b.mkdir(parents=True)
    _archive(mal_a / "pkg-1.0.tar.gz", "value = 1\n")
    _archive(mal_b / "pkg-1.0.tar.gz", "value = 2\n")
    out = tmp_path / "features.parquet"
    failures = tmp_path / "failures.csv"
    args = [
        "--malicious", str(mal_a),
        "--malicious", str(mal_b),
        "--out", str(out),
        "--failures", str(failures),
        "--groups", "static",
        "--no-meta-fetch",
        "--workers", "1",
    ]

    assert main(args) == 0
    frame = pd.read_parquet(out)
    assert len(frame) == 2

    assert main([*args, "--resume"]) == 0
    frame = pd.read_parquet(out)
    assert len(frame) == 2

    out2 = tmp_path / "features2.parquet"
    failures2 = tmp_path / "failures2.csv"
    args2 = [
        "--malicious", str(mal_a),
        "--malicious", str(mal_b),
        "--out", str(out2),
        "--failures", str(failures2),
        "--groups", "static",
        "--no-meta-fetch",
        "--workers", "1",
    ]

    assert main([*args2, "--limit", "1"]) == 0
    frame = pd.read_parquet(out2)
    assert len(frame) == 1

    assert main([*args2, "--resume"]) == 0
    frame = pd.read_parquet(out2)
    assert len(frame) == 2


def test_group_id_groups_versions_and_normalized_package_names(tmp_path):
    benign = tmp_path / "benign"
    malicious = tmp_path / "malicious"
    benign.mkdir()
    malicious.mkdir()
    for name in ("pkg-1.0.tar.gz", "pkg-2.0.tar.gz", "other-1.0.tar.gz"):
        _archive(benign / name)
    _archive(malicious / "Pkg_A-1.0.tar.gz")
    _archive(malicious / "pkg-a-1.0.tar.gz")
    out = tmp_path / "features.parquet"
    failures = tmp_path / "failures.csv"

    assert main(_args(benign, malicious, out, failures)) == 0

    frame = pd.read_parquet(out)
    groups = frame.groupby("package_name")["group_id"].first().to_dict()
    assert frame.loc[frame["package_name"] == "pkg", "group_id"].nunique() == 1
    assert groups["pkg"] != groups["other"]
    assert groups["Pkg_A"] == groups["pkg-a"]
    assert str(frame["group_id"].dtype) == "Int64"
    assert set(frame["group_id"]) == set(range(frame["group_id"].nunique()))


def test_group_id_differs_by_ecosystem_and_is_recomputed_on_resume(tmp_path):
    pypi_dir = tmp_path / "pypi"
    npm_dir = tmp_path / "npm"
    pypi_dir.mkdir()
    npm_dir.mkdir()
    _archive(pypi_dir / "pkg-1.0.tar.gz")
    _archive(pypi_dir / "pkg-2.0.tar.gz")
    _archive(npm_dir / "pkg-1.0.tar.gz")
    out = tmp_path / "features.parquet"
    failures = tmp_path / "failures.csv"
    pypi_args = _args(pypi_dir, tmp_path / "missing", out, failures)

    assert main([*pypi_args, "--ecosystem", "pypi", "--limit", "1"]) == 0
    assert main([*pypi_args, "--ecosystem", "pypi", "--resume"]) == 0
    npm_args = _args(npm_dir, tmp_path / "missing", out, failures)
    assert main([*npm_args, "--ecosystem", "npm", "--resume"]) == 0

    frame = pd.read_parquet(out)
    pypi = frame[frame["ecosystem"] == "pypi"]
    npm = frame[frame["ecosystem"] == "npm"]
    assert len(pypi) == 2
    assert pypi["group_id"].nunique() == 1
    assert npm.iloc[0]["group_id"] != pypi.iloc[0]["group_id"]
    assert set(frame["group_id"]) == set(range(frame["group_id"].nunique()))
