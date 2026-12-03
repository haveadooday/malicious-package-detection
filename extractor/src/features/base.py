"""Single entry point for feature extraction."""
import hashlib
import os

from src.archive import open_archive
from src.features.dynamic_features import extract_dynamic
from src.features.meta_features import extract_meta
from src.features.name_features import extract_name
from src.features.static_features import extract_static

_KNOWN_EXTS = (".tar.gz", ".tgz", ".whl", ".gem", ".zip")
FEATURE_GROUPS = ("name", "meta", "static", "dynamic")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_name_version(filename: str, dist_format: str):
    stem = filename
    for ext in _KNOWN_EXTS:
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    if not stem or "-" not in stem:
        return stem or filename, None
    parts = stem.split("-")
    if dist_format == "wheel":
        return parts[0], parts[1]
    return "-".join(parts[:-1]), parts[-1]


def extract_features(archive_path, ecosystem, *, groups=FEATURE_GROUPS, label=None,
                     popular_names=None, meta_client=None, dynamic_dir=None) -> dict:
    archive_path = os.fspath(archive_path)
    filename = os.path.basename(archive_path)
    base = {
        "ecosystem": ecosystem, "package_name": filename, "version": None,
        "sha256": None, "dist_format": None, "label": label,
    }
    try:
        sha256 = _sha256_file(archive_path)
    except Exception as e:
        return {**base, "error": f"failed to read archive: {e}"}
    base["sha256"] = sha256

    try:
        with open_archive(archive_path) as ar:
            name, version = _parse_name_version(filename, ar.dist_format)
            result = {
                "ecosystem": ecosystem,
                "package_name": name,
                "version": version,
                "sha256": sha256,
                "dist_format": ar.dist_format,
                "label": label,
            }
            if "name" in groups:
                result.update(extract_name(name, popular_names))
            if "meta" in groups:
                result.update(extract_meta(ecosystem, name, meta_client))
            if "static" in groups:
                static = extract_static(ar)
                static.pop("dist_format", None)
                result.update(static)
            if "dynamic" in groups:
                result.update(extract_dynamic(ecosystem, name, version, dynamic_dir, sha256))
            return result
    except Exception as e:
        return {**base, "error": f"failed to extract features: {e}"}
