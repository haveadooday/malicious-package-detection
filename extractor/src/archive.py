"""Read-only, in-memory access to package archives (tar.gz/tgz/gem/whl/zip).

Security notes:
- Never extracts to disk; everything is read into memory via tarfile/zipfile.
- Member names are validated (_safe_name) to reject path traversal.
- Per-file read size is capped (MAX_FILE_SIZE) and total member count is
  capped (MAX_MEMBERS) as a defense against zip/tar bombs.
"""
import gzip
import io
import os
import tarfile
import zipfile


def _safe_name(name: str) -> bool:
    if not name:
        return False
    n = name.replace("\\", "/")
    if n.startswith("/"):
        return False
    if len(n) >= 2 and n[1] == ":":  # drive letter, e.g. C:/...
        return False
    parts = n.split("/")
    if any(p == ".." for p in parts):
        return False
    return True


class ArchiveReader:
    MAX_FILE_SIZE = 8 * 1024 * 1024
    MAX_MEMBERS = 20000

    def __init__(self, path):
        self.path = os.fspath(path)
        self.gem_metadata = None
        self._tar = None
        self._zip = None
        self._outer_tar = None
        self._backend = None
        self.dist_format = self._detect_format(self.path)
        self._open()

    @staticmethod
    def _detect_format(path: str) -> str:
        p = path.lower()
        if p.endswith(".whl"):
            return "wheel"
        if p.endswith(".gem"):
            return "gem"
        if p.endswith(".tgz"):
            return "tgz"
        if p.endswith(".tar.gz"):
            return "sdist"
        if p.endswith(".zip"):
            return "wheel"
        raise ValueError(f"unsupported archive extension: {path}")

    def _open(self):
        if self.dist_format in ("tgz", "sdist"):
            self._tar = tarfile.open(self.path, mode="r:*")
            self._backend = "tar"
            self._maybe_fix_tgz()
        elif self.dist_format == "gem":
            self._backend = "tar"
            self._open_gem()
        else:  # wheel / plain zip
            self._zip = zipfile.ZipFile(self.path, mode="r")
            self._backend = "zip"

    def _open_gem(self):
        self._outer_tar = tarfile.open(self.path, mode="r:*")
        metadata_bytes = None
        data_bytes = None
        for m in self._outer_tar.getmembers():
            if not m.isfile():
                continue
            base = m.name.lstrip("./")
            if base == "metadata.gz" and metadata_bytes is None:
                f = self._outer_tar.extractfile(m)
                if f is not None:
                    metadata_bytes = f.read()
            elif base == "data.tar.gz" and data_bytes is None:
                f = self._outer_tar.extractfile(m)
                if f is not None:
                    data_bytes = f.read()
        if metadata_bytes is not None:
            try:
                self.gem_metadata = gzip.decompress(metadata_bytes).decode("utf-8", errors="replace")
            except Exception:
                self.gem_metadata = None
        if data_bytes is not None:
            try:
                self._tar = tarfile.open(fileobj=io.BytesIO(data_bytes), mode="r:*")
            except Exception:
                self._tar = None

    def _maybe_fix_tgz(self):
        # npm packages are occasionally handed to us as *.tar.gz. npm tarballs
        # always unpack under a "package/" root, so only reclassify when we
        # see that exact layout (not <name>-<version>/package.json sdists
        # that happen to bundle a package.json alongside setup.py).
        if self.dist_format != "sdist" or self._tar is None:
            return
        try:
            for m in self._tar.getmembers():
                if not _safe_name(m.name):
                    continue
                parts = m.name.split("/")
                if parts[-1] == "package.json" and (
                    parts == ["package", "package.json"] or parts == ["package.json"]
                ):
                    self.dist_format = "tgz"
                    break
        except Exception:
            pass

    def names(self):
        result = []
        if self._backend == "tar":
            if self._tar is None:
                return result
            for m in self._tar.getmembers():
                if len(result) >= self.MAX_MEMBERS:
                    break
                if not m.isfile():
                    continue
                if not _safe_name(m.name):
                    continue
                result.append(m.name)
        elif self._backend == "zip":
            for info in self._zip.infolist():
                if len(result) >= self.MAX_MEMBERS:
                    break
                if info.is_dir():
                    continue
                if not _safe_name(info.filename):
                    continue
                result.append(info.filename)
        return result

    def read(self, name):
        try:
            if self._backend == "tar":
                if self._tar is None:
                    return None
                member = self._tar.getmember(name)
                if member.size > self.MAX_FILE_SIZE:
                    return None
                f = self._tar.extractfile(member)
                if f is None:
                    return None
                data = f.read(self.MAX_FILE_SIZE + 1)
                if len(data) > self.MAX_FILE_SIZE:
                    return None
                return data
            elif self._backend == "zip":
                info = self._zip.getinfo(name)
                if info.file_size > self.MAX_FILE_SIZE:
                    return None
                data = self._zip.read(info)
                if len(data) > self.MAX_FILE_SIZE:
                    return None
                return data
        except Exception:
            return None
        return None

    def close(self):
        for h in (self._tar, self._zip, self._outer_tar):
            if h is not None:
                try:
                    h.close()
                except Exception:
                    pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def open_archive(path) -> ArchiveReader:
    return ArchiveReader(path)
