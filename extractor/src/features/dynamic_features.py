"""Parser for OSSF Package Analysis JSON results."""
import base64
import json
from pathlib import Path

_REGISTRY_DOMAINS = (
    "pypi.org", "files.pythonhosted.org", "rubygems.org", "registry.npmjs.org",
)
# ".netrc" is deliberately absent: pip/requests probe ~/.netrc on every HTTPS
# request, so it is read during every normal install and carries no signal.
_SENSITIVE_PATTERNS = (
    ".ssh/", ".aws/", ".bash_history", ".npmrc", ".git-credentials",
    ".docker/config.json", ".gitconfig", ".kube/config", ".gnupg/",
    "login data", "cookies", "local state", ".mozilla", "chrome/user data",
)
# These browser artifacts are exact filenames with no extension, so a plain
# substring check also matches unrelated source files (e.g. cookies.py). Only
# count a hit when the path's basename equals the pattern exactly.
_SENSITIVE_FILENAMES = ("login data", "cookies", "local state")
_BUILD_PATHS = (
    "/tmp/", "/app/.pyenv/", "site-packages", "/root/.cache/pip/",
)
# Pseudo file descriptors OSSF reports as "Files" (/dev/null, pipes, sockets,
# procfs/sysfs entries) aren't real writes outside the build tree.
_PSEUDO_PATHS = (
    "/dev/", "pipe:", "host:", "socket:", "anon_inode:", "/proc/", "/sys/",
)
# 53 is normal DNS resolution and 0 is an OSSF artifact port; neither is
# actually "non-standard" traffic.
_STANDARD_PORTS = (80, 443, 53)

_METRICS = (
    "ext_domain_count", "unique_ip_count", "dns_count", "nonstd_port",
    "command_count", "shell_exec", "socket_count", "file_read_count",
    "file_write_count", "file_delete_count", "write_outside_count",
    "sensitive_access", "etc_passwd_access", "stdout_len", "stderr_len",
)
_PHASES = (("install", "inst"), ("import", "imp"), ("execute", "exec"))


def _is_sensitive(path):
    basename = path.rsplit("/", 1)[-1]
    for pattern in _SENSITIVE_PATTERNS:
        if pattern in _SENSITIVE_FILENAMES:
            if basename == pattern:
                return True
        elif pattern in path:
            return True
    return False


def _hostname(value):
    if value is None:
        return None
    hostname = str(value).strip().lower().rstrip(".")
    return hostname or None


def _is_registry_domain(domain):
    return any(domain == registry or domain.endswith(f".{registry}")
               for registry in _REGISTRY_DOMAINS)


def _items(section, name):
    value = section.get(name)
    return value if isinstance(value, list) else []


def _decoded_len(value):
    if not isinstance(value, str):
        return 0
    try:
        return len(base64.b64decode(value, validate=True))
    except (ValueError, TypeError):
        return 0


def _stage(section):
    files = _items(section, "Files")
    sockets = _items(section, "Sockets")
    commands = _items(section, "Commands")
    dns = _items(section, "DNS")

    domains = set()
    addresses = set()
    for socket in sockets:
        if not isinstance(socket, dict):
            continue
        address = socket.get("Address")
        if address not in (None, ""):
            addresses.add(str(address))
        hostnames = socket.get("Hostnames")
        if not isinstance(hostnames, list):
            hostnames = []
        domains.update(hostname for value in hostnames
                       if (hostname := _hostname(value)))

    dns_count = 0
    for entry in dns:
        if not isinstance(entry, dict):
            continue
        queries = entry.get("Queries")
        if not isinstance(queries, list):
            continue
        dns_count += len(queries)
        domains.update(hostname for query in queries
                       if isinstance(query, dict)
                       and (hostname := _hostname(query.get("Hostname"))))

    paths = []
    read_count = write_count = delete_count = outside_count = 0
    for file in files:
        if not isinstance(file, dict):
            continue
        path = str(file.get("Path") or "").replace("\\", "/").lower()
        paths.append(path)
        read_count += bool(file.get("Read"))
        write_count += bool(file.get("Write"))
        delete_count += bool(file.get("Delete"))
        if (file.get("Write") and not any(token in path for token in _BUILD_PATHS)
                and not any(path.startswith(token) for token in _PSEUDO_PATHS)):
            outside_count += 1

    shell_exec = False
    for command in commands:
        parts = command.get("Command") if isinstance(command, dict) else None
        if isinstance(parts, list) and parts:
            executable = str(parts[0]).replace("\\", "/").rsplit("/", 1)[-1].lower()
            if executable in {"sh", "bash", "dash", "zsh", "cmd"}:
                shell_exec = True
                break

    ports = [socket.get("Port") for socket in sockets if isinstance(socket, dict)]
    external_domains = {domain for domain in domains
                        if not _is_registry_domain(domain)}
    return {
        "ext_domain_count": len(external_domains),
        "unique_ip_count": len(addresses),
        "dns_count": dns_count,
        "nonstd_port": any(port not in (None, "", 0)
                           and str(port) not in {str(p) for p in _STANDARD_PORTS}
                           for port in ports),
        "command_count": len(commands),
        "shell_exec": shell_exec,
        "socket_count": len(sockets),
        "file_read_count": read_count,
        "file_write_count": write_count,
        "file_delete_count": delete_count,
        "write_outside_count": outside_count,
        "sensitive_access": any(_is_sensitive(path) for path in paths),
        "etc_passwd_access": any("/etc/passwd" in path for path in paths),
        "stdout_len": _decoded_len(section.get("Stdout")),
        "stderr_len": _decoded_len(section.get("Stderr")),
    }


def _empty_result():
    result = {f"dyn_{prefix}_{metric}": None
              for _, prefix in _PHASES for metric in _METRICS}
    result.update({f"dyn_{prefix}_present": False for _, prefix in _PHASES})
    return result


def extract_dynamic(ecosystem, package_name, version, dynamic_dir, sha256=None) -> dict:
    empty = _empty_result()
    if dynamic_dir is None:
        return {**empty, "dyn_is_missing": True}
    root = Path(dynamic_dir)
    candidates = ([root / f"{ecosystem}__{package_name}__{version}__{sha256[:12]}.json"]
                  if sha256 else [])
    candidates.extend((
        root / ecosystem / package_name / f"{version}.json",
        root / ecosystem / f"{package_name}-{version}.json",
        root / f"{package_name}-{version}.json",
        root / package_name / f"{version}.json",
    ))
    path = next((item for item in candidates if item.is_file()), None)
    if path is None:
        return {**empty, "dyn_is_missing": True}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        analysis = raw.get("Analysis", {}) if isinstance(raw, dict) else {}
        if not isinstance(analysis, dict):
            analysis = {}
        result = dict(empty)
        for source, prefix in _PHASES:
            section = analysis.get(source)
            present = (isinstance(section, dict)
                       and str(section.get("Status", "")).lower() == "completed")
            result[f"dyn_{prefix}_present"] = present
            if present:
                result.update({f"dyn_{prefix}_{key}": value
                               for key, value in _stage(section).items()})
        return {**result, "dyn_is_missing": False}
    except Exception:
        return {**empty, "dyn_is_missing": True}
