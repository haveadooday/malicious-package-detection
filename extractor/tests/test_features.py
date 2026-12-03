import io
import base64
import gzip
import json
import shutil
import tarfile
import time
from pathlib import Path

from src.archive import ArchiveReader
from src.features.base import extract_features
from src.features.dynamic_features import extract_dynamic
from src.features.meta_features import MetaClient, extract_meta
from src.features.name_features import extract_name
from src.features.static_features import _gem_install_hook, _parse_order_key
from src.features import static_features


def _add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def _make_gem(path, files):
    data_buffer = io.BytesIO()
    with tarfile.open(fileobj=data_buffer, mode="w:gz") as data_tar:
        for name, data in files.items():
            _add(data_tar, name, data)
    with tarfile.open(path, "w") as gem_tar:
        _add(gem_tar, "metadata.gz", gzip.compress(b"---\nname: sample\nversion: 1.0\n"))
        _add(gem_tar, "data.tar.gz", data_buffer.getvalue())


def test_name_features():
    typo = extract_name("reqeusts", ["requests", "numpy"])
    assert typo["name_min_levenshtein"] == 1
    assert typo["name_keyboard_typo"] is False
    adjacent = extract_name("requedts", ["requests"])
    assert adjacent["name_keyboard_typo"] is True
    assert extract_name("requests-dev", ["requests"])["name_contains_popular"] is True


def test_name_empty_popular_names():
    result = extract_name("thing-2", [])
    assert all(value is None for value in result.values())


def test_meta_cached_missing_and_values(tmp_path):
    client = MetaClient(tmp_path / "meta.db", rate_limit=0)
    client._store("pypi", "gone", None, 404)
    missing = extract_meta("pypi", "gone", client)
    assert missing["meta_is_missing"] is True
    assert all(value is None for key, value in missing.items() if key != "meta_is_missing")

    raw = {
        "info": {"upload_time": "2020-01-01T00:00:00Z", "project_urls": {"Source": "https://example/repo"}},
        "releases": {
            "1.0": [{"upload_time_iso_8601": "2020-01-01T00:00:00Z"}],
            "2.0": [{"upload_time_iso_8601": "2021-01-01T00:00:00Z"}],
        },
    }
    client._store("pypi", "cached", raw, 200)
    result = extract_meta("pypi", "cached", client)
    assert result["meta_downloads_total"] is None
    assert result["meta_maintainer_count"] == 0
    assert result["meta_release_count"] == 2
    assert result["meta_pkg_age_days"] >= result["meta_days_since_last_release"]
    assert result["meta_has_repo_url"] is True
    assert result["meta_is_missing"] is False


def test_static_extensions_and_ablation(tmp_path):
    source = b'''"""doc"""\nimport urllib.request\nimport base64\nx = "QUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFB"\nurllib.request.urlopen("https://example")\nbase64.b64decode(x)\nimportlib.import_module("x")\n'''
    path = tmp_path / "sample-1.0.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "sample-1.0/sample/__init__.py", source)
        _add(tar, "sample-1.0/native.dll", b"MZ")
    result = extract_features(path, "pypi", groups=("static",))
    assert result["static_network_api_count"] == 1
    assert result["static_decode_api_count"] == 1
    assert result["static_dynamic_import_count"] == 1
    assert result["static_b64_blob_count"] >= 1
    assert result["static_longest_string_len"] >= 48
    assert result["static_toplevel_stmt_count"] == 3
    assert result["static_init_has_code"] is True
    assert result["static_has_binary"] is True
    assert not any(k.startswith(("name_", "meta_", "dyn_")) for k in result)


def test_dynamic_parser_and_missing(tmp_path):
    missing = extract_dynamic("pypi", "none", "1", tmp_path)
    assert missing["dyn_is_missing"] is True
    assert missing["dyn_inst_present"] is False
    assert missing["dyn_imp_present"] is False
    assert missing["dyn_exec_present"] is False
    assert all(
        value is None
        for key, value in missing.items()
        if key != "dyn_is_missing" and not key.endswith("_present")
    )


def test_dynamic_parser_ossf_schema_and_hashed_result_lookup(tmp_path):
    payload = {
        "Package": {"Ecosystem": "pypi", "Name": "evil", "Version": "1.0"},
        "CreatedTimestamp": "2024-01-01T00:00:00Z",
        "Analysis": {"install": {
        "Status": "COMPLETED",
        "Stdout": base64.b64encode(b"hello").decode(),
        "Stderr": base64.b64encode(b"bad").decode(),
        "DNS": [
            {"Class": "IN", "Queries": [
                {"Hostname": "pypi.org", "Types": ["A"]},
                {"Hostname": "cdn.pypi.org", "Types": ["AAAA"]},
                {"Hostname": "outside.example", "Types": ["A"]},
            ]},
            {"Class": "IN", "Queries": [
                {"Hostname": "other.example", "Types": ["A"]},
            ]},
        ],
        "Sockets": [
            {"Address": "1.2.3.4", "Port": 443,
             "Hostnames": ["registry.npmjs.org", "outside.example"]},
            {"Address": "1.2.3.4", "Port": 8080,
             "Hostnames": ["socket.example"]},
        ],
        "Commands": [{"Command": ["/bin/sh", "-c", "echo hi"], "Environment": []}],
        "Files": [
            {"Path": "/tmp/x", "Read": True, "Write": True, "Delete": False},
            {"Path": "/home/u/.bashrc", "Read": False, "Write": True, "Delete": True},
            {"Path": "/home/user/.config/google-chrome/Default/Login Data",
             "Read": False, "Write": False, "Delete": False},
        ],
    }, "import": {
        "Status": "completed", "Stdout": "not base64!", "Stderr": "",
        "Files": [], "Sockets": None, "Commands": [], "DNS": None,
    }, "execute": {
        "Status": "errored", "Stdout": "", "Stderr": "",
        "Files": [], "Sockets": [], "Commands": [], "DNS": [],
    }}}
    result_path = tmp_path / "pypi__evil__1.0__abcdef123456.json"
    result_path.write_text(json.dumps(payload), encoding="utf-8")

    result = extract_dynamic(
        "pypi", "evil", "1.0", tmp_path,
        sha256="abcdef1234567890",
    )

    assert result["dyn_is_missing"] is False
    assert result["dyn_inst_present"] is True
    assert result["dyn_inst_dns_count"] == 4
    assert result["dyn_inst_ext_domain_count"] == 3
    assert result["dyn_inst_unique_ip_count"] == 1
    assert result["dyn_inst_nonstd_port"] is True
    assert result["dyn_inst_socket_count"] == 2
    assert result["dyn_inst_command_count"] == 1
    assert result["dyn_inst_shell_exec"] is True
    assert result["dyn_inst_file_read_count"] == 1
    assert result["dyn_inst_file_write_count"] == 2
    assert result["dyn_inst_file_delete_count"] == 1
    assert result["dyn_inst_write_outside_count"] == 1
    assert result["dyn_inst_sensitive_access"] is True
    assert result["dyn_inst_stdout_len"] == 5
    assert result["dyn_inst_stderr_len"] == 3
    assert result["dyn_imp_present"] is True
    assert result["dyn_imp_ext_domain_count"] == 0
    assert result["dyn_imp_unique_ip_count"] == 0
    assert result["dyn_imp_dns_count"] == 0
    assert result["dyn_imp_nonstd_port"] is False
    assert result["dyn_imp_socket_count"] == 0
    assert result["dyn_imp_stdout_len"] == 0
    assert result["dyn_exec_present"] is False
    assert all(
        value is None
        for key, value in result.items()
        if key.startswith("dyn_exec_") and key != "dyn_exec_present"
    )


def test_dynamic_registry_domains_are_not_external(tmp_path):
    payload = {"Analysis": {"install": {
        "Status": "completed", "Stdout": "", "Stderr": "",
        "Files": [], "Sockets": [], "Commands": [],
        "DNS": [{"Queries": [
            {"Hostname": "files.pythonhosted.org"},
            {"Hostname": "cdn.rubygems.org"},
            {"Hostname": "registry.npmjs.org"},
        ]}],
    }, "import": {"Status": "errored"}}}
    (tmp_path / "pypi__safe__1.0__abcdef123456.json").write_text(
        json.dumps(payload), encoding="utf-8",
    )

    result = extract_dynamic(
        "pypi", "safe", "1.0", tmp_path,
        sha256="abcdef123456ffff",
    )

    assert result["dyn_inst_dns_count"] == 3
    assert result["dyn_inst_ext_domain_count"] == 0
    assert result["dyn_imp_present"] is False
    assert result["dyn_exec_present"] is False


def test_dynamic_parser_real_ossf_sample(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "8.6.json"
    target = tmp_path / "pypi__1inch__8.6__abc123456789.json"
    shutil.copy(fixture, target)

    result = extract_dynamic(
        "pypi", "1inch", "8.6", tmp_path,
        sha256="abc123456789" + "0" * 52,
    )

    assert result["dyn_is_missing"] is False
    assert result["dyn_inst_present"] is True
    assert result["dyn_imp_present"] is True
    assert result["dyn_exec_present"] is True

    assert result["dyn_inst_ext_domain_count"] == 0
    assert result["dyn_inst_dns_count"] == 2
    assert result["dyn_inst_socket_count"] == 10
    assert result["dyn_inst_unique_ip_count"] == 10
    assert result["dyn_inst_command_count"] == 24
    assert result["dyn_inst_shell_exec"] is True
    assert result["dyn_inst_nonstd_port"] is False
    assert result["dyn_inst_etc_passwd_access"] is True
    assert result["dyn_inst_write_outside_count"] == 0
    # This benign install touches only ubiquitous artifacts (/etc/passwd,
    # pip.conf, /root/.netrc), none of which count as sensitive access.
    assert result["dyn_inst_sensitive_access"] is False

    assert result["dyn_exec_stdout_len"] == 0
    assert result["dyn_imp_socket_count"] == 0


def test_gem_install_hook_line_boundaries():
    # empty post_install_message must not spill into the next line's value
    assert _gem_install_hook("post_install_message: \nrdoc_options: []\n") is False
    assert _gem_install_hook("post_install_message: pwned\n") is True
    # YAML block scalar: real message follows on indented lines
    assert _gem_install_hook(
        "post_install_message: |\n  line one\n  line two\n"
    ) is True
    assert _gem_install_hook(
        "extensions:\n- ext/foo/extconf.rb\nextra_rdoc_files: []\n"
    ) is True
    # empty extensions list must not match a later unrelated list item
    assert _gem_install_hook(
        "extensions: []\nrdoc_options: []\nfiles:\n- a.rb\n"
    ) is False


def test_static_javascript_counters_and_availability(tmp_path):
    source = b"""
const cp = require('child_process');
cp.exec('one');
cp.exec('two');
eval('x');
new Function('return 1');
fetch('https://example.test');
Buffer.from(payload, 'base64');
require(moduleName);
const marker = 'abcdefghijklmnopqrstuvwxyz0123456789';
"""
    path = tmp_path / "sample-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/index.js", source)

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_subprocess_count"] == 2
    assert result["static_exec_eval_count"] == 2
    assert result["static_network_api_count"] == 1
    assert result["static_decode_api_count"] == 1
    assert result["static_dynamic_import_count"] == 1
    assert result["static_longest_string_len"] == 36
    assert result["static_string_entropy_max"] > 4
    assert result["static_parse_method"] == "tree-sitter"
    assert result["static_yara_available"] is True
    assert isinstance(result["static_yara_hit_count"], int)
    assert result["static_guarddog_available"] is False
    assert result["static_guarddog_hit_count"] is None
    assert result["static_oversize_skipped"] == 0
    assert result["static_oversize_max_bytes"] is None
    assert result["static_files_parsed"] == 1
    assert result["static_files_truncated"] is False
    assert all(
        f"static_yara_hit_{category}" in result
        for category in ("exfil", "obfusc", "wallet", "persistence", "recon")
    )


def test_static_javascript_ignores_comments_and_string_mentions(tmp_path):
    source = b'''// exec("comment") and eval("comment")
/* eval("block") */
const text = "exec('string') eval('string')";
'''
    path = tmp_path / "clean-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/index.js", source)

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_subprocess_count"] == 0
    assert result["static_exec_eval_count"] == 0


def test_static_javascript_regex_fallback_ignores_comments_and_strings(tmp_path, monkeypatch):
    source = b'''// exec("comment") and eval("comment")
/* eval("block") */
const text = "exec('string') eval('string')";
require(dynamicName);
'''
    path = tmp_path / "fallback-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/index.js", source)
    monkeypatch.setattr(static_features, "_javascript_parser", lambda: None)

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_subprocess_count"] == 0
    assert result["static_exec_eval_count"] == 0
    assert result["static_dynamic_import_count"] == 1
    assert result["static_parse_method"] == "regex"


def test_static_ruby_counters(tmp_path):
    source = b"""
system('id')
`whoami`
eval('1 + 1')
Net::HTTP.get(URI('https://example.test'))
Base64.decode64(payload)
"""
    path = tmp_path / "sample-1.0.gem"
    _make_gem(path, {"lib/x.rb": source})

    result = extract_features(path, "gem", groups=("static",))

    assert result["static_subprocess_count"] == 2
    assert result["static_exec_eval_count"] == 1
    assert result["static_network_api_count"] == 1
    assert result["static_decode_api_count"] == 1
    assert result["static_parse_method"] == "tree-sitter"


def test_static_parse_method_ast_and_not_applicable(tmp_path):
    py_path = tmp_path / "python-1.0.tar.gz"
    with tarfile.open(py_path, "w:gz") as tar:
        _add(tar, "python-1.0/x.py", b"print('ok')\n")
    data_path = tmp_path / "data-1.0.tgz"
    with tarfile.open(data_path, "w:gz") as tar:
        _add(tar, "package/readme.txt", b"no code")

    assert extract_features(py_path, "pypi", groups=("static",))["static_parse_method"] == "ast"
    assert extract_features(data_path, "npm", groups=("static",))["static_parse_method"] == "not_applicable"


def test_static_yara_columns_are_stable(tmp_path):
    path = tmp_path / "yara-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/index.js", b"require('child_process').exec('id')")

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_yara_available"] is True
    assert isinstance(result["static_yara_hit_count"], int)
    # Rule content is authored by hand, so assert the column contract only.
    assert result["static_yara_hit_count"] >= 0
    assert all(
        f"static_yara_hit_{category}" in result
        for category in ("exfil", "obfusc", "wallet", "persistence", "recon")
    )


def test_static_parse_order_prioritizes_entrypoints_and_defers_auxiliary_dirs():
    names = ["test/a.js", "docs/b.js", "package/index.js", "deep/x/y/z.js"]

    assert sorted(names, key=_parse_order_key) == [
        "package/index.js", "deep/x/y/z.js", "docs/b.js", "test/a.js",
    ]


def test_static_files_parsed_counts_code_files_without_truncation(tmp_path):
    path = tmp_path / "count-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/index.js", b"const x = 1;")
        _add(tar, "package/lib.py", b"x = 1\n")
        _add(tar, "package/readme.txt", b"not code")

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_files_parsed"] == 2
    assert result["static_files_truncated"] is False


def test_static_yara_categories_are_none_when_unavailable(tmp_path, monkeypatch):
    path = tmp_path / "no-yara-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/index.js", b"const x = 1;")
    monkeypatch.setattr(static_features, "_yara_rules", lambda: None)

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_yara_available"] is False
    assert all(
        result[f"static_yara_hit_{category}"] is None
        for category in ("exfil", "obfusc", "wallet", "persistence", "recon")
    )


def test_static_tree_sitter_attempt_limit_counts_failures(tmp_path, monkeypatch):
    class Root:
        has_error = True

    class Tree:
        root_node = Root()

    class Parser:
        calls = 0

        def parse(self, data):
            self.calls += 1
            return Tree()

    parser = Parser()
    monkeypatch.setattr(static_features, "_javascript_parser", lambda: parser)
    path = tmp_path / "many-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        for index in range(301):
            _add(tar, f"package/{index}.js", b"eval('x')")

    extract_features(path, "npm", groups=("static",))

    assert parser.calls == 300


def test_static_unreadable_code_is_failed_and_counted():
    class UnreadableArchive:
        dist_format = "tgz"
        gem_metadata = None

        def names(self):
            return ["package/large.js"]

        def read(self, name):
            return None

    result = static_features.extract_static(UnreadableArchive())

    assert result["static_oversize_skipped"] == 1
    assert result["static_parse_method"] == "failed"


def test_static_nested_calls_are_not_double_counted(tmp_path):
    js_path = tmp_path / "nested-1.0.tgz"
    with tarfile.open(js_path, "w:gz") as tar:
        _add(tar, "package/index.js", b"wrap(http.get('x')); wrap(Buffer.from(x, 'base64'));")
    ruby_path = tmp_path / "nested-1.0.gem"
    _make_gem(ruby_path, {"lib/x.rb": b"puts(Net::HTTP.get(URI('https://x')))\n"})

    js = extract_features(js_path, "npm", groups=("static",))
    ruby = extract_features(ruby_path, "gem", groups=("static",))

    assert js["static_network_api_count"] == 1
    assert js["static_decode_api_count"] == 1
    assert ruby["static_network_api_count"] == 1


def test_static_ruby_regex_fallback_ignores_backticks_in_comments_and_strings(tmp_path, monkeypatch):
    source = b"# `comment`\ntext = '`string`'\ntext = <<~DOC\neval('not code')\nDOC\nsystem('id')\n"
    path = tmp_path / "fallback-1.0.gem"
    _make_gem(path, {"lib/x.rb": source})
    monkeypatch.setattr(static_features, "_ruby_parser", lambda: None)

    result = extract_features(path, "gem", groups=("static",))

    assert result["static_subprocess_count"] == 1
    assert result["static_exec_eval_count"] == 0
    assert result["static_parse_method"] == "regex"


def test_static_toplevel_excludes_exported_declarations_and_fallback_bodies(tmp_path, monkeypatch):
    export_path = tmp_path / "export-1.0.tgz"
    with tarfile.open(export_path, "w:gz") as tar:
        _add(tar, "package/index.js", b"export function harmless() {}\nfetch('x');\n")
    exported = extract_features(export_path, "npm", groups=("static",))
    assert exported["static_toplevel_stmt_count"] == 1

    fallback_path = tmp_path / "fallback-top-1.0.tgz"
    with tarfile.open(fallback_path, "w:gz") as tar:
        _add(tar, "package/index.js", b"function harmless() {\n  eval(value);\n}\nfetch(value);\n")
    monkeypatch.setattr(static_features, "_javascript_parser", lambda: None)
    fallback = extract_features(fallback_path, "npm", groups=("static",))
    assert fallback["static_toplevel_stmt_count"] == 1


def test_static_long_single_line_finishes_quickly_and_marks_truncated(tmp_path):
    path = tmp_path / "obfuscated-1.0.tgz"
    source = b'const payload = "' + (b"x" * 300_000) + b'";'
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/index.js", source)

    started = time.perf_counter()
    result = extract_features(path, "npm", groups=("static",))

    assert time.perf_counter() - started < 5
    assert result["static_text_truncated"] is True
    assert result["static_parse_method"] == "regex"


def test_static_small_archive_reports_complete_scans(tmp_path):
    path = tmp_path / "small-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/index.js", b"const value = 1;")

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_text_truncated"] is False
    assert result["static_yara_skipped"] == 0


def test_static_large_file_skips_yara(tmp_path):
    path = tmp_path / "large-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/index.js", b"x" * (1024 * 1024 + 1))

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_yara_skipped"] >= 1


def test_static_javascript_error_nodes_are_not_failed_files(tmp_path):
    path = tmp_path / "broken-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/index.js", b"function {{{")

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_parse_error_nodes"] >= 1
    assert result["static_parse_method"] == "tree-sitter"
    assert result["static_parse_failed_files"] == 0


def test_static_python_ast_has_no_tree_sitter_errors(tmp_path):
    path = tmp_path / "valid-1.0.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "valid-1.0/module.py", b"def f():\n    return 1\n")

    result = extract_features(path, "pypi", groups=("static",))

    assert result["static_parse_error_nodes"] is None
    assert result["static_parse_error_ratio"] is None
    assert result["static_parse_failed_files"] == 0


def test_static_broken_python_regex_fallback_is_not_failed(tmp_path):
    path = tmp_path / "broken-1.0.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "broken-1.0/module.py", b"def f(:\n")

    result = extract_features(path, "pypi", groups=("static",))

    assert result["static_parse_method"] == "regex"
    assert result["static_parse_failed_files"] == 0


def test_static_parse_error_ratio_uses_files_parsed(tmp_path):
    path = tmp_path / "errors-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/a.js", b"function {{{")
        _add(tar, "package/b.js", b"const ok = 1;")

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_parse_error_nodes"] >= 1
    assert result["static_parse_error_ratio"] == (
        result["static_parse_error_nodes"] / max(result["static_files_parsed"], 1)
    )


def test_static_archive_without_code_has_no_parse_failures(tmp_path):
    path = tmp_path / "data-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/readme.txt", b"no code here")

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_parse_failed_files"] == 0
    assert result["static_parse_error_nodes"] is None


def test_static_oversize_code_uses_prefix_for_counters(tmp_path, monkeypatch):
    path = tmp_path / "oversize-1.0.tgz"
    source = b"eval(value);\n" + (b"x" * 256)
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/index.js", source)

    monkeypatch.setattr(ArchiveReader, "MAX_FILE_SIZE", 64)
    monkeypatch.setattr(static_features, "_TEXT_SCAN_MAX_BYTES", 64)
    result = extract_features(path, "npm", groups=("static",))

    assert result["static_parse_method"] != "failed"
    assert result["static_exec_eval_count"] > 0
    assert result["static_text_truncated"] is True
    assert result["static_oversize_skipped"] >= 1
    assert result["static_oversize_max_bytes"] == len(source)
    assert result["static_yara_skipped"] >= 1


def test_static_code_concentration_is_missing_without_code(tmp_path):
    path = tmp_path / "data-only-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/readme.txt", b"documentation")

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_parse_method"] == "not_applicable"
    assert result["static_code_file_count"] == 0
    assert result["static_max_code_file_bytes"] is None
    assert result["static_max_code_file_ratio"] is None


def test_static_single_code_file_has_full_concentration(tmp_path):
    path = tmp_path / "single-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/index.js", b"const value = 1;")

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_code_file_count"] == 1
    assert result["static_max_code_file_ratio"] == 1.0


def test_static_code_file_ratio_uses_original_member_sizes(tmp_path):
    path = tmp_path / "multiple-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/small.js", b"x" * 10)
        _add(tar, "package/large.ts", b"y" * 30)
        _add(tar, "package/readme.txt", b"z" * 100)

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_code_file_count"] == 2
    assert result["static_max_code_file_bytes"] == 30
    assert 0.5 < result["static_max_code_file_ratio"] < 1.0
    assert result["static_max_code_file_ratio"] == 0.75
    assert result["static_code_file_count"] <= result["static_file_count"]


def test_static_deep_javascript_is_depth_limited(tmp_path):
    path = tmp_path / "deep-1.0.tgz"
    source = ("(" * 2000 + "1" + ")" * 2000).encode()
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/index.js", source)

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_parse_method"] != "failed"
    assert result["static_text_truncated"] is True


def test_static_shallow_javascript_is_complete_and_counted(tmp_path):
    path = tmp_path / "shallow-1.0.tgz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, "package/index.js", b"eval(value); fetch(url);")

    result = extract_features(path, "npm", groups=("static",))

    assert result["static_text_truncated"] is False
    assert result["static_exec_eval_count"] == 1
    assert result["static_network_api_count"] == 1
