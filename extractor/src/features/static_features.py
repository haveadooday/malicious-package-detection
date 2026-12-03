"""Static (no-execution) features extracted from a package archive."""
import ast
import json
import math
import re
import warnings
from collections import Counter
from functools import lru_cache
from pathlib import Path

# Parse method precedence: no code -> not_applicable; any successful Python
# AST -> ast; otherwise any successful tree-sitter parse -> tree-sitter;
# otherwise any regex fallback -> regex; otherwise failed.

try:
    from tree_sitter import Language, Parser
    import tree_sitter_javascript
    import tree_sitter_ruby
except ImportError:  # Optional at import time so batch extraction still loads.
    Language = Parser = tree_sitter_javascript = tree_sitter_ruby = None

_JS_EXTS = (".js", ".mjs", ".cjs", ".jsx", ".ts")
_RUBY_EXTS = (".rb", ".gemspec", ".rake")
_CODE_EXTS = (".py",) + _JS_EXTS + _RUBY_EXTS
_TREE_SITTER_MAX_BYTES = 2 * 1024 * 1024
_TREE_SITTER_MAX_FILES = 300
_YARA_MAX_BYTES = 1 * 1024 * 1024
_TEXT_SCAN_MAX_BYTES = 2 * 1024 * 1024
_TS_MAX_NODES = 2_000_000
_TS_MAX_DEPTH = 500
_MAX_LINE_CHARS = 100_000
_ENTRYPOINT_NAMES = {
    "setup.py", "setup.cfg", "pyproject.toml", "package.json", "__init__.py",
    "index.js", "main.js", "extconf.rb",
}
_DEFERRED_DIRS = {
    "test", "tests", "spec", "docs", "doc", "examples", "example",
    "__tests__", "fixtures",
}
_YARA_CATEGORIES = ("exfil", "obfusc", "wallet", "persistence", "recon")

_EXEC_EVAL_NAMES = {"exec", "eval", "compile", "__import__"}

_RE_EXEC_EVAL = re.compile(r"\b(?:exec|eval|compile|__import__)\s*\(")
_RE_SUBPROCESS = re.compile(
    r"\b(?:subprocess\.\w+|os\.system|os\.popen|os\.exec\w*|os\.spawn\w*"
    r"|popen2(?:\.\w+)?|commands\.get\w*)\s*\("
)
_RE_NETWORK = re.compile(r"\b(?:urllib(?:\.request)?\.(?:urlopen|Request)|requests\.\w+|httpx\.\w+|aiohttp\.\w+|socket\.\w+|urlopen)\s*\(")
_RE_DECODE = re.compile(r"\b(?:base64\.(?:b64decode|b32decode|b16decode|a85decode)|codecs\.decode|bytes\.fromhex|binascii\.\w+)\s*\(")
_RE_DYNAMIC_IMPORT = re.compile(r"\b(?:__import__|importlib\.(?:import_module|__import__))\s*\(")
_RE_B64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{40,}={0,2}(?![A-Za-z0-9+/=])")
_NETWORK_NAMES = {"urllib.request.urlopen", "urllib.request.Request", "urlopen"}
_DECODE_NAMES = {"base64.b64decode", "base64.b32decode", "base64.b16decode", "base64.a85decode", "codecs.decode", "bytes.fromhex"}
_DYNAMIC_IMPORT_NAMES = {"__import__", "importlib.import_module", "importlib.__import__"}


def _parse_order_key(name: str):
    normalized = name.replace("\\", "/")
    parts = normalized.split("/")
    basename = parts[-1].lower()
    deferred = any(part.lower() in _DEFERRED_DIRS for part in parts[:-1])
    entrypoint = basename in _ENTRYPOINT_NAMES or basename.endswith(".gemspec")
    return deferred, not entrypoint, len(parts) - 1, normalized.lower()


def _member_size(ar, name: str) -> int:
    # ArchiveReader intentionally hides size, so inspect its backend defensively.
    try:
        if ar._tar is not None:
            return ar._tar.getmember(name).size
        if ar._zip is not None:
            return ar._zip.getinfo(name).file_size
    except Exception:
        pass
    return 0


def _read_code_prefix(ar, name: str):
    # ArchiveReader keeps bomb limits strict, so oversized code is sampled via its backend.
    try:
        if ar._tar is not None:
            member = ar._tar.getmember(name)
            stream = ar._tar.extractfile(member)
            return stream.read(_TEXT_SCAN_MAX_BYTES) if stream is not None else None
        if ar._zip is not None:
            with ar._zip.open(name) as stream:
                return stream.read(_TEXT_SCAN_MAX_BYTES)
    except Exception:
        pass
    return None


def _dotted(func) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        base = _dotted(func.value)
        return f"{base}.{func.attr}" if base else func.attr
    return None


def _is_subprocess_dotted(name: str) -> bool:
    if name.startswith("subprocess."):
        return True
    if name in ("os.system", "os.popen"):
        return True
    if name.startswith("os.exec") or name.startswith("os.spawn"):
        return True
    if name == "popen2" or name.startswith("popen2."):
        return True
    if name.startswith("commands.get"):
        return True
    return False


def _is_setup_call(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id == "setup"
    if isinstance(func, ast.Attribute):
        return func.attr == "setup"
    return False


def _is_main_guard(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == "__name__":
        for op, comparator in zip(test.ops, test.comparators):
            if isinstance(op, ast.Eq) and isinstance(comparator, ast.Constant) and comparator.value == "__main__":
                return True
    return False


def _is_allowed_stmt(node) -> bool:
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return True
    if isinstance(node, ast.Expr):
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return True  # docstring
        if isinstance(node.value, ast.Call) and _is_setup_call(node.value):
            return True
    if isinstance(node, ast.If) and _is_main_guard(node):
        return True
    return False


def _is_network(name):
    return name in _NETWORK_NAMES or name.startswith(("requests.", "httpx.", "aiohttp.", "socket."))


def _is_decode(name):
    return name in _DECODE_NAMES or name.startswith("binascii.")


def _string_entropy(value):
    return _entropy(value.encode("utf-8", errors="replace"))


@lru_cache(maxsize=1)
def _javascript_parser():
    if Parser is None or tree_sitter_javascript is None:
        return None
    try:
        return Parser(Language(tree_sitter_javascript.language()))
    except Exception:
        return None


@lru_cache(maxsize=1)
def _ruby_parser():
    if Parser is None or tree_sitter_ruby is None:
        return None
    try:
        return Parser(Language(tree_sitter_ruby.language()))
    except Exception:
        return None


def _walk_ts(node, state=None):
    if state is None:
        state = [0, False]
    stack = [(node, 0)]
    while stack:
        current, depth = stack.pop()
        if state[0] >= _TS_MAX_NODES:
            state[1] = True
            return
        state[0] += 1
        yield current
        children = getattr(current, "named_children", ())
        if depth >= _TS_MAX_DEPTH:
            if children:
                state[1] = True
            continue
        stack.extend((child, depth + 1) for child in reversed(children))


def _node_text(node, source: bytes) -> str:
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _literal_value(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"`":
        return raw[1:-1]
    return raw


def _update_string_stats(values, longest, entropy_max):
    for value in values:
        longest = max(longest, len(value))
        if len(value) >= 20:
            entropy_max = max(entropy_max, _string_entropy(value))
    return longest, entropy_max


def _tree_string_values(nodes, source: bytes, language: str):
    types = {"string", "template_string"} if language == "js" else {"string", "heredoc_body"}
    return [_literal_value(_node_text(n, source)) for n in nodes if getattr(n, "type", None) in types]


def _js_counts(root, source: bytes, nodes):
    counts = [0, 0, 0, 0, 0]
    subprocess_aliases = {"child_process"}
    subprocess_functions = set()
    for node in nodes:
        if getattr(node, "type", None) != "variable_declarator":
            continue
        text = _node_text(node, source)
        match = re.match(r"\s*([A-Za-z_$][\w$]*)\s*=\s*require\s*\(\s*['\"]child_process['\"]\s*\)", text)
        if match:
            subprocess_aliases.add(match.group(1))
        destructured = re.match(r"\s*\{([^}]*)\}\s*=\s*require\s*\(\s*['\"]child_process['\"]\s*\)", text)
        if destructured:
            for part in destructured.group(1).split(","):
                name = part.strip().split(":")[-1].strip()
                if name:
                    subprocess_functions.add(name)
    subprocess_re = re.compile(
        r"(?:\bchild_process\s*\.\s*|require\s*\(\s*['\"]child_process['\"]\s*\)\s*\.\s*)"
        r"(?:exec|execSync|execFile|execFileSync|spawn|spawnSync|fork)\s*\("
    )
    for node in nodes:
        if getattr(node, "type", None) not in ("call_expression", "new_expression"):
            continue
        text = _node_text(node, source)
        func_names = "|".join(map(re.escape, sorted(subprocess_functions)))
        alias_names = "|".join(map(re.escape, sorted(subprocess_aliases)))
        if (subprocess_re.search(text)
                or re.match(rf"\s*(?:{alias_names})\s*\.\s*(?:exec|execSync|execFile|execFileSync|spawn|spawnSync|fork)\s*\(", text)
                or (func_names and re.match(rf"\s*(?:{func_names})\s*\(", text))):
            counts[1] += 1
        if (re.match(r"\s*(?:eval|Function)\s*\(", text)
                or re.match(r"\s*new\s+Function\s*\(", text)
                or re.match(r"\s*(?:setTimeout|setInterval)\s*\(\s*['\"`]", text)
                or re.search(r"\bvm\s*\.\s*runIn(?:New|This)Context\s*\(", text)):
            counts[0] += 1
        if re.match(r"\s*require\s*\(", text):
            arg = re.match(r"\s*require\s*\(\s*([^)]*)", text)
            if arg and not re.fullmatch(r"['\"][^'\"]*['\"]\s*", arg.group(1)):
                counts[4] += 1
        elif re.match(r"\s*import\s*\(", text):
            counts[4] += 1
        if (re.match(r"\s*(?:fetch|request|WebSocket)\s*\(", text)
                or re.match(r"\s*(?:http|https)\s*\.\s*(?:request|get)\s*\(", text)
                or re.match(r"\s*axios(?:\s*\.|\s*\()", text)
                or re.match(r"\s*(?:got|nodeFetch)\s*\(", text)
                or re.match(r"\s*net\s*\.\s*connect\s*\(", text)
                or re.match(r"\s*dgram\s*\.", text)):
            counts[2] += 1
        if (re.match(r"\s*Buffer\s*\.\s*from\s*\([^,]+,\s*['\"](?:base64|hex)['\"]", text)
                or re.match(r"\s*atob\s*\(", text)
                or re.search(r"\bzlib\s*\.\s*(?:inflate|inflateRaw|gunzip|unzip)\w*\s*\(", text)
                or re.search(r"\bcrypto\s*\.\s*createDecipher\w*\s*\(", text)):
            counts[3] += 1
    excluded = {"import_statement", "variable_declaration", "lexical_declaration",
                "function_declaration", "class_declaration", "empty_statement"}
    top_level = sum(
        child.type not in excluded
        and not (child.type == "export_statement" and any(
            nested.type in excluded for nested in child.named_children
        ))
        for child in getattr(root, "named_children", ())
    )
    return (*counts, top_level)


def _ruby_counts(root, source: bytes, nodes):
    counts = [0, 0, 0, 0, 0]
    for node in nodes:
        if getattr(node, "type", None) == "subshell":
            counts[1] += 1
            continue
        if getattr(node, "type", None) not in ("call", "command", "command_call"):
            continue
        text = _node_text(node, source)
        if (re.match(r"\s*(?:system|exec|spawn)\b", text)
                or re.match(r"\s*IO\s*\.\s*popen\b", text)
                or re.match(r"\s*Open3(?:::|\.)", text)):
            counts[1] += 1
        if re.match(r"\s*(?:eval|instance_eval|class_eval|module_eval)\b", text) or re.match(r"\s*binding\s*\.\s*eval\b", text):
            counts[0] += 1
        if re.match(r"\s*(?:send|__send__|public_send|const_get)\b", text):
            counts[4] += 1
        elif re.match(r"\s*require\b", text):
            arg = re.match(r"\s*require(?:\s*\(|\s+)\s*([^),\s]+)", text)
            if arg and not arg.group(1).startswith(("'", '"')):
                counts[4] += 1
        if (re.match(r"\s*Net::HTTP\b", text) or re.match(r"\s*URI\s*\.\s*(?:parse|open)\b", text)
                or re.match(r"\s*open\s*\(", text) or re.search(r"\b(?:Socket|TCPSocket)\b", text)):
            counts[2] += 1
        if (re.search(r"\bBase64\s*\.\s*(?:decode64|urlsafe_decode64)\b", text)
                or re.search(r"\bMarshal\s*\.\s*load\b", text)
                or re.search(r"\bZlib::", text) or re.search(r"\.unpack\s*\(\s*['\"]m", text)):
            counts[3] += 1
    excluded = {"assignment", "class", "module", "method", "singleton_method", "comment"}
    top_level = 0
    for child in getattr(root, "named_children", ()):
        text = _node_text(child, source)
        if child.type in excluded or re.match(r"\s*require\s*(?:\(|\s)", text):
            continue
        top_level += 1
    return (*counts, top_level)


def _strip_comments_and_strings(text: str, ruby: bool = False, count_backticks: bool = False):
    strings = []
    if ruby:
        chars = list(text)
        for match in list(re.finditer(r"<<[-~]?['\"]?([A-Za-z_]\w*)['\"]?[^\n]*\n", text)):
            terminator = re.search(rf"(?m)^\s*{re.escape(match.group(1))}\s*$", text[match.end():])
            if terminator is None:
                continue
            body_start = match.end()
            body_end = body_start + terminator.start()
            strings.append(text[body_start:body_end])
            chars[body_start:body_end] = ["\n" if ch == "\n" else " " for ch in text[body_start:body_end]]
        text = "".join(chars)
    out = list(text)
    backticks = 0
    i = 0
    while i < len(text):
        if not ruby and text.startswith("//", i):
            end = text.find("\n", i)
            end = len(text) if end < 0 else end
            out[i:end] = " " * (end - i)
            i = end
        elif not ruby and text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = len(text) if end < 0 else end + 2
            out[i:end] = " " * (end - i)
            i = end
        elif ruby and text[i] == "#":
            end = text.find("\n", i)
            end = len(text) if end < 0 else end
            out[i:end] = " " * (end - i)
            i = end
        elif text[i] in "'\"`":
            quote = text[i]
            if ruby and quote == "`":
                backticks += 1
            j = i + 1
            value = []
            while j < len(text):
                if text[j] == "\\" and j + 1 < len(text):
                    value.append(text[j + 1]); j += 2; continue
                if text[j] == quote:
                    j += 1; break
                value.append(text[j]); j += 1
            strings.append("".join(value))
            out[i:j] = " " * (j - i)
            i = j
        else:
            i += 1
    result = ("".join(out), strings)
    return (*result, backticks) if count_backticks else result


def _regex_counts(text: str, language: str, *, strip=True):
    if strip:
        clean, strings, backticks = _strip_comments_and_strings(
            text, ruby=language == "ruby", count_backticks=True,
        )
    else:
        clean, strings, backticks = text, [], 0
    if language == "js":
        subprocess_count = len(re.findall(r"(?:child_process\s*\.|require\s*\(\s+\)\s*\.\s*)(?:exec|execSync|execFile|execFileSync|spawn|spawnSync|fork)\s*\(", clean))
        exec_count = len(re.findall(r"\b(?:eval|Function)\s*\(|\bnew\s+Function\s*\(|\bvm\.runIn(?:New|This)Context\s*\(", clean))
        dynamic_count = len(re.findall(r"\brequire\s*\(\s*[^\s)]", clean)) + len(re.findall(r"\bimport\s*\(", clean))
        network_count = len(re.findall(r"\b(?:fetch|request|WebSocket)\s*\(|\b(?:http|https)\.(?:request|get)\s*\(|\baxios\.|\b(?:got|nodeFetch)\s*\(|\bnet\.connect\s*\(|\bdgram\.", clean))
        decode_count = len(re.findall(r"\bBuffer\.from\s*\(|\batob\s*\(|\bzlib\.(?:inflate|gunzip|unzip)\w*\s*\(|\bcrypto\.createDecipher\w*\s*\(", clean))
    else:
        subprocess_count = len(re.findall(r"\b(?:system|exec|spawn)\s*(?:\(|\s)|\bIO\.popen\b|\bOpen3(?:::|\.)|%x\s*[({]", clean)) + backticks
        exec_count = len(re.findall(r"\b(?:eval|instance_eval|class_eval|module_eval)\s*(?:\(|\s)|\bbinding\.eval\b", clean))
        dynamic_count = len(re.findall(r"\b(?:send|__send__|public_send|const_get)\s*(?:\(|\s)|\brequire\s*(?:\(|\s)\s*[^\s)]", clean))
        network_count = len(re.findall(r"\bNet::HTTP\b|\bURI\.(?:parse|open)\b|\bopen\s*\(|\b(?:Socket|TCPSocket)\b", clean))
        decode_count = len(re.findall(r"\bBase64\.(?:decode64|urlsafe_decode64)\b|\bMarshal\.load\b|\bZlib::|\.unpack\s*\(", clean))
    if language == "js":
        top_level = 0
        depth = 0
        declaration = re.compile(r"^(?:export\s+)?(?:async\s+)?(?:function|class)\b|^(?:const|let|var)\b")
        for line in clean.splitlines():
            stripped = line.strip()
            if depth == 0 and stripped and not declaration.match(stripped) and stripped not in ("{", "}"):
                top_level += 1
            depth += line.count("{") - line.count("}")
            depth = max(depth, 0)
    else:
        top_level = sum(bool(line.strip()) for line in clean.splitlines())
    return exec_count, subprocess_count, network_count, decode_count, dynamic_count, top_level, strings


@lru_cache(maxsize=1)
def _yara_rules():
    try:
        import yara
    except ImportError:
        warnings.warn("YARA unavailable: yara-python is not installed")
        return None
    rule_dir = Path(__file__).resolve().parents[2] / "rules"
    paths = (list(rule_dir.glob("*.yar")) + list(rule_dir.glob("*.yara"))
             + list(rule_dir.glob("*.yaml")))
    if not paths:
        warnings.warn(f"YARA unavailable: rules directory has no rule files: {rule_dir}")
        return None
    try:
        return yara.compile(filepaths={f"rule_{i}": str(path) for i, path in enumerate(paths)})
    except Exception as exc:
        warnings.warn(f"YARA unavailable: rule compilation failed: {exc}")
        return None


def _has_cmdclass_or_command_override(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_setup_call(node):
            for kw in node.keywords:
                if kw.arg == "cmdclass":
                    return True
        if isinstance(node, ast.ClassDef):
            bases = []
            for b in node.bases:
                if isinstance(b, ast.Name):
                    bases.append(b.id)
                elif isinstance(b, ast.Attribute):
                    bases.append(b.attr)
            if any(b in ("install", "develop", "Command") for b in bases):
                return True
    return False


def _find_top_level(names, filename: str):
    for n in names:
        parts = n.split("/")
        if len(parts) == 1 and parts[0] == filename:
            return n
        if len(parts) == 2 and parts[1] == filename:
            return n
    return None


def _entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    length = len(data)
    ent = 0.0
    for c in counts.values():
        p = c / length
        ent -= p * math.log2(p)
    return ent


def _gem_install_hook(metadata: str | None) -> bool:
    if not metadata:
        return False
    if re.search(r"^extensions:[ \t]*\n[ \t]*-[ \t]+\S+", metadata, re.MULTILINE):
        return True
    m = re.search(r"^post_install_message:[ \t]*(.*)$", metadata, re.MULTILINE)
    if m:
        val = m.group(1).strip().strip("\"'")
        if val in ("|", "|-", ">", ">-"):
            return True
        if val and val not in ("~", "null", "Null", "NULL"):
            return True
    return False


def _npm_install_hook(ar, names) -> bool:
    path = _find_top_level(names, "package.json")
    if path is None:
        return False
    data = ar.read(path)
    if data is None:
        return False
    try:
        obj = json.loads(data.decode("utf-8", errors="replace"))
    except Exception:
        return False
    scripts = obj.get("scripts") if isinstance(obj, dict) else None
    if not isinstance(scripts, dict):
        return False
    return any(k in scripts for k in ("preinstall", "install", "postinstall"))


def extract_static(ar) -> dict:
    names = ar.names()
    code_names = sorted(
        (name for name in names if name.lower().endswith(_CODE_EXTS)),
        key=_parse_order_key,
    )
    selected_code_names = set(code_names[:_TREE_SITTER_MAX_FILES])
    code_sizes = [_member_size(ar, name) for name in code_names]
    code_size_total = sum(code_sizes)
    max_code_file_bytes = max(code_sizes) if code_sizes else None
    files_truncated = len(code_names) > _TREE_SITTER_MAX_FILES
    parse_error_nodes = 0
    parse_failed_files = 0
    exec_eval_count = 0
    subprocess_count = 0
    entropies = []
    network_count = decode_count = dynamic_import_count = 0
    string_entropy_max = 0.0
    longest_string_len = b64_blob_count = 0
    top_level_count = 0
    init_results = []
    yara_hits = 0
    yara_skipped = 0
    yara_categories = {category: False for category in _YARA_CATEGORIES}
    rules = _yara_rules()
    oversize_skipped = 0
    oversize_max_bytes = None
    code_files = ast_successes = tree_successes = regex_fallbacks = 0
    tree_files = 0
    text_truncated = False

    for name in names:
        lower_name = name.lower()
        is_code = lower_name.endswith(_CODE_EXTS)
        data = ar.read(name)
        partial_oversize = False
        if data is None:
            member_size = _member_size(ar, name)
            oversize_skipped += 1
            oversize_max_bytes = max(oversize_max_bytes or 0, member_size)
            if rules is not None:
                yara_skipped += 1
            if is_code and member_size > getattr(ar, "MAX_FILE_SIZE", 8 * 1024 * 1024):
                data = _read_code_prefix(ar, name)
                partial_oversize = data is not None
            if not partial_oversize:
                if is_code:
                    parse_failed_files += 1
                continue
            text_truncated = True
        entropies.append(_entropy(data))
        if not partial_oversize and rules is not None and len(data) > _YARA_MAX_BYTES:
            yara_skipped += 1
        elif not partial_oversize and rules is not None:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    matches = rules.match(data=data, fast=True, timeout=5)
                yara_hits += len(matches)
                for match in matches:
                    category = match.meta.get("category")
                    if category in yara_categories:
                        yara_categories[category] = True
            except Exception:
                yara_skipped += 1
        scan_data = data[:_TEXT_SCAN_MAX_BYTES]
        if len(scan_data) < len(data):
            text_truncated = True
        if is_code:
            b64_blob_count += len(_RE_B64.findall(scan_data.decode("utf-8", errors="replace")))
        else:
            continue
        code_files += 1
        text = scan_data.decode("utf-8", errors="replace")
        long_line = any(len(line) > _MAX_LINE_CHARS for line in text.splitlines())
        if long_line:
            text_truncated = True
        if lower_name.endswith(_JS_EXTS) or lower_name.endswith(_RUBY_EXTS):
            language = "js" if lower_name.endswith(_JS_EXTS) else "ruby"
            parser = _javascript_parser() if language == "js" else _ruby_parser()
            use_tree = (name in selected_code_names and parser is not None
                        and len(data) <= _TREE_SITTER_MAX_BYTES and not long_line)
            root = None
            if use_tree:
                try:
                    root = parser.parse(data).root_node
                except Exception:
                    root = None
            if root is not None:
                tree_files += 1
                try:
                    walk_state = [0, False]
                    nodes = list(_walk_ts(root, walk_state))
                    file_error_nodes = sum(
                        getattr(node, "type", None) == "ERROR" for node in nodes
                    )
                    values = _tree_string_values(nodes, scan_data, language)
                    result = (_js_counts(root, scan_data, nodes) if language == "js"
                              else _ruby_counts(root, scan_data, nodes))
                except RecursionError:
                    parse_failed_files += 1
                    continue
                tree_successes += 1
                parse_error_nodes += file_error_nodes
                if walk_state[1]:
                    text_truncated = True
                ec, sc, nc, dc, dic, tlc = result
            else:
                regex_fallbacks += 1
                ec, sc, nc, dc, dic, tlc, values = _regex_counts(
                    text, language, strip=not long_line,
                )
            exec_eval_count += ec
            subprocess_count += sc
            network_count += nc
            decode_count += dc
            dynamic_import_count += dic
            top_level_count += tlc
            longest_string_len, string_entropy_max = _update_string_stats(
                values, longest_string_len, string_entropy_max,
            )
            continue
        if name not in selected_code_names:
            regex_fallbacks += 1
            clean, values = _strip_comments_and_strings(text, ruby=True)
            exec_eval_count += len(_RE_EXEC_EVAL.findall(clean))
            subprocess_count += len(_RE_SUBPROCESS.findall(clean))
            network_count += len(_RE_NETWORK.findall(clean))
            decode_count += len(_RE_DECODE.findall(clean))
            dynamic_import_count += len(_RE_DYNAMIC_IMPORT.findall(clean))
            longest_string_len, string_entropy_max = _update_string_stats(
                values, longest_string_len, string_entropy_max,
            )
            continue
        try:
            tree = ast.parse(text)
        except RecursionError:
            parse_failed_files += 1
            continue
        except SyntaxError:
            regex_fallbacks += 1
            clean, values = _strip_comments_and_strings(text, ruby=True)
            exec_eval_count += len(_RE_EXEC_EVAL.findall(clean))
            subprocess_count += len(_RE_SUBPROCESS.findall(clean))
            network_count += len(_RE_NETWORK.findall(clean))
            decode_count += len(_RE_DECODE.findall(clean))
            dynamic_import_count += len(_RE_DYNAMIC_IMPORT.findall(clean))
            longest_string_len, string_entropy_max = _update_string_stats(
                values, longest_string_len, string_entropy_max,
            )
            continue
        ast_successes += 1
        executable = sum(not _is_allowed_stmt(stmt) for stmt in tree.body)
        top_level_count += executable
        if name.replace("\\", "/").endswith("/__init__.py"):
            init_results.append((len(name.replace("\\", "/").split("/")), executable > 0))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                dotted = _dotted(node.func)
                if dotted is None:
                    continue
                if dotted in _EXEC_EVAL_NAMES:
                    exec_eval_count += 1
                if _is_subprocess_dotted(dotted):
                    subprocess_count += 1
                if _is_network(dotted):
                    network_count += 1
                if _is_decode(dotted):
                    decode_count += 1
                if dotted in _DYNAMIC_IMPORT_NAMES:
                    dynamic_import_count += 1
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                longest_string_len = max(longest_string_len, len(node.value))
                if len(node.value) >= 20:
                    string_entropy_max = max(string_entropy_max, _string_entropy(node.value))

    if not code_names:
        parse_method = "not_applicable"
    elif not code_files:
        parse_method = "failed"
    elif ast_successes:
        parse_method = "ast"
    elif tree_successes:
        parse_method = "tree-sitter"
    elif regex_fallbacks:
        parse_method = "regex"
    else:
        parse_method = "failed"

    setup_present = False
    setup_has_code = None
    install_hook = None

    if ar.dist_format == "sdist":
        setup_path = _find_top_level(names, "setup.py")
        setup_present = setup_path is not None
        if setup_present:
            data = ar.read(setup_path)
            tree = None
            if data is not None:
                try:
                    tree = ast.parse(data.decode("utf-8", errors="replace"))
                except SyntaxError:
                    pass
            if tree is not None:
                setup_has_code = any(not _is_allowed_stmt(s) for s in tree.body)
                install_hook = _has_cmdclass_or_command_override(tree)
            else:
                # ponytail: can't parse setup.py, flag conservatively instead
                # of silently assuming it's clean; revisit if this fires a lot.
                setup_has_code = True
                install_hook = False
    elif ar.dist_format == "gem":
        install_hook = _gem_install_hook(ar.gem_metadata)
    elif ar.dist_format == "tgz":
        install_hook = _npm_install_hook(ar, names)
    # wheel: setup_present stays False, setup_has_code/install_hook stay None

    return {
        "dist_format": ar.dist_format,
        "static_setup_present": setup_present,
        "static_setup_has_code": setup_has_code,
        "static_install_hook": install_hook,
        "static_exec_eval_count": exec_eval_count,
        "static_subprocess_count": subprocess_count,
        "static_entropy_max": max(entropies) if entropies else 0.0,
        "static_entropy_mean": (sum(entropies) / len(entropies)) if entropies else 0.0,
        "static_file_count": len(names),
        "static_code_file_count": len(code_names),
        "static_max_code_file_bytes": max_code_file_bytes,
        "static_max_code_file_ratio": (
            max_code_file_bytes / code_size_total if code_size_total else None
        ),
        "static_parse_error_nodes": parse_error_nodes if tree_files else None,
        "static_parse_failed_files": parse_failed_files,
        "static_parse_error_ratio": (
            parse_error_nodes / max(code_files, 1) if tree_files else None
        ),
        "static_parse_method": parse_method,
        "static_oversize_skipped": oversize_skipped,
        "static_oversize_max_bytes": oversize_max_bytes,
        "static_files_parsed": code_files,
        "static_files_truncated": files_truncated,
        "static_text_truncated": text_truncated,
        "static_network_api_count": network_count,
        "static_decode_api_count": decode_count,
        "static_dynamic_import_count": dynamic_import_count,
        "static_string_entropy_max": string_entropy_max,
        "static_longest_string_len": longest_string_len,
        "static_b64_blob_count": b64_blob_count,
        "static_has_binary": any(name.lower().endswith((".so", ".exe", ".dll", ".dylib", ".pyd")) for name in names),
        "static_toplevel_stmt_count": top_level_count,
        "static_init_has_code": min(init_results)[1] if init_results else None,
        "static_yara_available": rules is not None,
        "static_yara_skipped": yara_skipped if rules is not None else None,
        "static_yara_hit_count": yara_hits if rules is not None else None,
        **{
            f"static_yara_hit_{category}": yara_categories[category] if rules is not None else None
            for category in _YARA_CATEGORIES
        },
        "static_guarddog_available": False,
        # GuardDog CLI is out of scope due to batch performance and process isolation costs.
        "static_guarddog_hit_count": None,
    }
