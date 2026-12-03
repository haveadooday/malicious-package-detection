#!/usr/bin/env python3
"""K4 후속: 논문용 LaTeX 표 (2026-11-26). 계산과 읽기만 — 모델 파일의 중요도, 추출기·이름 묶음 소스에서 확인한 정의, 11-25 재현 검증 1 결과.
출력: /srv/detect/reports/paper/k4/appendix_features.tex, top15.tex, k4_followup.md"""
import json

import pandas as pd

K = "/srv/detect/reports/paper/k4"
fi = pd.read_csv(f"{K}/importance_full.csv")
si = pd.read_csv(f"{K}/importance_static_n.csv").set_index("feature")
src = pd.read_csv(f"{K}/feature_defs_source.csv").set_index("feature")

SHORT = {
    "static_setup_present": "sdist ships setup.py (archive root or one level deep)",
    "static_setup_has_code": "setup.py has top-level code beyond imports, defs, setup()",
    "static_install_hook": "install hook: setup.py cmdclass, npm (pre/post)install, gem ext.",
    "static_exec_eval_count": "call sites of exec/eval-style dynamic code execution",
    "static_subprocess_count": "call sites that spawn processes or shells",
    "static_entropy_max": "maximum byte-level Shannon entropy over archive files",
    "static_entropy_mean": "mean byte-level Shannon entropy over archive files",
    "static_file_count": "number of files in the archive (capped at 20,000)",
    "static_code_file_count": "number of code files (.py, .js, .ts, .rb, ... extensions)",
    "static_max_code_file_bytes": "size in bytes of the largest code file",
    "static_max_code_file_ratio": "largest code-file size divided by total code size",
    "static_parse_error_nodes": "tree-sitter ERROR nodes in JS/TS and Ruby files",
    "static_parse_error_ratio": "ERROR nodes per code file read",
    "static_parse_method": "parser used: ast, tree-sitter, regex, failed, not applicable",
    "static_oversize_skipped": "files not read (larger than 8 MiB or read error)",
    "static_oversize_max_bytes": "size of the largest file that was not read",
    "static_files_parsed": "code files whose text was read for analysis",
    "static_files_truncated": "more than 300 code files; the rest analysed by regex only",
    "static_text_truncated": "some text scanned only in part (size, line or node caps)",
    "static_network_api_count": "call sites of network APIs (HTTP clients, sockets)",
    "static_decode_api_count": "call sites of decoding APIs (base64, hex, zlib, decipher)",
    "static_dynamic_import_count": "dynamic imports or requires with a non-literal target",
    "static_string_entropy_max": "maximum entropy of string literals of 20+ characters",
    "static_longest_string_len": "length of the longest string literal",
    "static_b64_blob_count": "base64-like runs of 40+ characters in code files",
    "static_has_binary": "archive contains a .so, .exe, .dll, .dylib or .pyd file",
    "static_toplevel_stmt_count": "top-level executable statements in code files",
    "static_init_has_code": "shallowest __init__.py has executable top-level code",
    "static_yara_skipped": "files not YARA-scanned (over 1 MiB, unread or error)",
    "static_yara_hit_count": "YARA matches (single rule: base64 run plus os.system)",
    "name_min_levenshtein": "minimum edit distance to a popular package name",
    "name_norm_levenshtein": "minimum edit distance normalised by name length",
    "name_jaccard_max": "maximum character-trigram Jaccard similarity",
    "name_keyboard_typo": "name is a one-key (QWERTY-adjacent) typo of a popular name",
    "name_contains_popular": "a proper substring of the name is a popular name",
    "name_length": "number of characters in the package name",
    "name_digit_hyphen_ratio": "share of digits and separators in the name",
    "dyn_is_missing": "no sandbox result is available for the package",
}
DYN = {
    "ext_domain_count": "distinct hostnames contacted (registries excluded)",
    "unique_ip_count": "distinct IP addresses of sockets",
    "dns_count": "DNS queries issued",
    "nonstd_port": "a socket used a port other than 80, 443 or 53",
    "command_count": "commands executed",
    "shell_exec": "a shell (sh, bash, dash, zsh, cmd) was executed",
    "socket_count": "socket entries recorded",
    "file_read_count": "file read events",
    "file_write_count": "file write events",
    "file_delete_count": "file delete events",
    "write_outside_count": "writes outside temp, cache and site-packages paths",
    "sensitive_access": "access to credential paths (.ssh, .aws, .npmrc, ...)",
    "etc_passwd_access": "access to /etc/passwd",
    "stdout_len": "bytes written to stdout",
    "stderr_len": "bytes written to stderr",
}
PH = {"inst": "install", "imp": "import", "exec": "execute"}
for p, pn in PH.items():
    for k, v in DYN.items():
        SHORT[f"dyn_{p}_{k}"] = f"{pn}: {v}"
    SHORT[f"dyn_{p}_present"] = f"{pn} phase completed in the sandbox result"
# 자료형 (모델 입력 기준; 이름 특징은 이름 묶음 compute_name_features.py 기준)
NAME_TYPE = {"name_min_levenshtein": "int", "name_norm_levenshtein": "float", "name_jaccard_max": "float", "name_keyboard_typo": "bool",
             "name_contains_popular": "bool", "name_length": "int", "name_digit_hyphen_ratio": "float"}


def dtype(f):
    if f == "static_parse_method":
        return "categorical"
    return NAME_TYPE.get(f) or src.loc[f, "value_type"]


NOT_REPRO = ["dyn_inst_unique_ip_count", "dyn_inst_socket_count", "dyn_inst_file_read_count", "dyn_inst_file_write_count",
             "dyn_inst_file_delete_count", "dyn_inst_write_outside_count", "dyn_inst_stdout_len"]      # 11-25 사용자 판단 (승인 9)
# Table 2 묶음 (2026-11-26 사용자 바로잡음 1, PC 실험 코드 기준): parsing-quality 6개, parser-error 2개는 그 앞의 2개(부분집합)
PARSER_ERROR = ["static_parse_error_nodes", "static_parse_error_ratio"]
PARSING_QUALITY = ["static_parse_error_nodes", "static_parse_error_ratio", "static_parse_method", "static_files_parsed",
                   "static_files_truncated", "static_text_truncated"]
FILESZ = ["static_file_count", "static_code_file_count", "static_max_code_file_bytes", "static_max_code_file_ratio",
          "static_oversize_skipped", "static_oversize_max_bytes", "static_files_parsed"]
# 종류 (top15): B 행동 신호, S 파일 수·크기·구조, C 재현되지 않은 동적 개수, N 이름
B_STATIC = {"static_install_hook", "static_exec_eval_count", "static_subprocess_count", "static_network_api_count", "static_decode_api_count",
            "static_dynamic_import_count", "static_b64_blob_count", "static_yara_hit_count", "static_setup_has_code", "static_init_has_code"}


def kind(f):
    if f.startswith("name_"):
        return "N"
    if f in NOT_REPRO:
        return "C"
    if f.startswith("dyn_") or f in B_STATIC:
        return "B"
    return "S"


def mark(f):
    if f.startswith("name_"):
        return "n"
    if f in PARSER_ERROR:
        return "pq,pe"
    if f in PARSING_QUALITY:
        return "pq"
    if f == "dyn_is_missing":
        return "dm"
    return ""


def tt(f):
    return r"\texttt{" + f.replace("_", r"\_") + "}"


def tex(s):
    return s.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#").replace("~", r"\~{}")


assert set(SHORT) == set(fi.feature), set(fi.feature) ^ set(SHORT)
rows = []
for r in fi.itertuples():
    f = r.feature
    grp = "static" if f.startswith("static_") else "dynamic" if f.startswith("dyn_") else "name"
    rep = ("no" if f in NOT_REPRO else "yes") if grp == "dynamic" else "--"
    m = mark(f)
    name = tt(f) + (r"\textsuperscript{" + m + "}" if m else "")
    rows.append(f"{r.order} & {name} & {grp} & {dtype(f)} & {tex(SHORT[f])} & {rep} \\\\")

A = [r"% Appendix: the 86 features of the Full model, in the order stored in a_default_86_full.cbm.",
     r"% Requires \usepackage{longtable,booktabs}. Generated on the server from the extractor source (commit 2409814)",
     r"% and the frozen name bundle (compute_name_features.py); no values were computed for this table.",
     r"% Markers (Table 2 groups): n = name (7), pq = parsing-quality (6), pe = parser-error (2, a subset of pq), dm = dynamic-missing flag.",
     r"% Group membership of pq/pe follows the authors' experiment code (corrected 2026-11-26).",
     r"% Name features (rows 80-86) are worded so they hold for both computations: a_default_86 (Full) was trained with the",
     r"% extractor's name features (one popular-name list, Damerau-Levenshtein, raw names); Full-N/Static-N use the frozen",
     r"% per-ecosystem lists (Levenshtein, PEP 503-normalised names, the package's own name excluded).",
     r"% Reproduced = identical in the 2026-11-25 re-run of 198 benign packages (repro check 1), per the authors' judgement:",
     r"% the 7 install-phase counts unique_ip, socket, file_read/write/delete, write_outside, stdout_len were not reproduced.",
     r"\begingroup\small",
     r"\begin{longtable}{@{}r l l l p{0.42\linewidth} c@{}}",
     r"\caption{Features used by the Full model (86). Markers: \textsuperscript{n}~name features, \textsuperscript{pq}~parsing-quality, "
     r"\textsuperscript{pe}~parser-error (a subset of parsing-quality), \textsuperscript{dm}~dynamic-missing flag. "
     r"``Repro.'' applies to dynamic features only. Name features of the Full model use the extractor's popular-name list "
     r"(Damerau--Levenshtein on raw names); the -N models use frozen per-ecosystem lists (Levenshtein on normalised names, self excluded).}"
     r"\label{tab:features}\\",
     r"\toprule", r"\# & Feature & Group & Type & Definition & Repro. \\", r"\midrule", r"\endfirsthead",
     r"\toprule", r"\# & Feature & Group & Type & Definition & Repro. \\", r"\midrule", r"\endhead",
     r"\midrule \multicolumn{6}{r}{\emph{continued on next page}} \\", r"\endfoot", r"\bottomrule", r"\endlastfoot"] + rows + [
     r"\end{longtable}", r"\endgroup"]
open(f"{K}/appendix_features.tex", "w").write("\n".join(A) + "\n")

ft = fi.sort_values("importance", ascending=False).head(15).reset_index(drop=True)
st = si.reset_index().sort_values("importance", ascending=False).head(15).reset_index(drop=True)
T = [r"% Top-15 features by CatBoost PredictionValuesChange (each model sums to 100). Requires \usepackage{booktabs}.",
     r"% Kinds: B = behaviour signal (API call sites, install/import-time code, reproduced dynamic observations),",
     r"%        S = file count / size / structure (incl. entropy and string-length statistics, parse statistics),",
     r"%        C = dynamic count not reproduced in the re-run (7 install-phase counts), N = name feature.",
     r"\begin{table}[t]", r"\centering\small",
     r"\caption{Top-15 feature importance (PredictionValuesChange) of the Full and Static-N models. "
     r"Kinds: B~behaviour signal, S~file count/size/structure, C~dynamic count not reproduced on re-execution, N~name.}",
     r"\label{tab:top15}", r"\begin{tabular}{@{}r l c r l c r@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{Full (86)} & \multicolumn{3}{c}{Static-N (37)} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
     r"Rank & Feature & Kind & Value & Feature & Kind & Value \\", r"\midrule"]
for i in range(15):
    a, b = ft.iloc[i], st.iloc[i]
    T.append(f"{i + 1} & {tt(a.feature)} & {kind(a.feature)} & {a.importance:.2f} & {tt(b.feature)} & {kind(b.feature)} & {b.importance:.2f} \\\\")
T += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{K}/top15.tex", "w").write("\n".join(T) + "\n")

# 묶음별 합
S = json.load(open(f"{K}/importance_summary.json"))
fi["kind"] = fi.feature.map(kind)
si2 = si.reset_index(); si2["kind"] = si2.feature.map(kind)
ks = {m: {k: float(d[d.kind == k].importance.sum()) for k in "BSCN"} for m, d in (("full", fi), ("static_n", si2))}
json.dump({"kind_sums": ks, "filesz": FILESZ, "parser_error": PARSER_ERROR, "parsing_quality": PARSING_QUALITY, "not_repro": NOT_REPRO},
          open(f"{K}/k4_followup.json", "w"), indent=1)
print(ks)
print(S["full"]["group_sum"], S["static_n"]["group_sum"], S["full"]["file_count_size_sum"], S["static_n"]["file_count_size_sum"])
print("phase", {p: round(float(fi[fi.feature.str.startswith(f"dyn_{p}_")].importance.sum()), 2) for p in PH},
      "flags", round(float(fi[fi.feature.isin(["dyn_inst_present", "dyn_imp_present", "dyn_exec_present", "dyn_is_missing"])].importance.sum()), 2),
      "C", round(float(fi[fi.feature.isin(NOT_REPRO)].importance.sum()), 2))
