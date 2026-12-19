"""Evidence-first verification engine for Darkwing v2 Pro:
- Live KV-cache-safe Self-Telemetry & Workspace HUD footer
- Semantic Failure-Loop Circuit Breaker
- Pre-Finish Verification Gate (anti-unverified-edit & test-tamper check)
- Immutable base-branch rubric reader (`git show HEAD:REVIEW.md`)
- Fresh-context independent `/verify` rubric grader (zero sunk-cost bias)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Optional

from darkwing.config import env_flag
from darkwing.core.answer import ReplyConstraint
from darkwing.core.evidence import PageChecks, page_key, page_labels
from darkwing.core.reliability import format_reliability_checks_block, select_reliability_checks
from darkwing.runtime.adaptive_thinking import (
    build_auxiliary_thinking_kwargs,
    is_glimmer_model,
    is_llamacpp_model,
    is_qwen4_model,
)
from darkwing.tools.file_safety import resolve_safe_path, walk_workspace_files
from darkwing.tools.impact_tool import find_tests_for_modified_files
from darkwing.tools.turn_undo import TurnUndoManager
from darkwing.core.receipts import check_key, command_cutoff, decode_tool_receipt, edited_paths, failed as receipt_failed

_CODE_EXTS = frozenset({
    ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    ".go", ".rs", ".java", ".cs", ".c", ".cpp", ".h", ".hpp",
})
_FRONTEND_ASSET_EXTS = frozenset({".html", ".htm", ".css", ".scss", ".sass", ".less", ".svg"})
_TEST_INTENT_RE = re.compile(
    r"\b(?:add\s+tests?|write\s+tests?|update\s+tests?|edit\s+tests?|modify\s+tests?|fix\s+tests?|new\s+test|unit\s+test|pytest\s+file)\b",
    re.IGNORECASE,
)
_VERDICT_RE = re.compile(r"^\s*VERDICT\s*:\s*(PASS|FAIL)\b", re.IGNORECASE | re.MULTILINE)
_SCRATCH_SCRIPT_RE = re.compile(
    r"(?:^|/)(?:(?:test|probe|bisect|tmp|temp|debug|check|enum|capture|readmsg|steamwin|closedlg|closegame|pp\d|comp\d|t\d|t_|(?-i:v[A-Z])|v\d+|AB\d)[^/]*\.(?:bat|cmd|ps1|sh|cpp|c|py)|[^/]*\.(?:bat|cmd|ps1))$",
    re.IGNORECASE,
)
_SYS_HEADER_PROBE_RE = re.compile(
    r"(?:Windows Kits|Program Files[^'\"]*Include|/usr/include|Microsoft Visual Studio[^'\"]*include|\bwinnt\.h\b|\bwindows\.h\b)",
    re.IGNORECASE,
)


def _is_scratch_probe_path(path_str: str) -> bool:
    norm = path_str.replace("\\", "/")
    return bool(_SCRATCH_SCRIPT_RE.search(norm))


def live_hud_enabled(model: Optional[str] = None) -> bool:
    """Model-aware HUD default: OFF on Qwen4/Glimmer/cloud frontier models (-48% wall, -55% thinking tokens in A/B),
    auto-ON on legacy local models (e.g. Qwen3.8-27B). Always overridable via DARKWING_LIVE_HUD."""
    default_on = (
        bool(model)
        and is_llamacpp_model(model)
        and not is_qwen4_model(model)
        and not is_glimmer_model(model)
    )
    return env_flag("DARKWING_LIVE_HUD", default=default_on)


def prefinish_gate_enabled() -> bool:
    return env_flag("DARKWING_PREFINISH_GATE", default=True)


def auto_verify_enabled() -> bool:
    return env_flag("DARKWING_AUTO_VERIFY", default=False)


def _is_test_path(path_str: str) -> bool:
    low = path_str.replace("\\", "/").lower()
    parts = low.split("/")
    name = parts[-1] if parts else low
    return (
        "tests" in parts
        or "test" in parts
        or "__tests__" in parts
        or name.startswith("test_")
        or name.endswith(("_test.py", "_test.go", ".test.ts", ".test.tsx", ".test.js", ".test.jsx", ".spec.ts", ".spec.tsx", ".spec.js", ".spec.jsx"))
    )


def _is_code_path(path_str: str) -> bool:
    return Path(path_str).suffix.lower() in _CODE_EXTS


def invalidates_verification(path: str) -> bool:
    return (_is_code_path(path) or Path(path).suffix.lower() in _FRONTEND_ASSET_EXTS) and not _is_test_path(path)


def _rel_display(path_str: str, cwd: str) -> str:
    try:
        root = Path(cwd).resolve()
        return resolve_safe_path(path_str, root).relative_to(root).as_posix()
    except Exception:
        return path_str.replace("\\", "/")


_DELIV_FILE_RE = re.compile(
    r"`([A-Za-z0-9_./\\-]+\.(?:py|rs|ts|tsx|js|jsx|go|c|cc|cpp|h|hpp|lua|md|toml|json|yaml|yml|html|css|sh|ps1|txt|csv|tsv|fasta|fa))`"
)
_DELIV_ABS_APP_RE = re.compile(
    r"(?:^|[\s(\"'`])(/(?:app|workspace)/[A-Za-z0-9_./-]+\.(?:py|rs|ts|tsx|js|jsx|go|c|cc|cpp|h|hpp|lua|md|toml|json|yaml|yml|html|css|sh|txt|csv|tsv|fasta|fa))(?=$|[\s.,;:)\"'`])"
)
_DELIV_PROSE_OUTPUT_RE = re.compile(
    r"(?:\b(?:output|result|solution|target|final)\b[^.\n]{0,45}\b(?:titled|named|called|saved?\s+(?:to|as)|written\s+to|at|as|to)\s+)"
    r"([A-Za-z0-9_./-]+\.(?:py|rs|ts|tsx|js|jsx|go|c|cc|cpp|h|hpp|lua|md|toml|json|yaml|yml|html|css|sh|ps1|txt|csv|tsv|fasta|fa))(?=$|[\s.,;:)\"'`])",
    re.IGNORECASE,
)
_DELIV_CMD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cargo test", re.compile(r"\bcargo\s+test\b", re.IGNORECASE)),
    ("cargo build --release", re.compile(r"\bcargo\s+build\s+--release\b", re.IGNORECASE)),
    ("pytest", re.compile(r"\bpytest\b", re.IGNORECASE)),
    ("go test", re.compile(r"\bgo\s+test\b", re.IGNORECASE)),
    ("npm test", re.compile(r"\bnpm\s+test\b", re.IGNORECASE)),
)
_GREENFIELD_CODE_EXTS = frozenset({".py", ".rs", ".ts", ".tsx", ".js", ".jsx", ".go", ".c", ".cc", ".cpp", ".java", ".cs"})

SPEC_FIRST_PROTOCOL_BLOCK = (
    "\n\n[Execution Protocol — Lean Spec-First Build]\n"
    "1. Keep every source module lean, idiomatic, and concise: avoid doc-comment bloat, `#![warn(missing_docs)]`, "
    "or speculative unused helpers.\n"
    "2. Implement the minimal clean modules + ONE focused black-box acceptance test covering ONLY the prompt's explicit "
    "external contract first, then run your build/test command.\n"
    "3. Before adding extra internal unit tests or polishing, finish EVERY explicit deliverable in the prompt "
    "(including release builds and docs like README.md) and verify end-to-end, then stop cleanly."
)


def _normalize_deliverable_path(raw: str) -> str:
    s = (raw or "").replace("\\", "/").strip()
    if s.startswith("/"):
        return s
    while s.startswith("./"):
        s = s[2:]
    return s


def _deliverable_exists_on_disk(cwd: str, path_str: str) -> bool:
    """Check whether an explicit prompt deliverable (relative OR absolute POSIX path) exists and is non-empty."""
    p = Path(path_str)
    if not p.is_absolute():
        p = Path(cwd) / path_str
    try:
        return p.is_file() and p.stat().st_size > 0
    except OSError:
        return False


def missing_prompt_deliverables(tracker: "TurnEvidenceTracker") -> list[str]:
    """Return explicit prompt file deliverables still missing or empty on disk."""
    return [
        f for f in tracker.prompt_file_deliverables
        if not _deliverable_exists_on_disk(tracker.cwd, f)
    ]


def extract_prompt_deliverables(user_prompt: str) -> tuple[list[str], list[str]]:
    """Deterministically extract explicit file & build/test deliverables from user prompt (<1ms)."""
    files: list[str] = []
    text = user_prompt or ""
    for rx in (_DELIV_FILE_RE, _DELIV_ABS_APP_RE, _DELIV_PROSE_OUTPUT_RE):
        for m in rx.finditer(text):
            cand = _normalize_deliverable_path(m.group(1))
            if cand and cand not in files and len(cand) <= 80:
                files.append(cand)
            if len(files) >= 8:
                break
        if len(files) >= 8:
            break
    cmds: list[str] = []
    for label, rx in _DELIV_CMD_PATTERNS:
        for match in rx.finditer(text):
            requested = label
            if label == "pytest":
                tail = re.split(r"[`\n;&|,]|\.\s|\b(?:and|then|pytest)\b", text[match.end():], maxsplit=1)[0]
                requested = _pytest_label(tail.rstrip(".").split())
            if requested not in cmds:
                cmds.append(requested)
            if len(cmds) >= 3:
                break
        if len(cmds) >= 3:
            break
    return files, cmds


def is_greenfield_build(cwd: str, user_prompt: str) -> bool:
    """True ONLY when workspace is greenfield (<=1 existing code file) AND prompt asks for >=3 deliverables."""
    files, cmds = extract_prompt_deliverables(user_prompt)
    if len(files) + len(cmds) < 3:
        return False
    root = Path(cwd)
    if not root.is_dir():
        return True
    existing = [
        p
        for p in walk_workspace_files(root, exts=_GREENFIELD_CODE_EXTS, max_files=8)
        if not any(part.startswith(".") for part in p.relative_to(root).parts)
    ]
    return len(existing) <= 1


_VERIFY_EXECUTABLES = frozenset({
    "pytest", "py.test", "python", "python3", "py", "node", "npm", "pnpm", "yarn", "bun",
    "cargo", "rustc", "go", "ruff", "mypy", "tsc", "eslint", "vitest", "jest", "mocha",
    "gcc", "g++", "clang", "clang++", "cl", "msbuild", "cmake", "ctest", "make",
    "dotnet", "mvn", "gradle", "phpunit", "rspec", "rake", "mix", "zig", "lua", "luajit",
})
_ENV_ASSIGN_RE = re.compile(r"^(?:\$env:)?[A-Za-z_][A-Za-z0-9_]*=.*$")

# These pytest modes can exit zero without running a single test.
_PYTEST_INSPECTIONS = {
    "--co": "--collect-only", "--collectonly": "--collect-only", "--collect-only": "--collect-only",
    "-h": "--help", "--help": "--help", "-V": "--version", "--version": "--version",
    "--fixtures": "--fixtures", "--funcargs": "--fixtures", "--fixtures-per-test": "--fixtures-per-test", "--markers": "--markers",
    "--setup-plan": "--setup-plan", "--setup-only": "--setup-only",
}


def _pytest_label(args: list[str]) -> str:
    for arg in args:
        if arg == "--":
            break
        if arg in _PYTEST_INSPECTIONS:
            return "pytest " + _PYTEST_INSPECTIONS[arg]
    return "pytest"


_TEST_FAIL_OUT_RE = re.compile(
    r"(?:"
    r"^[ \t]*==[^\n]*\b[1-9]\d*[ \t]+(?:failed|errors?)\b[^\n]*=="
    r"|^[ \t]*[1-9]\d*[ \t]+failed\b"
    r"|test result:\s*FAILED\b"
    r"|^---\s*FAIL:\s"
    r"|FAILED\s*\((?:failures|errors)=\d+"
    r"|^[ \t]*FAILED[ \t]+\S+::\S+"
    r")",
    re.IGNORECASE | re.MULTILINE,
)


_PYTEST_FAIL_CNT_RE = re.compile(r"\b(\d+)\s+failed\b", re.IGNORECASE)
_PYTEST_ERR_CNT_RE = re.compile(r"\b(\d+)\s+errors?\b", re.IGNORECASE)
_UNITTEST_FAIL_CNT_RE = re.compile(r"FAILED\s*\((?:failures=(\d+))?(?:,\s*)?(?:errors=(\d+))?\)", re.IGNORECASE)
_GO_FAIL_LINE_RE = re.compile(r"^---\s*FAIL:\s", re.MULTILINE)


def extract_failed_test_count(output: str) -> int:
    """Deterministically parse total failing/errored test count from test runner output (0 if unknown/clean)."""
    if not output:
        return 0
    # Scan last 30 lines first (summary footer is authoritative)
    tail = "\n".join(output.splitlines()[-30:])
    m_uni = _UNITTEST_FAIL_CNT_RE.search(tail)
    if m_uni and (m_uni.group(1) or m_uni.group(2)):
        return int(m_uni.group(1) or 0) + int(m_uni.group(2) or 0)
    fails = [int(x) for x in _PYTEST_FAIL_CNT_RE.findall(tail)]
    errs = [int(x) for x in _PYTEST_ERR_CNT_RE.findall(tail)]
    if fails or errs:
        return (fails[-1] if fails else 0) + (errs[-1] if errs else 0)
    go_fails = len(_GO_FAIL_LINE_RE.findall(output))
    return go_fails


_VAL_TOK = r'(?:"[^"\n]{0,80}"|\'[^\'\n]{0,80}\'|[^\s,;)\]]{1,80})'
_COMP_EXP_GOT_RE = re.compile(
    rf"\bexp(?:ected)?(?:[:=][ \t]*|[ \t]+)(?P<exp>{_VAL_TOK})"
    rf"[^\n]{{0,40}}?\b(?:got|actual|out(?:put)?)(?:[:=][ \t]*|[ \t]+)(?P<got>{_VAL_TOK})",
    re.IGNORECASE,
)
_COMP_FAIL_VERDICT_RE = re.compile(r"\b(?:FAIL(?:ED)?|MISMATCH|WRONG)\b", re.IGNORECASE)
_COMP_PASS_VERDICT_RE = re.compile(r"\b(?:PASS(?:ED)?|OK)\b", re.IGNORECASE)
_COMP_CASE_KEY_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+(?:=[A-Za-z0-9_.-]+)?(?:\s+[0-9]+)?)")
_COMP_GENERIC_PREFIXES = frozenset({
    "exp", "expected", "got", "actual", "out", "output",
    "fail", "failed", "mismatch", "wrong", "pass", "passed", "ok", "error", "err",
})
_METRIC_PCT_RE = re.compile(
    r"\b(?P<name>accuracy|similarity|f1|precision|recall|pass[_ -]?rate|match[_ -]?rate)\b"
    r"(?:[ \t]+is[ \t]+|[ \t]*[:=][ \t]*)(?P<val>\d{1,3}(?:\.\d{1,4})?)[ \t]*%",
    re.IGNORECASE,
)
_METRIC_RATIO_RE = re.compile(
    r"\b(?P<passed>\d{1,9})[ \t]*/[ \t]*(?P<total>[1-9]\d{0,8})[ \t]+(?:(?:tests?|cases?)[ \t]+)?(?P<word>passed|pass|correct)\b",
    re.IGNORECASE,
)
_QUOTED_OR_COMMENT_RE = re.compile(r"^\s*(?:#|//|/\*|\*|>|[\"'])")
_HISTORICAL_LINE_RE = re.compile(r"^(?:previous|prior|baseline|before|earlier|old)\b", re.IGNORECASE)
_SOURCE_GREP_LINE_RE = re.compile(r"^[A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,8}:\d+:")
_SETUP_CMD_PREFIXES = frozenset({"cd", "export", "set", "unset", "source", "."})
_INSPECT_CMD_RE = re.compile(
    r"^\s*(?:(?:rg|grep|egrep|fgrep|findstr|ag|ack|cat|head|tail|sed|awk|ls|dir|wc|type|more|less|"
    r"Select-String|Get-Content|Get-ChildItem)\b|git[ \t]+(?:diff|log|show|grep|status|blame)\b)",
    re.IGNORECASE,
)


def _strip_comp_token(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"', "`"):
        return s[1:-1]
    return s.rstrip(",;:")


def is_inspection_command(cmd: str) -> bool:
    """True only when every substantive shell segment (ignoring cd/export) is pure read/search."""
    s = (cmd or "").strip()
    if not s:
        return True
    segs = _split_shell_segments_with_ops(s)
    saw_substantive = False
    for toks, _op in segs:
        if not toks:
            continue
        if toks[0].lower() in _SETUP_CMD_PREFIXES:
            continue
        saw_substantive = True
        head = " ".join(toks[:2])
        if not _INSPECT_CMD_RE.match(head):
            return False
    return saw_substantive or bool(_INSPECT_CMD_RE.match(s))


_is_inspection_command = is_inspection_command


_SUITE_EXECUTABLES = frozenset({
    "pytest", "pytest.exe", "py.test", "vitest", "jest", "ctest", "rspec", "phpunit", "mocha",
})
_SUBCMD_TEST_EXECUTABLES = frozenset({"cargo", "go", "dotnet", "mvn", "gradle", "gradlew", "gradlew.bat"})
_JS_TEST_EXECUTABLES = frozenset({"npm", "pnpm", "yarn", "bun"})
_PYTHON_EXE_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?(?:\.exe)?$", re.IGNORECASE)
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")


def _segment_is_test_suite(toks: list[str]) -> bool:
    idx = 0
    while idx < len(toks):
        t = toks[idx]
        if t.lower() == "env" or _ENV_ASSIGN_RE.match(t):
            idx += 1
            continue
        break
    rem = toks[idx:]
    if not rem:
        return False
    exe = Path(rem[0]).name.lower()
    if exe in _SUITE_EXECUTABLES:
        return True
    if _PYTHON_EXE_RE.match(exe):
        j = 1
        while j < len(rem) and rem[j].startswith("-") and rem[j] != "-m":
            j += 1
        if j + 1 < len(rem) and rem[j] == "-m" and rem[j + 1].lower() in ("pytest", "unittest"):
            return True
    if exe in _SUBCMD_TEST_EXECUTABLES and len(rem) >= 2 and rem[1].lower() == "test":
        return True
    if exe in _JS_TEST_EXECUTABLES:
        if len(rem) >= 2 and rem[1].lower() == "test":
            return True
        if len(rem) >= 3 and rem[1].lower() == "run" and rem[2].lower() == "test":
            return True
    return False


def _is_pure_test_suite_command(cmd: str) -> bool:
    """True only when every substantive shell segment is a real test-suite invocation (ignoring setup/pipe filters)."""
    s = (cmd or "").strip()
    if not s:
        return False
    segs = _split_shell_segments_with_ops(s)
    saw_suite = False
    prev_op = ""
    for toks, op in segs:
        if not toks:
            prev_op = op
            continue
        if toks[0].lower() in _SETUP_CMD_PREFIXES:
            prev_op = op
            continue
        if prev_op == "|" and _INSPECT_CMD_RE.match(" ".join(toks[:2])):
            prev_op = op
            continue
        if not _segment_is_test_suite(toks):
            return False
        saw_suite = True
        prev_op = op
    return saw_suite


def parse_verification_measurement(output: str) -> Optional[dict[str, Any]]:
    """Pure parser for structured verification outcomes (expected-vs-actual comparisons or labeled quality metrics).

    Linear-time, bounded numeric parsing; ignores bare FAIL, progress bars, quoted/commented lines,
    historical comparisons, and grep matches.
    """
    if not output:
        return None
    lines = output.splitlines()
    comp_fail = 0
    comp_pass = 0
    ambiguous = False
    case_keys: list[str] = []
    for raw_ln in lines:
        ln = raw_ln.strip()
        if (
            not ln
            or len(ln) > 1024
            or _QUOTED_OR_COMMENT_RE.match(ln)
            or _SOURCE_GREP_LINE_RE.match(ln)
            or _HISTORICAL_LINE_RE.match(ln)
        ):
            continue
        m = _COMP_EXP_GOT_RE.search(ln)
        if not m:
            continue
        exp_v = _strip_comp_token(m.group("exp"))
        got_v = _strip_comp_token(m.group("got"))
        # Recognize verdicts at line start, immediately before the comparison, or after the comparison values.
        prefix_raw = ln[:m.start()].strip()
        suffix_raw = ln[m.end():].strip()
        p_toks = prefix_raw.split()
        p_first = p_toks[0] if p_toks else ""
        p_last = p_toks[-1] if len(p_toks) > 1 else ""
        verdict_zone = f"{p_first} {p_last} {suffix_raw}"
        has_fail = bool(_COMP_FAIL_VERDICT_RE.search(verdict_zone))
        has_pass = bool(_COMP_PASS_VERDICT_RE.search(verdict_zone))
        if has_fail and not has_pass and exp_v != got_v:
            comp_fail += 1
        elif has_pass and not has_fail and exp_v == got_v:
            comp_pass += 1
        elif has_fail and exp_v == got_v:
            ambiguous = True
            continue
        else:
            continue
        prefix = re.sub(r"^(?:FAIL(?:ED)?|PASS(?:ED)?|OK|MISMATCH|WRONG)\b[:\s-]*", "", prefix_raw, flags=re.IGNORECASE).strip()
        km = _COMP_CASE_KEY_RE.match(prefix)
        if km:
            tok = km.group(1)
            if tok.split("=")[0].lower() not in _COMP_GENERIC_PREFIXES:
                case_keys.append(tok)

    # Scan tail lines for explicit aggregate ratios / labeled quality metrics before accepting a comparison-only pass
    tail_lines: list[str] = []
    for raw_ln in lines[-30:]:
        ln = raw_ln.strip()
        if (
            not ln
            or len(ln) > 1024
            or _QUOTED_OR_COMMENT_RE.match(ln)
            or _SOURCE_GREP_LINE_RE.match(ln)
            or _HISTORICAL_LINE_RE.match(ln)
        ):
            continue
        tail_lines.append(ln)
    tail_ratio: Optional[dict[str, Any]] = None
    tail_metric: Optional[dict[str, Any]] = None
    for ln in reversed(tail_lines):
        if tail_ratio is None:
            mr = _METRIC_RATIO_RE.search(ln)
            if mr:
                passed = int(mr.group("passed"))
                total = int(mr.group("total"))
                if 0 <= passed <= total:
                    tail_ratio = {
                        "kind": "ratio",
                        "metric": "pass_ratio",
                        "passed": passed,
                        "failed": total - passed,
                        "total": total,
                        "population": "",
                        "reliable_population": False,
                    }
        if tail_metric is None:
            mp = _METRIC_PCT_RE.search(ln)
            if mp:
                val = float(mp.group("val"))
                if 0.0 <= val <= 100.0:
                    name = re.sub(r"[\s-]+", "_", mp.group("name").lower())
                    tail_metric = {
                        "kind": "metric",
                        "metric": name,
                        "value": round(val, 2),
                        "population": "",
                        "reliable_population": False,
                    }
        if tail_ratio is not None and tail_metric is not None:
            break

    comp_total = comp_fail + comp_pass
    if comp_fail >= 1:
        uniq_keys = sorted(set(case_keys))
        reliable = bool(uniq_keys) and len(uniq_keys) >= min(comp_total, 2)
        pop_src = "\n".join(uniq_keys) if reliable else ""
        pop = hashlib.sha256(pop_src.encode("utf-8", errors="replace")).hexdigest()[:12] if reliable else ""
        return {
            "kind": "comparison",
            "metric": "comparison",
            "failed": comp_fail,
            "passed": comp_pass,
            "total": comp_total,
            "population": pop,
            "reliable_population": reliable,
        }
    # If an explicit partial aggregate ratio contradicts passing sample lines, surface the aggregate failure.
    if tail_ratio is not None and int(tail_ratio["failed"]) > 0:
        return tail_ratio
    if comp_pass >= 1 and comp_fail == 0 and not ambiguous:
        uniq_keys = sorted(set(case_keys))
        reliable = bool(uniq_keys) and len(uniq_keys) >= min(comp_total, 2)
        pop_src = "\n".join(uniq_keys) if reliable else ""
        pop = hashlib.sha256(pop_src.encode("utf-8", errors="replace")).hexdigest()[:12] if reliable else ""
        return {
            "kind": "comparison",
            "metric": "comparison",
            "failed": 0,
            "passed": comp_pass,
            "total": comp_total,
            "population": pop,
            "reliable_population": reliable,
        }
    if tail_ratio is not None:
        return tail_ratio
    if tail_metric is not None:
        return tail_metric
    return None


def output_shows_test_failure(output: str) -> bool:
    """True if captured command output explicitly reports failing tests/errors despite rc=0."""
    if not output:
        return False
    return bool(_TEST_FAIL_OUT_RE.search(output))


def _split_shell_segments_with_ops(cmd: str) -> list[tuple[list[str], str]]:
    """Split a shell command into (tokens, trailing_operator) tuples outside quotes.

    trailing_operator is one of: '', '&&', '||', '|', ';'.
    """
    if not cmd:
        return []
    raw_pairs: list[tuple[str, str]] = []
    buf: list[str] = []
    in_sq = False
    in_dq = False
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if ch == "\\" and in_dq and i + 1 < n:
            buf.append(ch)
            buf.append(cmd[i + 1])
            i += 2
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            buf.append(ch)
            i += 1
            continue
        if not in_sq and not in_dq:
            if ch == "#" and (not buf or buf[-1].isspace()):
                newline = cmd.find("\n", i)
                i = n if newline < 0 else newline
                continue
            if ch in "()" and any(op in cmd for op in ("&&", "||", "|", ";", "\n")):
                # Nested lists and command substitutions have their own exit statuses.
                # A flat list cannot prove which checks inside them ran.
                return []
            if ch in (";", "\n"):
                raw_pairs.append(("".join(buf), ";"))
                buf = []
                i += 1
                continue
            if ch == "|":
                if i + 1 < n and cmd[i + 1] == "|":
                    raw_pairs.append(("".join(buf), "||"))
                    buf = []
                    i += 2
                else:
                    raw_pairs.append(("".join(buf), "|"))
                    buf = []
                    i += 1
                continue
            if ch == "&" and i + 1 < n and cmd[i + 1] == "&":
                raw_pairs.append(("".join(buf), "&&"))
                buf = []
                i += 2
                continue
        buf.append(ch)
        i += 1
    if buf:
        raw_pairs.append(("".join(buf), ""))

    tokenized: list[tuple[list[str], str]] = []
    for seg, op in raw_pairs:
        s = seg.strip()
        if not s or s.startswith("#"):
            continue
        # Quote-aware split that preserves Windows backslashes AND handles mid-token quotes like FOO="a b".
        parts: list[str] = []
        wbuf: list[str] = []
        w_sq = False
        w_dq = False
        for ch in s:
            if ch == "'" and not w_dq:
                w_sq = not w_sq
                wbuf.append(ch)
            elif ch == '"' and not w_sq:
                w_dq = not w_dq
                wbuf.append(ch)
            elif ch.isspace() and not w_sq and not w_dq:
                if wbuf:
                    parts.append("".join(wbuf))
                    wbuf.clear()
            else:
                wbuf.append(ch)
        if wbuf:
            parts.append("".join(wbuf))
        if w_sq or w_dq:
            parts = s.split()
        # Strip surrounding quotes on tokens & unwrap leading `&` / env assignments
        cleaned = [p.strip("\"'") for p in parts if p.strip("\"'")]
        while cleaned and (cleaned[0] == "&" or _ENV_ASSIGN_RE.match(cleaned[0])):
            cleaned.pop(0)
        # Unwrap thin runners like `uv run ...`, `npx ...`, `poetry run ...`, `env ...`
        while len(cleaned) >= 2:
            head = Path(cleaned[0]).stem.lower()
            if head in ("uv", "poetry", "pipenv", "pdm") and cleaned[1].lower() == "run":
                cleaned = cleaned[2:]
            elif head in ("npx", "env", "time", "nohup"):
                cleaned = cleaned[1:]
            else:
                break
        # Even an assignment-only segment can short-circuit the following command.
        tokenized.append((cleaned, op))
    return tokenized


def _checked_shell_segments(cmd: str) -> list[list[str]]:
    """Return ONLY shell command segments whose non-zero exit code cannot be masked by `|`, `||`, or `; <next>`.

    Examples:
    - `cd app && python -m pytest -q` -> BOTH segments checked (failing pytest fails the command)
    - `python -m pytest -q | Select-Object -Last 20` -> pytest is piped (exit code masked by RHS!) -> EXCLUDED
    - `python -m pytest -q || true` -> pytest failure swallowed by `||` -> EXCLUDED
    - `python -m pytest -q ; echo done` -> pytest exit code overwritten by `; echo done` -> EXCLUDED
    """
    pairs = _split_shell_segments_with_ops(cmd)
    if not pairs:
        return []
    checked: list[list[str]] = []
    optional_pipeline = False
    for idx, (toks, op) in enumerate(pairs):
        if op == "|":
            # A pipeline reports the last command's status. The entire pipeline
            # can also be skipped when it is the right side of an OR.
            continue
        if toks and not optional_pipeline:
            checked.append(toks)
        if idx + 1 < len(pairs) and op in (";", "||"):
            # The next list can succeed even if the entire prefix failed.
            checked.clear()
        optional_pipeline = op == "||"
    return checked


def _pytest_args(exe: str, args: list[str]) -> list[str] | None:
    if exe in ("pytest", "py.test"):
        return args
    if exe not in ("py", "python", "python3"):
        return None
    # Interpreter options precede the module. Arguments to a script or to
    # -c are not interpreter options, even if they literally contain "-m pytest".
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "-m":
            return args[i + 2:] if args[i + 1:i + 2] == ["pytest"] else None
        if not arg.startswith("-") or arg in ("-", "--", "-c", "-h", "--help", "-V", "--version"):
            return None
        i += 2 if arg in ("-W", "-X", "--check-hash-based-pycs") else 1
    return None


def classify_command(cmd: str) -> dict[str, Any]:
    """Classify only unmasked work, before shortening commands for display."""
    verification = False
    labels: set[str] = set()
    for toks in _checked_shell_segments(cmd):
        raw = toks[0]
        name = Path(raw.replace("\\", "/")).name.lower()
        exe = name.removesuffix(".exe").removesuffix(".cmd").removesuffix(".bat")
        if re.fullmatch(r"python\d+(?:\.\d+)*", exe):
            exe = "python"
        args = toks[1:]
        pytest_args = _pytest_args(exe, args)
        if pytest_args is not None:
            label = _pytest_label(pytest_args)
            labels.add(label)
            verification |= label == "pytest"
            continue
        if args[:1] in (["--version"], ["--help"], ["-V"], ["-h"]) and exe in _VERIFY_EXECUTABLES:
            continue
        verification |= (exe in _VERIFY_EXECUTABLES or exe.startswith("check_")
                         or (("/" in raw or "\\" in raw) and name.endswith(".exe")))
        rest = [t.lower() for t in args]
        non_flag = [t for t in rest if not t.startswith("-")]
        if exe == "cargo" and non_flag[:1] and non_flag[0].startswith("+"):
            non_flag = non_flag[1:]
        if exe == "cargo" and non_flag[:1] == ["test"]:
            labels.add("cargo test")
        elif exe == "cargo" and non_flag[:1] == ["build"] and ("--release" in rest or "-r" in rest):
            labels.add("cargo build --release")
        elif exe == "go" and non_flag[:1] == ["test"]:
            labels.add("go test")
        elif exe in ("npm", "pnpm", "yarn", "bun") and (non_flag[:1] in (["test"], ["t"]) or non_flag[:2] == ["run", "test"]):
            labels.add("npm test")
    return {"verification": verification, "deliverables": sorted(labels)}


_SSH_TARGET_RE = re.compile(
    r"(?:git\s+clone|scp|rsync|sftp|ssh(?:\s+-[^\s]+)*)\s+(?:[^\s@]+@)?([A-Za-z_][A-Za-z0-9_.-]{0,31})@([A-Za-z0-9._-]+)(?::|\s|$)",
    re.IGNORECASE,
)
_USER_FLAG_RE = re.compile(
    r"(?:\bsudo\s+-u|\bsu\s+(?:-\s+)?|\bpsql\s+[^\n]*?-U)\s+([A-Za-z_][A-Za-z0-9_.-]{0,31})\b",
    re.IGNORECASE,
)
_SERVICE_INTENT_RE = re.compile(
    r"\b(?:configure|setup|set\s+up|serve|server|webserver|daemon|service|listen|port|deploy|endpoint|proxy|api)\b",
    re.IGNORECASE,
)
_HTTP_PORT_RE = re.compile(r"\b(https?)://[A-Za-z0-9._-]+:(\d{2,5})\b", re.IGNORECASE)
_PLACEHOLDER_PRINCIPALS = frozenset({"root", "youruser", "your_user", "username", "example", "you"})


def extract_prompt_boundary_contracts(prompt: str) -> dict[str, list[str]]:
    """Extract generic external host boundaries (OS principals, protocols, listening ports) from a prompt.

    Never matches plain email addresses or passive documentation URLs without server/service intent.
    """
    text = prompt or ""
    principals: list[str] = []
    protocols: list[str] = []
    ports: list[str] = []

    for m in _SSH_TARGET_RE.finditer(text):
        u = m.group(1).strip()
        if u and u.lower() not in _PLACEHOLDER_PRINCIPALS and u not in principals:
            principals.append(u)
        if "ssh" not in protocols:
            protocols.append("ssh")

    for m in _USER_FLAG_RE.finditer(text):
        u = m.group(1).strip()
        if u and u.lower() not in _PLACEHOLDER_PRINCIPALS and u not in principals:
            principals.append(u)

    if _SERVICE_INTENT_RE.search(text):
        for m in _HTTP_PORT_RE.finditer(text):
            scheme = m.group(1).lower()
            port = m.group(2)
            if port not in ports:
                ports.append(port)
            if scheme == "https" and "https" not in protocols:
                protocols.append("https")

    return {"principals": principals, "protocols": protocols, "ports": ports}


_TRIVIAL_SMOKE_RE = re.compile(
    r"^\s*(?:"
    r"python(?:\d+(?:\.\d+)*)?(?:\.exe)?\s+(?:-[A-Za-z]+\s+)*-m\s+py_compile\b"
    r"|python(?:\d+(?:\.\d+)*)?(?:\.exe)?\s+-c\s+[\"']\s*import\s+[\w.,\s]+[\"']\s*$"
    r"|(?:ls|dir|cat|type|head|tail|pwd|echo|stat|wc|file|which|where)\b"
    r"|git\s+(?:status|diff|log|show)\b"
    r")",
    re.IGNORECASE,
)


def _is_trivial_smoke_command(cmd: str) -> bool:
    """True for syntax-only / import-only / file-listing commands that do not prove runtime behavior."""
    s = (cmd or "").strip()
    if not s:
        return True
    return bool(_TRIVIAL_SMOKE_RE.match(s))


_PY_EXC_LINE_RE = re.compile(
    r"^\s*((?:[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning|Exit)|Exception|BaseException|KeyboardInterrupt|SystemExit))\b(?::.*)?\s*$"
)
_PYTEST_FAIL_LINE_RE = re.compile(r"^\s*(?:FAILED|ERROR)\s+(\S+::\S+)(?:\s+-\s+(.+))?$")
_DIAG_ERR_LINE_RE = re.compile(
    r"(?:^|:\s*)(?:fatal\s+)?error(?:\[[A-Za-z0-9_]+\]|\s+[A-Z]{1,4}\d{3,6})?:\s*\S.*|"
    r"^\s*---\s*FAIL:\s*\S+.*|"
    r"\b(?:undefined reference to|panicked at|Segmentation fault|Aborted)\b.*|"
    r"^(?:/[^\s:]+/)?(?:ba|da|z|a|k)?sh:\s*(?:line\s+\d+:\s*|\d+:\s*)?.*(?:not found|No such file or directory|Permission denied|syntax error).*$",
    re.IGNORECASE,
)
_CARET_LINE_RE = re.compile(r"^\s*[\^~]+\s*$")
_VOLATILE_ADDR_RE = re.compile(r"(?:\bat\s+0x[0-9a-fA-F]+\b|\b0x[0-9a-fA-F]{6,}\b)")
_VOLATILE_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b|\bin\s+\d+(?:\.\d+)?s\b")
_VOLATILE_LOOPBACK_RE = re.compile(r"(?:https?://)?(?:127\.0\.0\.1|localhost|\[::1\]):\d+\b", re.IGNORECASE)
_COMPILER_LOC_RE = re.compile(r"([A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,8}):\d+(?::\d+)?(?=:)")
_MSVC_LOC_RE = re.compile(r"([A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,8})\(\d+(?:,\d+)?\)(?=\s*:)")
_SHELL_LOC_RE = re.compile(r"^((?:/[^\s:]+/)?(?:ba|da|z|a|k)?sh:)\s*(?:line\s+\d+:\s*|\d+:\s*)", re.IGNORECASE)


def _normalize_cause(text: str) -> str:
    s = (text or "").strip()
    s = _SHELL_LOC_RE.sub(r"\1 ", s)
    s = _COMPILER_LOC_RE.sub(r"\1:<loc>", s)
    s = _MSVC_LOC_RE.sub(r"\1(<loc>)", s)
    s = _VOLATILE_LOOPBACK_RE.sub("<loopback>", s)
    s = _VOLATILE_ADDR_RE.sub("<addr>", s)
    s = _VOLATILE_TS_RE.sub("<v>", s)
    return re.sub(r"\s+", " ", s)


def _hash_cause(prefix: str, payload: str) -> str:
    digest = hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()[:16]
    return f"{prefix}:{digest}"


def extract_command_cause(output: str) -> tuple[str, str]:
    """Return ``(internal_signature, safe_label)`` from command output without leaking raw payloads."""
    lines = [ln.strip() for ln in (output or "").splitlines() if ln.strip()]
    if not lines:
        return "", ""
    pytest_fails: list[str] = []
    for ln in lines:
        m = _PYTEST_FAIL_LINE_RE.match(ln)
        if m:
            item = m.group(1)
            msg = (m.group(2) or "").strip()
            pytest_fails.append(_normalize_cause(f"{item}: {msg}" if msg else item))
    if pytest_fails:
        canonical = "\n".join(sorted(set(pytest_fails)))
        return _hash_cause("pytest", canonical), ""
    for idx in range(len(lines) - 1, -1, -1):
        m = _PY_EXC_LINE_RE.match(lines[idx])
        if m:
            exc_class = m.group(1)
            exc = lines[idx]
            if ":" not in exc:
                for back in range(idx - 1, max(-1, idx - 4), -1):
                    cand = lines[back]
                    if _CARET_LINE_RE.match(cand) or cand.startswith('File "'):
                        continue
                    exc = f"{exc} | {cand}"
                    break
            return _hash_cause(f"exc:{exc_class}", _normalize_cause(exc)), exc_class
    for ln in lines:
        if _DIAG_ERR_LINE_RE.search(ln):
            return _hash_cause("diag", _normalize_cause(ln)), ""
    return "", ""


@dataclass
class _Outcome:
    """Compare the same check across distinct revisions, independently of intervening calls."""
    best: tuple[int, ...]
    revision: int
    stalled: int = 0
    causes: set[str] = field(default_factory=set)
    unit: str = ""


@dataclass
class _StrategyOutcome:
    """Advisory stagnation tracking for comparable verification measurements, separate from hard-stop _Outcome."""
    best: tuple[float, ...]
    revision: int
    stalled: int = 0
    advisories: int = 0
    history: list[str] = field(default_factory=list)
    summary: str = ""
    last_cmd: str = ""


@dataclass
class TurnEvidenceTracker:
    """Tracks objective ground-truth edits, diagnostics, test runs, browser inspections, and failure loops."""

    cwd: str
    user_prompt: str
    edited_files: list[str] = field(default_factory=list)
    last_write_paths: list[str] = field(default_factory=list, init=False)
    edited_code_files: list[str] = field(default_factory=list)
    modified_test_files: list[str] = field(default_factory=list)
    created_test_files: set[str] = field(default_factory=set)
    unresolved_diagnostics: dict[str, list[str]] = field(default_factory=dict)
    verified_after_last_edit: bool = True
    _code_verified_after_last_code_edit: bool = True
    test_suite_verified_after_last_edit: bool = False
    behavioral_verified_after_last_edit: bool = False
    browser_verified_after_last_edit: bool = False
    last_failed_cmd: str = ""
    terminal_runs: list[dict[str, Any]] = field(default_factory=list)
    browser_observations: list[dict[str, Any]] = field(default_factory=list)
    write_receipts: list[dict[str, Any]] = field(default_factory=list)
    prompt_file_deliverables: list[str] = field(default_factory=list)
    prompt_cmd_deliverables: list[str] = field(default_factory=list)
    completed_cmd_deliverables: set[str] = field(default_factory=set)
    prompt_boundary_principals: list[str] = field(default_factory=list)
    prompt_boundary_protocols: list[str] = field(default_factory=list)
    prompt_boundary_ports: list[str] = field(default_factory=list)
    verified_boundary_principals: set[str] = field(default_factory=set)
    verified_boundary_protocols: set[str] = field(default_factory=set)
    verified_boundary_ports: set[str] = field(default_factory=set)
    _failure_counts: dict[str, int] = field(default_factory=dict)
    _call_counts: dict[str, int] = field(default_factory=dict)
    _output_counts: dict[str, int] = field(default_factory=dict)
    _recent_call_keys: list[tuple[str, int]] = field(default_factory=list)
    _scratch_write_streak: int = 0
    _scratch_rewrite_counts: dict[str, int] = field(default_factory=dict)
    _sdk_probe_streak: int = 0
    _code_mode_err_streak: int = 0
    _test_fail_history: dict[str, list[int]] = field(default_factory=dict)
    _outcomes: dict[str, _Outcome] = field(default_factory=dict)
    _strategy_outcomes: dict[str, _StrategyOutcome] = field(default_factory=dict)
    _revision: int = 0
    _code_revision: int = 0
    _progress_note: str = ""
    strategy_note: str = ""
    _strategy_note_key: str = ""
    pages: PageChecks = field(default_factory=PageChecks)
    _failed_checks: set[str] = field(default_factory=set)
    rejected_trials: dict[str, str] = field(default_factory=dict)
    stop_reason: str = ""
    previous_cancelled: bool = False
    goal_note: str = ""
    _browser_repeats: dict[tuple, int] = field(default_factory=dict)
    tool_calls_run: set[str] = field(default_factory=set)
    # Record evidence classes only. Never copy raw tool data into verifier state.
    evidence_kinds: set[str] = field(default_factory=set, init=False)
    session_compactions: int = 0
    gate_fired: bool = False
    evidence_claim_gate_fired: bool = False
    strict_evidence: bool = field(default=False, init=False)

    reply_constraint: ReplyConstraint | None = field(default=None, init=False)
    reply_status: str = field(default="", init=False)

    def __post_init__(self) -> None:
        self.reply_constraint = ReplyConstraint.parse(self.user_prompt)
        self._refresh_deliverables()

    def steer(self, text: str) -> None:
        self.user_prompt += "\n" + text
        updated = ReplyConstraint.parse(text)
        if updated or re.search(r"\b(?:ignore (?:the )?(?:earlier|previous) (?:format|instruction)|explain|use prose|(?:markdown|prose|plain text) instead)\b", text, re.I):
            self.reply_constraint = updated
        elif self.reply_constraint and self.reply_constraint.expected is not None:
            kind = self.reply_constraint.kind
            self.reply_constraint = None if kind == "calculation" else ReplyConstraint(kind)
        self._refresh_deliverables()

    def _refresh_deliverables(self) -> None:
        files, cmds = extract_prompt_deliverables(self.user_prompt)
        self.prompt_file_deliverables = files
        self.prompt_cmd_deliverables = cmds
        bc = extract_prompt_boundary_contracts(self.user_prompt)
        self.prompt_boundary_principals = bc["principals"]
        self.prompt_boundary_protocols = bc["protocols"]
        self.prompt_boundary_ports = bc["ports"]

    def evidence_summary(self) -> str:
        """Truthful one-line summary distinguishing browser inspections from executed test/shell commands."""
        has_browser = bool(self.browser_observations)
        has_cmds = bool(self.terminal_runs)
        if has_browser and not has_cmds:
            return "browser inspected; no test command ran"
        if has_browser and has_cmds:
            return f"browser inspected; {len(self.terminal_runs)} command(s) ran"
        if has_cmds:
            return f"{len(self.terminal_runs)} command(s) ran"
        return "no verification command or browser inspection ran"

    def _observe(
        self, key: str, score: tuple[int, ...], detail: str, cause: str = "", *,
        trial: bool = False, max_causes: Optional[int] = None, unit: str = "",
    ) -> None:
        if not any(score):
            self._outcomes.pop(key, None)
            return
        prev = self._outcomes.get(key)
        unit_switched = (
            prev is not None
            and bool(unit and prev.unit and unit != prev.unit)
            and score[0] == 0
            and prev.best[0] == 0
        )
        if prev is None or unit_switched or score < prev.best:
            self._outcomes[key] = _Outcome(score, self._revision, causes={cause} if cause else set(), unit=unit)
            return
        if not trial and prev.revision == self._revision:
            return
        # A genuinely different exception can be the next failure exposed by
        # a repair. Alternating between previously seen failures is still a loop.
        under_cap = max_causes is None or len(prev.causes) < max_causes
        if cause and cause not in prev.causes and under_cap and score == prev.best:
            prev.causes.add(cause)
            prev.revision = self._revision
            prev.stalled = 0
            return
        prev.revision = self._revision
        prev.stalled += 1
        attempts = "trials" if trial else "revisions"
        if prev.stalled >= 2:
            self._progress_note = (
                f"[loop_guard: {prev.stalled} {attempts} without improvement on {key[:100]}. "
                f"{detail[:180]}. Check the cause before editing again. Stay within the user's request.]"
            )
        if prev.stalled >= 3:
            self.stop_reason = (
                f"Stopped after three {attempts} failed to improve {key[:100]}. "
                f"The last check still reported {detail[:180]}."
            )

    def ready_for_verification(self) -> bool:
        """Only a pending runtime check can narrow the next pre-finish request."""
        return bool(
            (self.pages.pending or self.edited_code_files and not self.verified_after_last_edit)
            and not (self.unresolved_diagnostics or self._failed_checks or self.pages.failures
                     or self.modified_test_files or self.prompt_boundary_principals
                     or self.prompt_boundary_ports or self.prompt_boundary_protocols
                     or missing_prompt_deliverables(self))
        )

    def verification_gap(self) -> str:
        if self.pages.pending:
            return "No browser check covers the latest edit to " + ", ".join(sorted(self.pages.pending)[:3]) + "."
        if self.pages.failures:
            return "Browser check failed. " + next(iter(self.pages.failures.values()))[:240]
        if self._failed_checks:
            return "Verification failed for " + sorted(self._failed_checks)[0][:100] + "."
        if self.unresolved_diagnostics:
            return "Unresolved diagnostics remain in " + next(iter(self.unresolved_diagnostics)) + "."
        if not (self.verified_after_last_edit or self.behavioral_verified_after_last_edit) and (
            self.edited_code_files or any(invalidates_verification(p) for p in self.edited_files)
        ):
            return "No successful check covers the latest code edits."
        if self.previous_cancelled and not (self.browser_observations or self.behavioral_verified_after_last_edit):
            if (
                self.pages.prior
                or self.edited_files
                or re.fullmatch(
                    r"(?:continue|resume|go on|keep going|thanks|thank you|(?:is|did|does|was|are|can|have)\b[^.!?\n]{0,100}"
                    r"\b(?:it|that|this|the page|the layout|the site|everything|the controls|tests?|checks?)\b[^.!?\n]{0,60})[.?! ]*",
                    self.user_prompt.strip(),
                    re.I,
                )
            ):
                return "The previous turn was cancelled. Its result has not been verified."
        return ""

    def reply_gap(self) -> str:
        """Prior checks qualify follow-ups without scheduling another tool call."""
        gap = self.verification_gap()
        if gap or not self.pages.prior:
            return gap
        prompt = self.user_prompt.replace("\\", "/")
        named = [key for key in self.pages.prior if key.casefold() in prompt.casefold()]
        if named or re.fullmatch(
            r"(?:continue|resume|go on|keep going|thanks|(?:is|did|does|was|are|can|have)\b[^.!?\n]{0,100}"
            r"\b(?:it|that|this|the page|the layout|the site|everything|the controls)\b[^.!?\n]{0,60})[.?! ]*",
            self.user_prompt.strip(), re.I,
        ):
            return "Outstanding browser checks for " + page_labels(named or self.pages.prior) + "."
        return ""

    def checked_reply(self, reply: str, *, complete: bool = True) -> str:
        """Keep useful handoff details, but never endorse a missing or failed check."""
        gap = self.reply_gap()
        if not gap:
            if self.reply_constraint and complete:
                reply, self.reply_status = self.reply_constraint.check(reply)
            if not self.pages.findings or self.reply_status in ("valid", "normalized"):
                return reply
        claim = re.compile(
            r"\b(?:verified|successfully|(?:tests?|checks?) (?:all )?pass(?:ed)?|(?:all|everything) (?:works|fixed|passed)|"
            r"(?:now |is |are |should (?:now )?be )(?:working|running|fixed|perfect|fully visible)|"
            r"no (?:clipping|overflow|issues)|all clear|fully responsive)\b|^(?:fixed|done|perfect)[.! ]*$", re.I)
        negative = re.compile(r"\b(?:not|never|\w+n['’]t|cannot|unverified|failed|pending|unable)\b", re.I)
        layout = re.compile(
            r"\b(?:no (?:clipping|overflow|issues)|perfect|fully (?:visible|responsive)|"
            r"(?:layout|controls?|page) (?:is|are) fixed|all (?:fixed|clear)|everything works)\b", re.I)
        pattern = claim if gap else layout
        kept = []
        removed = False
        code = False
        for line in reply.splitlines():
            if line.lstrip().startswith(("```", "~~~")):
                code = not code
            elif not code and pattern.search(line.strip()):
                parts = []
                segments = re.split(r"(?<=[.!?;])\s+|,\s+|(?<=\S)\s+(?=but\s+)", line, flags=re.I)
                for part in segments:
                    if negative.search(part) or not pattern.search(part.strip()):
                        parts.append(part)
                    elif not gap and any(
                        obs["target"] and obs["target"] in part and obs["clean"] and not obs["issue_count"]
                        for obs in self.browser_observations
                    ) and not any(key in part for key in self.pages.findings):
                        parts.append(part)
                    else:
                        removed = True
                if not parts:
                    continue
                line = " ".join(parts) if len(parts) < len(segments) else line
            kept.append(line)
        if not removed:
            return reply
        gap = gap or self.pages.summary()
        return ("\n".join(kept).strip() + "\n\nVerification pending. " + gap).strip()

    def _browser_result(self, args: dict[str, Any], data: dict[str, Any]) -> Optional[str]:
        target = str(args.get("target") or data.get("target") or data.get("url") or "")
        key = page_key(target, self.cwd) if target else ""
        errors = data.get("console_errors") or []
        failed = data.get("failed_requests") or []
        issues = data["issues"] if isinstance(data.get("issues"), list) else []
        count, failure = self.pages.inspect(key, data)
        clean = not failure
        first = failure or (str(issues[0]) if issues else "")
        mobile = data.get("mobile") or {}
        edges = mobile.get("edge_cramped") or []
        overflow = max((max(0, -x["left"], -x["rightGap"]) for x in edges
                        if isinstance(x, dict) and all(isinstance(x.get(k), (float, int)) for k in ("left", "rightGap"))), default=0)
        frontend = all(Path(p).suffix.lower() in {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}
                       for p in self.edited_code_files)
        covered = (
            (frontend or self._code_verified_after_last_code_edit or self.behavioral_verified_after_last_edit)
            and not (self.pages.pending or self.pages.failures)
        )
        self.browser_verified_after_last_edit = covered and not self.pages.findings
        self.verified_after_last_edit = covered and not self._failed_checks
        self.browser_observations.append({
            "kind": "browser_inspection", "target": target, "console_errors": len(errors),
            "failed_requests": len(failed), "clean": clean, "issue_count": count,
            "screenshots": len(data.get("screenshots") or []), "revision": self._revision,
        })
        # Geometry, runtime failures and remaining findings matter. Ignore screenshot
        # names, loopback ports assigned by the inspector, clocks and HUD counters.
        score = (max(len(errors) + len(failed), int(not clean)), count, int(overflow // 16))
        cause = first.split(" at ", 1)[0][:120] if errors else ""
        if clean and overflow:
            first = f"mobile content outside the viewport by {overflow}px"
        self._observe("browser " + key, score, first, cause)
        signature = (key, score, re.sub(r"127\.0\.0\.1:\d+", "localhost", first))
        repeats = self._browser_repeats.get(signature, 0) + 1
        self._browser_repeats[signature] = repeats
        if clean and re.search(r"\b(?:not readable|access (?:to .*? was |was )?denied|can(?:not|'?t) (?:still )?open|file permissions)\b", self.user_prompt, re.I):
            self.goal_note = "[goal: Check access to the original file. An HTTP preview does not establish file permissions. Leave unrelated layout suggestions alone.]"
        if self._progress_note:
            return self._progress_note
        if repeats > 1:
            return f"[loop_guard: Same browser outcome {repeats} times without an edit. Use the result already available.]"
        return None

    def retrying_check(self, cmd: str) -> bool:
        return check_key(cmd) in self._failed_checks

    def strategy_summary_line(self) -> str:
        """One bounded factual line derived from active stagnation plateaus for compaction snapshots."""
        active = [o.summary for o in self._strategy_outcomes.values() if o.summary]
        if not active:
            return ""
        return " | ".join(active[:2])[:260]

    def _clear_strategy_key(self, skey: str) -> None:
        self._strategy_outcomes.pop(skey, None)
        if self._strategy_note_key == skey:
            self.strategy_note = ""
            self._strategy_note_key = ""

    def _clear_strategy_for_check(self, check: str) -> None:
        prefix = f"cmd:{check}"
        to_drop = [
            k for k, o in self._strategy_outcomes.items()
            if k == prefix or k.startswith(prefix + ":") or o.last_cmd == check
        ]
        for k in to_drop:
            self._clear_strategy_key(k)

    def _observe_strategy(
        self,
        check: str,
        rc: int,
        fc: int,
        measurement: Optional[dict[str, Any]],
    ) -> None:
        """Track comparable evaluation stagnation across real code revisions without ever triggering hard-stop."""
        if isinstance(measurement, dict) and measurement.get("kind"):
            kind = str(measurement.get("kind"))
            metric = str(measurement.get("metric") or kind)
            pop = str(measurement.get("population") or "")
            reliable = bool(measurement.get("reliable_population")) and bool(pop)
            # Only share cross-script advisory history when reliable case identities match; otherwise scope to check.
            skey = f"{kind}:{metric}:{pop}" if reliable else f"cmd:{check}:{kind}:{metric}"
            try:
                if kind in ("comparison", "ratio"):
                    failed = int(measurement.get("failed", 0))
                    passed = int(measurement.get("passed", 0))
                    total = max(int(measurement.get("total", failed + passed)), failed + passed)
                    if failed < 0 or passed < 0 or total > 10**9:
                        return
                    if failed == 0 and rc == 0:
                        self._clear_strategy_key(skey)
                        self._clear_strategy_for_check(check)
                        return
                    # Compare normalized fail rate for ratios (handles changing denominators like 1/3 -> 2/4 -> 4/6)
                    if kind == "ratio" and total > 0:
                        score: tuple[float, ...] = (round(failed / total, 4), float(-passed))
                    else:
                        score = (float(failed), float(-passed))
                    label = f"{failed}/{total} fail" if total else f"{failed} fail"
                elif kind == "metric":
                    val = float(measurement.get("value", 0.0))
                    if not (0.0 <= val <= 100.0):
                        return
                    if val >= 99.99 and rc == 0:
                        self._clear_strategy_key(skey)
                        self._clear_strategy_for_check(check)
                        return
                    score = (-round(val, 2),)
                    label = f"{metric}={val:.1f}%"
                else:
                    return
            except (TypeError, ValueError, OverflowError):
                return
        elif rc == 0 and fc == 0:
            self._clear_strategy_for_check(check)
            return
        elif fc > 0:
            skey = f"cmd:{check}"
            score = (float(fc),)
            label = f"{fc} failing tests"
        else:
            return

        cur_rev = self._code_revision
        prev = self._strategy_outcomes.get(skey)
        if prev is None or score < prev.best:
            self._strategy_outcomes[skey] = _StrategyOutcome(
                best=score,
                revision=cur_rev,
                stalled=0,
                advisories=0,
                history=[label],
                summary="",
                last_cmd=check,
            )
            if self._strategy_note_key == skey:
                self.strategy_note = ""
                self._strategy_note_key = ""
            return
        if prev.revision == cur_rev:
            return
        prev.revision = cur_rev
        prev.last_cmd = check
        prev.stalled += 1
        prev.history = (prev.history + [label])[-4:]
        trend = " -> ".join(prev.history)
        # Emit first checkpoint at 2 stalled code revisions (before hard-stop at 3 on exit-1 commands)
        # and escalation at 4 stalled code revisions.
        if prev.stalled == 2 and prev.advisories == 0:
            prev.advisories = 1
            self.strategy_note = (
                f"[strategy_checkpoint: 2 code revisions produced no measurable improvement ({trend}). "
                "Before another patch, identify which assumption is contradicted by the evidence, test the smallest "
                "counterexample, and compare or switch to a structurally different approach if that assumption fails. "
                "Preserve your best verified result.]"
            )
            self._strategy_note_key = skey
            prev.summary = (
                f"Active evaluation plateau ({trend}): 2 code revisions without improvement; pivot advisory already issued."
            )
        elif prev.stalled == 4 and prev.advisories == 1:
            prev.advisories = 2
            self.strategy_note = (
                f"[strategy_checkpoint: 4 code revisions without measurable improvement ({trend}). "
                "Incremental patching has plateaued — step back to first principles, challenge the core design, "
                "and verify a structurally different approach on the smallest failing case.]"
            )
            self._strategy_note_key = skey
            prev.summary = (
                f"Active evaluation plateau ({trend}): 4 code revisions without improvement; escalation advisory already issued."
            )

    def _record_command(
        self, cmd: str, rc: int, tail: str, *, current: bool = True, checks: Optional[dict[str, Any]] = None,
        kind: str = "shell", raw_output: Optional[str] = None,
        cause_override: str = "", label_override: str = "",
        measurement: Optional[dict[str, Any]] = None,
    ) -> None:
        self.terminal_runs.append({"kind": kind, "command": cmd[:120], "exit_code": rc, "tail": tail})
        self.last_failed_cmd = f"`{cmd[:60]}` (exit={rc})" if rc else ""
        if not current:
            return
        if checks is None:
            checks = classify_command(cmd)
        verification = checks.get("verification") is True
        matched = set(checks.get("deliverables", [])).intersection(self.prompt_cmd_deliverables)
        if rc:
            self.completed_cmd_deliverables.difference_update(matched)
        else:
            self.completed_cmd_deliverables.update(matched)
        inspect_cmd = _is_inspection_command(cmd)
        meas: Optional[dict[str, Any]] = None
        if not inspect_cmd:
            meas = measurement if isinstance(measurement, dict) else parse_verification_measurement(
                raw_output if raw_output is not None else tail
            )
        meas_comp_failed = (
            isinstance(meas, dict)
            and meas.get("kind") == "comparison"
            and int(meas.get("failed", 0) or 0) > 0
        )
        meas_ratio_failed = (
            isinstance(meas, dict)
            and meas.get("kind") == "ratio"
            and int(meas.get("failed", 0) or 0) > 0
        )
        if verification:
            check = check_key(cmd)
            if self.rejected_trials:
                self.rejected_trials.clear()
            self._outcomes.pop("trial " + check, None)
            # Authoritative _failed_checks tracks ONLY real non-zero exits (or reported_test_failure via eff_rc).
            # Exit-0 inferred measurements stay strictly advisory so renamed scripts and passing test suites
            # never poison _failed_checks or falsely arm repair_trial.
            if rc:
                self._failed_checks.add(check)
            else:
                self._failed_checks.discard(check)
            fc = extract_failed_test_count(tail) if rc else 0
            if rc:
                if cause_override:
                    cause, cause_label = cause_override, label_override
                else:
                    cause, cause_label = extract_command_cause(raw_output if raw_output is not None else tail)
            else:
                cause, cause_label = "", ""
            # 2-tuple hard-stop score: (0, 0) pass < (0, n) counted failure < (1, 0) uncounted crash,
            # with explicit `unit` tagging so incompatible scales (raw count vs ratio basis points) never cross-compare.
            obs_unit = ""
            if not rc:
                obs_score: tuple[int, ...] = (0, 0)
                detail = "exit code 0"
            elif meas_ratio_failed and int(meas.get("total", 0) or 0) > 0:  # type: ignore[union-attr]
                m_fail = int(meas["failed"])  # type: ignore[index]
                m_tot = int(meas["total"])  # type: ignore[index]
                obs_score = (0, max(1, int(round((m_fail / m_tot) * 10000))))
                obs_unit = "ratio"
                detail = f"{m_fail}/{m_tot} failing cases"
            elif fc > 0:
                obs_score = (0, fc)
                obs_unit = "count"
                detail = f"{fc} failing tests"
            elif meas_comp_failed:
                m_fail = int(meas["failed"])  # type: ignore[index]
                obs_score = (0, m_fail)
                obs_unit = "comp"
                detail = f"{m_fail} failing comparisons"
            elif isinstance(meas, dict) and meas.get("kind") == "metric":
                m_val = float(meas.get("value", 0.0))
                obs_score = (0, max(1, int(round((100.0 - m_val) * 100))))
                obs_unit = "metric"
                detail = f"exit code {rc}"
            else:
                obs_score = (1, 0)
                detail = f"{cause_label} (exit code {rc})" if cause_label else f"exit code {rc}"
            self._observe("command " + check, obs_score, detail, cause, max_causes=8, unit=obs_unit)
            self._observe_strategy(check, rc, fc, meas)
            is_test_suite = _is_pure_test_suite_command(cmd)
            # Passing test suites (rc==0) are authoritative; only non-test-suite exit-0 commands with
            # explicit expected-vs-actual comparison or partial ratio failures withhold verification credit.
            clean_pass = rc == 0 and (is_test_suite or not (meas_comp_failed or meas_ratio_failed))
            self.verified_after_last_edit = clean_pass and not (self.pages.pending or self.pages.failures or self._failed_checks)
            if clean_pass and not self._failed_checks:
                self._code_verified_after_last_code_edit = True
            if is_test_suite:
                self.test_suite_verified_after_last_edit = rc == 0
                if rc == 0:
                    self.behavioral_verified_after_last_edit = True
            elif clean_pass and not _is_trivial_smoke_command(cmd):
                self.behavioral_verified_after_last_edit = True
        elif not _is_trivial_smoke_command(cmd) and not inspect_cmd:
            # Custom runtime binaries / test harnesses (e.g. `./run_check`, `make test`) observed on ANY exit status
            # including clean passes without structured metrics (so stale plateaus clear).
            if isinstance(meas, dict) or rc == 0:
                self._observe_strategy(check_key(cmd), rc, 0, meas)
            if rc == 0 and not (meas_comp_failed or meas_ratio_failed) and any(
                tok in cmd.lower() for tok in ("assert", "test", "verify", "check", "bench", "pytest", "unittest")
            ):
                self.behavioral_verified_after_last_edit = True
        if rc == 0:
            self._record_boundary_evidence(cmd)

    def _record_boundary_evidence(self, cmd: str) -> None:
        """Mark prompt-declared host boundaries verified only when the real principal/protocol/port was exercised."""
        low = (cmd or "").lower()
        for principal in self.prompt_boundary_principals:
            p_re = re.escape(principal.lower())
            if re.search(
                rf"(?:\b(?:id|useradd|adduser|usermod|passwd|chown|su)\b[^\n]*\b{p_re}\b"
                rf"|\bsudo\s+-u\s+{p_re}\b"
                rf"|\bgetent\s+passwd\s+{p_re}\b"
                rf"|/home/{p_re}\b"
                rf"|\b{p_re}@(?:localhost|127\.0\.0\.1)\b)",
                low,
            ):
                self.verified_boundary_principals.add(principal)
        if "ssh" in self.prompt_boundary_protocols:
            if re.search(
                r"(?:\bsshd\b|\bopenssh-server\b|\bservice\s+ssh\b|\bsystemctl\s+(?:start|restart|status)\s+ssh"
                r"|\bssh\b[^\n]*\b(?:localhost|127\.0\.0\.1)\b"
                r"|@(?:localhost|127\.0\.0\.1):)",
                low,
            ):
                self.verified_boundary_protocols.add("ssh")
        if "https" in self.prompt_boundary_protocols:
            if re.search(r"https://(?:localhost|127\.0\.0\.1)", low):
                self.verified_boundary_protocols.add("https")
        for port in self.prompt_boundary_ports:
            if re.search(rf"(?:curl|wget|nc|ss|netstat|lsof|http|urllib|requests)[^\n]*:{re.escape(port)}\b", low):
                self.verified_boundary_ports.add(port)

    def record_tool_result(self, tool_name: str, args: dict[str, Any], result_str: str) -> Optional[str]:
        """Update evidence state and return an optional semantic loop-breaker warning."""
        if tool_name:
            self.tool_calls_run.add(tool_name)
        self.last_write_paths.clear()
        self._progress_note = ""
        self.strategy_note = ""
        self._strategy_note_key = ""
        self.goal_note = ""
        data = decode_tool_receipt(result_str)
        if tool_name in _EVIDENCE_TOOL_NAMES:
            self.evidence_kinds.update(_receipt_kinds(tool_name, args, data))

        if tool_name == "patch" and data.get("status") == "rejected" and data.get("candidate"):
            # Count attempts without attributing an edit or check to the live workspace.
            self._observe("trial " + str(data.get("check")), (1,), str(data.get("error")), trial=True)

        touched_edits = edited_paths(tool_name, args, data)
        touched = list(touched_edits)
        # Restoring bytes also invalidates a verification run against the previous state.
        restores = data.get("savepoint_rollbacks")
        if tool_name in ("patch", "write_file", "code_mode") and isinstance(restores, list):
            touched.extend(p for p in restores if isinstance(p, str) and p)
        if touched:
            self._revision += 1
            self._browser_repeats.clear()
            self.browser_verified_after_last_edit = False
            touched_scratch: list[str] = []
            touched_real_code = False
            edited_real_impl = any(
                not _is_scratch_probe_path(_rel_display(raw, self.cwd))
                and invalidates_verification(_rel_display(raw, self.cwd))
                for raw in touched_edits
            )
            if edited_real_impl:
                self._code_revision += 1
            for raw in touched:
                rel = _rel_display(raw, self.cwd)
                if rel in self.last_write_paths:
                    continue
                self.last_write_paths.append(rel)
                if Path(rel).suffix.lower() in _FRONTEND_ASSET_EXTS:
                    self.verified_after_last_edit = False
                    self.behavioral_verified_after_last_edit = False
                    self.test_suite_verified_after_last_edit = False
                    if Path(rel).suffix.lower() in (".html", ".htm"):
                        self.pages.edit(page_key(raw, self.cwd))
                if _is_scratch_probe_path(rel):
                    touched_scratch.append(rel)
                elif _is_code_path(rel):
                    touched_real_code = True
                if rel not in self.edited_files:
                    self.edited_files.append(rel)
                if _is_test_path(rel):
                    if tool_name == "write_file" and data.get("created") is True:
                        self.created_test_files.add(rel)
                    elif rel not in self.created_test_files and rel not in self.modified_test_files:
                        self.modified_test_files.append(rel)
                elif _is_code_path(rel):
                    if rel not in self.edited_code_files:
                        self.edited_code_files.append(rel)
                    self.verified_after_last_edit = False
                    self._code_verified_after_last_code_edit = False
                    self.test_suite_verified_after_last_edit = False
                    self.behavioral_verified_after_last_edit = False
                    self.completed_cmd_deliverables.clear()

            if isinstance(data.get("write_receipt"), dict):
                self.write_receipts.append({
                    "kind": "write_receipt",
                    "path": _rel_display(str(data.get("path") or ""), self.cwd),
                    **data["write_receipt"],
                })

                diags = data.get("diagnostics")
                if isinstance(diags, list) and diags:
                    self.unresolved_diagnostics[rel] = [str(d) for d in diags[:5]]
                elif isinstance(diags, dict) and diags:
                    for k, v in diags.items():
                        self.unresolved_diagnostics[_rel_display(str(k), self.cwd)] = [str(x) for x in (v or [])[:5]]
                else:
                    self.unresolved_diagnostics.pop(rel, None)

            if touched_real_code and not touched_scratch:
                self._scratch_write_streak = 0
                self._sdk_probe_streak = 0
            elif touched_scratch:
                self._scratch_write_streak += 1
                hot_file = ""
                hot_count = 0
                for sp in touched_scratch:
                    c = self._scratch_rewrite_counts.get(sp, 0) + 1
                    self._scratch_rewrite_counts[sp] = c
                    if c > hot_count:
                        hot_count = c
                        hot_file = sp
                if hot_count >= 3:
                    self._scratch_rewrite_counts[hot_file] = 0
                    self._scratch_write_streak = 0
                    return (
                        f"[loop_guard: scratch-script thrashing — rewrote `{hot_file}` {hot_count}x without fixing the target source. "
                        "Pause probe-script edits; read the first compiler/runtime error line, check exact character-by-character "
                        "spelling of failing identifiers and working directory (CWD) in your real code, or use `code_mode` in RAM.]"
                    )
                if self._scratch_write_streak >= 4:
                    n = self._scratch_write_streak
                    self._scratch_write_streak = 0
                    return (
                        f"[loop_guard: scratch-script thrashing — wrote {n} throwaway probe/test scripts without fixing the target source. "
                        "Pause creating `.bat`/`.ps1`/repro files and check your actual source file: "
                        "(1) exact character-by-character spelling of the failing symbol/field (watch for missing underscores), "
                        "(2) working directory (CWD) & arguments, (3) first error line. Use `code_mode` in RAM for quick diffs.]"
                    )

        # Ingest command runs executed inside code_mode (dw.sh) + track consecutive code_mode error streaks
        if tool_name == "code_mode":
            runs = data.get("commands_run") or []
            mixed = any(invalidates_verification(str(p)) for p in data.get("files_modified") or [])
            cutoff = command_cutoff(data, len(runs), mixed=mixed)
            for idx, r in enumerate(runs):
                if not isinstance(r, dict) or "exit_code" not in r:
                    continue
                rc = int(r["exit_code"])
                cmd = str(r.get("command") or "").strip()
                out_tail = str(r.get("tail") or "")[-400:]
                failed_in_out = rc == 0 and (r.get("reported_test_failure") or output_shows_test_failure(out_tail))
                eff_rc = 1 if failed_in_out else rc
                checks = r.get("command_checks")
                if not isinstance(checks, dict):
                    checks = None
                complete = len(cmd) < 120 or checks is not None
                self._record_command(
                    cmd, eff_rc, out_tail, current=idx >= cutoff and complete, checks=checks,
                    cause_override=str(r.get("failure_cause") or ""),
                    label_override=str(r.get("failure_label") or ""),
                    measurement=r.get("verification_measurement") if isinstance(r.get("verification_measurement"), dict) else None,
                )
            if data.get("ok") is False or data.get("error"):
                self._code_mode_err_streak += 1
                if self._code_mode_err_streak >= 4:
                    n = self._code_mode_err_streak
                    self._code_mode_err_streak = 0
                    return (
                        f"[loop_guard: code_mode failed {n}x in a row — pause tweaking broken Python snippets; "
                        "inspect the exact exception/line, check `dw.vars()`, or use an installed library instead of hand-parsing.]"
                    )
            else:
                self._code_mode_err_streak = 0

        elif tool_name == "speculate" and data.get("status") == "passed" and data.get("promoted"):
            for rel in data.get("promoted_files") or []:
                rel_s = str(rel)
                if rel_s not in self.edited_files:
                    self.edited_files.append(rel_s)
                if _is_code_path(rel_s) and not _is_test_path(rel_s) and rel_s not in self.edited_code_files:
                    self.edited_code_files.append(rel_s)
                self.unresolved_diagnostics.pop(rel_s, None)
            verify_cmd = str(args.get("verify_command") or "").strip()
            self.verified_after_last_edit = True
            self.behavioral_verified_after_last_edit = True
            self.test_suite_verified_after_last_edit = bool(_TEST_SUITE_CMD_RE.search(verify_cmd))
            self.last_failed_cmd = ""
            if verify_cmd:
                self.terminal_runs.append({
                    "kind": "speculate_verify",
                    "command": verify_cmd[:120],
                    "exit_code": 0,
                    "tail": str(data.get("verify_tail") or "")[-300:],
                })
        elif tool_name == "web_inspect":
            return self._browser_result(args, data)

        elif tool_name == "terminal":
            cmd = str(args.get("command") or "").strip()
            stall_note: Optional[str] = None
            if "exit_code" in data:
                rc = int(data["exit_code"])
                raw_out = str(data.get("output") or data.get("tail") or "")
                out_tail = "\n".join(raw_out.splitlines()[-6:])[-400:]
                failed_in_out = rc == 0 and (data.get("reported_test_failure") or output_shows_test_failure(raw_out))
                eff_rc = 1 if failed_in_out else rc
                self._record_command(
                    cmd, eff_rc, out_tail,
                    kind="speculate_verify" if data.get("isolated") else "shell",
                    raw_output=raw_out[-1600:],
                    measurement=data.get("verification_measurement") if isinstance(data.get("verification_measurement"), dict) else None,
                )
                if _TEST_SUITE_CMD_RE.search(cmd):
                    history = self._test_fail_history.setdefault(cmd, [])
                    if eff_rc == 0:
                        history.clear()
                    else:
                        fc = extract_failed_test_count(raw_out)
                        if fc > 0:
                            history.append(fc)
                            if (
                                len(history) >= 3
                                and history[-1] >= history[-2] >= history[-3]
                            ):
                                hist_s = " -> ".join(str(x) for x in history[-3:])
                                # Keep only latest count so it doesn't spam every turn unless stalled again
                                history[:] = history[-1:]
                                stall_note = (
                                    f"[loop_guard: test-convergence stall ({hist_s} failing tests across 3 consecutive runs) — "
                                    "pause micro-tweaking the same approach; re-read the exact failing assertion & root contract "
                                    "and switch to a genuinely different design/fix.]"
                                )
            if stall_note:
                return stall_note
            if _SYS_HEADER_PROBE_RE.search(cmd):
                self._sdk_probe_streak += 1
                if self._sdk_probe_streak >= 5:
                    n = self._sdk_probe_streak
                    self._sdk_probe_streak = 0
                    return (
                        f"[loop_guard: spent {n} commands inspecting system/SDK headers without editing your source — "
                        "recheck your own code first (typo, missing underscore, struct field, or include/flag) "
                        "character-by-character against the first compiler error.]"
                    )

        if self._progress_note:
            return self._progress_note
        # Background wait/status heartbeats legitimately return identical `still_running` receipts.
        if tool_name == "process_manage" and str(args.get("action") or "").strip().lower() in ("wait", "status", "list", "output"):
            return None

        # Semantic repetition circuit breaker (catches BOTH failing loops AND exit=0 identical loops!)
        exit_code = data.get("exit_code")
        is_fail = bool(data.get("error")) or (tool_name == "terminal" and int(exit_code or 0) != 0)
        raw_err = str(data.get("error") or "")
        # Use tail of error (actual exception line, not boilerplate Traceback header) and FULL args before hashing!
        raw_out = str(data.get("output") or result_str)
        sig_payload = (
            raw_err[-240:]
            if raw_err
            else (raw_out[:240] + "|" + raw_out[-240:] if len(raw_out) > 240 else raw_out)
        )
        args_json = json.dumps(args, sort_keys=True, default=str)
        key_src = f"{tool_name}|{args_json}|{sig_payload}"
        sig = hashlib.sha256(key_src.encode("utf-8", errors="ignore")).hexdigest()[:16]

        # Canonical cycle key preserves exact command arguments (never mutating user query timestamps!)
        # while normalizing volatile output fields (bg_<id>, HH:MM:SS) and hashing BOTH head+tail + exit_code.
        norm_cycle_out = raw_err[-480:] if raw_err else (raw_out[:240] + "|" + raw_out[-240:])
        norm_cycle_out = re.sub(r"\bbg_[0-9a-f]{6,12}\b", "bg_<id>", norm_cycle_out)
        norm_cycle_out = re.sub(r"\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b", "<ts>", norm_cycle_out)
        cycle_src = f"{tool_name}|{args_json}|{exit_code}|{int(is_fail)}|{norm_cycle_out}"
        cycle_sig = hashlib.sha256(cycle_src.encode("utf-8", errors="ignore")).hexdigest()[:16]
        self._recent_call_keys.append((cycle_sig, self._revision))
        if len(self._recent_call_keys) > 16:
            del self._recent_call_keys[:-16]

        if is_fail:
            count = self._failure_counts.get(sig, 0) + 1
            self._failure_counts[sig] = count
            if count >= 2:
                return (
                    f"[loop_guard: identical {tool_name} failure repeated {count}x — avoid repeating the same call; "
                    "diagnose the root cause, re-read the failing region, or switch approach.]"
                )
        else:
            count = self._call_counts.get(sig, 0) + 1
            self._call_counts[sig] = count
            if count >= 2:
                return (
                    f"[loop_guard: identical {tool_name} call repeated {count}x with the exact same output — "
                    "pause repeating this command, examine why the output looks this way, and switch strategy.]"
                )
            # Near-duplicate output detector: catches minor command mutations (e.g. range(6)->range(8))
            # that keep producing the exact same output prefix without making progress.
            # Skip test-suite commands (they use the dedicated test-convergence stall detector above).
            norm_out = re.sub(r"\s+", " ", str(data.get("output") or "")).strip()
            cmd_str = str(args.get("command") or "")
            if tool_name == "terminal" and len(norm_out) >= 40 and not _TEST_SUITE_CMD_RE.search(cmd_str):
                # For long outputs (>240 chars), include both head+tail so changes past char 240 are
                # never misclassified as no-progress; for short probe dumps (<=240 chars), match the
                # 120-char prefix so minor command tweaks producing the same prefix still trigger.
                out_sample = (norm_out[:120] + "|" + norm_out[-120:]) if len(norm_out) > 240 else norm_out[:120]
                out_sig = hashlib.sha256(f"{tool_name}|{out_sample}".encode("utf-8", errors="ignore")).hexdigest()[:16]
                out_count = self._output_counts.get(out_sig, 0) + 1
                self._output_counts[out_sig] = out_count
                if out_count >= 3:
                    return (
                        f"[loop_guard: near-duplicate {tool_name} output repeated {out_count}x despite minor command edits — "
                        "pause tweaking the same snippet; examine what the raw bytes/output mean and try a different method.]"
                    )
        # 2-step alternating cycle detector (A -> B -> A -> B with zero workspace edits across all 4 steps)
        if len(self._recent_call_keys) >= 4:
            (k1, r1), (k2, _), (k3, _), (k4, r4) = self._recent_call_keys[-4:]
            if k4 == k2 and k3 == k1 and k4 != k3 and r4 == r1:
                return (
                    "[loop_guard: alternating 2-step tool cycle (A → B → A → B) repeated without edits or new output — "
                    "break out of this cycle immediately and try a genuinely different approach.]"
                )
        return None


def _fmt_duration(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    m, sec = divmod(s, 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h}h{m:02d}m{sec:02d}s"
    return f"{m}m{sec:02d}s"


def format_wall_clock_footer(
    *,
    elapsed_s: float,
    wall_budget_s: float,
    iteration: int,
    max_iterations: int,
) -> str:
    """KV-cache-safe 1-line elapsed-time clock appended to newest tool receipt only when a wall budget is active."""
    if wall_budget_s < 60.0 or not env_flag("DARKWING_WALL_CLOCK", default=True):
        return ""
    pct = min(100, int(round((max(0.0, elapsed_s) / wall_budget_s) * 100.0)))
    rem = max(0.0, wall_budget_s - elapsed_s)
    iter_s = f"iter {iteration}/{max_iterations}" if max_iterations > 0 else f"iter {iteration}"
    return f"\n[clock: {_fmt_duration(elapsed_s)} / {_fmt_duration(wall_budget_s)} ({pct}% used, {_fmt_duration(rem)} left) | {iter_s}]"


def format_live_hud_footer(
    *,
    prompt_tokens: int,
    context_length: int,
    cached_tokens: int,
    iteration: int,
    max_iterations: int,
    tracker: TurnEvidenceTracker,
    model: Optional[str] = None,
) -> str:
    """Compact 1-line live self-telemetry & workspace HUD (KV-safe: appended only to latest tool msg)."""
    if not live_hud_enabled(model=model):
        return ""
    ctx_k = prompt_tokens / 1000.0
    max_k = max(1, context_length) / 1000.0
    pct = int(round((prompt_tokens / max(1, context_length)) * 100.0))
    parts = [f"ctx={ctx_k:.1f}k/{max_k:.0f}k ({pct}%)"]
    if prompt_tokens > 0 and cached_tokens > 0:
        kv_pct = int(round((cached_tokens / prompt_tokens) * 100.0))
        parts.append(f"kv={kv_pct}%")
    parts.append(f"iter={iteration}/{max_iterations}" if max_iterations > 0 else f"iter={iteration}")
    parts.append(f"compacted={max(0, int(tracker.session_compactions))}")
    if tracker.edited_files:
        shown = ",".join(tracker.edited_files[-4:])
        parts.append(f"edited={shown}")
    if tracker.unresolved_diagnostics:
        parts.append(f"diags={len(tracker.unresolved_diagnostics)} file(s)")
    elif tracker.edited_files and not tracker.verified_after_last_edit:
        parts.append("unverified_edits")
    if tracker.last_failed_cmd:
        parts.append(f"last_fail={tracker.last_failed_cmd}")
    return "\n[hud: " + " | ".join(parts) + "]"


def check_pre_finish_gate(tracker: TurnEvidenceTracker) -> Optional[str]:
    """Return a one-time verification nudge if the agent tries to finish with unverified/broken edits or host boundaries."""
    if not prefinish_gate_enabled() or tracker.gate_fired:
        return None
    has_boundary_contracts = bool(
        tracker.prompt_boundary_principals or tracker.prompt_boundary_protocols or tracker.prompt_boundary_ports
    )
    if not tracker.edited_files and not (has_boundary_contracts and tracker.terminal_runs):
        return None

    reasons: list[str] = []

    if tracker.pages.pending or tracker.pages.failures:
        reasons.append(tracker.verification_gap() + " Verify the requested behavior with web_inspect on that file, or report what remains unverified. Leave optional polish alone.")
    elif tracker._failed_checks:
        reasons.append(tracker.verification_gap() + " Recheck the failing command or report the failure.")

    if tracker.unresolved_diagnostics:
        files_s = ", ".join(tracker.unresolved_diagnostics.keys())
        reasons.append(f"Unresolved static diagnostics remain in: {files_s}. Fix them before finishing.")

    if tracker.edited_code_files:
        related_tests = find_tests_for_modified_files(tracker.cwd, tracker.edited_code_files)
        has_tests_dir = (Path(tracker.cwd) / "tests").is_dir() or bool(related_tests)
        if has_tests_dir and not tracker.verified_after_last_edit:
            if related_tests:
                reasons.append(
                    f"You edited {', '.join(tracker.edited_code_files)} after your last test run. "
                    f"Run verification (e.g. `pytest -q {' '.join(related_tests[:3])}`) before claiming done."
                )
            else:
                reasons.append(
                    f"You edited {', '.join(tracker.edited_code_files)} after your last test run. "
                    "Run the relevant verification command (`pytest -q`) before claiming done."
                )
        elif (
            not has_tests_dir
            and not tracker.behavioral_verified_after_last_edit
            and not tracker.browser_verified_after_last_edit
        ):
            reasons.append(
                f"You edited {', '.join(tracker.edited_code_files)} in a workspace with no visible test suite "
                "and have not run a behavioral verification probe after your latest edit (syntax/import smoke checks "
                "do not prove correctness). Run a targeted multi-assertion runtime test exercising the exact "
                "requirements AND boundary/overload cases (e.g. N > limit, empty inputs, interrupts/cancellations, exact config flags) before finishing."
            )

    if tracker.modified_test_files and not _TEST_INTENT_RE.search(tracker.user_prompt):
        reasons.append(
            f"Test-tamper check: you modified test file(s) {', '.join(tracker.modified_test_files)} "
            "even though the request did not ask to edit tests. Confirm those test edits were strictly required or revert them."
        )

    # Exp M: Missing explicit prompt deliverable check (files & build/test commands)
    if env_flag("DARKWING_SPEC_FIRST", default=True):
        missing_files = missing_prompt_deliverables(tracker)
        missing_cmds = [
            c for c in tracker.prompt_cmd_deliverables
            if c not in tracker.completed_cmd_deliverables
        ]
        if missing_files:
            reasons.append(
                f"Explicit prompt file deliverable(s) still missing on disk: {', '.join(missing_files)}. Create them before finishing."
            )
        if missing_cmds:
            reasons.append(
                f"Explicit prompt verification/build command(s) not yet passed after your latest code edit: {', '.join(missing_cmds)}. Run them now."
            )

    # External Boundary Fidelity Check: catch transport/principal shortcuts (e.g. local-path/root checks skipping real OS user/daemon/port).
    missing_boundaries: list[str] = []
    for p in tracker.prompt_boundary_principals:
        if p not in tracker.verified_boundary_principals:
            missing_boundaries.append(f"OS user `{p}`")
    for proto in tracker.prompt_boundary_protocols:
        if proto not in tracker.verified_boundary_protocols:
            missing_boundaries.append(f"protocol `{proto}` daemon/localhost transport")
    for port in tracker.prompt_boundary_ports:
        if port not in tracker.verified_boundary_ports:
            missing_boundaries.append(f"listening port `:{port}`")
    if missing_boundaries and (tracker.edited_files or tracker.terminal_runs):
        reasons.append(
            f"Boundary fidelity check: the prompt's client workflow crosses external host boundaries not yet verified "
            f"end-to-end ({', '.join(missing_boundaries)}). Do not rely on local-path or root-only shortcuts: "
            "verify on this host that every required server-side prerequisite actually exists and is running "
            "(the exact named OS user account(s) & permissions — do not substitute a different username, "
            "required server daemon/listener such as sshd/web server, and an end-to-end localhost test over the real "
            "transport/port — even if the user said they will handle their own client login/keys). "
            "Keep any temporary verification keys/artifacts under `/tmp` and clean them up afterwards so `~/.ssh` and user home directories stay pristine."
        )

    if not reasons:
        return None

    tracker.gate_fired = True
    return "[Pre-Finish Verification Gate]\n" + "\n".join(f"- {r}" for r in reasons)


_EVIDENCE_TOOL_NAMES = frozenset({
    "terminal",
    "search_files",
    "read_file",
    "code_mode",
    "read_archive",
    "web_fetch",
    "web_search",
    "web_inspect",
    "view_image",
    "forensic_audit",
    "process_manage",
})


def _receipt_kinds(name: str, args: dict[str, Any], data: dict[str, Any]) -> set[str]:
    """What was inspected, not whether a claim about the result is true."""
    if not data or data.get("errors") or data.get("blocked"):
        return set()
    # An executed command can truthfully be reported as run even if tests failed.
    if name == "terminal":
        if type(data.get("exit_code")) is not int or data.get("error"):
            return set()
        command = str(args.get("command") or data.get("command") or "")
        kinds = {"terminal"}
        for segment in _checked_shell_segments(command):
            exe = Path(segment[0].replace("\\", "/")).stem.lower()
            if exe in {"grep", "rg", "ripgrep", "select-string"}:
                kinds.add("grep")
            if exe in {"jest", "vitest", "ctest"} or segment[1:3] == ["-m", "unittest"]:
                kinds.add("test")
        checks = classify_command(command)["deliverables"]
        if "pytest" in checks:
            kinds.add("pytest")
        if any(label.endswith("test") for label in checks):
            kinds.add("test")
        return kinds
    if receipt_failed(data):
        return set()
    if name == "read_archive" and data.get("mode") == "transcript":
        if isinstance(data.get("matches"), list) or isinstance(data.get("turns"), list):
            return {"transcript"}
        return set()
    if name == "web_fetch":
        if not str(data.get("content") or "").strip():
            return set()
        kinds = {"web_fetch"}
        if re.match(r"^https?://(?:learn|msdn)\.microsoft\.com(?:/|$)", str(data.get("url")), re.I):
            kinds.add("ms_learn")
        return kinds
    if name == "web_search":
        if not isinstance(data.get("results"), list):
            return set()
        return {"web_search", "ms_search"} if "ms_learn" in (data.get("sources") or []) else {"web_search"}
    if name == "read_file" and "files" in data:
        files = data.get("files")
        if not isinstance(files, list) or not any(
            isinstance(f, dict) and "content" in f and not receipt_failed(f) for f in files
        ):
            return set()
    if name == "code_mode":
        kinds = {name}
        if data.get("files_read"):
            kinds.add("read_file")
        runs = data.get("commands_run")
        for run in runs if isinstance(runs, list) else []:
            if isinstance(run, dict):
                kinds.update(_receipt_kinds("terminal", run, run))
        return kinds
    return {name}


def _claim_supported(claim: str, kinds: set[str]) -> bool:
    """Require a matching receipt class for common unambiguous action claims."""
    text = claim.lower()
    if re.match(r"(?:grep|rg|ripgrep)\b", text.lstrip(" #*\t")):
        return "grep" in kinds
    if re.search(r"\b(?:transcript|conversation|chat\s+history)\b", text):
        return "transcript" in kinds or ("grepped" in text and "grep" in kinds)
    if re.search(r"\b(?:microsoft\s+learn|msdn)\b", text):
        return "ms_learn" in kinds or ("searched" in text and "ms_search" in kinds)
    if re.search(r"\bweb_fetch\b", text):
        return "web_fetch" in kinds
    if re.search(r"\bweb_search\b", text):
        return "web_search" in kinds
    if re.search(r"\b(?:docs?|documentation)\b", text):
        sources = {"web_fetch", "read_file", "web_inspect"}
        if "searched" in text:
            sources.update({"search_files", "web_search", "grep"})
        return bool(kinds & sources)
    if "pytest" in text:
        return "pytest" in kinds
    if re.search(r"\btests?\b", text):
        return "test" in kinds
    if re.search(r"\b(?:grepped|grep|ripgrep|rg)\b", text):
        return bool(kinds & {"grep", "search_files"})
    if re.search(r"\b(?:command|shell|terminal|powershell|git|python|script)\b", text):
        return "terminal" in kinds or ("script" in text and "code_mode" in kinds)
    if re.search(r"\b(?:files?|repo|codebase|source)\b", text):
        return bool(kinds & {"read_file", "search_files", "code_mode", "terminal"})
    return bool(kinds)


_FENCED_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_BLOCKQUOTE_LINE_RE = re.compile(r"(?m)^\s*>.*$")
_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:did\s+not|didn['’]t|have\s+not|haven['’]t|never|cannot|can['’]t|"
    r"would(?:n['’]t)?|could(?:n['’]t)?|should(?:n['’]t)?|will|won['’]t|"
    r"let\s+me|going\s+to|without|before\s+i|if\s+i|instead\s+of|not\s+yet)\s+$",
    re.I,
)
_FABRICATED_EXEC_RE = re.compile(
    r"(?:"
    r"(?m:^[ \t]*(?:#{1,6}[ \t]+)?(?:\*\*)?(?:grep|rg|ripgrep)\s+"
    r"(?:results?|output|(?:of|across)\s+[^:\n]{1,80})\s*:)|"
    r"\bi(?:'ve|’ve|\s+have)?\s+(?:(?:just|actually)\s+)?(?:"
    r"grepped(?:\s+(?:the\s+)?(?:transcript|conversation|chat\s+history))?|"
    r"(?:ran|executed)\s+(?:a\s+|the\s+|an\s+)?(?:grep|rg|ripgrep|search|command|script|test|pytest|probe|check|query|shell|powershell|python|git)|"
    r"(?:searched|checked|inspected|queried|read|fetched)\s+(?:the\s+|your\s+|my\s+)?(?:logs?|transcript|conversation|chat\s+history|files?|codebase|source|repo|docs?|documentation|output|microsoft\s+learn|msdn)|"
    r"verified\s+(?:this\s+|it\s+)?(?:by\s+running|via\s+(?:grep|terminal|shell|code|probe|web_fetch|web_search|docs?)|with\s+(?:a\s+)?(?:grep|command|probe|test|script))"
    r")|"
    r"\bmy\s+(?:grep|ripgrep|search|command|probe|check|test\s+run)\s+(?:returned|showed|found|confirmed|matched|printed|output)\b"
    r")",
    re.I,
)
_FALSE_TRUNCATION_RE = re.compile(
    r"\b(?:"
    r"(?:my\s+|the\s+)?context\s+(?:was|got|has\s+been)\s+(?:truncated|compacted|cut\s+off|pruned|dropped)|"
    r"context\s+(?:truncation|compaction)\s+(?:occurred|happened|dropped|removed|cut|wiped|stripped)|"
    r"(?:lost|dropped|missing)\s+(?:that|those|earlier|previous)\s+(?:messages?|quotes?|turns?|lines?|context)\s+(?:due\s+to|from|to)\s+(?:context\s+)?(?:truncation|compaction)|"
    r"(?:was|got)\s+(?:truncated|compacted)\s+(?:out\s+of|from)\s+(?:my\s+|the\s+)?context"
    r")\b",
    re.I,
)
_ATTRIBUTION_RE = re.compile(
    r"\b(?P<speaker>you|your|I|my)\s+(?:"
    r"(?P<when>earlier|previously|first|originally|previous|original)\s+"
    r"(?:said|wrote|asked|stated|correction|message|reply|question|words)(?:\s+was)?"
    r"|(?:said|wrote|asked|stated)\s+(?P<after>earlier|previously|first|originally))"
    r"\s*[:,]?\s*[\"“](?P<quote>[^\"”\n]{3,500})[\"”]", re.I,
)


def _quote_issue(prose: str, prior_turns: tuple[dict[str, Any], ...], compactions: int) -> str:
    """Recognize explicit historical attributions. A retained occurrence does not prove authorship."""
    for match in _ATTRIBUTION_RE.finditer(prose):
        role = "user" if match["speaker"].lower() in {"you", "your"} else "assistant"
        phrase = match["quote"]
        first = (match["when"] or match["after"]).lower() in {"first", "originally", "original"}
        if first and (compactions or (prior_turns and prior_turns[0].get("turn", 1) > 1)):
            return "The retained history may be incomplete. Avoid claiming who used the phrase first."
        for entry in prior_turns:
            if phrase in entry.get("text", ""):
                if entry.get("role") == role:
                    break
                if first:
                    return "The earliest retained occurrence is from the other speaker. Check the original turn."
            if first and entry.get("clipped"):
                return "A prior message is clipped. Avoid attributing the first use of this phrase."
        else:
            return ("The attributed quotation is missing from that speaker's retained earlier turns. "
                    "Check the speaker or remove the quotation. An incomplete history cannot prove absence.")
    return ""


def check_fabricated_evidence_claim(
    reply_text: str, tracker: TurnEvidenceTracker, *,
    prior_turns: tuple[dict[str, Any], ...] = (),
) -> Optional[str]:
    """Default to one nudge. Strict callers recheck and own the retry limit."""
    if not prefinish_gate_enabled() or (tracker.evidence_claim_gate_fired and not tracker.strict_evidence):
        return None
    raw = (reply_text or "").strip()
    if not raw:
        return None

    prose = _BLOCKQUOTE_LINE_RE.sub("", _FENCED_BLOCK_RE.sub("", raw))
    if not prose.strip():
        return None

    reasons: list[str] = []

    # Avoid treating the content of a historical quotation as a new action claim.
    actions = _ATTRIBUTION_RE.sub("", prose) if tracker.strict_evidence else prose
    for m in _FABRICATED_EXEC_RE.finditer(actions):
        prefix = actions[max(0, m.start() - 40) : m.start()]
        if _NEGATION_PREFIX_RE.search(prefix) or _claim_supported(m.group(0), tracker.evidence_kinds):
            continue
        detail = ("no matching tool result was recorded"
                  if tracker.tool_calls_run & _EVIDENCE_TOOL_NAMES
                  else "ZERO inspection/search/command tools were executed")
        reasons.append(
            f"Your draft states {m.group(0)!r}, but {detail} in this turn. "
            "Check the relevant source if permitted, describe any failed attempt accurately, "
            "or retract the unsupported claim. Do not infer success from an unrelated tool."
        )
        break

    if tracker.strict_evidence:
        issue = _quote_issue(prose, prior_turns, tracker.session_compactions)
        if issue:
            reasons.append(issue)

    if int(tracker.session_compactions or 0) == 0:
        for tm in _FALSE_TRUNCATION_RE.finditer(actions):
            prefix = actions[max(0, tm.start() - 40) : tm.start()]
            if _NEGATION_PREFIX_RE.search(prefix) or re.search(r"\b(?:no|not|zero|without)\s+$", prefix, re.I):
                continue
            reasons.append(
                f"Your draft cites {tm.group(0)!r}, but Darkwing recorded `compacted=0`. "
                "This count tracks session compaction only. Use `read_archive(mode='transcript', query=...)` "
                "to check earlier wording, or retract the unsupported explanation."
            )
            break

    if not reasons:
        return None

    tracker.evidence_claim_gate_fired = True
    return "[Evidence Verification Gate]\n" + "\n".join(f"- {r}" for r in reasons)


def read_immutable_review_rubric(cwd: str) -> tuple[str, str]:
    """Read `REVIEW.md` / `VERIFY.md` from immutable git `HEAD` (prevents self-editing the grading rubric!).

    Returns ``(rubric_text, source_label)``.
    """
    root = Path(cwd).resolve()
    in_git = False
    try:
        chk = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=root, capture_output=True, text=True, timeout=5, check=False)
        in_git = chk.returncode == 0 and chk.stdout.strip() == "true"
    except Exception:
        in_git = False

    for fname in ("REVIEW.md", "VERIFY.md", ".darkwing/REVIEW.md"):
        if in_git:
            res = subprocess.run(["git", "show", f"HEAD:{fname}"], cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5, check=False)
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()[:4000], f"git HEAD:{fname}"
        else:
            p = root / fname
            if p.is_file():
                try:
                    return p.read_text(encoding="utf-8", errors="replace").strip()[:4000], f"file:{fname}"
                except OSError:
                    pass
    return "", "none"


def _truncate_diff_with_notice(text: str, max_chars: int) -> str:
    """Bound diff size while keeping both head and tail + an explicit truncation banner.

    Prevents fresh-context auditors from misreading a collector-truncated large file
    as a syntactically truncated file on disk.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    banner = (
        f"\n\n... [DIFF VIEWER TRUNCATED: ~{omitted:,} chars omitted from the middle — "
        "the file on disk is COMPLETE; DO NOT report the file as truncated or missing closing tags] ...\n\n"
    )
    budget = max(256, max_chars - len(banner))
    head_len = int(budget * 0.65)
    tail_len = max(128, budget - head_len)
    return text[:head_len].rstrip() + banner + text[-tail_len:].lstrip()


def collect_workspace_diff(
    cwd: str,
    undo_mgr: Optional[TurnUndoManager] = None,
    target_files: Optional[list[str]] = None,
    max_chars: int = 32000,
) -> str:
    """Collect real ground-truth diff (git diff + untracked files, else TurnUndoManager diff, else modified code snapshots)."""
    root = Path(cwd).resolve()
    try:
        res = subprocess.run(["git", "diff"], cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10, check=False)
        git_chunks: list[str] = []
        if res.returncode == 0 and res.stdout.strip():
            git_chunks.append(res.stdout)
        if res.returncode == 0:
            untracked = subprocess.run(
                ["git", "ls-files", "--others", "--exclude-standard"],
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
            )
            if untracked.returncode == 0:
                for rel in [ln.strip() for ln in untracked.stdout.splitlines() if ln.strip()][:20]:
                    p = (root / rel).resolve()
                    if not p.is_relative_to(root) or not p.is_file():
                        continue
                    try:
                        raw_b = p.read_bytes()
                    except OSError:
                        continue
                    if b"\x00" in raw_b[:4096] or len(raw_b) > 200_000:
                        continue
                    after_lines = raw_b.decode("utf-8", errors="replace").splitlines()
                    ud = list(difflib.unified_diff([], after_lines, fromfile="/dev/null", tofile=f"b/{rel}", lineterm=""))
                    if ud:
                        git_chunks.append("\n".join(ud))
        joined_git = "\n".join(git_chunks).strip()
        if joined_git:
            return _truncate_diff_with_notice(joined_git, max_chars)
    except Exception:
        pass

    if undo_mgr is not None and undo_mgr._turns:
        chunks: list[str] = []
        last_turn = undo_mgr._turns[-1]
        for snap in last_turn.files.values():
            p = Path(snap.path)
            before = snap.content.decode("utf-8", errors="replace").splitlines() if (snap.existed and snap.content is not None) else []
            after = p.read_text(encoding="utf-8", errors="replace").splitlines() if p.is_file() else []
            ud = list(difflib.unified_diff(before, after, fromfile=f"a/{p.name}", tofile=f"b/{p.name}", lineterm=""))
            if ud:
                chunks.append("\n".join(ud))
        joined = "\n".join(chunks)
        if joined:
            return _truncate_diff_with_notice(joined, max_chars)

    # Fallback for non-git workspaces or newly created/audited code files: read exact file snapshots with line numbers!
    if target_files:
        snaps: list[str] = []
        per_file = max(4000, max_chars // max(1, len(target_files)))
        for raw in target_files:
            p = Path(raw)
            if not p.is_absolute():
                p = root / p
            if not p.is_file():
                continue
            try:
                lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            numbered = "\n".join(f"{i + 1:4d}: {ln}" for i, ln in enumerate(lines))
            snaps.append(
                f"=== FILE: {_rel_display(str(p), str(root))} ({len(lines)} lines total) ===\n"
                f"{_truncate_diff_with_notice(numbered, per_file)}"
            )
        if snaps:
            return _truncate_diff_with_notice("\n\n".join(snaps), max_chars)

    return "(no file diffs detected)"


_VERIFIER_SYSTEM = (
    "You are an adversarial, senior systems & software QA auditor with ZERO prior chat bias. "
    "Audit the actual on-disk code/diff, the diff-filtered reliability checks, and observed command evidence "
    "to catch real bugs BEFORE the user sees them.\n"
    "Severity rules (Anthropic Code Review discipline — zero false-positive nitpick spam):\n"
    "- Tag every finding with [CRITICAL], [BUG], or [NIT].\n"
    "- [CRITICAL]: crash, infinite recursion, memory corruption, security/SQLi/auth bypass, hardcoded secret, wrong vtable/API causing silent no-op.\n"
    "- [BUG]: broken logic, wrong execution order, resource/handle leak, missing required setup, hand-rolled fragile parser/decoder where a standard lib/simpler native pattern exists, dead/unused locks, unverified runtime claims, or missing user requirement.\n"
    "- Check EVERY explicit prompt requirement, config/build flag, and boundary/overload case (e.g. N > limit, interrupts/cancellations) against on-disk code/evidence — NOT just happy-path tests.\n"
    "- [NIT]: minor style/formatting/naming preference only.\n"
    "- ONLY output `VERDICT: FAIL` if there is at least one [CRITICAL] or [BUG] finding. NEVER fail a diff solely for [NIT] items.\n"
    "- NEVER flag a file as truncated, incomplete, or missing closing tags when the diff snapshot contains a `[DIFF VIEWER TRUNCATED]` marker.\n"
    "- Claims in the assistant's reply are NOT proof — trust ONLY the code/diff and command evidence.\n"
    "- Cite exact filenames, line numbers, and symbols for every finding.\n"
    "- Respond in this exact format:\n"
    "VERDICT: PASS  (or VERDICT: FAIL)\n"
    "SUMMARY: <one crisp sentence>\n"
    "ISSUES:\n"
    "- <none, or [CRITICAL]/[BUG]/[NIT] file:line description>"
)


_TEST_SUITE_CMD_RE = re.compile(
    r"(?:^|[\s&;])(?:pytest|py\.test|vitest|jest|ctest|rspec|phpunit|mocha)\b"
    r"|\bpython(?:\d+(?:\.\d+)*)?(?:\.exe)?\s+-m\s+(?:pytest|unittest)\b"
    r"|\b(?:cargo|go|dotnet|mvn|gradle|gradlew)\s+test\b"
    r"|\b(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?test\b",
    re.IGNORECASE,
)


def _count_diff_changed_lines(diff_text: str) -> int:
    if not diff_text or diff_text == "(no file diffs detected)":
        return 0
    changed = 0
    for ln in diff_text.splitlines():
        if ln.startswith(("+++", "---", "@@", "diff ", "index ")):
            continue
        if ln.startswith(("+", "-")):
            changed += 1
    if changed == 0 and "=== FILE:" in diff_text:
        return sum(1 for ln in diff_text.splitlines() if not ln.startswith("=== FILE:"))
    return changed


def should_run_fresh_audit(
    *,
    cwd: str,
    tracker: Optional[TurnEvidenceTracker],
    undo_mgr: Optional[TurnUndoManager] = None,
    target_files: Optional[list[str]] = None,
    home: Optional[Path] = None,
) -> bool:
    """Return True when a fresh-context LLM diff audit adds real signal.

    Skips the expensive cold-cache 2nd LLM call ONLY when:
    - Objective runtime proof exists (a real test suite passed after the latest edit),
    - Zero unresolved diagnostics and zero modified test files,
    - No immutable REVIEW.md / VERIFY.md rubric exists,
    - Zero CRITICAL diff-matched reliability rules fired, AND
    - The change is a focused edit (<= 6 code files and <= 250 changed lines; large
      greenfield builds and multi-subsystem refactors still receive a fresh audit).
    """
    if tracker is None:
        return True
    files_for_diff = list(target_files or tracker.edited_code_files or tracker.edited_files)
    long_horizon_shell = len(tracker.terminal_runs) >= 15 and not tracker.test_suite_verified_after_last_edit
    if not files_for_diff and not long_horizon_shell:
        return False
    if len(files_for_diff) > 6 or long_horizon_shell:
        return True
    frontend_only = bool(files_for_diff) and not tracker.edited_code_files and all(
        Path(f).suffix.lower() in _FRONTEND_ASSET_EXTS for f in files_for_diff
    )
    if frontend_only and tracker.browser_verified_after_last_edit:
        if tracker.unresolved_diagnostics or tracker.modified_test_files:
            return True
        rubric_text, _ = read_immutable_review_rubric(cwd)
        return bool(rubric_text)
    if not (tracker.verified_after_last_edit and tracker.test_suite_verified_after_last_edit):
        return True
    if tracker.unresolved_diagnostics or tracker.modified_test_files:
        return True
    rubric_text, _ = read_immutable_review_rubric(cwd)
    if rubric_text:
        return True
    diff_text = collect_workspace_diff(cwd, undo_mgr=undo_mgr, target_files=files_for_diff)
    if _count_diff_changed_lines(diff_text) > 250:
        return True
    matched_checks = select_reliability_checks(diff_text, files_for_diff, home=home, cwd=cwd, max_checks=6)
    return any(not c.always and c.severity == "CRITICAL" for c in matched_checks)


def run_fresh_verifier(
    *,
    client: Any,
    model: str,
    base_url: str,
    cwd: str,
    user_prompt: str,
    assistant_reply: str,
    tracker: Optional[TurnEvidenceTracker] = None,
    undo_mgr: Optional[TurnUndoManager] = None,
    target_files: Optional[list[str]] = None,
    enable_thinking: bool = True,
    home: Optional[Path] = None,
) -> dict[str, Any]:
    """Run a fresh zero-history Qwen adversarial bug & reliability audit (~5-20s, zero sunk-cost bias)."""
    t0 = time.monotonic()
    rubric_text, rubric_source = read_immutable_review_rubric(cwd)
    files_for_diff = list(
        target_files
        or (tracker.edited_code_files if tracker is not None else [])
        or (tracker.edited_files if tracker is not None else [])
    )
    diff_text = collect_workspace_diff(cwd, undo_mgr=undo_mgr, target_files=files_for_diff)
    matched_checks = select_reliability_checks(diff_text, files_for_diff, home=home, cwd=cwd, max_checks=6)
    checks_block = format_reliability_checks_block(matched_checks)

    evidence_lines = [
        f"## Original User Request\n{user_prompt.strip()[:1500]}",
    ]
    if rubric_text:
        evidence_lines.append(f"## Immutable Repository Rubric ({rubric_source})\n{rubric_text}")
    if checks_block:
        evidence_lines.append(checks_block)
    evidence_lines.append(f"## Actual On-Disk Code / Diff\n```diff\n{diff_text}\n```")

    if tracker is not None:
        if tracker.modified_test_files:
            evidence_lines.append(f"## Test Files Modified\n{', '.join(tracker.modified_test_files)}")
        if tracker.unresolved_diagnostics:
            evidence_lines.append(f"## Unresolved Static Diagnostics\n{json.dumps(tracker.unresolved_diagnostics)}")
        if tracker.write_receipts:
            wr_txt = "\n".join(
                f"- `{w['path']}` sha256={str(w.get('sha256') or '')[:12]} saved={w.get('saved')}"
                for w in tracker.write_receipts[-5:]
            )
            evidence_lines.append(f"## Observed Write Receipts\n{wr_txt}")
        if tracker.browser_observations:
            bo_txt = "\n".join(
                f"- target=`{b['target']}` clean={b['clean']} console_errors={b['console_errors']} "
                f"failed_requests={b['failed_requests']} screenshots={b['screenshots']}"
                for b in tracker.browser_observations[-5:]
            )
            evidence_lines.append(f"## Observed Browser Inspections\n{bo_txt}")
        if tracker.terminal_runs:
            runs_txt = "\n".join(
                f"- [{r.get('kind', 'shell')}] `{r['command']}` -> exit={r['exit_code']}\n  {r['tail']}"
                for r in tracker.terminal_runs[-5:]
            )
            evidence_lines.append(f"## Observed Verification Commands\n{runs_txt}")
        elif tracker.browser_observations:
            evidence_lines.append("## Observed Verification Commands\n(none — browser inspected; no test command ran)")
        else:
            evidence_lines.append("## Observed Verification Commands\n(none executed)")

    evidence_lines.append(f"## Assistant Claimed Reply\n{assistant_reply.strip()[:1200]}")
    payload = "\n\n".join(evidence_lines)

    req: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": _VERIFIER_SYSTEM},
            {"role": "user", "content": payload},
        ],
        "max_tokens": (
            (2048 if (is_qwen4_model(model) or is_glimmer_model(model)) else 1536)
            if enable_thinking
            else (1024 if is_glimmer_model(model) else 600)
        ),
        "temperature": 0.0,
    }
    eb = build_auxiliary_thinking_kwargs(
        model,
        base_url=base_url,
        enable_thinking=bool(enable_thinking),
        effort="medium" if enable_thinking else "off",
    )
    if eb:
        req["extra_body"] = eb

    try:
        resp = client.chat.completions.create(**req)
        raw = str(resp.choices[0].message.content or "").strip() if (resp and getattr(resp, "choices", None)) else ""
    except Exception as exc:
        return {
            "verdict": "ERROR",
            "passed": False,
            "rubric_source": rubric_source,
            "matched_checks": [c.id for c in matched_checks],
            "elapsed_s": round(time.monotonic() - t0, 2),
            "report": f"Verifier call failed: {exc}",
        }

    m = _VERDICT_RE.search(raw)
    if m:
        verdict = m.group(1).upper()
    elif not raw:
        verdict = "ERROR"
    else:
        verdict = "INCONCLUSIVE"
    # Severity safeguard: if the model mistakenly said FAIL with ONLY [NIT] findings and zero [CRITICAL]/[BUG], downgrade to PASS!
    if verdict == "FAIL" and "[NIT]" in raw.upper() and "[CRITICAL]" not in raw.upper() and "[BUG]" not in raw.upper():
        verdict = "PASS"
    evidence_summary = tracker.evidence_summary() if tracker is not None else "no tracker attached"
    if (
        tracker is not None
        and tracker.browser_observations
        and not tracker.terminal_runs
        and "browser inspected; no test command ran" not in raw.lower()
    ):
        raw = f"{raw}\n\nEVIDENCE: browser inspected; no test command ran".strip()
    return {
        "verdict": verdict,
        "passed": verdict == "PASS",
        "rubric_source": rubric_source,
        "matched_checks": [c.id for c in matched_checks],
        "evidence_summary": evidence_summary,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "report": raw,
    }
