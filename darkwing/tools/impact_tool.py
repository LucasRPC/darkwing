"""Zero-daemon 1-call AST impact & caller analyzer for Darkwing.

Answers: "If I change symbol X, where is it defined, who calls/references it across
production code, and which test files exercise it?" in <100 ms.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
from typing import Any

from darkwing.tools.file_safety import get_read_block_error
from darkwing.tools.symbol_nav import search_symbols

_SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", "dist", "build",
    "target", ".next", "coverage", ".idea", ".vscode", ".worktrees",
})
_CODE_EXTS = frozenset({
    ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    ".go", ".rs", ".java", ".cs", ".c", ".cpp", ".h", ".hpp",
})
_MAX_FILE_BYTES = 1_000_000
_MAX_FILES = 1_500


def _is_test_path(rel_posix: str) -> bool:
    low = rel_posix.lower()
    parts = low.split("/")
    name = parts[-1] if parts else low
    return (
        "tests" in parts
        or "test" in parts
        or "__tests__" in parts
        or name.startswith("test_")
        or name.endswith(("_test.py", "_test.go", ".test.ts", ".test.tsx", ".test.js", ".test.jsx", ".spec.ts", ".spec.tsx", ".spec.js", ".spec.jsx"))
    )


def _iter_code_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if not get_read_block_error(root) else []
    out: list[Path] = []
    stack = [root]
    while stack and len(out) < _MAX_FILES:
        cur = stack.pop()
        subdirs: list[Path] = []
        try:
            with os.scandir(cur) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name not in _SKIP_DIRS:
                        subdirs.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    p = Path(entry.path)
                    if p.suffix.lower() not in _CODE_EXTS:
                        continue
                    if get_read_block_error(p):
                        continue
                    if entry.stat(follow_symlinks=False).st_size > _MAX_FILE_BYTES:
                        continue
                    out.append(p)
                    if len(out) >= _MAX_FILES:
                        break
            except OSError:
                continue
        stack.extend(reversed(subdirs))
    return out


def _py_ast_references(text: str, symbol: str) -> list[tuple[int, str, str]]:
    """Return list of ``(lineno, kind, line_text)`` for AST calls/imports/references to ``symbol``."""
    if "\x00" in text:
        return []
    try:
        tree = ast.parse(text.removeprefix("\ufeff"))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    lines = text.splitlines()
    hits: dict[tuple[int, str], str] = {}

    def _line(ln: int) -> str:
        if 1 <= ln <= len(lines):
            return lines[ln - 1].strip()[:180]
        return ""

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            matched = (isinstance(fn, ast.Name) and fn.id == symbol) or (
                isinstance(fn, ast.Attribute) and fn.attr == symbol
            )
            if matched and getattr(node, "lineno", 0):
                hits[(node.lineno, "call")] = _line(node.lineno)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == symbol and getattr(node, "lineno", 0):
                    hits[(node.lineno, "import")] = _line(node.lineno)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if (alias.name == symbol or parts[-1] == symbol or alias.asname == symbol) and getattr(node, "lineno", 0):
                    hits[(node.lineno, "import")] = _line(node.lineno)
        elif isinstance(node, ast.Attribute) and node.attr == symbol:
            ln = getattr(node, "lineno", 0)
            if ln and (ln, "call") not in hits:
                hits[(ln, "attr")] = _line(ln)

    return [(ln, kind, txt) for (ln, kind), txt in sorted(hits.items())]


def _regex_references(text: str, symbol: str) -> list[tuple[int, str, str]]:
    rx = re.compile(rf"\b{re.escape(symbol)}\b")
    out: list[tuple[int, str, str]] = []
    for idx, line in enumerate(text.splitlines(), 1):
        if rx.search(line):
            kind = "call" if re.search(rf"\b{re.escape(symbol)}\s*\(", line) else "ref"
            out.append((idx, kind, line.strip()[:180]))
    return out


def analyze_symbol_impact(
    root_path: str,
    symbol: str,
    *,
    limit: int = 40,
) -> dict[str, Any]:
    """Return definitions, production callers, and related test files for ``symbol``."""
    raw = (symbol or "").strip()
    if not raw:
        return {"error": "pattern (symbol name) is required for target='impact'"}
    # Accept qualified names like `Class.method` -> match leaf method name for AST calls
    leaf = raw.split(".")[-1]
    root = Path(root_path).resolve()
    if not root.exists():
        return {"error": f"Path not found: {root_path}"}

    defs_res = search_symbols(str(root), target="symbols", pattern=f"^{re.escape(leaf)}$", limit=15)
    defs_text = defs_res.get("symbols_text", "") if isinstance(defs_res, dict) else ""

    files = _iter_code_files(root)
    base = root.parent if root.is_file() else root
    needle_bytes = leaf.encode("utf-8")

    prod_callers: list[dict[str, Any]] = []
    test_callers: list[dict[str, Any]] = []
    test_files: list[str] = []
    total_prod = 0
    total_test = 0

    for f in files:
        try:
            raw_bytes = f.read_bytes()
        except OSError:
            continue
        if needle_bytes not in raw_bytes:
            continue
        text = raw_bytes.decode("utf-8", errors="replace")
        try:
            rel = f.relative_to(base).as_posix()
        except ValueError:
            rel = f.as_posix()

        refs = _py_ast_references(text, leaf) if f.suffix.lower() in (".py", ".pyi") else _regex_references(text, leaf)
        if not refs:
            continue

        is_test = _is_test_path(rel)
        if is_test and rel not in test_files:
            test_files.append(rel)

        bucket = test_callers if is_test else prod_callers
        for ln, kind, snippet in refs:
            if is_test:
                total_test += 1
            else:
                total_prod += 1
            if len(bucket) < limit:
                bucket.append({"file": rel, "line": ln, "kind": kind, "text": snippet})

    out: dict[str, Any] = {
        "target": "impact",
        "symbol": raw,
        "definitions": defs_text.splitlines() if defs_text else [],
        "production_callers": prod_callers,
        "test_callers": test_callers,
        "total_production_callers": total_prod,
        "total_test_callers": total_test,
        "affected_test_files": test_files,
        "files_scanned": len(files),
    }
    if total_prod > len(prod_callers) or total_test > len(test_callers):
        out["truncated"] = True
    return out


def find_tests_for_modified_files(root_path: str, modified_paths: list[str]) -> list[str]:
    """Quickly find test files importing/referencing any modified source file stems."""
    root = Path(root_path).resolve()
    if not root.is_dir() or not modified_paths:
        return []
    stems = {Path(p).stem for p in modified_paths if p and not _is_test_path(p.replace("\\", "/"))}
    if not stems:
        return []

    matched: list[str] = []
    for f in _iter_code_files(root):
        try:
            rel = f.relative_to(root).as_posix()
        except ValueError:
            rel = f.as_posix()
        if not _is_test_path(rel):
            continue
        try:
            txt = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if any(s in txt or s in f.stem for s in stems):
            matched.append(rel)
    return matched[:10]
