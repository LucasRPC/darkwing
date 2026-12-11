"""Native fast search_files tool: content regex, file globbing, and AST outline/symbols."""

from __future__ import annotations

import fnmatch
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Optional

from darkwing.tools.file_safety import get_read_block_error, redact_secrets, resolve_safe_path
from darkwing.tools.impact_tool import analyze_symbol_impact
from darkwing.tools.symbol_nav import search_symbols, symbol_nav_enabled

_SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", "dist", "build",
    "target", ".next", "coverage", ".idea", ".vscode", ".worktrees",
    "AppData", "OneDrive", ".cache", ".lmstudio", ".ollama", "NTUSER.DAT",
})
_MAX_FILE_BYTES = 1_500_000
_MAX_SCAN_FILES = 3_000
_MAX_SCAN_SECONDS = 10.0


def _iter_files(root: Path, file_glob: Optional[str] = None) -> tuple[list[Path], bool]:
    if root.is_file():
        if get_read_block_error(root):
            return [], False
        return [root], False

    files: list[Path] = []
    truncated = False
    deadline = time.monotonic() + _MAX_SCAN_SECONDS
    stack = [root]
    while stack:
        if time.monotonic() >= deadline:
            truncated = True
            break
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
                    if file_glob and not fnmatch.fnmatch(entry.name, file_glob):
                        continue
                    if get_read_block_error(entry.path):
                        continue
                    files.append(Path(entry.path))
                    if len(files) >= _MAX_SCAN_FILES:
                        truncated = True
                        break
            except OSError:
                continue
        if truncated:
            break
        stack.extend(reversed(subdirs))
    return files, truncated


def search_files_tool(
    pattern: str = "",
    *,
    cwd: str,
    target: str = "content",
    path: str = ".",
    file_glob: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    case_sensitive: bool = False,
) -> str:
    tgt = (target or "content").strip().lower()
    try:
        root = resolve_safe_path(path or ".", cwd)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    if not root.exists():
        return json.dumps({"error": f"Path not found: {path}"})

    lim = max(1, min(int(limit or 50), 200))
    off = max(0, int(offset or 0))

    if tgt not in {"content", "files", "files_only", "impact", "outline", "symbols"}:
        return json.dumps({"error": f"Unknown search target: {tgt}"})

    if tgt == "impact":
        return json.dumps(analyze_symbol_impact(str(root), pattern or "", limit=lim), ensure_ascii=False)

    if tgt in ("outline", "symbols"):
        if not symbol_nav_enabled():
            return json.dumps({"error": "Symbol navigation disabled via DARKWING_SYMBOL_NAV=0"})
        display_root = path if path and path not in (".", "./") else None
        res = search_symbols(
            str(root),
            target=tgt,
            pattern=pattern or "",
            file_glob=file_glob,
            limit=lim,
            offset=off,
            display_root=display_root,
        )
        return json.dumps(res, ensure_ascii=False)

    base = root.parent if root.is_file() else root
    workspace = Path(cwd).resolve()

    def result_path(p: Path) -> str:
        return p.relative_to(workspace).as_posix() if p.is_relative_to(workspace) else p.as_posix()

    if tgt == "files":
        glob_pat = (pattern or "").strip() or (file_glob or "*")
        files, scan_trunc = _iter_files(root, None)
        matched: list[str] = []
        for f in files:
            rel = f.relative_to(base).as_posix()
            if fnmatch.fnmatch(f.name, glob_pat) or fnmatch.fnmatch(rel, glob_pat):
                matched.append(result_path(f))
        page = matched[off: off + lim]
        out: dict[str, Any] = {
            "target": "files",
            "total_count": len(matched),
            "files": page,
        }
        if (off + len(page)) < len(matched) or scan_trunc:
            out["truncated"] = True
        return json.dumps(out, ensure_ascii=False)

    # content or files_only regex search
    raw_pat = (pattern or "").strip()
    if not raw_pat:
        return json.dumps({"error": "pattern is required for content search"})
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        rx = re.compile(raw_pat, flags)
    except re.error:
        rx = re.compile(re.escape(raw_pat), flags)

    files, scan_trunc = _iter_files(root, file_glob)
    if tgt == "files_only":
        matched_files: list[str] = []
        for f in files:
            try:
                if f.stat().st_size > _MAX_FILE_BYTES:
                    continue
                raw = f.read_bytes()
                if b"\x00" in raw[:4096]:
                    continue
                text = raw.decode("utf-8", errors="replace")
            except OSError:
                continue
            if rx.search(text):
                matched_files.append(result_path(f))
        page = matched_files[off: off + lim]
        out = {"target": "files_only", "total_count": len(matched_files), "files": page}
        if (off + len(page)) < len(matched_files) or scan_trunc:
            out["truncated"] = True
        return json.dumps(out, ensure_ascii=False)

    matches: list[dict[str, Any]] = []
    total_matches = 0
    literal = re.escape(raw_pat) == raw_pat
    for f in files:
        try:
            if f.stat().st_size > _MAX_FILE_BYTES:
                continue
            raw = f.read_bytes()
            if b"\x00" in raw[:4096]:
                continue
            text = raw.decode("utf-8", errors="replace")
        except OSError:
            continue
        # Content search is line-oriented. A whole-file prefilter is only
        # equivalent for literal patterns (anchors and lookarounds differ).
        if literal and not rx.search(text):
            continue
        rel = None
        in_key = False
        for lineno, line in enumerate(text.splitlines(), 1):
            if "-----BEGIN " in line and "PRIVATE KEY-----" in line:
                in_key = True
            masked = in_key
            if "-----END " in line and "PRIVATE KEY-----" in line:
                in_key = False
            if rx.search(line):
                total_matches += 1
                if total_matches > off and len(matches) < lim:
                    if rel is None:
                        rel = result_path(f)
                    safe = "[REDACTED:PRIVATE_KEY]" if masked else redact_secrets(line, path=f)[0]
                    snippet = safe if len(safe) <= 240 else safe[:237] + "..."
                    matches.append({"file": rel, "line": lineno, "text": snippet})

    out = {
        "target": "content",
        "total_count": total_matches,
        "matches": matches,
    }
    if total_matches == 0 and off == 0 and re.fullmatch(r"[\w-]+(?:\.[\w-]+)+", raw_pat):
        needle = raw_pat if case_sensitive else raw_pat.casefold()
        exact_paths = []
        for f in files:
            name = f.name if case_sensitive else f.name.casefold()
            if name == needle and f.is_relative_to(workspace):
                if file_glob and not fnmatch.fnmatch(f.name, file_glob):
                    continue
                if len(exact_paths) >= min(6, lim):
                    out["filename_matches_truncated"] = True
                    break
                exact_paths.append(f.relative_to(workspace).as_posix())
        if exact_paths:
            out["filename_matches"] = exact_paths
    if (off + len(matches)) < total_matches or scan_trunc:
        out["truncated"] = True
    return json.dumps(out, ensure_ascii=False)
