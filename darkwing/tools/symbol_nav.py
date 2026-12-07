"""Zero-daemon multi-language AST / structural symbol navigation for Darkwing.

Powers ``search_files(target='outline' | 'symbols')`` with an 8-worker raw-bytes
pre-filter (~0.8s cold / ~0.1s warm across 400+ files on Windows).
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fnmatch
import os
from pathlib import Path
import re
from typing import Any, Optional

from darkwing.config import env_flag
from darkwing.tools.file_safety import get_read_block_error

_SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", "dist", "build",
    "target", ".next", "coverage", ".idea", ".vscode", ".worktrees",
})
_SUPPORTED_EXTS = frozenset({
    ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    ".go", ".rs", ".c", ".h", ".cpp", ".hpp", ".cc", ".cs", ".java",
})
_MAX_FILE_BYTES = 1_000_000
_MAX_FILES_SCANNED = 1_500


@dataclass(frozen=True)
class SymbolEntry:
    path: str
    name: str
    qualified_name: str
    kind: str
    start_line: int
    end_line: int
    signature: str
    depth: int = 0


def symbol_nav_enabled() -> bool:
    return env_flag("DARKWING_SYMBOL_NAV", default=True)


def _format_py_args(args: ast.arguments) -> str:
    parts = [a.arg for a in args.posonlyargs]
    if args.posonlyargs:
        parts.append("/")
    parts.extend(a.arg for a in args.args)
    if args.vararg:
        parts.append(f"*{args.vararg.arg}")
    elif args.kwonlyargs:
        parts.append("*")
    parts.extend(a.arg for a in args.kwonlyargs)
    if args.kwarg:
        parts.append(f"**{args.kwarg.arg}")
    sig = ", ".join(parts)
    return sig if len(sig) <= 72 else sig[:69] + "..."


def _extract_python_symbols(path: str, text: str) -> list[SymbolEntry]:
    if "\x00" in text:
        return []
    try:
        tree = ast.parse(text.removeprefix("\ufeff"), filename=path)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    out: list[SymbolEntry] = []

    def _visit(nodes: list[ast.stmt], parents: tuple[str, ...], depth: int) -> None:
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                qname = ".".join((*parents, node.name))
                bases = []
                for b in node.bases[:3]:
                    try:
                        bases.append(ast.unparse(b))
                    except Exception:
                        pass
                base_str = f"({', '.join(bases)})" if bases else ""
                out.append(SymbolEntry(
                    path=path, name=node.name, qualified_name=qname, kind="class",
                    start_line=int(getattr(node, "lineno", 1)),
                    end_line=int(getattr(node, "end_lineno", getattr(node, "lineno", 1))),
                    signature=f"class {node.name}{base_str}", depth=depth,
                ))
                _visit(node.body, (*parents, node.name), depth + 1)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qname = ".".join((*parents, node.name))
                kind = "method" if parents else "function"
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                out.append(SymbolEntry(
                    path=path, name=node.name, qualified_name=qname, kind=kind,
                    start_line=int(getattr(node, "lineno", 1)),
                    end_line=int(getattr(node, "end_lineno", getattr(node, "lineno", 1))),
                    signature=f"{prefix} {node.name}({_format_py_args(node.args)})", depth=depth,
                ))

    _visit(tree.body, (), 0)
    return out


def _brace_end_line(lines: list[str], start_idx: int, max_scan: int = 400) -> int:
    depth = 0
    seen = False
    for i in range(start_idx, min(len(lines), start_idx + max_scan)):
        opens, closes = lines[i].count("{"), lines[i].count("}")
        if opens > 0:
            seen = True
        depth += opens - closes
        if seen and depth <= 0:
            return i + 1
    return start_idx + 1


_LANG_PATTERNS: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    "js": (
        ("class", re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)")),
        ("interface", re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z_$][\w$]*)")),
        ("type", re.compile(r"^\s*(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\s*(?:<[^>]+>)?\s*=")),
        ("function", re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*\(")),
        ("function", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>")),
    ),
    "go": (
        ("method", re.compile(r"^func\s+\([^)]*?\b\*?([A-Za-z_]\w*)(?:\[[^\]]+\])?\s*\)\s+([A-Za-z_]\w*)\s*\(")),
        ("function", re.compile(r"^func\s+([A-Za-z_]\w*)\s*(?:\[[^\]]+\])?\s*\(")),
        ("struct", re.compile(r"^type\s+([A-Za-z_]\w*)\s+struct\b")),
        ("interface", re.compile(r"^type\s+([A-Za-z_]\w*)\s+interface\b")),
    ),
    "rs": (
        ("struct", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_]\w*)")),
        ("enum", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?enum\s+([A-Za-z_]\w*)")),
        ("trait", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?trait\s+([A-Za-z_]\w*)")),
        ("function", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)")),
    ),
    "c": (
        ("class", re.compile(r"^\s*(?:public|private|protected|internal|static|final|abstract|\s)*(?:class|struct|interface|enum)\s+([A-Za-z_]\w*)")),
        ("function", re.compile(r"^\s*(?:[A-Za-z_][\w:<>,\s\*&]+?)\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*(?:const\s*)?\{")),
    ),
}


def extract_symbols_from_text(path: str, text: str) -> list[SymbolEntry]:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".py", ".pyi"):
        return _extract_python_symbols(path, text)
    lang = "js" if ext in (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs") else (
        "go" if ext == ".go" else ("rs" if ext == ".rs" else "c")
    )
    pats = _LANG_PATTERNS[lang]
    lines = text.splitlines()
    out: list[SymbolEntry] = []
    for idx, line in enumerate(lines):
        for kind, regex in pats:
            m = regex.match(line)
            if m:
                if lang == "go" and kind == "method" and m.lastindex and m.lastindex >= 2:
                    recv_type, name = m.group(1), m.group(2)
                    qname = f"{recv_type}.{name}"
                else:
                    name = m.group(1)
                    qname = name
                if name in ("if", "for", "while", "switch", "catch", "return"):
                    continue
                end_line = _brace_end_line(lines, idx)
                sig = line.strip()[:100]
                out.append(SymbolEntry(path, name, qname, kind, idx + 1, end_line, sig, 0))
                break
    return out


def _iter_source_files(root: Path, file_glob: Optional[str]) -> tuple[list[Path], bool]:
    if root.is_file():
        return ([root] if not get_read_block_error(root) else []), False
    files: list[Path] = []
    truncated = False
    stack = [root]
    while stack:
        cur = stack.pop()
        subdirs: list[Path] = []
        try:
            with os.scandir(cur) as it:
                entries = sorted(it, key=lambda e: e.name.lower())
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            try:
                if entry.is_dir(follow_symlinks=False):
                    if name not in _SKIP_DIRS and not name.startswith("."):
                        subdirs.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    if os.path.splitext(name)[1].lower() not in _SUPPORTED_EXTS:
                        continue
                    if file_glob and not fnmatch.fnmatch(name, file_glob):
                        continue
                    if get_read_block_error(entry.path):
                        continue
                    if entry.stat(follow_symlinks=False).st_size > _MAX_FILE_BYTES:
                        continue
                    files.append(Path(entry.path))
                    if len(files) >= _MAX_FILES_SCANNED:
                        truncated = True
                        break
            except OSError:
                continue
        if truncated:
            break
        stack.extend(reversed(subdirs))
    return files, truncated


def search_symbols(
    root_path: str,
    *,
    target: str,
    pattern: str = "",
    file_glob: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    display_root: Optional[str] = None,
) -> dict[str, Any]:
    root = Path(root_path)
    if not root.exists():
        return {"error": f"Path not found: {root_path}"}
    files, scan_truncated = _iter_source_files(root, file_glob)
    base_for_rel = root.parent if root.is_file() else root

    def _rel(p: Path) -> str:
        try:
            rel = p.relative_to(base_for_rel).as_posix()
            if display_root and display_root not in (".", ""):
                return (Path(display_root) / rel).as_posix() if not root.is_file() else display_root
            return rel
        except ValueError:
            return p.as_posix()

    raw_pat = (pattern or "").strip()
    use_filter = bool(raw_pat) and raw_pat not in ("*", ".*")
    regex: Optional[re.Pattern[str]] = None
    if use_filter:
        try:
            regex = re.compile(raw_pat, re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(raw_pat), re.IGNORECASE)

    bytes_regex: Optional[re.Pattern[bytes]] = None
    if use_filter and regex is not None:
        prefilter_pat: Optional[str] = None
        if "." not in raw_pat:
            prefilter_pat = raw_pat
        else:
            # For qualified-name queries like `Class.method` or `^Server\.Start$`, prefilter on the leaf identifier.
            leaf_cand = raw_pat.strip("^$").replace(r"\.", ".").split(".")[-1]
            if re.fullmatch(r"[A-Za-z_]\w*", leaf_cand):
                prefilter_pat = re.escape(leaf_cand)
        if prefilter_pat:
            try:
                bytes_regex = re.compile(prefilter_pat.encode("utf-8"), re.IGNORECASE)
            except re.error:
                bytes_regex = re.compile(re.escape(prefilter_pat).encode("utf-8"), re.IGNORECASE)

    def _read_candidate(fpath: Path) -> Optional[tuple[Path, str]]:
        try:
            if bytes_regex is not None:
                raw = fpath.read_bytes()
                if not bytes_regex.search(raw):
                    return None
                return fpath, raw.decode("utf-8", errors="replace")
            return fpath, fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    if bytes_regex is not None and len(files) >= 32:
        workers = min(8, max(2, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            candidates = [x for x in pool.map(_read_candidate, files) if x is not None]
    else:
        candidates = [x for f in files if (x := _read_candidate(f)) is not None]

    all_symbols: list[SymbolEntry] = []
    for fpath, text in candidates:
        syms = extract_symbols_from_text(_rel(fpath), text)
        if use_filter and regex is not None:
            syms = [s for s in syms if regex.search(s.qualified_name) or regex.search(s.name) or regex.search(s.signature)]
        all_symbols.extend(syms)

    if target == "symbols" and use_filter:
        pl = raw_pat.lower()
        all_symbols.sort(key=lambda s: (0 if s.name.lower() == pl else (1 if s.qualified_name.lower() == pl else 2), s.path, s.start_line))

    total = len(all_symbols)
    page = all_symbols[offset: offset + limit]
    truncated = (offset + len(page)) < total or scan_truncated

    if target == "outline":
        grouped: list[str] = []
        cur_file: Optional[str] = None
        for s in page:
            if s.path != cur_file:
                grouped.append(f"{s.path}:")
                cur_file = s.path
            span = f"L{s.start_line}-{s.end_line}" if s.end_line > s.start_line else f"L{s.start_line}"
            grouped.append(f"{'  ' * (s.depth + 1)}{s.signature} [{span}]")
        out: dict[str, Any] = {"target": "outline", "total_count": total, "files_scanned": len(files), "outline": "\n".join(grouped)}
    else:
        rows = [f"{s.path}:{s.start_line}-{s.end_line}  {s.kind:9s} {s.qualified_name}  |  {s.signature}" for s in page]
        out = {"target": "symbols", "total_count": total, "files_scanned": len(files), "symbols_text": "\n".join(rows)}
    if truncated:
        out["truncated"] = True
    return out
