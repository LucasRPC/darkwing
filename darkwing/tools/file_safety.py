"""Filesystem path safety guards (NT-namespace refusal, binary/secret guards)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

_BLOCKED_BASENAMES = frozenset({
    "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa",
})


def is_nt_namespace_path(raw: str) -> bool:
    s = (raw or "").strip()
    return s.startswith(("\\\\?\\", "\\\\.\\", "//?/", "//./", "\\\\"))


def resolve_safe_path(raw: str, cwd: str | Path) -> Path:
    if not raw or not isinstance(raw, str):
        raise ValueError("Path must be a non-empty string")
    if is_nt_namespace_path(raw):
        raise ValueError(f"Refusing NT/UNC namespace path: {raw}")
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = Path(cwd) / p
    return p.resolve()


def get_read_block_error(path: str | Path) -> Optional[str]:
    raw = str(path)
    if is_nt_namespace_path(raw):
        return f"Refusing NT/UNC namespace path: {raw}"
    name = os.path.basename(raw).lower()
    if name in _BLOCKED_BASENAMES:
        return f"Refusing to read private key file: {name}"
    return None


COMMON_SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".ruff_cache", ".mypy_cache", "dist", "build", ".next",
    "target", ".darkwing", ".tox", ".eggs",
})


def walk_workspace_files(
    root: str | Path,
    *,
    skip_dirs: frozenset[str] = COMMON_SKIP_DIRS,
    exts: frozenset[str] | None = None,
    max_files: int = 5000,
) -> list[Path]:
    """Pruned os.walk file enumerator (avoids walking .venv/node_modules/.git like rglob('*'))."""
    base = Path(root)
    if not base.is_dir():
        return []
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs and not d.startswith(".git"))
        cur = Path(dirpath)
        for fn in sorted(filenames):
            p = cur / fn
            if exts is not None and p.suffix.lower() not in exts:
                continue
            out.append(p)
            if len(out) >= max_files:
                return out
    return out
