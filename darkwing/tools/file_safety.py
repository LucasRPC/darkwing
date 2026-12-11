"""Filesystem path safety guards (NT-namespace refusal, binary/secret guards)."""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any, Optional

from darkwing.config import env_flag

_BLOCKED_BASENAMES = frozenset({
    "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa",
})

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "PRIVATE_KEY",
        re.compile(
            r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----[\s\S]+?-----END (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"
        ),
    ),
    ("OPENAI_KEY", re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{24,}\b")),
    ("GH_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}\b")),
    ("HF_TOKEN", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("AWS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b")),
)
_ENV_SECRET_LINE_RE = re.compile(
    r"^(\s*(?:export\s+)?[A-Z0-9_]*(?:TOKEN|SECRET|API_KEY|ACCESS_KEY|PRIVATE_KEY|PASSWORD|PASSWD|AUTH_KEY|CREDENTIAL|DATABASE_URL|DSN)[A-Z0-9_]*\s*=\s*)(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def is_sensitive_env_file(path: str | Path) -> bool:
    """True for live .env secret files (excludes .env.example / .env.sample / .env.template)."""
    name = os.path.basename(str(path)).lower()
    if name in (".env.example", ".env.sample", ".env.template", ".env.dist"):
        return False
    return name == ".env" or name.startswith(".env.")


def redact_secrets(text: str, *, path: str | Path | None = None) -> tuple[str, int]:
    """Deterministically scrub high-confidence API keys / private keys (and .env secret values) before LLM context."""
    if not text or not env_flag("DARKWING_REDACT_SECRETS", default=True):
        return text, 0
    out = text
    total = 0
    for kind, rx in _SECRET_PATTERNS:
        out, n = rx.subn(f"[REDACTED:{kind}]", out)
        total += n
    if path is not None and is_sensitive_env_file(path):
        def _mask_env(m: re.Match[str]) -> str:
            val = m.group(2).strip().strip("\"'")
            if not val or val.startswith("[REDACTED:") or val.lower() in ("changeme", "your_key_here", "example", "todo"):
                return m.group(0)
            return f"{m.group(1)}[REDACTED:ENV_SECRET]"

        new_out, n_env = _ENV_SECRET_LINE_RE.subn(_mask_env, out)
        if new_out != out:
            out = new_out
            total += n_env
    return out, total


def scan_added_diff_lines_for_secrets(diff_text: str) -> list[dict[str, Any]]:
    """Scan ONLY newly added (`+`) lines of a unified diff for real secrets or accidental symlink creation.

    Ignores `+++ ` file headers and untouched context lines to avoid false positives on pre-existing files.
    """
    if not diff_text:
        return []
    findings: list[dict[str, Any]] = []
    cur_file = ""
    for line_no, raw_ln in enumerate(diff_text.splitlines(), 1):
        if raw_ln.startswith("+++ "):
            cur_file = raw_ln[4:].strip().removeprefix("b/")
            continue
        if raw_ln.startswith("new file mode 120000"):
            findings.append({"kind": "SYMLINK_MODE", "file": cur_file, "line": line_no})
            continue
        if not raw_ln.startswith("+"):
            continue
        added = raw_ln[1:]
        for kind, rx in _SECRET_PATTERNS:
            if rx.search(added):
                findings.append({"kind": kind, "file": cur_file, "line": line_no})
    return findings


def is_nt_namespace_path(raw: str) -> bool:
    s = (raw or "").strip()
    return s.startswith(("\\\\?\\", "\\\\.\\", "//?/", "//./", "\\\\"))


def resolve_safe_path(raw: str, cwd: str | Path) -> Path:
    if not raw or not isinstance(raw, str):
        raise ValueError("Path must be a non-empty string")
    if raw[:5].lower() == "file:":
        from urllib.parse import urlsplit
        from urllib.request import url2pathname
        uri = urlsplit(raw)
        try:
            raw = url2pathname(uri.path)
        except OSError as exc:
            raise ValueError("Invalid local file URL") from exc
        if (uri.netloc.lower() not in ("", "localhost") or "\0" in raw
                or raw.replace("\\", "/").startswith("//") or not Path(raw).is_absolute()):
            raise ValueError("Expected an absolute local file URL without a remote host.")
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
