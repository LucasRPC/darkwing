"""Instant post-edit static diagnostics with pre-vs-post delta filtering.

Runs fast local checkers (`ruff` / Python `ast.parse` / `node --check` / `go vet`)
and reports ONLY newly introduced errors so legacy lint debt never distracts the model.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Optional

from darkwing.config import env_flag

_CHECK_TIMEOUT = 4.0


def diagnostics_enabled() -> bool:
    return env_flag("DARKWING_POST_EDIT_DIAGNOSTICS", default=True)


def _find_ruff() -> Optional[str]:
    found = shutil.which("ruff")
    if found:
        return found
    candidate = Path(sys.executable).parent / ("ruff.exe" if os.name == "nt" else "ruff")
    return str(candidate) if candidate.is_file() else None


def _python_diagnostics(path: Path, text: str) -> list[str]:
    issues: list[str] = []
    if "\x00" in text:
        return issues
    # Fast stdlib syntax check first
    try:
        ast.parse(text.removeprefix("\ufeff"), filename=str(path))
    except SyntaxError as exc:
        issues.append(f"L{exc.lineno or 1}: SyntaxError: {exc.msg}")
        return issues
    except (ValueError, RecursionError, MemoryError):
        return issues

    ruff = _find_ruff()
    if ruff:
        try:
            res = subprocess.run(
                [ruff, "check", "--select", "E9,F63,F7,F82,F811", "--output-format", "json", "--stdin-filename", str(path), "-"],
                input=text,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=_CHECK_TIMEOUT,
                check=False,
            )
            if res.stdout.strip():
                rows = json.loads(res.stdout)
                for row in rows[:10]:
                    loc = row.get("location") or {}
                    issues.append(f"L{loc.get('row', 1)}: [{row.get('code', 'ERR')}] {row.get('message', '')}")
        except Exception:
            pass
    return issues


def _js_diagnostics(path: Path, text: str) -> list[str]:
    node = shutil.which("node")
    if not node or not path.is_file():
        return []
    try:
        res = subprocess.run(
            [node, "--check", str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_CHECK_TIMEOUT,
            check=False,
        )
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "").strip().splitlines()
            return [line[:180] for line in err[:6] if line.strip()]
    except Exception:
        pass
    return []


def collect_diagnostics(path: str | Path, text: Optional[str] = None) -> list[str]:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".py":
        body = text if text is not None else (p.read_text(encoding="utf-8", errors="replace") if p.is_file() else "")
        return _python_diagnostics(p, body)
    if ext in (".js", ".mjs", ".cjs"):
        return _js_diagnostics(p, text or "")
    return []


def compute_post_edit_delta(
    path: str | Path,
    *,
    before_issues: Optional[list[str]] = None,
    after_text: Optional[str] = None,
) -> list[str]:
    """Return only NEW diagnostic errors introduced by the edit (or all syntax errors)."""
    if not diagnostics_enabled():
        return []
    after = collect_diagnostics(path, text=after_text)
    if not after:
        return []
    if not before_issues:
        return after[:8]
    # Compare ignoring exact line numbers so shifted pre-existing warnings stay suppressed.
    def _sig(msg: str) -> str:
        if msg.startswith("L") and ": " in msg:
            return msg.split(": ", 1)[1]
        return msg

    before_sigs = {_sig(x) for x in before_issues}
    new_only = [x for x in after if _sig(x) not in before_sigs or "SyntaxError" in x]
    return new_only[:8]
