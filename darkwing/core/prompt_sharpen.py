"""Fast (<5ms), workspace-aware prompt sharpener for local Qwen coding turns."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Optional

_SKIP_SHORT_RE = re.compile(r"^\s*(?:hi|hello|hey|thanks|ok|yes|no|continue|go ahead|/)\b", re.IGNORECASE)
_TASK_CUE_RE = re.compile(
    r"\b(?:fix|bug|add|implement|build|create|refactor|optimize|debug|test|patch|write|update|rename|audit|investigate|endpoint|api|cli|function|class|error|fail)\b",
    re.IGNORECASE,
)


def _detect_workspace_hints(cwd: str) -> list[str]:
    root = Path(cwd)
    if not root.is_dir():
        return []
    hints: list[str] = []
    if (root / "pyproject.toml").is_file() or (root / "pytest.ini").is_file() or any(root.glob("*.py")):
        hints.append("Python workspace (verify with targeted pytest or python -c)")
    if (root / "package.json").is_file():
        hints.append("Node/JS workspace")
    if (root / ".git").exists():
        hints.append("Git repo")
    return hints


def sharpen_prompt(prompt: str, *, cwd: Optional[str] = None, force: bool = False) -> str:
    """Expand a terse or under-specified coding prompt into a tight, actionable engineering spec."""
    raw = (prompt or "").strip()
    if not raw:
        return raw
    if not force:
        if len(raw) > 550 or _SKIP_SHORT_RE.match(raw) or not _TASK_CUE_RE.search(raw):
            return raw

    hints = _detect_workspace_hints(cwd) if cwd else []
    env_line = f"Workspace: {', '.join(hints)}." if hints else ""

    parts = [
        f"Goal: {raw}",
    ]
    if env_line:
        parts.append(env_line)
    parts.append(
        "Execution contract:\n"
        "1. Inspect the relevant files/symbols first (prefer `search_files(target='outline'|'symbols')` or targeted `read_file`).\n"
        "2. Make minimal, atomic edits (`patch` with `edits[]` for multi-hunk edits in one file, or `mode='patch'` for multi-file edits) and fix any inline post-edit diagnostics immediately.\n"
        "3. Verify directly with targeted `pytest` / `TestClient` / unit command. Stop as soon as targeted tests pass — do NOT spawn redundant live HTTP/uvicorn servers.\n"
        "4. Report exact files changed and verification results concisely."
    )
    return "\n\n".join(parts)
