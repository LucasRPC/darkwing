"""Fast (<5ms), workspace-aware prompt sharpener for local Qwen coding turns."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Optional

_SKIP_SHORT_RE = re.compile(r"^\s*(?:hi|hello|hey|thanks|ok|yes|no|continue|go ahead|/)\b", re.IGNORECASE)
_TASK_CUE_RE = re.compile(
    r"\b(?:fix|bug|add|implement|build|create|refactor|optimize|debug|test|patch|write|update|rename|audit|investigate|endpoint|api|cli|function|class|error|fail|design|redesign|website|webpage|frontend|landing|layout|ui|css|html)\b",
    re.IGNORECASE,
)
_UI_TASK_CUE_RE = re.compile(
    r"\b(?:website|webpage|landing\s+page|frontend|front-end|redesign|html|css|layout|dashboard|navbar|hero\s+section|responsive|tailwind|design\.md|ui\s+design|web\s+app|web\s+page|page\s+design|visual\s+design)\b",
    re.IGNORECASE,
)


def _detect_workspace_hints(cwd: str) -> list[str]:
    root = Path(cwd)
    if not root.is_dir():
        return []
    hints: list[str] = []
    if (root / "DESIGN.md").is_file():
        hints.append("DESIGN.md present")
    if (root / "pyproject.toml").is_file() or (root / "pytest.ini").is_file() or any(root.glob("*.py")):
        hints.append("Python workspace (verify with targeted pytest or python -c)")
    if (root / "package.json").is_file():
        hints.append("Node/JS workspace")
    if any(root.glob("*.html")) or (root / "docs" / "index.html").is_file() or (root / "public" / "index.html").is_file():
        hints.append("Web UI files present")
    if (root / ".git").exists():
        hints.append("Git repo")
    return hints


def sharpen_prompt(prompt: str, *, cwd: Optional[str] = None, force: bool = False) -> str:
    """Expand a terse or under-specified coding or UI prompt into a tight, actionable spec."""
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

    if _UI_TASK_CUE_RE.search(raw):
        parts.append(
            "Execution contract (Frontend / UI):\n"
            "1. Batch-read `skills/frontend-design/SKILL.md` (and `DESIGN.md` if present) plus the target HTML/CSS files in 1 turn — avoid unnecessary shell lookups.\n"
            "2. Write the redesigned HTML/CSS decisively with a distinctive subject-derived palette, clean `:root` tokens (WCAG AA contrast), strict typography discipline (<=2 font families, <=3 body sizes, no <13px above fold), `min-height: 44px` interactive mobile tap targets, and zero decorative clutter (no eyebrow pills, no em-dashes, no `transition: all`, honor `prefers-reduced-motion`).\n"
            "3. Verify via `tool_call(name='web_inspect', arguments={'target': '<html-path-or-localhost-url>'})` across desktop (`1440x900`) and mobile (`390x844`), fix every reported issue in one focused pass, and re-run `web_inspect` to confirm `issue_count: 0`.\n"
            "4. Report exact files changed and `web_inspect` results concisely."
        )
    else:
        parts.append(
            "Execution contract:\n"
            "1. Inspect the relevant files/symbols first (prefer `search_files(target='outline'|'symbols')` or targeted `read_file`).\n"
            "2. Make minimal, atomic edits (`patch` with `edits[]` for multi-hunk edits in one file, or `mode='patch'` for multi-file edits) and fix any inline post-edit diagnostics immediately.\n"
            "3. Verify directly with targeted `pytest` / `TestClient` / unit command. Stop as soon as targeted tests pass — do NOT spawn redundant live HTTP/uvicorn servers.\n"
            "4. Report exact files changed and verification results concisely."
        )
    return "\n\n".join(parts)
