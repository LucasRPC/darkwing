"""Self-learning skill writer (`save_skill`) and `/learn` prompt builder for Darkwing."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Optional

from darkwing.config import get_darkwing_home
from darkwing.core.reliability import add_reliability_check

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n[\s\S]*?\r?\n---\s*(?:\r?\n)*")


def _strip_leading_frontmatter(text: str) -> str:
    """Remove any repeated leading YAML frontmatter blocks from skill body text."""
    out = str(text or "").lstrip()
    while True:
        m = _FRONTMATTER_RE.match(out)
        if not m:
            break
        out = out[m.end() :].lstrip()
    return out.strip()


def _slugify_skill_name(raw: str) -> str:
    slug = _SLUG_RE.sub("-", str(raw or "").strip().lower()).strip("-")
    return slug[:64]


def save_skill_tool(
    *,
    name: str,
    description: str,
    content: str,
    scope: str = "global",
    cwd: str = ".",
    home: Optional[Path] = None,
    file_exts: Optional[list[str]] = None,
    patterns: Optional[list[str]] = None,
    severity: str = "BUG",
) -> str:
    """Persist a reusable SKILL.md, project DARKWING.md lesson, or diff-filtered reliability check."""
    slug = _slugify_skill_name(name)
    if len(slug) < 2:
        return json.dumps({"error": "Invalid skill name; use 2+ alphanumeric/hyphen characters (e.g. 'd3d11-overlay-hook')."})

    desc = " ".join(str(description or "").split()).strip()
    body = str(content or "").strip()
    if not desc:
        return json.dumps({"error": "Missing required `description` (1-sentence trigger summary)."})
    if not body:
        return json.dumps({"error": "Missing required `content` (markdown checklist, verified patterns, and pitfalls)."})

    sc = str(scope or "global").strip().lower()
    if sc == "check":
        dest = add_reliability_check(
            check_id=slug,
            rule=f"{desc} — {body}" if body != desc else body,
            severity=severity,
            file_exts=file_exts,
            patterns=patterns,
            always=not (file_exts or patterns),
            home=home,
        )
        return json.dumps({
            "saved": True,
            "skill": slug,
            "scope": "check",
            "path": str(dest),
            "severity": severity.upper(),
        })
    if sc == "project":
        proj_md = Path(cwd).resolve() / "DARKWING.md"
        if not proj_md.is_file():
            return json.dumps({"error": f"No DARKWING.md found in {proj_md.parent}; use scope='global' or run /init first."})
        existing = proj_md.read_text(encoding="utf-8", errors="replace")
        entry = f"- **{slug}** — {desc}\n  {body.replace(chr(10), chr(10) + '  ')}\n"
        if "## Self-Learning Log" not in existing:
            updated = existing.rstrip() + "\n\n## Self-Learning Log\n" + entry
        else:
            updated = existing.rstrip() + "\n" + entry
        proj_md.write_text(updated, encoding="utf-8")
        return json.dumps({
            "saved": True,
            "skill": slug,
            "scope": "project",
            "path": str(proj_md),
            "chars": len(entry),
        })

    if sc == "darkwing":
        base_dir = (home or get_darkwing_home()) / "skills"
    else:
        sc = "global"
        base_dir = Path.home() / ".agents" / "skills"

    skill_dir = base_dir / slug
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_path = skill_dir / "SKILL.md"
    clean_body = _strip_leading_frontmatter(body) or body
    safe_desc = desc.replace('"', "'")
    doc = f'---\nname: {slug}\ndescription: "{safe_desc}"\n---\n\n{clean_body}\n'
    skill_path.write_text(doc, encoding="utf-8")
    return json.dumps({
        "saved": True,
        "skill": slug,
        "scope": sc,
        "path": str(skill_path),
        "chars": len(doc),
    })


def build_learn_prompt(topic: str = "", *, has_project_md: bool = True) -> str:
    """Build a crisp self-learning prompt for `/learn [topic]`."""
    focus = f" Focus specifically on: {topic.strip()}." if topic.strip() else ""
    step3 = (
        "3. For repo-specific facts (offsets, build quirks, project layout), update `DARKWING.md` (`scope='project'` or `patch`).\n"
        if has_project_md
        else "3. No `DARKWING.md` exists in this directory — do NOT use `scope='project'`; store searchable project/session notes via `memory(action='add', target='archive', content=...)` (SQLite FTS5 indexed, zero system-prompt bloat) and keep always-on `MEMORY.md` strictly for short global preferences.\n"
    )
    return (
        "Distill the hard-won lessons, verified API signatures, gotchas, and working checklist from this session "
        f"so these mistakes NEVER happen again.{focus}\n"
        "1. For any concrete bug pattern that should be caught automatically on future code diffs ('incidents as evals'), "
        "call `save_skill(name='...', description='...', content='...', scope='check', file_exts=['.py'], patterns=['...'], severity='BUG')` "
        "to add a diff-filtered reliability check.\n"
        "2. For a reusable multi-step playbook/workflow across future projects, call `save_skill(name='...', description='...', content='...', scope='global')` to save a concise `SKILL.md`.\n"
        f"{step3}"
        "4. Always pass `name`, `description` (1-sentence summary), and `content`. Keep everything tight, actionable, and grounded strictly in verified facts — no generic style fluff."
    )
