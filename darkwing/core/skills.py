"""Lightweight Markdown SKILL.md loader for Darkwing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Optional

import yaml

from darkwing.config import ROOT_DIR, get_darkwing_home

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)


@dataclass(frozen=True)
class SkillInfo:
    name: str
    description: str
    path: Path
    body: str
    disable_model_invocation: bool = False


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in ("true", "yes", "1")
    return False


def _parse_skill(path: Path) -> Optional[SkillInfo]:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    name = path.parent.name
    desc = ""
    disable_model_inv = False
    body = raw
    m = _FRONTMATTER_RE.match(raw)
    if m:
        fm, body = m.group(1), m.group(2)
        meta: Any = None
        try:
            meta = yaml.safe_load(fm)
        except yaml.YAMLError:
            meta = None
        if isinstance(meta, dict):
            norm = {str(k).strip().lower(): v for k, v in meta.items()}
            raw_name = norm.get("name")
            if isinstance(raw_name, str) and raw_name.strip():
                name = raw_name.strip()
            raw_desc = norm.get("description")
            if isinstance(raw_desc, str) and raw_desc.strip():
                desc = " ".join(raw_desc.split())
            if "disable-model-invocation" in norm:
                disable_model_inv = _parse_bool(norm["disable-model-invocation"])
        else:
            # Minimal line fallback for non-YAML frontmatter
            for ln in fm.splitlines():
                if ":" not in ln or ln.startswith((" ", "\t")):
                    continue
                k, v = ln.split(":", 1)
                k = k.strip().lower()
                v_clean = v.split("#", 1)[0].strip().strip("'\"")
                if k == "name" and v_clean:
                    name = v_clean
                elif k == "description" and v_clean and v_clean not in (">", ">-", "|", "|-"):
                    desc = v_clean
                elif k == "disable-model-invocation":
                    disable_model_inv = _parse_bool(v_clean)
    if not desc:
        for ln in body.splitlines():
            s = ln.strip().lstrip("#").strip()
            if s:
                desc = s[:140]
                break
    return SkillInfo(
        name=name,
        description=desc,
        path=path,
        body=body.strip(),
        disable_model_invocation=disable_model_inv,
    )


def discover_skills(home: Optional[Path] = None) -> list[SkillInfo]:
    """Load skills from wheel-packaged ``darkwing/bundled_skills``, repo ``skills/``, ``~/.agents/skills``, and ``~/.darkwing/skills``."""
    found: dict[str, SkillInfo] = {}
    packaged_skills = Path(__file__).resolve().parent.parent / "bundled_skills"
    search_dirs = [
        packaged_skills,
        ROOT_DIR / "skills",
        Path.home() / ".agents" / "skills",
        (home or get_darkwing_home()) / "skills",
    ]
    for base in search_dirs:
        if not base.is_dir():
            continue
        for md in sorted(base.glob("*/SKILL.md")):
            info = _parse_skill(md)
            if info:
                found[info.name.lower()] = info
    return list(found.values())


def format_skills_index(skills: list[SkillInfo], *, max_desc_chars: int = 120) -> str:
    visible = [s for s in skills if not s.disable_model_invocation]
    if not visible:
        return ""
    lines = ["## Available Skills (read SKILL.md with read_file when relevant)"]
    for s in visible:
        desc = " ".join((s.description or "").split())
        if len(desc) > max_desc_chars:
            desc = desc[: max_desc_chars - 1].rstrip() + "…"
        lines.append(f"- **{s.name}**: {desc} (`{s.path}`)")
    return "\n".join(lines)


def apply_skill_command(
    raw_line: str, skills: list[SkillInfo]
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Parse `/skill <name> <task>` into `(skill_name, skill_prefix, user_task, error_msg)`.

    Returns `skill_prefix` separately from `user_task` so callers can expand `@file` mentions
    and prompt-sharpen exclusively on user-authored text before prepending the skill body.
    """
    rest = (raw_line or "").strip()
    if rest.lower().startswith("/skill"):
        rest = rest[6:].strip()
    if not rest:
        return None, None, None, "Usage: /skill <name> <task>. Use /skills to list installed skills."
    parts = rest.split(None, 1)
    wanted = parts[0].strip().lower()
    task = parts[1].strip() if len(parts) > 1 else ""
    by_name = {s.name.lower(): s for s in skills}
    skill = by_name.get(wanted)
    if skill is None:
        avail = ", ".join(sorted(s.name for s in skills)) or "(none)"
        return None, None, None, f"Unknown skill `{parts[0]}`. Available: {avail}"
    if not task:
        return None, None, None, f"Provide a task after `/skill {skill.name} <task>`."
    prefix = f"[Applied skill: {skill.name}]\n{skill.body}\n\n---\nTask:\n"
    return skill.name, prefix, task, None
