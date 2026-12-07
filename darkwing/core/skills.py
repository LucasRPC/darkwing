"""Lightweight Markdown SKILL.md loader for Darkwing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Optional

from darkwing.config import ROOT_DIR, get_darkwing_home

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)


@dataclass(frozen=True)
class SkillInfo:
    name: str
    description: str
    path: Path
    body: str


def _parse_skill(path: Path) -> Optional[SkillInfo]:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    name = path.parent.name
    desc = ""
    body = raw
    m = _FRONTMATTER_RE.match(raw)
    if m:
        fm, body = m.group(1), m.group(2)
        for ln in fm.splitlines():
            if ":" in ln:
                k, v = ln.split(":", 1)
                k = k.strip().lower()
                v = v.strip().strip("'\"")
                if k == "name" and v:
                    name = v
                elif k == "description" and v:
                    desc = v
    if not desc:
        for ln in body.splitlines():
            s = ln.strip().lstrip("#").strip()
            if s:
                desc = s[:140]
                break
    return SkillInfo(name=name, description=desc, path=path, body=body.strip())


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
                found[info.name] = info
    return list(found.values())


def format_skills_index(skills: list[SkillInfo], *, max_desc_chars: int = 120) -> str:
    if not skills:
        return ""
    lines = ["## Available Skills (read SKILL.md with read_file when relevant)"]
    for s in skills:
        desc = " ".join((s.description or "").split())
        if len(desc) > max_desc_chars:
            desc = desc[: max_desc_chars - 1].rstrip() + "…"
        lines.append(f"- **{s.name}**: {desc} (`{s.path}`)")
    return "\n".join(lines)
