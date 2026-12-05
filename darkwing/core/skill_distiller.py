"""1-Click Session Skill Distiller powered by Darkwing's compact SQLite MMU trace.

Instead of feeding a 100K-token raw conversation transcript to an LLM, this reads ONLY:
  - The session goal (first user prompt, <= 700 chars)
  - Modified files & distinct successful commands from SQLite MMU events
  - Deduplicated failure -> recovery transitions from SQLite MMU events
  - Concise final assistant summary (<= 1,500 chars)
Total input stays <= 4 KB, so distillation runs in ~8-15s on local models and saves a
reusable SKILL.md into `~/.agents/skills/<slug>/SKILL.md` (with zero Turn-0 bloat!).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any, Optional

from darkwing.core.mmu import SQLiteMMUStore
from darkwing.runtime.adaptive_thinking import build_auxiliary_thinking_kwargs

_DISTILL_SYSTEM_PROMPT = (
    "You are a Senior Engineering Knowledge Distiller. Given a compact trace of a solved coding/debugging "
    "session (goal, modified files, dead-end errors hit, and final resolution), extract ONE crisp, reusable "
    "engineering skill that would help solve similar tasks on the first try in future sessions.\n"
    "Rules:\n"
    "- Output STRICTLY valid JSON with keys: `name` (lowercase kebab-case slug, 2-4 words, a-z0-9-), "
    "`description` (1 concise sentence <= 160 chars explaining when to use it), and `body` (markdown recipe "
    "<= 1,800 chars covering: When to use, Verified pattern/recipe, and Concrete traps/gotchas to avoid).\n"
    "- Keep it reusable across projects (strip ephemeral temp paths/UUIDs); ground every gotcha in the trace.\n"
    "- Return ONLY the JSON object (no markdown fences, no commentary)."
)


def _slugify(raw: str) -> str:
    s = re.sub(r"[^a-z0-9-]+", "-", (raw or "").strip().lower()).strip("-")
    s = re.sub(r"-{2,}", "-", s)[:48].strip("-")
    return s or "distilled-skill"


def build_compact_session_digest(
    *,
    messages: list[dict[str, Any]],
    mmu: Optional[SQLiteMMUStore],
    cwd: str = "",
) -> str:
    """Compile a <= 4 KB factual digest from the session messages + SQLite MMU trace."""
    first_user = ""
    last_assistant = ""
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        c = m.get("content")
        text = c if isinstance(c, str) else " ".join(
            str(p.get("text") or "") for p in (c or []) if isinstance(p, dict) and p.get("type") == "text"
        )
        text = text.strip()
        if role == "user" and not first_user and text:
            first_user = text[:700]
        elif role == "assistant" and text:
            last_assistant = text[:1500]

    parts = [f"Workspace: {cwd}"]
    if first_user:
        parts.append(f"Goal:\n{first_user}")
    if mmu is not None:
        ws = mmu.compile_world_state(goal_text="")
        parts.append(ws[:1600])
    if last_assistant:
        parts.append(f"Final Resolution:\n{last_assistant}")
    return "\n\n".join(parts)[:4200]


def _extract_json_object(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", raw).strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError("Model did not return a valid JSON skill object.")


def distill_session_skill(
    *,
    client: Any,
    model: str,
    messages: list[dict[str, Any]],
    mmu: Optional[SQLiteMMUStore],
    cwd: str = "",
    skills_root: Optional[Path] = None,
    save: bool = True,
) -> dict[str, Any]:
    """Distill the current session's MMU trace into a reusable SKILL.md."""
    if client is None:
        return {"ok": False, "error": "No LLM client configured."}
    if not messages:
        return {"ok": False, "error": "No conversation messages to distill yet."}

    t0 = time.monotonic()
    digest = build_compact_session_digest(messages=messages, mmu=mmu, cwd=cwd)
    req: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": _DISTILL_SYSTEM_PROMPT},
            {"role": "user", "content": digest},
        ],
        "temperature": 0.2,
        "max_tokens": 2048,
    }
    eb = build_auxiliary_thinking_kwargs(
        model,
        enable_thinking=False,
        effort="off",
        reasoning_budget=0,
    )
    if eb:
        req["extra_body"] = eb
    resp = client.chat.completions.create(**req)
    raw_text = ""
    if resp and getattr(resp, "choices", None):
        raw_text = str(resp.choices[0].message.content or "").strip()

    try:
        parsed = _extract_json_object(raw_text)
    except Exception as exc:
        return {"ok": False, "error": f"Failed to parse distilled skill JSON: {exc}", "raw": raw_text[:600]}

    slug = _slugify(str(parsed.get("name") or ""))
    desc = str(parsed.get("description") or f"Distilled skill from {Path(cwd).name or 'session'}").strip().replace('"', "'")[:180]
    body = str(parsed.get("body") or "").strip()
    if not body:
        return {"ok": False, "error": "Distilled skill body was empty."}

    skill_md = f'---\nname: {slug}\ndescription: "{desc}"\n---\n\n{body}\n'
    saved_path: Optional[str] = None
    if save:
        root = skills_root or (Path.home() / ".agents" / "skills")
        out_dir = root / slug
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "SKILL.md"
        out_file.write_text(skill_md, encoding="utf-8")
        saved_path = str(out_file)

    return {
        "ok": True,
        "name": slug,
        "description": desc,
        "path": saved_path,
        "digest_chars": len(digest),
        "skill_chars": len(skill_md),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "content": skill_md,
    }
