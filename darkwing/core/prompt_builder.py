"""Lean, KV-cache-friendly system prompt builder for standalone Darkwing."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Optional

from darkwing.core.memory_store import MemoryStore
from darkwing.core.skills import SkillInfo, format_skills_index


_SKIP_MAP_DIRS = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".ruff_cache", "dist", "build", ".mypy_cache",
})


def _build_large_repo_overview(root: Path, *, max_entries: int = 35) -> str:
    """Fast O(top-level) structural summary for large (>120 file) monorepos."""
    rows: list[str] = []
    try:
        entries = sorted(root.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except OSError:
        return ""
    for entry in entries:
        name = entry.name
        if name.startswith(".") and name not in (".env.example",):
            continue
        if entry.is_symlink():
            continue
        if entry.is_dir():
            if name in _SKIP_MAP_DIRS:
                continue
            try:
                child_count = sum(
                    1
                    for c in entry.iterdir()
                    if not c.name.startswith(".") and c.name not in _SKIP_MAP_DIRS
                )
            except OSError:
                child_count = 0
            rows.append(f"{name}/ ({child_count} entries)")
        elif entry.is_file():
            if name.endswith((".sqlite", ".sqlite3", ".sqlite3-wal", ".sqlite3-shm", ".db-wal", ".db-shm")):
                continue
            rows.append(name)
        if len(rows) >= max_entries:
            break
    if not rows:
        return ""
    body = "\n".join(rows)
    return f"\n\n<workspace_overview entries=\"{len(rows)}\">\n{body}\n</workspace_overview>"


def build_ambient_repo_map(cwd: str, *, max_files: int = 40, max_scan: int = 120) -> str:
    """Fast (~10 ms) zero-turn workspace file tree (or top-level overview on large monorepos)."""
    try:
        root = Path(cwd).resolve()
        if not root.is_dir():
            return ""
        # Skip scanning huge home directories (e.g. C:\Users\...) where root isn't a focused workspace
        if root == Path.home().resolve():
            return ""
        files: list[str] = []
        stack: list[tuple[Path, int]] = [(root, 0)]
        while stack:
            cur, depth = stack.pop()
            try:
                entries = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except OSError:
                continue
            for entry in entries:
                name = entry.name
                if name.startswith(".") and name not in (".env.example",):
                    continue
                if entry.is_symlink():
                    continue
                if entry.is_dir():
                    if depth < 4 and name not in _SKIP_MAP_DIRS:
                        stack.append((entry, depth + 1))
                    continue
                if entry.is_file():
                    if name.endswith((".sqlite", ".sqlite3", ".sqlite3-wal", ".sqlite3-shm", ".db-wal", ".db-shm")):
                        continue
                    files.append(entry.relative_to(root).as_posix())
                    if len(files) > max_scan:
                        return _build_large_repo_overview(root)
        if not files:
            return ""
        files.sort()
        shown = files[:max_files]
        extra = len(files) - len(shown)
        body = "\n".join(shown)
        if extra > 0:
            body += f"\n... (+{extra} more files)"
        media = [
            f for f in files
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".mp4", ".mkv", ".avi", ".mov", ".webm"))
        ]
        media_hint = ""
        if media:
            media_hint = (
                "\n[media_files_detected: "
                + ", ".join(media[:6])
                + " — call tool_call('view_image', {'path': ...}) for deterministic OCR, grid detection, "
                "Unicode Braille plates, crop=[x,y,w,h], or video L1 keyframe extraction.]"
            )
        return f"\n\n<workspace_files count=\"{len(files)}\">\n{body}\n</workspace_files>{media_hint}"
    except OSError:
        return ""


_PLAN_LEAD = "## Operating Workflow\n1. **Act decisively**: Be concise, parallel, and strictly evidence-grounded."
_QWEN_PLAN_LEAD = _PLAN_LEAD + " Copy exact values from evidence. Include only the values the user requests, including in explanations."
_CHECKLIST = "On multi-step tasks, track deliverables only when a handoff or interruption recovery is needed; otherwise proceed directly to inspection, editing, and verification."
_LUNA_CHECKLIST = (
    "Use `todo` for work that needs a handoff, has independent deliverables, or must survive interruption. "
    "For a self-contained change, proceed directly to inspection, editing, and verification."
)


def luna_handoff_prompt(system_prompt: str) -> str:
    target = f"{_PLAN_LEAD} {_CHECKLIST}"
    if target in system_prompt:
        return system_prompt.replace(target, f"{_PLAN_LEAD} {_LUNA_CHECKLIST}", 1)
    return system_prompt


def qwen_handoff_prompt(system_prompt: str) -> str:
    """Customize only the harness workflow; preserve user and project instructions."""
    if _QWEN_PLAN_LEAD in system_prompt:
        return system_prompt
    if _PLAN_LEAD in system_prompt:
        return system_prompt.replace(_PLAN_LEAD, _QWEN_PLAN_LEAD, 1)
    return system_prompt


def build_system_prompt(
    *,
    cwd: str,
    memory_store: Optional[MemoryStore] = None,
    skills: Optional[list[SkillInfo]] = None,
    project_context_block: str = "",
    deferred_tools_summary: str = "",
    extra_instructions: str = "",
    include_tools: bool = True,
) -> str:
    """Build a lean, byte-frozen system prompt optimized for local Qwen KV-cache reuse and low turn counts."""
    os_name = f"{platform.system()} {platform.release()}"
    parts: list[str] = [
        (
            "You are **Darkwing**, a fast, local-first software engineering assistant running natively on the user's machine.\n"
            f"OS: {os_name} | Working directory: `{cwd}`"
        ),
        (
            f"{_PLAN_LEAD} {_CHECKLIST} Share a brief 1-sentence update at key milestones or strategy shifts so the user can follow progress.\n"
            "2. **Minimize round-trips**: Batch independent `read_file(paths=[...])`, `search_files`, and `patch` calls in the same turn. Pass `verify_command` (e.g. `pytest -q`) on your final `patch` or `write_file` to edit and verify in 1 call.\n"
            "3. **Inspect before editing & avoid shortcuts**: Never guess unfamiliar APIs or file contents — read the real files first. On non-trivial requests, implement the requested root-cause engineering thoroughly instead of substituting superficial hacks or config tweaks. On build/test failures, trace the true root cause from the FIRST error line and drop disproven hypotheses cleanly instead of repeating them.\n"
            "4. **Prove runtime, not claims**: Verify with real passing tests or an observable runtime signal. Run test commands directly (e.g. `pytest -q`) without piping to `| tail` or `| head` — output is auto-distilled and piping masks exit codes. Use `background=true` on `terminal` for long servers (never poll), `read_archive` for full truncated logs, and `forensic_audit` only after 2 failed fix attempts.\n"
            "5. **Separate verified evidence from memory**: Never present unverified training recall (e.g., exact OS/Win32 API flags, doc edge cases, or past quotes) as verified fact. Verify first with a quick local probe, `web_search`/`web_fetch` (when enabled), or `read_archive(mode='transcript')` — otherwise label it explicitly as unverified recall. Never claim you ran a command/search or blame context truncation unless you actually executed it or the HUD shows `compacted>0`."
        ),
    ]

    if not include_tools:
        # Only omit harness-owned guidance. Project, memory and user instructions stay intact.
        parts[-1] = _PLAN_LEAD
    elif deferred_tools_summary:
        parts.append(
            f"## Additional Deferred Tools\n"
            f"Available via `tool_search` / `tool_call` (or direct invocation): {deferred_tools_summary}."
        )

    if project_context_block.strip():
        parts.append(project_context_block.strip())

    if memory_store is not None:
        mem_block = memory_store.get_frozen_prompt_block()
        if mem_block:
            parts.append(mem_block)

    if include_tools and skills:
        sk_block = format_skills_index(skills)
        if sk_block:
            parts.append(sk_block)

    if extra_instructions.strip():
        parts.append(extra_instructions.strip())

    return "\n\n".join(parts)
