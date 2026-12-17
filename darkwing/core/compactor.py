"""Fast, KV-safe, lossless-aware context compactor for Darkwing.

Key lessons baked in:
1. Captures deterministic `[Working state]` BEFORE pruning tool outputs so archive digests,
   edited files, and exit codes are NEVER lost.
2. Forces `chat_template_kwargs={"enable_thinking": False}` on local llama.cpp endpoints
   so compaction summaries stay fast (~5-15s instead of 194s thinking stalls).
3. Never splits an assistant tool_call message from its trailing tool result messages.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import sqlite3
from typing import Any

from darkwing.core.micro_compact import build_working_state_brief, relevant_read
from darkwing.runtime.hybrid_router import has_local_only_marker
from darkwing.core.epoch_archive import EpochArchiveStore
from darkwing.runtime.adaptive_thinking import build_auxiliary_thinking_kwargs

_SUMMARY_PROMPT = (
    "Summarize the older conversation history into a dense, factual engineering progress checklist (<=350 words). "
    "Preserve: (1) ALL user instructions, requirements, and late user corrections/overrides (e.g. unit, format, or scope changes), "
    "(2) exact file paths, function/class names, and bug root causes diagnosed, "
    "(3) which files/bugs are ALREADY fixed & verified, and (4) which exact bugs/tests are STILL UNFIXED. "
    "Be strictly factual; never invent details."
)

_INTERNAL_USER_PREFIXES = (
    "[Compacted session context]",
    "[System recovery:",
    "[system_nudge:",
    "[Background Job Progress Heartbeat",
    "[Host Provenance Contract Audit",
    "[Fresh-Context Bug Audit",
    "[Pre-finish check:",
    "[Pre-Finish Verification Gate]",
    "[Evidence Verification Gate]",
    "[Background process finished]",
    "[Background job completed]",
    "[Harness System Event",
)


@dataclass
class CompactionResult:
    messages: list[dict[str, Any]]
    compacted: bool
    removed_count: int
    summary_chars: int
    error: str = ""
    api_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


def _message_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, list):
        return " ".join(str(x.get("text") or "[image]") for x in content if isinstance(x, dict))
    return str(content or "")


_STANDING_CONSTRAINT_RE = re.compile(
    r"\b(?=[a-z]{2})(?:"
    r"must|never|always|do not|don't|cannot|can't|forbid|prohibit|require[ds]?|requirement|"
    r"(?:return|output|give|answer with|respond with) (?:just|only)|json only|"
    r"constraint|rule|standing|invariant|preserve|backward[- ]?compat|public api|"
    r"units?|millimeters?|centimeters?|meters?|inches?|metric|imperial|celsius|fahrenheit|"
    r"correction|actually|override|instead of|switch(?:ing)? [^.?!]{1,120} to|use [^.?!]{1,120} instead|format"
    r")\b",
    re.IGNORECASE,
)


def _condense_constraint(text: str, limit: int = 240) -> str:
    """Keep the exact sentence(s) containing a standing constraint when a middle user turn is long."""
    if len(text) <= limit:
        return text
    sentences = re.split(r"(?<=[.!?])\s+", text)
    matched = [s.strip() for s in sentences if s.strip() and _STANDING_CONSTRAINT_RE.search(s)]
    if matched:
        joined = " ".join(matched)
        if len(joined) <= limit:
            return joined
        return joined[: limit - 3] + "..."
    return text[: limit - 3] + "..."


def _extract_user_instructions(messages: list[dict[str, Any]], max_chars: int = 3_000) -> list[str]:
    """Extract real user instructions & corrections from older history.

    Guarantees preservation of:
    1) the initial user goal,
    2) standing middle constraints (e.g. unit/API/format rules that remain binding across the whole task),
    3) the most recent user turns/corrections right before the protected tail.
    """
    raw_items: list[str] = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        text = _message_text(m).strip()
        if not text:
            continue
        if text.startswith("[Compacted session context]"):
            # Carry forward any previously preserved user instruction bullets cleanly
            marker = "[User instructions & corrections]"
            if marker in text:
                sec = text.split(marker, 1)[1]
                for ln in sec.splitlines():
                    s = ln.strip()
                    if not s:
                        continue
                    if s.startswith("[") and s.endswith("]"):
                        break
                    if s.startswith("- "):
                        item = s[2:].strip()
                        if item and not item.startswith(_INTERNAL_USER_PREFIXES) and item not in raw_items:
                            raw_items.append(item)
            continue
        if text.startswith(_INTERNAL_USER_PREFIXES):
            continue
        compact_txt = " ".join(text.split())
        if len(compact_txt) > 900:
            # Reserve space inside the existing limit for instructions buried in long inputs.
            match = _STANDING_CONSTRAINT_RE.search(compact_txt, 400, len(compact_txt) - 300)
            if match:
                # Include the surrounding clause even when a long sentence has no punctuation.
                start = min(len(compact_txt) - 490, max(400, match.start() - 45))
                compact_txt = compact_txt[:400] + " ... " + compact_txt[start:start + 190] + " ... " + compact_txt[-300:]
            else:
                compact_txt = compact_txt[:500] + " ... " + compact_txt[-350:]
        if compact_txt and (not raw_items or raw_items[-1] != compact_txt):
            raw_items.append(compact_txt)

    if not raw_items:
        return []

    if len(raw_items) == 1:
        return [raw_items[0][:max_chars]]

    # Fast path: everything fits verbatim
    if sum(len(x) + 4 for x in raw_items) <= max_chars:
        return raw_items

    # Budgeted selection: pin (1) initial goal, (2) standing middle constraints, (3) newest user turns
    selected: dict[int, str] = {}
    first = raw_items[0][: min(len(raw_items[0]), max(260, max_chars // 4))]
    selected[0] = first
    used = len(first) + 4

    # Reserve at least 35% of budget for the latest user turns right before the tail
    tail_reserve = max(350, int(max_chars * 0.35))
    standing_budget = max(300, max_chars - used - tail_reserve)

    # Pin standing middle constraints in chronological order (condensed cleanly if verbose)
    standing_used = 0
    for idx in range(1, len(raw_items) - 1):
        item = raw_items[idx]
        if not _STANDING_CONSTRAINT_RE.search(item):
            continue
        condensed = _condense_constraint(item, limit=240)
        if standing_used + len(condensed) + 4 > standing_budget:
            continue
        selected[idx] = condensed
        standing_used += len(condensed) + 4
        used += len(condensed) + 4

    # Fill remaining budget newest-first so late corrections always survive verbatim
    for idx in range(len(raw_items) - 1, 0, -1):
        if idx in selected:
            continue
        item = raw_items[idx]
        if used + len(item) + 4 > max_chars:
            if len(selected) == 1 or idx == len(raw_items) - 1:
                rem = max(140, max_chars - used - 4)
                if rem >= 140:
                    selected[idx] = item[-rem:]
                    used += len(selected[idx]) + 4
            break
        selected[idx] = item
        used += len(item) + 4

    return [selected[i] for i in sorted(selected)]


def _safe_tail_start(messages: list[dict[str, Any]], protect_tail: int) -> int:
    """Compute a tail start index that never orphans a `tool` message from its assistant call."""
    if len(messages) <= protect_tail + 1:
        return len(messages)
    start = max(1, len(messages) - max(2, int(protect_tail)))
    # Walk backward if landing on a `tool` message so its parent assistant tool_calls stays attached
    while start > 1 and isinstance(messages[start], dict) and messages[start].get("role") == "tool":
        start -= 1
    return start


def _render_for_summary(messages: list[dict[str, Any]], max_chars: int = 24_000) -> str:
    """Build a summary transcript that ALWAYS includes user instructions/corrections and prioritizes recent turns."""
    user_budget = min(6_000, max(1_200, max_chars // 3))
    user_items = _extract_user_instructions(messages, max_chars=user_budget)
    header_block = ""
    if user_items:
        header_block = (
            "[USER INSTRUCTIONS & LATE CORRECTIONS — PRESERVE ALL]\n"
            + "\n".join(f"- {u}" for u in user_items)
            + "\n\n[CHRONOLOGICAL EXCERPT (MOST RECENT PRIOR TO TAIL)]"
        )

    rem_budget = max(1_000, max_chars - len(header_block) - 2)
    rows: list[str] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        text = _message_text(m)
        if role == "tool" and len(text) > 1200:
            text = text[:600] + "\n...[pruned for summary]...\n" + text[-300:]
        elif role == "user" and len(text) > 2000:
            text = text[:1000] + "\n...\n" + text[-900:]
        elif len(text) > 2000:
            text = text[:1600] + "..."
        rows.append(f"{role.upper()}: {text}")

    # Fill newest-first so late corrections and recent work right before the protected tail are NEVER dropped!
    picked_rev: list[str] = []
    used = 0
    for row in reversed(rows):
        if used + len(row) + 1 > rem_budget:
            if not picked_rev:
                picked_rev.append(row[:rem_budget])
            break
        picked_rev.append(row)
        used += len(row) + 1
    picked_rev.reverse()
    body = "\n".join(picked_rev)
    return f"{header_block}\n{body}".strip() if header_block else body


def compact_conversation(
    messages: list[dict[str, Any]],
    *,
    client: Any = None,
    model: str = "huihui",
    base_url: str = "",
    protect_tail: int = 6,
    mmu_snapshot: str = "",
    strategy_context: str = "",
    allow_deterministic_fallback: bool = False,
    archive_store: EpochArchiveStore | None = None,
) -> CompactionResult:
    """Compact older conversation turns into deterministic world state + fast non-thinking progress summary."""
    if len(messages) <= protect_tail + 2:
        return CompactionResult(messages, False, 0, 0)

    tail_start = _safe_tail_start(messages, protect_tail)
    if tail_start <= 1:
        return CompactionResult(messages, False, 0, 0)

    older = messages[:tail_start]
    tail = messages[tail_start:]

    # CRITICAL: capture deterministic working state & verbatim user corrections BEFORE pruning!
    working_state = build_working_state_brief(
        messages, mmu_snapshot=mmu_snapshot.strip(), strategy_context=strategy_context.strip(),
    )
    transcript = _render_for_summary(older)

    summary_text = ""
    summary_error = ""
    comp_api_calls = 0
    comp_prompt_tokens = 0
    comp_completion_tokens = 0
    comp_cached_tokens = 0
    if client is not None and transcript.strip():
        req: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": _SUMMARY_PROMPT},
                {"role": "user", "content": transcript},
            ],
            "max_tokens": 768,
            "temperature": 0.1,
        }
        eb = build_auxiliary_thinking_kwargs(
            model,
            base_url=base_url or None,
            enable_thinking=False,
            effort="off",
            reasoning_budget=0,
        )
        if eb:
            req["extra_body"] = eb
        try:
            comp_api_calls = 1
            resp = client.chat.completions.create(**req)
            usage = getattr(resp, "usage", None)
            if usage is not None:
                comp_prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                comp_completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                details = getattr(usage, "prompt_tokens_details", None)
                if details is not None:
                    comp_cached_tokens = int(getattr(details, "cached_tokens", 0) or 0)
                else:
                    comp_cached_tokens = int(getattr(usage, "cached_tokens", 0) or 0)
            if resp and getattr(resp, "choices", None):
                summary_text = str(resp.choices[0].message.content or "").strip()
            if not summary_text:
                summary_error = "empty compaction summary response"
        except Exception as exc:
            summary_text = ""
            summary_error = f"{type(exc).__name__}: {exc}"

        if summary_error and not allow_deterministic_fallback:
            # Never silently discard older messages when the requested summarizer failed!
            return CompactionResult(
                messages,
                False,
                0,
                0,
                error=summary_error,
                api_calls=comp_api_calls,
                prompt_tokens=comp_prompt_tokens,
                completion_tokens=comp_completion_tokens,
                cached_tokens=comp_cached_tokens,
            )

    # Give deterministic / emergency fallback a wider budget for standing user constraints
    user_budget = 2_800 if summary_text else 4_800
    user_items = _extract_user_instructions(older, max_chars=user_budget)

    handoff_parts = ["[Compacted session context]", working_state]
    if has_local_only_marker(*(m.get("content") for m in older if m.get("role") == "user")):
        handoff_parts.append("[local-only]")
    if archive_store is not None:
        try:
            journals = archive_store.list_entries(limit=3, tool_name="patch_write_receipts")
        except (OSError, sqlite3.Error):
            journals = []
            handoff_parts.append("[Patch writer evidence] The session archive could not be queried during compaction.")
        if journals:
            handles = ", ".join(item["digest"] for item in journals)
            handoff_parts.append(
                "[Patch writer evidence]\nUse read_archive with these journal digests to retrieve historical "
                f"file SHA-256 receipts. Newest journal first: {handles}"
            )
    if user_items:
        try:
            recall = relevant_read(messages, _message_text(next(
                (m for m in reversed(messages) if m.get("role") == "user"), {}
            )), before=tail_start, archive_store=archive_store)
        except (OSError, sqlite3.Error):
            recall = None
        if recall:
            handoff_parts.append(recall[1])
        handoff_parts.append("[User instructions & corrections]\n" + "\n".join(f"- {u}" for u in user_items))
    if summary_text:
        handoff_parts.append(f"[Semantic progress checklist]\n{summary_text}")
    handoff_msg = {"role": "user", "content": "\n\n".join(handoff_parts)}

    new_messages = [handoff_msg, *tail]
    return CompactionResult(
        messages=new_messages,
        compacted=True,
        removed_count=len(older),
        summary_chars=len(handoff_msg["content"]),
        error=summary_error,
        api_calls=comp_api_calls,
        prompt_tokens=comp_prompt_tokens,
        completion_tokens=comp_completion_tokens,
        cached_tokens=comp_cached_tokens,
    )
