"""Deterministic smart terminal output distillation backed by EpochArchiveStore.

Compresses huge noisy test/build/compiler logs down to high-signal errors,
failing tests, tracebacks, and summary lines while archiving 100% of verbatim
bytes for lossless `read_archive(digest=...)` recall.
"""

from __future__ import annotations

import re
from typing import Optional

from darkwing.config import env_flag
from darkwing.core.epoch_archive import EpochArchiveStore

DEFAULT_DISTILL_MIN_CHARS = 3_500
_ERROR_LINE_RE = re.compile(
    r"(?:^FAILED\b|^ERROR\b|^E\s+|Traceback\s+\(most\s+recent|\bAssertionError\b|\bSyntaxError\b|"
    r"\bTypeError\b|\bValueError\b|\bImportError\b|\bModuleNotFoundError\b|:\s*error[\[:\s]|"
    r"\bFAIL\b|\bpanic:|^\s*>\s+assert\b|===+\s*(?:FAILURES|ERRORS|short test summary))",
    re.IGNORECASE,
)
_SUMMARY_LINE_RE = re.compile(
    r"(?:\b\d+\s+(?:passed|failed|error|errors|warning|warnings)\b|Found\s+\d+\s+error|Exit\s+code:)",
    re.IGNORECASE,
)


def distill_enabled() -> bool:
    return env_flag("DARKWING_DISTILL_OUTPUT", default=True)


def distill_terminal_output(
    command: str,
    raw_output: str,
    exit_code: int,
    *,
    store: Optional[EpochArchiveStore] = None,
    min_chars: int = DEFAULT_DISTILL_MIN_CHARS,
) -> tuple[str, Optional[str]]:
    """Return ``(display_text, digest_or_none)``. Untouched when below ``min_chars``."""
    if not distill_enabled() or not raw_output or len(raw_output) < min_chars:
        return raw_output, None

    digest: Optional[str] = None
    if store is not None:
        digest = store.put("terminal", raw_output)

    lines = raw_output.splitlines()
    char_budget = 6_000

    # Two-pass priority selection so failure #1 in a huge log can never starve
    # failures in the middle/tail or the final short test summary.
    priority_idx: set[int] = set()
    context_idx: set[int] = set()

    # Pass 1 (highest priority): every error/failure/summary line + final 18 lines
    for i, ln in enumerate(lines):
        if _ERROR_LINE_RE.search(ln) or _SUMMARY_LINE_RE.search(ln):
            priority_idx.add(i)
            for j in range(max(0, i - 1), min(len(lines), i + 3)):
                context_idx.add(j)
    for i in range(max(0, len(lines) - 18), len(lines)):
        priority_idx.add(i)

    # First 8 header lines go into context pass
    for i in range(min(8, len(lines))):
        context_idx.add(i)

    chosen: set[int] = set()
    used = 0
    # Reserve budget for high-signal lines first (tail summary + all failures)
    tail_start = max(0, len(lines) - 18)
    tail_lines = [i for i in sorted(priority_idx) if i >= tail_start]
    body_errors = [i for i in sorted(priority_idx) if i < tail_start]
    for i in (*tail_lines, *body_errors):
        ln_len = min(len(lines[i]), 240) + 1
        if used + ln_len <= char_budget or i >= len(lines) - 10:
            chosen.add(i)
            used += ln_len

    # Fill remaining budget with surrounding context & header lines
    for i in sorted(context_idx - chosen):
        ln_len = min(len(lines[i]), 240) + 1
        if used + ln_len > char_budget:
            continue
        chosen.add(i)
        used += ln_len

    ordered = sorted(chosen)
    selected: list[str] = []
    prev_i = -1
    for i in ordered:
        if prev_i >= 0 and i > prev_i + 1:
            selected.append(f"... ({i - prev_i - 1} lines omitted) ...")
        selected.append(lines[i][:240])
        prev_i = i

    short = digest[:12] if digest else ""
    footer = (
        f"\n[Distilled terminal output: {len(raw_output):,} chars -> {used:,} chars | exit_code={exit_code} | "
        f"full verbatim log preserved: read_archive(digest='{short}', mode='read'|'search', ...)]"
        if short
        else f"\n[Distilled terminal output: {len(raw_output):,} chars -> {used:,} chars | exit_code={exit_code}]"
    )
    return "\n".join(selected) + footer, digest
