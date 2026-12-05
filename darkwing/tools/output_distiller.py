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
    selected: list[str] = []
    seen_idx: set[int] = set()

    # Keep first 10 lines for command header/platform context
    for i in range(min(10, len(lines))):
        seen_idx.add(i)

    # Keep every error/failure/traceback line + 2 lines of surrounding context
    for i, ln in enumerate(lines):
        if _ERROR_LINE_RE.search(ln) or _SUMMARY_LINE_RE.search(ln):
            for j in range(max(0, i - 1), min(len(lines), i + 3)):
                seen_idx.add(j)

    # Keep last 20 lines for final summary/exit status
    for i in range(max(0, len(lines) - 20), len(lines)):
        seen_idx.add(i)

    ordered = sorted(seen_idx)
    prev_i = -1
    char_budget = 2_400
    used = 0
    for i in ordered:
        if prev_i >= 0 and i > prev_i + 1:
            selected.append(f"... ({i - prev_i - 1} lines omitted) ...")
        ln = lines[i][:240]
        if used + len(ln) > char_budget and i < len(lines) - 8:
            continue
        selected.append(ln)
        used += len(ln) + 1
        prev_i = i

    short = digest[:12] if digest else ""
    footer = (
        f"\n[Distilled terminal output: {len(raw_output):,} chars -> {used:,} chars | exit_code={exit_code} | "
        f"full verbatim log preserved: read_archive(digest='{short}', mode='read'|'search', ...)]"
        if short
        else f"\n[Distilled terminal output: {len(raw_output):,} chars -> {used:,} chars | exit_code={exit_code}]"
    )
    return "\n".join(selected) + footer, digest
