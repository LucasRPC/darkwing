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
from darkwing.tools.file_safety import redact_secrets

DEFAULT_DISTILL_MIN_CHARS = 3_500
DEFAULT_CLEAN_OUTPUT_MAX_CHARS = 24_000
_ERROR_LINE_RE = re.compile(
    r"(?:^FAILED\b|^ERROR\b|^E\s+|Traceback\s+\(most\s+recent|\bAssertionError\b|\bSyntaxError\b|"
    r"\bTypeError\b|\bValueError\b|\bImportError\b|\bModuleNotFoundError\b|:\s*error[\[:\s]|"
    r"\bFAIL\b|\bpanic:|^\s*>\s+assert\b|===+\s*(?:FAILURES|ERRORS|short test summary))",
    re.IGNORECASE | re.MULTILINE,
)
_SUMMARY_LINE_RE = re.compile(
    r"(?:\b\d+\s+(?:passed|failed|error|errors|warning|warnings)\b|Found\s+\d+\s+error|Exit\s+code:)",
    re.IGNORECASE,
)


def distill_enabled() -> bool:
    return env_flag("DARKWING_DISTILL_OUTPUT", default=True)


def _page_clean_output(
    raw_output: str,
    exit_code: int,
    *,
    digest: Optional[str],
    limit: int = DEFAULT_CLEAN_OUTPUT_MAX_CHARS,
) -> str:
    """Line-aligned head+tail window for huge clean (`exit_code==0`) outputs (never strips normal stdout)."""
    lines = raw_output.splitlines()
    total_lines = len(lines)
    head_budget = limit * 2 // 3
    tail_budget = max(2_000, limit - head_budget)

    head_lines: list[str] = []
    used_h = 0
    for ln in lines:
        if used_h + len(ln) + 1 > head_budget and head_lines:
            break
        head_lines.append(ln)
        used_h += len(ln) + 1

    tail_lines: list[str] = []
    used_t = 0
    for ln in reversed(lines[len(head_lines):]):
        if used_t + len(ln) + 1 > tail_budget and tail_lines:
            break
        tail_lines.append(ln)
        used_t += len(ln) + 1
    tail_lines.reverse()

    cut_start = len(head_lines) + 1
    cut_end = max(cut_start, total_lines - len(tail_lines))
    short = digest[:12] if digest else ""
    recall = (
        f" | full verbatim output preserved: read_archive(digest='{short}', start_line={cut_start}, max_lines=200) "
        f"or read_archive(digest='{short}', mode='search', query='...')"
        if short
        else ""
    )
    head_str = "\n".join(head_lines) if head_lines else raw_output[:head_budget]
    tail_str = "\n".join(tail_lines) if tail_lines else raw_output[-tail_budget:]
    omitted_chars = max(0, len(raw_output) - len(head_str) - len(tail_str))
    omitted_tok = (omitted_chars + 3) // 4
    return (
        f"{head_str}\n"
        f"[... Paged clean terminal output: {len(raw_output):,} chars -> lines {cut_start}-{cut_end} of {total_lines} "
        f"(~{omitted_tok:,} tokens) omitted | exit_code={exit_code}{recall} ...]\n"
        f"{tail_str}"
    )


def distill_terminal_output(
    command: str,
    raw_output: str,
    exit_code: int,
    *,
    store: Optional[EpochArchiveStore] = None,
    min_chars: int = DEFAULT_DISTILL_MIN_CHARS,
    clean_max_chars: Optional[int] = None,
) -> tuple[str, Optional[str]]:
    """Return ``(display_text, digest_or_none)``.

    Clean (`exit_code == 0`, error-free) outputs stay verbatim up to ``clean_max_chars`` (24 KB
    by default, or ``min_chars`` when explicitly lowered by caller) so inspection/extraction
    commands are never shredded into error-only snippets, while still archiving outputs above
    ``min_chars`` losslessly when a store is attached. Failing or error-bearing logs above
    ``min_chars`` (3.5 KB) use two-pass priority error distillation.
    """
    if not distill_enabled() or not raw_output:
        clean_raw, _ = redact_secrets(raw_output) if raw_output else (raw_output, 0)
        return clean_raw, None

    raw_output, _ = redact_secrets(raw_output)

    effective_clean_cap = (
        int(clean_max_chars)
        if clean_max_chars is not None
        else (min_chars if min_chars < DEFAULT_DISTILL_MIN_CHARS else DEFAULT_CLEAN_OUTPUT_MAX_CHARS)
    )
    has_error_signal = (int(exit_code) != 0) or bool(_ERROR_LINE_RE.search(raw_output))
    if not has_error_signal:
        digest = store.put("terminal", raw_output) if (store is not None and len(raw_output) >= min_chars) else None
        if len(raw_output) <= effective_clean_cap:
            return raw_output, digest
        return _page_clean_output(raw_output, exit_code, digest=digest, limit=effective_clean_cap), digest

    if len(raw_output) < min_chars:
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
