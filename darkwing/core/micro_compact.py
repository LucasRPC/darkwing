"""KV-cache-safe micro-compaction of superseded reads + deterministic working-state brief."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
from typing import Any, Sequence

from darkwing.config import env_flag
from darkwing.core.epoch_archive import archive_batch
from darkwing.core.evidence import SessionEvidence
from darkwing.core.receipts import archive_summary, decode_tool_receipt, edited_paths, failed, failure_detail

_ARCHIVE_DIGEST_RE = re.compile(r"read_archive\(digest='([0-9a-f]{8,64})'", re.IGNORECASE)
_STUB_PREFIXES = ("[Superseded read_file", "[Archived tool output", "[Masked observation")


@dataclass(frozen=True)
class MicroCompactResult:
    messages: list[dict[str, Any]]
    compacted_count: int
    chars_reclaimed: int
    superseded_paths: tuple[str, ...]


def micro_compact_enabled() -> bool:
    return env_flag("DARKWING_MICRO_COMPACT", default=True)


def _norm_path(raw: str) -> str:
    p = (raw or "").strip().strip("'\"")
    if not p:
        return ""
    return os.path.normcase(os.path.normpath(p.replace("\\", "/")))


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            v = json.loads(raw)
            return v if isinstance(v, dict) else {}
        except Exception:
            return {}
    return {}


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(x.get("text") or "") for x in content if isinstance(x, dict))
    return ""


def _tool_call_index(messages: Sequence[dict[str, Any]]) -> dict[str, tuple[str, dict[str, Any]]]:
    mapping: dict[str, tuple[str, dict[str, Any]]] = {}
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            tid = str(tc.get("id") or "")
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            if tid and name:
                args = _parse_args(fn.get("arguments"))
                if name == "tool_call":
                    from darkwing.tools.registry import unwrap_deferred_tool_call
                    name, args = unwrap_deferred_tool_call(args)
                mapping[tid] = (name, args)
    return mapping


def _complete_read(data: Any) -> bool:
    return (isinstance(data, dict) and isinstance(data.get("content"), str) and not failed(data)
            and not data.get("truncated") and not data.get("partial_line")
            and data.get("start_line", 1) == 1 and data.get("end_line") == data.get("total_lines"))


def micro_compact_superseded_reads(
    messages: list[dict[str, Any]],
    *,
    min_item_chars: int = 800,
    epoch_trigger_chars: int = 4_000,
    protect_tail: int = 4,
) -> MicroCompactResult:
    """Fold older ``read_file`` outputs whose file was later re-read, patched, or overwritten.

    Epoch-gated (fires only once reclaimable chars >= ``epoch_trigger_chars``) so the
    local llama.cpp KV prefix stays hot between epochs.
    """
    if not micro_compact_enabled() or len(messages) <= protect_tail + 1:
        return MicroCompactResult(messages, 0, 0, ())

    cutoff = max(0, len(messages) - max(0, int(protect_tail)))
    pending_calls: dict[str, tuple[str, dict[str, Any]]] = {}

    # Decode a replacement only when there is an older, foldable observation.
    pending_paths: set[str] = set()
    latest_touch: dict[str, tuple[int, str]] = {}
    read_entries: list[tuple[int, tuple[str, ...], str, int]] = []  # (msg_idx, norm_paths, display_label, len)

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            pending_calls.update(_tool_call_index([msg]))
            continue
        if role != "tool":
            continue
        tid = str(msg.get("tool_call_id") or "")
        tname, args = pending_calls.pop(tid, (str(msg.get("name") or ""), {}))
        content = msg.get("content")
        if not isinstance(content, str):
            continue

        if tname == "read_file":
            raw_list: list[str] = []
            if isinstance(args.get("paths"), list) and args["paths"]:
                raw_list = [str(p) for p in args["paths"] if str(p).strip()]
            elif args.get("path"):
                raw_list = [str(args.get("path") or "")]
            norm_list = [np for np in (_norm_path(p) for p in raw_list) if np]
            if norm_list:
                if not pending_paths.isdisjoint(norm_list):
                    data = decode_tool_receipt(content, history=True)
                    pages = data.get("files", [data] if len(norm_list) == 1 else [])
                    if isinstance(pages, list) and not failed(data):
                        for np, page in zip(norm_list, pages):
                            if _complete_read(page):
                                latest_touch[np] = (idx, "re-read")
                if idx < cutoff and len(content) >= min_item_chars and not content.startswith(_STUB_PREFIXES):
                    label = raw_list[0] if len(raw_list) == 1 else ", ".join(raw_list[:4])
                    read_entries.append((idx, tuple(norm_list), label, len(content)))
                    pending_paths.update(norm_list)
        elif pending_paths and tname in ("write_file", "patch", "code_mode"):
            data = decode_tool_receipt(content, history=True)
            if not data.get("savepoint_rollbacks"):
                for path in edited_paths(tname, args, data):
                    latest_touch[_norm_path(path)] = (idx, tname)

    candidates: list[tuple[int, str, str, int]] = []
    reclaimable = 0
    for idx, norm_paths, raw_p, clen in read_entries:
        touches = [latest_touch.get(np, (-1, "")) for np in norm_paths]
        if all(last_idx > idx for last_idx, _ in touches):
            reason = touches[-1][1]
            candidates.append((idx, raw_p, reason, clen))
            reclaimable += clen

    if not candidates or reclaimable < epoch_trigger_chars:
        return MicroCompactResult(messages, 0, 0, ())

    updated = list(messages)
    reclaimed = 0
    paths_folded: list[str] = []
    for idx, raw_p, reason, clen in candidates:
        stub = (
            f"[Superseded read_file output for {raw_p!r} ({clen:,} chars) — "
            f"file was later modified/re-read via {reason}; re-read if needed]"
        )
        cp = dict(messages[idx])
        cp["content"] = stub
        updated[idx] = cp
        reclaimed += max(0, clen - len(stub))
        if raw_p not in paths_folded:
            paths_folded.append(raw_p)

    return MicroCompactResult(updated, len(candidates), reclaimed, tuple(paths_folded))


def mask_aged_observations(
    messages: list[dict[str, Any]],
    archive_store: Any = None,
    *,
    protect_tail: int = 6,
    min_item_chars: int = 800,
) -> MicroCompactResult:
    """Archive older observations without a model call.

    Replaces bulky older tool outputs before the protected tail with structural stubs
    preserving tool name, target path/command, exit code, first error line, and an exact
    `read_archive(digest=...)` recall handle while leaving every user instruction, late
    correction, assistant decision, and tool invocation 100% verbatim.
    """
    if archive_store is None or len(messages) <= protect_tail + 2:
        return MicroCompactResult(messages, 0, 0, ())

    cutoff = max(1, len(messages) - max(2, int(protect_tail)))
    # Never orphan a `tool` message from its parent assistant `tool_calls`
    while cutoff > 1 and isinstance(messages[cutoff], dict) and messages[cutoff].get("role") == "tool":
        cutoff -= 1
    if cutoff <= 1:
        return MicroCompactResult(messages, 0, 0, ())

    pending_calls: dict[str, tuple[str, dict[str, Any]]] = {}
    updated = list(messages)
    pending: list[tuple[int, str, str, str]] = []

    for idx in range(cutoff):
        msg = messages[idx]
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            pending_calls.update(_tool_call_index([msg]))
            continue
        if role != "tool":
            continue
        tid = str(msg.get("tool_call_id") or "")
        tname, args = pending_calls.pop(tid, (str(msg.get("name") or "tool"), {}))
        content = msg.get("content")
        if not isinstance(content, str) or len(content) < min_item_chars:
            continue
        if content.startswith(_STUB_PREFIXES):
            continue
        # Never mask pinned instruction docs
        if tname == "read_file" and any(k in content[:300] for k in ("SKILL.md", "DARKWING.md", "REVIEW.md")):
            continue

        # Extract high-signal structural metadata from JSON receipts
        target = ""
        if isinstance(args.get("path"), str) and args["path"].strip():
            target = args["path"].strip()
        elif isinstance(args.get("command"), str) and args["command"].strip():
            target = args["command"].strip()[:72]
        elif isinstance(args.get("pattern"), str) and args["pattern"].strip():
            target = args["pattern"].strip()[:48]

        pending.append((idx, tname, target, content))

    if not pending:
        return MicroCompactResult(messages, 0, 0, ())

    # A handle printed inside a file or linked by a tool may refer to different bytes.
    digests = archive_batch(archive_store, [(name, text) for _, name, _, text in pending])
    masked_count = 0
    reclaimed = 0
    masked_targets: list[str] = []
    for (idx, tname, target, content), stored in zip(pending, digests):
        digest = stored[:12]
        parsed = decode_tool_receipt(content, history=True)
        meta = f"{len(content):,} chars"
        if "exit_code" in parsed:
            meta += f", exit={parsed['exit_code']}"
        recall = f" | exact bytes: read_archive(digest='{digest}', mode='read'|'search')"
        tgt_s = f" {target!r}" if target else ""
        stub = f"[Masked observation ({tname}{tgt_s}; {meta}){recall}]{archive_summary(parsed)}"
        if len(stub) >= len(content):
            continue
        cp = dict(messages[idx])
        cp["content"] = stub
        updated[idx] = cp
        masked_count += 1
        reclaimed += len(content) - len(stub)
        if target and target not in masked_targets:
            masked_targets.append(target)

    if masked_count == 0:
        return MicroCompactResult(messages, 0, 0, ())
    return MicroCompactResult(updated, masked_count, reclaimed, tuple(masked_targets))


def relevant_read(
    messages: Sequence[dict[str, Any]], goal: str, *, archive_store: Any = None, mmu: Any = None,
    before: int | None = None,
) -> tuple[int, str] | None:
    """Recover one historical source line for a named file, never an entire old read.

    During compaction only reads being evicted qualify. On resume only hidden reads qualify.
    A later read, edit or restore supersedes that source, even across tool wrappers.
    """
    if "." not in goal or not messages:
        return None
    names = {_norm_path(s.rstrip(".")) for s in re.findall(r"[\w./\\-]+\.[\w.-]+", goal)}
    if not names:
        return None
    start = max(0, len(messages) - 240)
    calls: dict = {}
    candidates: dict[str, tuple[int, str]] = {}
    for i, msg in enumerate(messages[start:], start):
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            calls.update(_tool_call_index([msg]))
        if msg.get("role") != "tool":
            continue
        name, args = calls.pop(str(msg.get("tool_call_id") or ""), (msg.get("name"), {}))
        text = msg.get("content")
        if not isinstance(text, str):
            continue
        if candidates and name in ("patch", "write_file", "code_mode"):
            data = decode_tool_receipt(text, history=True)
            if data.get("savepoint_rollbacks"):
                candidates.clear()
            for path in edited_paths(name, args, data):
                key = _norm_path(path)
                for old in list(candidates):
                    if key == old or key.endswith(os.sep + old) or old.endswith(os.sep + key):
                        del candidates[old]
        if name == "read_file":
            key = _norm_path(str(args.get("path") or ""))
            if key and (key in names or os.path.basename(key) in names):
                candidates[key] = (i, text)
    if len(candidates) != 1:
        return None
    path, (index, text) = next(iter(candidates.items()))
    if before is not None and index >= before:
        return None
    hidden = text.startswith(("[Masked observation", "[Archived tool output"))
    if hidden:
        handle = _ARCHIVE_DIGEST_RE.search(text)
        if archive_store is None or not handle:
            return None
        page = archive_store.read_page(handle[1], limit=32000)
        if page.get("has_more") or page.get("tool_name") not in ("read_file", "tool_call"):
            return None
        text = page.get("content", "")
    data = decode_tool_receipt(text, history=True)
    blob = data.get("_paged_to_ram")
    if isinstance(blob, str) and mmu is not None:
        data = decode_tool_receipt(mmu.get_blob(blob) or "")
    elif not hidden and before is None:
        return None
    body = data.get("content")
    if failed(data) or not isinstance(body, str):
        return None
    terms = {s.casefold() for s in re.findall(r"\w{4,}", goal)} - set(re.findall(r"\w+", path.casefold()))
    lines = (line.strip() for line in body[:32000].splitlines() if line.strip())
    best = max(lines, key=lambda line: len(terms.intersection(re.findall(r"\w+", line.casefold()))), default="")
    if not best:
        return None
    from darkwing.tools.file_safety import redact_secrets
    excerpt, _ = redact_secrets(best, path=path)
    return index, f"Historical excerpt from {path[:96]} (recheck before editing) {excerpt[:220]!r}"


def build_working_state_brief(
    messages: Sequence[dict[str, Any]], *, max_chars: int = 1800, mmu_snapshot: str = "", strategy_context: str = "",
) -> str:
    """Deterministic working-state brief captured BEFORE compaction pruning.

    Preserves active user goal, modified files (incl. V4A patches), recent terminal exit codes,
    lossless archive digests, and saved memory notes.
    """
    calls: dict = {}
    user_goals: list[str] = []
    evidence = SessionEvidence()
    failed_attempts: list[str] = []
    digests: list[str] = []
    memory_notes: list[str] = []
    carried_checks: list[str] = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            calls.update(_tool_call_index([msg]))
        elif role == "user":
            txt = _extract_text(msg.get("content")).strip()
            if txt.startswith("[Compacted session context]"):
                # Carry forward deterministic evidence & archive handles across repeated compactions
                for m in _ARCHIVE_DIGEST_RE.finditer(txt):
                    d = m.group(1)[:12]
                    if d not in digests:
                        digests.append(d)
                for line in txt.splitlines():
                    s_line = line.strip()
                    if s_line.startswith("- Archived outputs"):
                        for h in re.findall(r"\b[0-9a-f]{12,64}\b", s_line):
                            if h[:12] not in digests:
                                digests.append(h[:12])
                    elif s_line.startswith(("- Last recorded check:", "- Unresolved", "- Failed / rejected")):
                        if s_line not in carried_checks:
                            carried_checks.append(s_line[:180])
                    elif not mmu_snapshot and s_line.startswith("- Goal:"):
                        goal_txt = s_line[len("- Goal:"):].strip()
                        if goal_txt and not user_goals:
                            user_goals.append(goal_txt[:220])
            elif not mmu_snapshot:
                if txt.startswith("[Fresh-Context Bug Audit — FAIL") or txt.startswith("[Pre-Finish Verification Gate]"):
                    first_issue = next(
                        (ln.strip()[:140] for ln in txt.splitlines()[1:] if ln.strip().startswith("-")),
                        txt[:140].replace("\n", " "),
                    )
                    entry = f"gate/audit rejected: {first_issue}"
                    if entry not in failed_attempts:
                        failed_attempts.append(entry)
                elif txt:
                    user_goals.append(txt[:220].replace("\n", " "))
        elif role == "tool":
            tid = str(msg.get("tool_call_id") or "")
            tname, args = calls.pop(tid, (str(msg.get("name") or ""), {}))
            txt = _extract_text(msg.get("content"))

            if txt.startswith(_STUB_PREFIXES) or tname in ("terminal", "code_mode"):
                for m in _ARCHIVE_DIGEST_RE.finditer(txt):
                    d = m.group(1)[:12]
                    if d not in digests:
                        digests.append(d)

            if tname not in ("patch", "write_file", "code_mode", "terminal", "memory", "web_inspect"):
                continue
            data = decode_tool_receipt(txt, history=True)
            output_digest = data.get("archive_digest")
            if isinstance(output_digest, str) and re.fullmatch(r"[0-9a-f]{12,64}", output_digest):
                if output_digest[:12] not in digests:
                    digests.append(output_digest[:12])
            evidence.observe(tname, args, data)
            if tname == "memory" and data.get("success") is True and args.get("action") in ("add", "replace"):
                note = str(args.get("content") or "").strip()[:120]
                if note and note not in memory_notes:
                    memory_notes.append(note)
            if not mmu_snapshot and tname not in ("terminal", "web_inspect") and failed(data):
                target = args.get("path") or tname
                entry = f"{target}: {failure_detail(data) or 'failed'}"
                if entry not in failed_attempts:
                    failed_attempts.append(entry)

    edited_files = list(evidence.files)
    term_runs, last_edit = evidence.commands, evidence.last_edit

    lines: list[str] = [] if mmu_snapshot else ["[Working state]"]
    if user_goals:
        lines.append(f"- Goal: {user_goals[-1]}")
    if edited_files and not mmu_snapshot:
        lines.append("- Edited files: " + ", ".join(edited_files[-12:]))
    unresolved = evidence.unresolved()
    if unresolved:
        lines.extend("- " + failure for failure in unresolved)
    elif status := evidence.summary():
        lines.append("- Last recorded check: " + status)
    elif carried_checks:
        lines.extend(carried_checks[-3:])
    if evidence.recovery:
        lines.append("- " + evidence.recovery)
    if digests:
        # Place archive recall handles BEFORE routine command lists so max_chars truncation never drops them.
        lines.append("- Archived outputs (exact bytes via read_archive): " + ", ".join(digests[-12:]))
    if term_runs:
        # Spend the existing handoff budget on open problems before routine passes.
        start = max(0, len(term_runs) - (3 if unresolved else 5))
        if last_edit is None:
            lines.append("- Recent commands: " + "; ".join(term_runs[start:]))
        else:
            if last_edit > start:
                lines.append("- Before last edit: " + "; ".join(term_runs[start:last_edit]))
            lines.append("- After last edit: " + ("; ".join(term_runs[max(start, last_edit):]) or "no recorded commands"))
    if failed_attempts and not mmu_snapshot:
        lines.append("- Failed / rejected (do not repeat): " + "; ".join(failed_attempts[-6:]))
    if memory_notes:
        lines.append("- Saved memories: " + "; ".join(memory_notes[-4:]))

    brief = "\n".join(lines)
    strat = f"- Strategy status: {strategy_context.strip()}" if strategy_context and strategy_context.strip() else ""
    if strat:
        strat = strat[:max_chars]
        budget = max(0, max_chars - len(strat) - (1 if brief else 0))
        if len(brief) > budget:
            brief = (brief[: budget - 3] + "...") if budget >= 3 else brief[:budget]
        body = f"{brief}\n{strat}" if brief else strat
    else:
        if len(brief) > max_chars:
            brief = brief[: max_chars - 3] + "..."
        body = brief
    return "\n".join(part for part in (mmu_snapshot, body) if part)
