"""KV-cache-safe micro-compaction of superseded reads + deterministic working-state brief."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
from typing import Any, Sequence

from darkwing.config import env_flag
from darkwing.tools.turn_undo import extract_v4a_paths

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
                mapping[tid] = (name, _parse_args(fn.get("arguments")))
    return mapping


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

    calls = _tool_call_index(messages)
    cutoff = max(0, len(messages) - max(0, int(protect_tail)))

    # Record latest touch index per normalized file path
    latest_touch: dict[str, tuple[int, str]] = {}
    read_entries: list[tuple[int, tuple[str, ...], str, int]] = []  # (msg_idx, norm_paths, display_label, len)

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        tid = str(msg.get("tool_call_id") or "")
        tname, args = calls.get(tid, (str(msg.get("name") or ""), {}))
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
                for np in norm_list:
                    latest_touch[np] = (idx, "re-read")
                if idx < cutoff and len(content) >= min_item_chars and not content.startswith(_STUB_PREFIXES):
                    label = raw_list[0] if len(raw_list) == 1 else ", ".join(raw_list[:4])
                    read_entries.append((idx, tuple(norm_list), label, len(content)))
        elif tname in ("write_file", "patch"):
            paths: list[str] = []
            if isinstance(args.get("path"), str) and args["path"].strip():
                paths.append(args["path"].strip())
            if tname == "patch" and isinstance(args.get("patch"), str):
                paths.extend(extract_v4a_paths(args["patch"]))
            for raw_p in paths:
                np = _norm_path(raw_p)
                if np:
                    latest_touch[np] = (idx, tname)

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
    """Lossless JetBrains-style observation masking (<1ms, 0 LLM calls, zero hallucination).

    Replaces bulky older tool outputs before the protected tail with 1-line structural stubs
    preserving tool name, target path/command, exit code, first error line, and an exact
    `read_archive(digest=...)` recall handle while leaving every user instruction, late
    correction, assistant decision, and tool invocation 100% verbatim.
    """
    if len(messages) <= protect_tail + 2:
        return MicroCompactResult(messages, 0, 0, ())

    cutoff = max(1, len(messages) - max(2, int(protect_tail)))
    # Never orphan a `tool` message from its parent assistant `tool_calls`
    while cutoff > 1 and isinstance(messages[cutoff], dict) and messages[cutoff].get("role") == "tool":
        cutoff -= 1
    if cutoff <= 1:
        return MicroCompactResult(messages, 0, 0, ())

    calls = _tool_call_index(messages)
    updated = list(messages)
    pending: list[tuple[int, str, str, list[str], str, str]] = []
    need_archive: list[tuple[int, str, str]] = []

    for idx in range(cutoff):
        msg = messages[idx]
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        content = msg.get("content")
        if not isinstance(content, str) or len(content) < min_item_chars:
            continue
        if content.startswith(_STUB_PREFIXES):
            continue
        tid = str(msg.get("tool_call_id") or "")
        tname, args = calls.get(tid, (str(msg.get("name") or "tool"), {}))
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

        meta_parts: list[str] = [f"{len(content):,} chars"]
        parsed: dict[str, Any] = {}
        if content.lstrip().startswith("{"):
            try:
                obj = json.loads(content.partition("\n\n[STREAMED SCAR-TISSUE MEMORY]\n")[0])
                if isinstance(obj, dict):
                    parsed = obj
            except Exception:
                parsed = {}
        if "exit_code" in parsed:
            meta_parts.append(f"exit={parsed['exit_code']}")
        if parsed.get("error"):
            err_line = str(parsed["error"]).splitlines()[0][:100]
            meta_parts.append(f"err={err_line!r}")
        elif parsed.get("exit_code") not in (None, 0) and isinstance(parsed.get("output"), str):
            raw_lines = [ln.strip() for ln in parsed["output"].splitlines() if ln.strip()]
            if raw_lines:
                meta_parts.append(f"tail={raw_lines[-1][:100]!r}")

        digest = ""
        m_dig = _ARCHIVE_DIGEST_RE.search(content)
        if m_dig:
            digest = m_dig.group(1)[:12]
        elif isinstance(parsed.get("archive_digest"), str) and parsed["archive_digest"].strip():
            digest = parsed["archive_digest"].strip()[:12]
        elif archive_store is not None:
            need_archive.append((len(pending), tname, content))

        pending.append((idx, tname, target, meta_parts, content, digest))

    if not pending:
        return MicroCompactResult(messages, 0, 0, ())

    archived_digests: dict[int, str] = {}
    if need_archive and archive_store is not None:
        try:
            if hasattr(archive_store, "put_many"):
                digs = archive_store.put_many([(tname, content) for _, tname, content in need_archive])
                for (p_pos, _, _), d in zip(need_archive, digs):
                    d_str = str(d or "").strip()[:12]
                    if d_str:
                        archived_digests[p_pos] = d_str
            else:
                for p_pos, tname, content in need_archive:
                    d_str = str(archive_store.put(tname, content) or "").strip()[:12]
                    if d_str:
                        archived_digests[p_pos] = d_str
        except Exception:
            pass

    masked_count = 0
    reclaimed = 0
    masked_targets: list[str] = []
    for p_pos, (idx, tname, target, meta_parts, content, existing_digest) in enumerate(pending):
        digest = existing_digest or archived_digests.get(p_pos, "")
        # Strict lossless invariant: never mask an observation without a confirmed archive recall handle.
        if not digest:
            continue
        recall = f" | exact bytes: read_archive(digest='{digest}', mode='read'|'search')"
        tgt_s = f" {target!r}" if target else ""
        stub = f"[Masked observation ({tname}{tgt_s}; {', '.join(meta_parts)}){recall}]"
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


def build_working_state_brief(messages: Sequence[dict[str, Any]], *, max_chars: int = 1800) -> str:
    """Deterministic working-state brief captured BEFORE compaction pruning.

    Preserves active user goal, modified files (incl. V4A patches), recent terminal exit codes,
    lossless archive digests, and saved memory notes.
    """
    calls = _tool_call_index(messages)
    user_goals: list[str] = []
    edited_files: list[str] = []
    term_runs: list[str] = []
    failed_attempts: list[str] = []
    digests: list[str] = []
    memory_notes: list[str] = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "user":
            txt = _extract_text(msg.get("content")).strip()
            if txt.startswith("[Fresh-Context Bug Audit — FAIL") or txt.startswith("[Pre-Finish Verification Gate]"):
                first_issue = next(
                    (ln.strip()[:140] for ln in txt.splitlines()[1:] if ln.strip().startswith("-")),
                    txt[:140].replace("\n", " "),
                )
                entry = f"gate/audit rejected: {first_issue}"
                if entry not in failed_attempts:
                    failed_attempts.append(entry)
            elif txt and not txt.startswith("[Compacted session context]"):
                user_goals.append(txt[:220].replace("\n", " "))
        elif role == "tool":
            tid = str(msg.get("tool_call_id") or "")
            tname, args = calls.get(tid, (str(msg.get("name") or ""), {}))
            txt = _extract_text(msg.get("content"))

            for m in _ARCHIVE_DIGEST_RE.finditer(txt):
                d = m.group(1)[:12]
                if d not in digests:
                    digests.append(d)

            if tname in ("write_file", "patch"):
                paths: list[str] = []
                if isinstance(args.get("path"), str) and args["path"].strip():
                    paths.append(args["path"].strip())
                if tname == "patch" and isinstance(args.get("patch"), str):
                    paths.extend(extract_v4a_paths(args["patch"]))
                for p in paths:
                    if p not in edited_files:
                        edited_files.append(p)
            elif tname == "code_mode":
                try:
                    cm_parsed = json.loads(txt) if txt.strip().startswith("{") else {}
                except Exception:
                    cm_parsed = {}
                if isinstance(cm_parsed, dict) and cm_parsed.get("ok") is not False:
                    for p in cm_parsed.get("files_modified") or []:
                        if isinstance(p, str) and p.strip() and p.strip() not in edited_files:
                            edited_files.append(p.strip())
            elif tname == "terminal":
                cmd = str(args.get("command") or "").strip()[:90]
                rc_m = re.search(r'"exit_code"\s*:\s*(-?\d+)', txt)
                rc = rc_m.group(1) if rc_m else "?"
                if cmd:
                    term_runs.append(f"`{cmd}` -> exit={rc}")
                    if rc not in ("0", "?"):
                        err_snip = ""
                        try:
                            td = json.loads(txt) if txt.strip().startswith("{") else {}
                            raw_o = str(td.get("error") or td.get("output") or "").strip()
                            err_line = next((ln.strip() for ln in raw_o.splitlines() if ln.strip()), "")
                            if err_line:
                                err_snip = f" ({err_line[:90]})"
                        except Exception:
                            pass
                        f_entry = f"`{cmd[:60]}` exit={rc}{err_snip}"
                        if f_entry not in failed_attempts:
                            failed_attempts.append(f_entry)
            elif tname in ("patch", "write_file") and '"error"' in txt:
                try:
                    pd = json.loads(txt) if txt.strip().startswith("{") else {}
                    if pd.get("error"):
                        f_entry = f"{tname}({args.get('path', '?')}): {str(pd['error'])[:90]}"
                        if f_entry not in failed_attempts:
                            failed_attempts.append(f_entry)
                except Exception:
                    pass
            elif tname == "memory" and str(args.get("action") or "") in ("add", "replace"):
                note = str(args.get("content") or "").strip()[:120]
                if note and note not in memory_notes:
                    memory_notes.append(note)

    lines: list[str] = ["[Working state]"]
    if user_goals:
        lines.append(f"- Goal: {user_goals[-1]}")
    if edited_files:
        lines.append("- Edited files: " + ", ".join(edited_files[-12:]))
    if term_runs:
        lines.append("- Recent commands: " + "; ".join(term_runs[-5:]))
    if failed_attempts:
        lines.append("- Failed / rejected (do not repeat): " + "; ".join(failed_attempts[-6:]))
    if digests:
        lines.append("- Archived outputs (exact bytes via read_archive): " + ", ".join(digests[-8:]))
    if memory_notes:
        lines.append("- Saved memories: " + "; ".join(memory_notes[-4:]))

    brief = "\n".join(lines)
    return brief if len(brief) <= max_chars else brief[: max_chars - 3] + "..."
