"""Evidence-gated Continual Harness `/refine` & Trace-to-Eval exporter for Darkwing.

Deterministically analyzes real Darkwing sessions (`sessions.sqlite3`) or Harbor trajectory
directories (`darkwing-trajectory.json`) at $0 / <20ms to:
1. Detect recurring harness friction and silent failures (loop_guard hits, user corrections,
   corrupted/double-wrapped tool args, pre-finish gate catches, repeated tool errors, timeouts).
2. Surface strictly evidence-backed refinement recommendations (never guessing without trace proof).
3. Export secret-redacted, deduplicated Darkwing Gym v2 regression cases JSON for continuous evals.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any

from darkwing.core.sessions import SessionStore
from darkwing.tools.file_safety import redact_secrets

_USER_CORRECTION_RE = re.compile(
    r"(?:^|\b)(?:no[,!.]\s|wrong\b|that(?:'s| is)\s+not\b|still\s+fail(?:s|ing|ed)\b|"
    r"didn(?:'t| not)\s+work\b|doesn(?:'t| not)\s+work\b|broken\b|revert\b|undo\b|"
    r"you\s+missed\b|actually[,!.]\s)",
    re.IGNORECASE,
)

_RECOMMENDATION_BY_TAG: dict[str, str] = {
    "loop_guard_hit": "Add a targeted SKILL.md recipe or diagnostic check for the tool pattern triggering loop_guard.",
    "corrupted_tool_args": "Prefer writing multi-line scripts via write_file or code_mode instead of long inline JSON arguments.",
    "double_wrapped_tool_call": "Verify deferred tool schemas and unwrap_deferred_tool_call() coverage for affected tools.",
    "user_correction": "Turn repeated user-corrected turns into explicit Gym v2 regression cases and project DARKWING.md rules.",
    "prefinish_gate_hit": "Use verify_command on final patch/write_file calls so edits are verified before finishing.",
    "repeated_tool_error": "Inspect failing tool inputs/environment prerequisites and add a quick pre-check or skill.",
    "wall_timeout": "Check long-running commands for missing parallelism (nproc) or runaway prose reasoning.",
    "landing_gear_hit": "Deliverable materialization triggered late (>75% budget); verify intermediate checkpoints earlier.",
    "failed_eval": "Convert this failed benchmark trajectory into a focused Gym v2 regression task.",
}

_TAG_WEIGHT: dict[str, int] = {
    "failed_eval": 4,
    "wall_timeout": 4,
    "corrupted_tool_args": 3,
    "loop_guard_hit": 3,
    "user_correction": 3,
    "double_wrapped_tool_call": 2,
    "repeated_tool_error": 2,
    "prefinish_gate_hit": 1,
    "landing_gear_hit": 1,
}


def _msg_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _is_internal_user_msg(text: str) -> bool:
    return text.startswith(
        (
            "[system_nudge:",
            "[Background job",
            "[Pre-Finish Verification Gate]",
            "[Fresh-Context Bug Audit",
            "[Host Provenance",
            "[Compacted session context]",
            "[web_inspect screenshots",
            "[view_image attached",
        )
    )


def analyze_message_trace(
    messages: list[dict[str, Any]],
    *,
    source_id: str,
    title: str = "",
    cwd: str = "",
    finish_reason: str = "",
    reward: Any = None,
    exc: Any = None,
) -> dict[str, Any]:
    """Deterministically extract friction signals & silent failures from one message list ($0)."""
    tags: set[str] = set()
    evidence: list[str] = []
    tool_error_counts: Counter[str] = Counter()
    loop_guard_count = 0
    user_correction_count = 0
    first_prompt = ""
    real_user_turns = 0

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        txt = _msg_text(msg.get("content")).strip()

        if role == "user" and txt:
            if "[Pre-Finish Verification Gate]" in txt:
                tags.add("prefinish_gate_hit")
                if len(evidence) < 4:
                    evidence.append(txt.splitlines()[0][:160])
                continue
            if _is_internal_user_msg(txt):
                continue
            real_user_turns += 1
            cleaned = txt.split("<workspace_files", 1)[0].split("[Execution Protocol", 1)[0].strip()
            if not first_prompt and cleaned:
                first_prompt = cleaned[:600]
            elif real_user_turns >= 2 and _USER_CORRECTION_RE.search(cleaned):
                user_correction_count += 1
                tags.add("user_correction")
                if len(evidence) < 4:
                    evidence.append(f"user_correction: {cleaned[:140]}")

        elif role == "assistant":
            for tc in (msg.get("tool_calls") or []):
                fn = tc.get("function") if isinstance(tc, dict) else None
                if not isinstance(fn, dict):
                    continue
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str) and "_corrupted_arguments" in raw_args:
                    tags.add("corrupted_tool_args")
                    if len(evidence) < 4:
                        evidence.append(f"corrupted_args on {tname}")
                if tname == "tool_call":
                    try:
                        parsed = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    except Exception:
                        parsed = {}
                    inner = parsed.get("arguments") if isinstance(parsed, dict) else None
                    if isinstance(inner, dict) and isinstance(inner.get("arguments"), dict):
                        tags.add("double_wrapped_tool_call")
                        if len(evidence) < 4:
                            evidence.append(f"double_wrapped tool_call({parsed.get('name')})")

        elif role == "tool":
            tname = str(msg.get("name") or "tool")
            if "[loop_guard:" in txt:
                loop_guard_count += 1
                tags.add("loop_guard_hit")
                if len(evidence) < 4:
                    idx = txt.index("[loop_guard:")
                    evidence.append(txt[idx : idx + 140].splitlines()[0])
            if "[budget_checkpoint:" in txt:
                tags.add("landing_gear_hit")
            # Detect tool errors cleanly without re-parsing huge payloads
            head = txt[:600]
            if '"error":' in head or '"exit_code": 1' in head or '"exit_code": 2' in head:
                tool_error_counts[tname] += 1

    for tname, cnt in tool_error_counts.items():
        if cnt >= 2:
            tags.add("repeated_tool_error")
            if len(evidence) < 4:
                evidence.append(f"repeated_tool_error: {tname} failed {cnt}x")

    if finish_reason == "max_iterations" or exc == "AgentTimeoutError" or finish_reason == "in_progress":
        tags.add("wall_timeout")
    if reward is not None and reward != 1.0:
        tags.add("failed_eval")

    sorted_tags = sorted(tags)
    friction_score = sum(_TAG_WEIGHT.get(t, 1) for t in sorted_tags)
    redacted_prompt, _ = redact_secrets(first_prompt or title)
    redacted_evidence = [redact_secrets(e)[0] for e in evidence[:4]]

    return {
        "source_id": source_id,
        "title": redact_secrets(title[:140])[0],
        "cwd": cwd,
        "message_count": len(messages),
        "finish_reason": finish_reason,
        "reward": reward,
        "tags": sorted_tags,
        "friction_score": friction_score,
        "loop_guard_count": loop_guard_count,
        "user_correction_count": user_correction_count,
        "first_prompt": redacted_prompt,
        "evidence": redacted_evidence,
    }


def _aggregate_report(source: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    tag_counts: Counter[str] = Counter()
    for it in items:
        for t in it.get("tags") or []:
            tag_counts[t] += 1
    high_friction = sorted(
        [it for it in items if int(it.get("friction_score") or 0) >= 2],
        key=lambda x: int(x.get("friction_score") or 0),
        reverse=True,
    )
    recs: list[dict[str, Any]] = []
    for tag, count in tag_counts.most_common():
        if tag in _RECOMMENDATION_BY_TAG:
            recs.append({
                "tag": tag,
                "occurrences": count,
                "action": _RECOMMENDATION_BY_TAG[tag],
            })
    return {
        "source": source,
        "analyzed_count": len(items),
        "high_friction_count": len(high_friction),
        "pattern_counts": dict(tag_counts.most_common()),
        "recommendations": recs,
        "high_friction": high_friction[:25],
        "all_items": items,
    }


def refine_from_session_store(session_store: SessionStore, *, limit: int = 50) -> dict[str, Any]:
    """Analyze recent sessions from Darkwing's sessions.sqlite3 at $0."""
    sessions = session_store.list_sessions(limit=limit)
    items: list[dict[str, Any]] = []
    for s in sessions:
        sid = str(s.get("session_id") or "")
        msgs = session_store.load_messages(sid)
        if not msgs:
            continue
        items.append(
            analyze_message_trace(
                msgs,
                source_id=sid,
                title=str(s.get("title") or ""),
                cwd=str(s.get("cwd") or ""),
                finish_reason="completed",
            )
        )
    return _aggregate_report(f"sessions:{session_store.db_path}", items)


def refine_from_trajectory_dir(root_dir: str | Path) -> dict[str, Any]:
    """Analyze a Harbor/Darkwing trajectory directory containing darkwing-trajectory.json files at $0."""
    root = Path(root_dir).expanduser().resolve()
    items: list[dict[str, Any]] = []
    if not root.exists():
        return _aggregate_report(f"dir:{root}", items)
    for tf in sorted(root.rglob("darkwing-trajectory.json")):
        try:
            tj = json.loads(tf.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        msgs = tj.get("messages") or []
        if not isinstance(msgs, list):
            continue
        # Look for sibling trial result.json (Harbor layout: <trial>/agent/darkwing-trajectory.json)
        trial_dir = tf.parent.parent
        reward: Any = None
        exc: Any = None
        task_name = trial_dir.name
        res_file = trial_dir / "result.json"
        if res_file.is_file():
            try:
                rj = json.loads(res_file.read_text(encoding="utf-8", errors="replace"))
                task_name = str(rj.get("task_name") or task_name)
                vr = rj.get("verifier_result") or {}
                reward = (vr.get("rewards") or {}).get("reward")
                ex_info = rj.get("exception_info")
                exc = ex_info.get("exception_type") if isinstance(ex_info, dict) else ex_info
            except Exception:
                pass
        items.append(
            analyze_message_trace(
                msgs,
                source_id=task_name,
                title=task_name,
                cwd=str(trial_dir),
                finish_reason=str(tj.get("finish_reason") or ""),
                reward=reward,
                exc=exc,
            )
        )
    return _aggregate_report(f"dir:{root}", items)


def export_gym_v2_cases(
    report: dict[str, Any],
    *,
    out_path: str | Path,
    min_friction: int = 2,
    max_cases: int = 30,
) -> dict[str, Any]:
    """Convert real high-friction traces into deduplicated, secret-redacted Darkwing Gym v2 regression cases."""
    target = Path(out_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    existing_by_id: dict[str, dict[str, Any]] = {}
    if target.is_file():
        try:
            prev = json.loads(target.read_text(encoding="utf-8"))
            for c in (prev.get("cases") or []):
                if isinstance(c, dict) and c.get("case_id"):
                    existing_by_id[str(c["case_id"])] = c
        except Exception:
            pass

    added = 0
    for item in report.get("high_friction") or []:
        if int(item.get("friction_score") or 0) < min_friction:
            continue
        prompt = str(item.get("first_prompt") or "").strip()
        if not prompt:
            continue
        src_id = str(item.get("source_id") or "")
        cid = "gym2_" + hashlib.sha256(f"{src_id}|{prompt[:120]}".encode("utf-8")).hexdigest()[:10]
        if cid not in existing_by_id:
            added += 1
        existing_by_id[cid] = {
            "case_id": cid,
            "source_id": src_id,
            "title": str(item.get("title") or src_id)[:120],
            "prompt": prompt,
            "observed_tags": list(item.get("tags") or []),
            "avoid_tags": [t for t in (item.get("tags") or []) if t in ("loop_guard_hit", "corrupted_tool_args", "double_wrapped_tool_call", "wall_timeout", "failed_eval")],
            "friction_score": int(item.get("friction_score") or 0),
            "evidence": list(item.get("evidence") or []),
            "exported_at": round(time.time(), 1),
        }
        if len(existing_by_id) >= max_cases:
            break

    cases_sorted = sorted(existing_by_id.values(), key=lambda c: int(c.get("friction_score") or 0), reverse=True)
    payload = {
        "schema_version": "darkwing-gym-v2-cases-v1",
        "source": report.get("source", ""),
        "total_cases": len(cases_sorted),
        "cases": cases_sorted,
    }
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "ok": True,
        "path": str(target),
        "added": added,
        "total_cases": len(cases_sorted),
    }


def format_refine_report(report: dict[str, Any]) -> str:
    """Format a compact Markdown summary of trace friction & evidence-backed refinements."""
    lines = [
        f"### `/refine` Trace Audit (`{report.get('source', '')}`)",
        f"- Analyzed traces: **{report.get('analyzed_count', 0)}** | High-friction / failed: **{report.get('high_friction_count', 0)}**",
    ]
    pats = report.get("pattern_counts") or {}
    if pats:
        pat_s = ", ".join(f"`{k}` ({v})" for k, v in list(pats.items())[:8])
        lines.append(f"- Observed patterns: {pat_s}")
    else:
        lines.append("- Observed patterns: none (all scanned traces were clean!)")
    recs = report.get("recommendations") or []
    if recs:
        lines.append("\n**Evidence-gated refinements:**")
        for r in recs[:5]:
            lines.append(f"- `{r['tag']}` ({r['occurrences']}x): {r['action']}")
    hf = report.get("high_friction") or []
    if hf:
        lines.append("\n**Top traces for Gym v2 (`/refine export`):**")
        for item in hf[:5]:
            tags_s = ", ".join(item.get("tags") or [])
            lines.append(f"- `{item['source_id']}` (score={item['friction_score']}): [{tags_s}]")
    return "\n".join(lines)
