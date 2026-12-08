"""Tier-1 deterministic $0 L5 Trace Analyzer & Message Deduplicator for Darkwing / Harbor runs.

Implements the 3-layer failure taxonomy (Harness / Loop / Graph), message deduplication metrics,
and amortized cost-per-finished-task reporting without making any LLM judge calls.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Any


def dedupe_messages(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Deduplicate identical messages by normalized SHA-256 digest and report compression ratio."""
    seen: dict[str, dict[str, Any]] = {}
    raw_bytes = 0
    unique_bytes = 0
    for msg in messages:
        blob = json.dumps(msg, sort_keys=True, ensure_ascii=False)
        raw_bytes += len(blob.encode("utf-8"))
        digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
        if digest not in seen:
            seen[digest] = msg
            unique_bytes += len(blob.encode("utf-8"))
    return {
        "total_messages": len(messages),
        "unique_messages": len(seen),
        "raw_bytes": raw_bytes,
        "unique_bytes": unique_bytes,
        "compression_ratio": round(raw_bytes / unique_bytes, 2) if unique_bytes else 1.0,
    }


def classify_trial(trial_dir: Path, *, task_name: str, reward: Any, exc: Any, wall_s: float) -> dict[str, Any]:
    """Classify a single Harbor/Darkwing trial into Harness/Loop/Graph tags using only deterministic code."""
    tags: list[str] = []
    layers: list[str] = []
    api_calls: int | None = None
    comp_tok: int | None = None
    prompt_tok: int | None = None
    cached_tok: int | None = None
    sleep_cmds = 0
    pm_calls = 0
    wait_refunds = 0
    landing_gear = False
    dedupe_stats: dict[str, Any] = {}

    traj = trial_dir / "agent" / "darkwing-trajectory.json"
    if traj.is_file():
        try:
            tj = json.loads(traj.read_text(encoding="utf-8"))
        except Exception:
            tj = {}
        api_calls = tj.get("api_calls")
        comp_tok = tj.get("completion_tokens")
        prompt_tok = tj.get("prompt_tokens")
        cached_tok = tj.get("cached_tokens")
        wait_refunds = int(tj.get("wait_iterations_refunded") or 0)
        landing_gear = bool(tj.get("landing_gear_triggered"))
        msgs = tj.get("messages") or []
        dedupe_stats = dedupe_messages(msgs)
        test_tamper = False
        compacted = False
        for m in msgs:
            content = str(m.get("content") or "")
            if m.get("role") == "user":
                if "Test-tamper check:" in content:
                    test_tamper = True
                if content.startswith("[Compacted session context]"):
                    compacted = True
            for tc in (m.get("tool_calls") or []):
                fn = tc.get("function") or {}
                tn = fn.get("name")
                targs = str(fn.get("arguments") or "")
                if tn == "terminal" and "sleep " in targs:
                    sleep_cmds += 1
                if tn == "tool_call" and "process_manage" in targs:
                    pm_calls += 1
        if isinstance(api_calls, int) and api_calls > 0 and (sleep_cmds + pm_calls) / api_calls >= 0.15:
            tags.append("polling_tax")
            layers.append("LOOP")
        if tj.get("finish_reason") == "max_iterations":
            tags.append("iter_cap_hit")
            layers.append("LOOP")
        if test_tamper:
            tags.append("test_tamper_fired")
            layers.append("HARNESS")
        if compacted:
            tags.append("context_compacted")

    vout = trial_dir / "verifier" / "test-stdout.txt"
    if reward != 1.0 and vout.is_file():
        vt = vout.read_text(encoding="utf-8", errors="replace")
        err_lines = [ln for ln in vt.splitlines() if ln.startswith(("E ", "E\t")) or ln.startswith("FAILED ")]
        err_blob = "\n".join(err_lines)
        if "FileNotFoundError" in err_blob or "does not exist" in err_blob or "not found" in err_blob.lower():
            tags.append("missing_deliverable")
            layers.append("LOOP")
        m_res = re.search(r"(\d+)\s+failed,\s+(\d+)\s+passed", vt)
        if m_res:
            f_n, p_n = int(m_res.group(1)), int(m_res.group(2))
            if f_n == 1 and p_n >= 2:
                tags.append(f"single_assertion_near_miss({p_n}/{p_n + f_n})")
                layers.append("LOOP")

    if exc == "AgentTimeoutError":
        tags.append("wall_timeout")
        layers.append("LOOP")

    unique_layers = sorted(set(layers)) if reward != 1.0 else []
    kv_hit_pct = round(100.0 * cached_tok / prompt_tok, 1) if (prompt_tok and cached_tok is not None) else None
    return {
        "task_name": task_name,
        "passed": reward == 1.0,
        "reward": reward,
        "exc": exc,
        "wall_s": round(float(wall_s or 0.0), 1),
        "api_calls": api_calls,
        "comp_tok": comp_tok,
        "kv_hit_pct": kv_hit_pct,
        "sleep_cmds": sleep_cmds,
        "pm_calls": pm_calls,
        "wait_refunds": wait_refunds,
        "landing_gear": landing_gear,
        "layers": unique_layers,
        "tags": tags,
        "dedupe": dedupe_stats,
    }


def summarize_suite(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute pass rate, amortized wall/tokens per finished task, and top failure causes (L5 input)."""
    n = len(rows)
    passed = [r for r in rows if r["passed"]]
    missed = [r for r in rows if not r["passed"]]
    total_wall = round(sum(float(r["wall_s"] or 0.0) for r in rows), 1)
    pass_wall = round(sum(float(r["wall_s"] or 0.0) for r in passed), 1)
    comp_all = [int(r["comp_tok"]) for r in rows if r.get("comp_tok") is not None]
    comp_pass = [int(r["comp_tok"]) for r in passed if r.get("comp_tok") is not None]
    tag_counts = Counter(t.split("(")[0] for r in missed for t in r.get("tags", []))
    layer_counts = Counter(ly for r in missed for ly in r.get("layers", []))
    return {
        "total": n,
        "passed": len(passed),
        "pass_rate_pct": round(100.0 * len(passed) / n, 1) if n else 0.0,
        "total_wall_s": total_wall,
        "amortized_wall_per_pass_s": round(total_wall / len(passed), 1) if passed else None,
        "avg_pass_wall_s": round(pass_wall / len(passed), 1) if passed else None,
        "known_comp_tok_total": sum(comp_all),
        "amortized_known_comp_tok_per_pass": round(sum(comp_all) / len(passed), 0) if (passed and comp_all) else None,
        "avg_pass_comp_tok": round(sum(comp_pass) / len(comp_pass), 0) if comp_pass else None,
        "miss_tag_counts": dict(tag_counts.most_common()),
        "miss_layer_counts": dict(layer_counts.most_common()),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier-1 deterministic L5 Trace Analyzer for Darkwing/Harbor benchmarks")
    parser.add_argument("summary_json", help="Path to consolidated or live_summary JSON file with {task_name, reward, exc, wall_s, dir} rows")
    parser.add_argument("--out", default=None, help="Optional JSON report output path")
    args = parser.parse_args()

    raw = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))
    in_rows = raw["rows"] if isinstance(raw, dict) and "rows" in raw else raw
    classified = [
        classify_trial(
            Path(str(r["dir"])),
            task_name=str(r["task_name"]),
            reward=r.get("reward"),
            exc=r.get("exc"),
            wall_s=float(r.get("wall_s") or 0.0),
        )
        for r in in_rows
    ]
    report = summarize_suite(classified)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
