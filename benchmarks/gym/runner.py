"""Live Qwen 3.8-27B runner for the 15-task Darkwing Gym + Vision/Memory/Undo/Fail-Fast checks."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket
import tempfile
import time
from typing import Any

from darkwing.config import ROOT_DIR
from darkwing.core.agent import DarkwingAgent
from darkwing.runtime.local_qwen import QwenControl
from benchmarks.gym.tasks import GymTask, get_tasks


def _run_task(task: GymTask, *, base_url: str, model: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"dw_gym_{task.task_id}_") as td:
        root = Path(td)
        project = root / "project"
        home = root / "darkwing_home"
        project.mkdir(parents=True, exist_ok=True)
        home.mkdir(parents=True, exist_ok=True)

        ctx = task.setup_fn(project)
        prompts = task.prompts_fn(ctx)
        if "eval_tests" not in ctx:
            test_root = project / "tests"
            ctx["eval_tests"] = {f.relative_to(test_root).as_posix(): f.read_text(encoding="utf-8")
                                 for f in test_root.rglob("*.py")}

        agent = DarkwingAgent(
            home=home,
            cwd=str(project),
            model=model,
            base_url=base_url,
            max_iterations=task.max_iterations,
            enable_memory=False,
            enable_sessions=False,
        )
        turns: list[dict[str, Any]] = []
        t0 = time.monotonic()
        try:
            for idx, prompt in enumerate(prompts):
                if task.before_turn_fn is not None:
                    task.before_turn_fn(idx, ctx)
                try:
                    res = agent.run(prompt, max_iterations=task.max_iterations)
                    turns.append(res)
                finally:
                    if task.after_turn_fn is not None:
                        task.after_turn_fn(idx, ctx)
        finally:
            agent.close()
        wall_s = round(time.monotonic() - t0, 2)

        grade = task.grade_fn(project, turns, ctx)
        api_calls = sum(int(t.get("api_calls") or 0) for t in turns)
        prompt_tokens = sum(int(t.get("prompt_tokens") or 0) for t in turns)
        cached_tokens = sum(int(t.get("cached_tokens") or 0) for t in turns)
        fresh_tokens = sum(int(t.get("fresh_input_tokens") or 0) for t in turns)
        tools_used = [tool for t in turns for tool in (t.get("tools_used") or [])]

        return {
            "task_id": task.task_id,
            "dataset": "development",
            "grader_revision": "gym-frozen-checks-v1",
            "prompt_digest_encoding": "utf8-exact-v1",
            "turn_prompt_sha256": [hashlib.sha256(prompt.encode("utf-8")).hexdigest() for prompt in prompts],
            "category": task.category,
            "title": task.title,
            "passed": grade.passed,
            "score": grade.score,
            "details": grade.details,
            "wall_s": wall_s,
            "api_calls": api_calls,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "fresh_input_tokens": fresh_tokens,
            "tools_used": tools_used,
            "metrics": grade.metrics,
        }


def _run_extra_live_checks(*, base_url: str, model: str) -> dict[str, Any]:
    """Verify native Qwen Vision, cross-session MEMORY.md, live /undo, and dead-loopback fail-fast."""
    checks: dict[str, Any] = {}

    # 1. Native Qwen Vision check (render a crisp PNG report with PIL and read it via DarkwingAgent)
    try:
        from PIL import Image, ImageDraw
        with tempfile.TemporaryDirectory(prefix="dw_vis_") as td:
            root = Path(td)
            img_path = root / "invoice_summary.png"
            img = Image.new("RGB", (640, 220), color=(255, 255, 255))
            draw = ImageDraw.Draw(img)
            draw.text((24, 24), "DARKWING LIVE VISION REPORT", fill=(0, 0, 0))
            draw.text((24, 70), "Project: Falcon-Clean", fill=(0, 0, 0))
            draw.text((24, 110), "Total Hours Logged: 38.5 hrs", fill=(0, 0, 180))
            draw.text((24, 150), "Status Code: DW-9421", fill=(180, 0, 0))
            img.save(img_path)

            agent = DarkwingAgent(
                home=root / "home",
                cwd=str(root),
                model=model,
                base_url=base_url,
                max_iterations=3,
                enable_memory=False,
                enable_sessions=False,
            )
            try:
                res = agent.run(
                    "Read the exact Total Hours Logged and Status Code from this image. Reply concisely.",
                    image_paths=[img_path],
                )
            finally:
                agent.close()
            txt = res.get("final_response") or ""
            ok = ("38.5" in txt) and ("DW-9421" in txt)
            checks["native_vision"] = {
                "passed": ok,
                "elapsed_s": res.get("elapsed_s"),
                "reply": txt[:200],
            }
    except Exception as exc:
        checks["native_vision"] = {"passed": False, "error": str(exc)}

    # 2. Cross-session MEMORY.md + Live /undo check
    with tempfile.TemporaryDirectory(prefix="dw_mem_undo_") as td:
        root = Path(td)
        home = root / "home"
        proj = root / "proj"
        proj.mkdir()
        target_file = proj / "config_val.py"
        target_file.write_text("RATE = 10\n", encoding="utf-8")

        a1 = DarkwingAgent(home=home, cwd=str(proj), model=model, base_url=base_url, max_iterations=6)
        try:
            r1 = a1.run(
                "Save the persistent memory note 'Favorite codename is NIGHTWING-77' using the memory tool, "
                "and patch `config_val.py` to set `RATE = 99`."
            )
            edited_ok = "99" in target_file.read_text(encoding="utf-8")
            undo_res = a1.undo_mgr.undo_turns(1)
            reverted_ok = "RATE = 10" in target_file.read_text(encoding="utf-8")
        finally:
            a1.close()

        # Session 2: fresh agent reads persisted MEMORY.md without calling tools
        a2 = DarkwingAgent(home=home, cwd=str(proj), model=model, base_url=base_url, max_iterations=4)
        try:
            r2 = a2.run("What is the favorite codename stored in your persistent memory? Reply with just the codename.")
        finally:
            a2.close()
        mem_ok = "NIGHTWING-77" in (r2.get("final_response") or "")
        checks["memory_and_undo"] = {
            "passed": edited_ok and reverted_ok and mem_ok,
            "edited_ok": edited_ok,
            "reverted_ok": reverted_ok,
            "mem_recalled": mem_ok,
            "undo_turns": undo_res.get("turns_reverted"),
            "t1_s": r1.get("elapsed_s"),
            "t2_s": r2.get("elapsed_s"),
        }

    # 3. Dead-loopback fail-fast (< 5s with actionable /qwen load hint)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        dead_port = s.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="dw_dead_") as td:
        a_dead = DarkwingAgent(
            home=Path(td) / "home",
            cwd=td,
            model=model,
            base_url=f"http://127.0.0.1:{dead_port}/v1",
            max_iterations=3,
            enable_memory=False,
            enable_sessions=False,
        )
        t0 = time.monotonic()
        try:
            r_dead = a_dead.run("hello")
        finally:
            a_dead.close()
        dt = round(time.monotonic() - t0, 2)
        err = str(r_dead.get("error") or r_dead.get("final_response") or "")
        checks["dead_loopback_fail_fast"] = {
            "passed": dt < 5.0 and "/qwen load" in err,
            "elapsed_s": dt,
            "message": err[:160],
        }

    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Run standalone Darkwing Gym on live local Qwen")
    parser.add_argument("--suite", choices=["smoke", "full"], default="full")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--skip-extra", action="store_true", help="Skip vision/memory/undo/fail-fast checks")
    args = parser.parse_args()

    qwen = QwenControl()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT_DIR / "results" / f"gym-{args.suite}-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Starting local Qwen 3.8-27B (80k + turbo4 + native vision)...", flush=True)
    status = qwen.ensure_running(start_if_stopped=True)
    base_url = status["base_url"]
    model = "huihui"
    print(f"Qwen ready at {base_url} | status={status}", flush=True)

    results: list[dict[str, Any]] = []
    extra: dict[str, Any] = {}
    try:
        tasks = get_tasks(suite=args.suite, task_ids=args.tasks)
        for i, task in enumerate(tasks, 1):
            print(f"[{i:02d}/{len(tasks):02d}] {task.task_id} ...", end=" ", flush=True)
            row = _run_task(task, base_url=base_url, model=model)
            results.append(row)
            verdict = "PASS" if row["passed"] else "FAIL"
            print(
                f"{verdict} ({row['wall_s']}s, calls={row['api_calls']}, "
                f"prompt={row['prompt_tokens']}, cached={row['cached_tokens']}) -> {row['details']}",
                flush=True,
            )

        if not args.skip_extra:
            print("\nRunning live Vision + Memory/Undo + Fail-Fast checks...", flush=True)
            extra = _run_extra_live_checks(base_url=base_url, model=model)
            for k, v in extra.items():
                print(f"  [{k}] {'PASS' if v.get('passed') else 'FAIL'} -> {v}", flush=True)
    finally:
        qwen.stop_if_started(status)

    passed_n = sum(1 for r in results if r["passed"])
    total_wall = round(sum(r["wall_s"] for r in results), 2)
    total_calls = sum(r["api_calls"] for r in results)
    total_prompt = sum(r["prompt_tokens"] for r in results)
    total_cached = sum(r["cached_tokens"] for r in results)

    summary = {
        "suite": args.suite,
        "passed": passed_n,
        "total": len(results),
        "pass_rate": round((passed_n / len(results)) * 100.0, 1) if results else 0.0,
        "total_wall_s": total_wall,
        "total_api_calls": total_calls,
        "total_prompt_tokens": total_prompt,
        "total_cached_tokens": total_cached,
        "results": results,
        "extra_checks": extra,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        f"# Darkwing-Clean Gym Results ({args.suite})",
        "",
        f"- **Pass rate:** `{passed_n}/{len(results)}` ({summary['pass_rate']}%)",
        f"- **Total wall time:** `{total_wall}s`",
        f"- **Total API calls:** `{total_calls}`",
        f"- **Total prompt tokens:** `{total_prompt:,}` (cached: `{total_cached:,}`)",
        "",
        "| Task | Result | Wall (s) | Calls | Prompt Tok | Cached Tok | Details |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in results:
        md_lines.append(
            f"| `{r['task_id']}` | {'PASS' if r['passed'] else 'FAIL'} | {r['wall_s']} | "
            f"{r['api_calls']} | {r['prompt_tokens']:,} | {r['cached_tokens']:,} | {r['details']} |"
        )
    if extra:
        md_lines.append("")
        md_lines.append("## Extra Live Checks")
        for k, v in extra.items():
            md_lines.append(f"- **{k}**: `{'PASS' if v.get('passed') else 'FAIL'}` — `{v}`")
    (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n=== SUMMARY: {passed_n}/{len(results)} ({summary['pass_rate']}%) in {total_wall}s | calls={total_calls} | prompt={total_prompt:,} ===")
    print(f"Saved report: {out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
