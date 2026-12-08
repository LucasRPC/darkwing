"""Regression tests for Wait-Without-Spinning, Landing-Gear deliverable checkpoint, and Goldfish audit."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

from darkwing.config import AgentSettings
from darkwing.core.agent import DarkwingAgent
from darkwing.core.verifier import (
    TurnEvidenceTracker,
    extract_prompt_deliverables,
    missing_prompt_deliverables,
    should_run_fresh_audit,
)
from darkwing.tools.terminal_tool import TerminalManager, _is_sleep_only_command


def test_process_manage_wait_blocks_once_and_consumes_notification(tmp_path: Path) -> None:
    mgr = TerminalManager(tmp_path, session_id="s_wait")
    try:
        cmd = f'"{sys.executable}" -c "import time; print(\'step1\', flush=True); time.sleep(0.4); print(\'ALL_DONE\', flush=True)"'
        res = json.loads(mgr.run_command(cmd, timeout=10, background=True))
        jid = res["job_id"]
        waited = json.loads(mgr.manage_process("wait", job_id=jid, timeout=5))
        assert waited["done"] is True
        assert waited["exit_code"] == 0
        assert "ALL_DONE" in waited["output"]
        # Consumed notification must NOT fire a duplicate notification later
        assert mgr.drain_notifications("s_wait") == []
        assert mgr.has_pending_notifying_jobs("s_wait") is False
    finally:
        mgr.cleanup(kill_persistent=True)


def test_process_manage_wait_returns_still_running_and_respects_cancel(tmp_path: Path) -> None:
    cancel = threading.Event()
    mgr = TerminalManager(tmp_path, session_id="s_cancel", cancel_event=cancel)
    try:
        cmd = f'"{sys.executable}" -c "import time; time.sleep(5)"'
        res = json.loads(mgr.run_command(cmd, timeout=20, background=True))
        jid = res["job_id"]
        threading.Timer(0.15, cancel.set).start()
        waited = json.loads(mgr.manage_process("wait", job_id=jid, timeout=5))
        assert waited["done"] is False
        assert waited["still_running"] is True
        assert waited["cancelled"] is True
    finally:
        mgr.cleanup(kill_persistent=True)


def test_sleep_command_is_never_elastic_detached(tmp_path: Path) -> None:
    assert _is_sleep_only_command("sleep 30") is True
    assert _is_sleep_only_command("sleep 30; echo done-waiting") is True
    assert _is_sleep_only_command("make -j8") is False

    mgr = TerminalManager(tmp_path, session_id="s_sleep")
    try:
        # Even with a tiny elastic_detach_s, a pure sleep command must NOT spawn a background job.
        cmd = "timeout /t 1 /nobreak" if sys.platform == "win32" else "sleep 0.4"
        if _is_sleep_only_command(cmd):
            res = json.loads(mgr.run_command(cmd, timeout=5, elastic_detach_s=0.05))
            assert res.get("elastic_detached") is not True
    finally:
        mgr.cleanup(kill_persistent=True)


def test_extract_and_check_absolute_and_relative_deliverables(tmp_path: Path) -> None:
    abs_file = (tmp_path / "solution.txt").resolve()
    files, _ = extract_prompt_deliverables(
        "Create a file `/app/solution.txt` and write `./src/app.py` plus /app/output.csv."
    )
    assert "/app/solution.txt" in files
    assert "src/app.py" in files
    assert "/app/output.csv" in files

    # Relative & absolute existence checks work cleanly
    tracker = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Write `out.txt`")
    assert missing_prompt_deliverables(tracker) == ["out.txt"]
    (tmp_path / "out.txt").write_text("hello\n", encoding="utf-8")
    assert missing_prompt_deliverables(tracker) == []

    # Absolute path check directly on disk
    tracker_abs = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="empty")
    tracker_abs.prompt_file_deliverables = [str(abs_file)]
    assert missing_prompt_deliverables(tracker_abs) == [str(abs_file)]
    abs_file.write_text("done\n", encoding="utf-8")
    assert missing_prompt_deliverables(tracker_abs) == []


def test_goldfish_audit_triggers_on_long_horizon_shell_and_config_edits(tmp_path: Path) -> None:
    t_short = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Check version")
    t_short.terminal_runs = [{"command": "python --version", "exit_code": 0, "tail": "3.12"}]
    assert should_run_fresh_audit(cwd=str(tmp_path), tracker=t_short) is False

    t_long = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Build Caffe CPU-only")
    t_long.terminal_runs = [{"command": f"step {i}", "exit_code": 0, "tail": "ok"} for i in range(16)]
    assert should_run_fresh_audit(cwd=str(tmp_path), tracker=t_long) is True

    t_cfg = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Update solver config")
    t_cfg.edited_files = ["cifar10_quick_solver.prototxt"]
    assert should_run_fresh_audit(cwd=str(tmp_path), tracker=t_cfg) is True


def test_landing_gear_checkpoint_and_wait_iteration_refund(tmp_path: Path) -> None:
    """Pure process_manage(wait/list) calls do not consume work iterations; 75% budget checkpoint fires once."""
    seen_tool_contents: list[str] = []
    call_idx = {"n": 0}

    def _fake_call(self, *, full_messages, **kwargs):
        call_idx["n"] += 1
        n = call_idx["n"]
        for m in full_messages:
            if m.get("role") == "tool":
                seen_tool_contents.append(str(m.get("content") or ""))
        usage = {"prompt_tokens": 100, "completion_tokens": 10, "cached_tokens": 0}
        # Calls 1..3: pure process_manage(list) heartbeats (should be refunded, NOT eating work budget)
        if n <= 3:
            return (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"tc_{n}",
                            "type": "function",
                            "function": {
                                "name": "tool_call",
                                "arguments": json.dumps({"name": "process_manage", "arguments": {"action": "list"}}),
                            },
                        }
                    ],
                },
                usage,
            )
        # Calls 4..18: 15 work iterations (at iteration 15 == 75% of max_iterations=20, budget_checkpoint fires!)
        if n <= 18:
            return (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"tc_{n}",
                            "type": "function",
                            "function": {
                                "name": "search_files",
                                "arguments": json.dumps({"pattern": f"probe_{n}"}),
                            },
                        }
                    ],
                },
                usage,
            )
        # Call 19: materialize the deliverable and finish cleanly
        (tmp_path / "answer.txt").write_text("42\n", encoding="utf-8")
        return ({"role": "assistant", "content": "Wrote answer.txt."}, usage)

    settings = AgentSettings(
        provider="custom-openai",
        model="fake-model",
        base_url="http://127.0.0.1:9999/v1",
        api_key="test",
        max_iterations=20,
    )
    agent = DarkwingAgent(
        settings=settings,
        cwd=str(tmp_path),
        home=tmp_path / ".dw",
        client=SimpleNamespace(),
    )
    try:
        agent._call_model = _fake_call.__get__(agent, DarkwingAgent)  # type: ignore[method-assign]
        res = agent.run("Create `answer.txt` with the result.")
        assert res.get("wait_iterations_refunded") == 3
        assert res.get("landing_gear_triggered") is True
        assert any("[budget_checkpoint:" in c and "answer.txt" in c for c in seen_tool_contents)
        assert res.get("final_response") == "Wrote answer.txt."
    finally:
        agent.close()


def test_working_state_brief_preserves_failed_and_rejected_approaches() -> None:
    from darkwing.core.micro_compact import build_working_state_brief

    msgs = [
        {"role": "user", "content": "Build CompCert cleanly."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": "./configure bad-arch"})}},
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "name": "terminal", "content": json.dumps({"exit_code": 2, "output": "Unsupported architecture bad-arch"})},
        {"role": "user", "content": "[Fresh-Context Bug Audit — FAIL (strike 1/3)]\n- [BUG] Missing CPU_ONLY:BOOL=ON in CMakeCache.txt"},
    ]
    brief = build_working_state_brief(msgs)
    assert "Failed / rejected (do not repeat):" in brief
    assert "./configure bad-arch" in brief
    assert "CPU_ONLY:BOOL=ON" in brief


def test_trace_audit_dedupe_and_summary(tmp_path: Path) -> None:
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmarks.trace_audit import classify_trial, dedupe_messages, summarize_suite

    d = dedupe_messages([
        {"role": "user", "content": "same"},
        {"role": "user", "content": "same"},
        {"role": "assistant", "content": "ok"},
    ])
    assert d["total_messages"] == 3
    assert d["unique_messages"] == 2
    assert d["compression_ratio"] > 1.0

    tdir = tmp_path / "trial1"
    (tdir / "agent").mkdir(parents=True)
    (tdir / "verifier").mkdir(parents=True)
    (tdir / "agent" / "darkwing-trajectory.json").write_text(
        json.dumps({
            "api_calls": 10,
            "completion_tokens": 5000,
            "prompt_tokens": 10000,
            "cached_tokens": 8000,
            "finish_reason": "max_iterations",
            "messages": [
                {"role": "assistant", "tool_calls": [{"function": {"name": "terminal", "arguments": '{"command": "sleep 30"}'}}]},
                {"role": "assistant", "tool_calls": [{"function": {"name": "tool_call", "arguments": '{"name": "process_manage"}'}}]},
            ],
        }),
        encoding="utf-8",
    )
    (tdir / "verifier" / "test-stdout.txt").write_text(
        "FAILED test_x - AssertionError: File /app/solution.txt does not exist\n1 failed, 3 passed in 0.2s\n",
        encoding="utf-8",
    )
    row = classify_trial(tdir, task_name="demo", reward=0.0, exc="NonZeroAgentExitCodeError", wall_s=120.0)
    assert "polling_tax" in row["tags"]
    assert "iter_cap_hit" in row["tags"]
    assert "missing_deliverable" in row["tags"]
    assert "single_assertion_near_miss(3/4)" in row["tags"]
    assert row["kv_hit_pct"] == 80.0

    summ = summarize_suite([row, {**row, "task_name": "demo_pass", "passed": True, "reward": 1.0, "wall_s": 60.0}])
    assert summ["passed"] == 1 and summ["total"] == 2
    assert summ["amortized_wall_per_pass_s"] == 180.0
    assert summ["avg_pass_wall_s"] == 60.0

