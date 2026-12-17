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


def test_ctrl_b_backgrounds_foreground_command_without_killing_it(tmp_path: Path) -> None:
    mgr = TerminalManager(tmp_path, session_id="s_ctrlb")
    try:
        # Pressing Ctrl+B when idle returns "" and does NOT arm a latent detach for future commands
        assert mgr.request_background_active() == ""
        quick = json.loads(mgr.run_command(f'"{sys.executable}" -c "print(\'QUICK_OK\')"', timeout=10))
        assert quick["exit_code"] == 0 and "QUICK_OK" in quick["output"]
        assert not quick.get("backgrounded_by_user")

        # Pressing Ctrl+B during an active foreground command detaches it cleanly without killing it
        cmd = f'"{sys.executable}" -c "import time; print(\'STARTED\', flush=True); time.sleep(0.8); print(\'BG_SURVIVED\', flush=True)"'
        modes: list[str] = []

        def _press_ctrl_b() -> None:
            modes.append(mgr.request_background_active())

        timer = threading.Timer(0.2, _press_ctrl_b)
        timer.start()
        res = json.loads(mgr.run_command(cmd, timeout=15, elastic_detach_s=0, allow_user_background=True))
        timer.join(timeout=2.0)

        assert modes == ["foreground"]
        assert res["status"] == "running"
        assert res["backgrounded_by_user"] is True
        jid = res["job_id"]
        assert mgr.active_background_count("s_ctrlb") == 1

        waited = json.loads(mgr.manage_process("wait", job_id=jid, timeout=5))
        assert waited["done"] is True
        assert waited["exit_code"] == 0
        assert "BG_SURVIVED" in waited["output"]

        # Internal isolated verification calls (elastic_detach_s=0 without allow_user_background=True)
        # MUST NOT be detached by Ctrl+B (prevents TemporaryDirectory cleanup races)
        iso_modes: list[str] = []
        t_iso = threading.Timer(0.15, lambda: iso_modes.append(mgr.request_background_active()))
        t_iso.start()
        iso_res = json.loads(
            mgr.run_command(f'"{sys.executable}" -c "import time; time.sleep(0.4); print(\'ISO_OK\')"', timeout=10, elastic_detach_s=0)
        )
        t_iso.join(timeout=2.0)
        assert iso_modes == [""]
        assert iso_res["exit_code"] == 0 and "ISO_OK" in iso_res["output"]
    finally:
        mgr.cleanup(kill_persistent=True)


def test_interactive_auto_backgrounds_slow_command_and_answers_while_running(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DARKWING_INTERACTIVE_DETACH_S", "0.25")
    settings = AgentSettings(
        provider="custom-openai",
        model="fake-model",
        base_url="http://127.0.0.1:9999/v1",
        api_key="test",
        max_iterations=2,
    )
    agent = DarkwingAgent(
        settings=settings,
        cwd=str(tmp_path),
        home=tmp_path / ".dw",
        client=SimpleNamespace(),
    )
    try:
        cmd = f'"{sys.executable}" -c "import time; print(\'WORK_START\', flush=True); time.sleep(2.5); print(\'WORK_END\', flush=True)"'
        queued: list[tuple[str, list[str]]] = []
        steered: list[str] = []
        bg_wait_events: list[list[dict]] = []
        seen_tool_receipts: list[dict] = []
        calls = {"n": 0}

        def _fake_call(self, *, full_messages, **kwargs):
            calls["n"] += 1
            usage = {"prompt_tokens": 100, "completion_tokens": 15, "cached_tokens": 0}
            if calls["n"] == 1:
                return (
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc_auto_bg",
                                "type": "function",
                                "function": {
                                    "name": "terminal",
                                    "arguments": json.dumps({"command": cmd, "timeout": 20}),
                                },
                            }
                        ],
                    },
                    usage,
                )
            for m in full_messages:
                if m.get("role") == "tool" and m.get("tool_call_id") == "tc_auto_bg":
                    try:
                        seen_tool_receipts.append(json.loads(str(m.get("content") or "").split("\n[")[0]))
                    except Exception:
                        pass
            if calls["n"] == 2:
                # Immediately after entering bg wait, user asks a side question (even on last iteration max_iterations=2!)
                threading.Timer(0.15, lambda: queued.append(("[local-only] What is 2+2 while that runs?", []))).start()
                return ({"role": "assistant", "content": "Running your script in the background."}, usage)
            # Third call answers the user's side question, then Ctrl+B yields cleanly to prompt
            threading.Timer(0.15, agent.request_background_active).start()
            return ({"role": "assistant", "content": "2+2 is 4 (script still running in background)."}, usage)

        agent._call_model = _fake_call.__get__(agent, DarkwingAgent)  # type: ignore[method-assign]
        res = agent.run(
            "Run the slow script",
            pop_queued_message=lambda: queued.pop(0) if queued else None,
            has_queued_message=lambda: bool(queued),
            on_steer_injected=lambda txt, _n: steered.append(txt),
            on_bg_wait=lambda jobs: bg_wait_events.append(jobs),
        )
        # Command auto-backgrounded after ~0.25s with ZERO user hotkey
        assert seen_tool_receipts and seen_tool_receipts[0]["status"] == "running"
        assert seen_tool_receipts[0]["elastic_detached"] is True
        assert "Do NOT call process_manage(action='wait')" in seen_tool_receipts[0]["note"]
        # UI was notified of background wait, user's question woke it even on the final iteration, and MMU escalated to local-only
        assert bg_wait_events and len(bg_wait_events[0]) == 1
        assert calls["n"] == 3
        assert steered == ["[local-only] What is 2+2 while that runs?"]
        assert agent.mmu is None or agent.mmu._local_only is True
        assert res["final_response"] == "2+2 is 4 (script still running in background)."
        assert res["background_jobs_running"] == 1
    finally:
        agent.terminal_mgr.cleanup(kill_persistent=True)
        agent.close()


def test_reactive_wait_wakes_on_user_message_and_ctrl_b_returns_to_prompt(tmp_path: Path) -> None:
    settings = AgentSettings(
        provider="custom-openai",
        model="fake-model",
        base_url="http://127.0.0.1:9999/v1",
        api_key="test",
        max_iterations=10,
    )
    agent = DarkwingAgent(
        settings=settings,
        cwd=str(tmp_path),
        home=tmp_path / ".dw",
        client=SimpleNamespace(),
    )
    try:
        # Start a 4s notifying background job inside this session
        cmd = f'"{sys.executable}" -c "import time; time.sleep(4); print(\'JOB_DONE\')"'
        started = json.loads(agent.terminal_mgr.run_command(cmd, timeout=20, background=True, notify=True))
        assert started["status"] == "running"

        queued: list[tuple[str, list[str]]] = []
        steered: list[str] = []
        calls = {"n": 0}

        def _fake_call(self, *, full_messages, **kwargs):
            calls["n"] += 1
            usage = {"prompt_tokens": 100, "completion_tokens": 15, "cached_tokens": 0}
            if calls["n"] == 1:
                # Schedule a live user question 0.15s after entering reactive wait
                threading.Timer(0.15, lambda: queued.append(("Quick side question?", []))).start()
                return ({"role": "assistant", "content": "Job is running in the background."}, usage)
            # Second call answers the user's question, then Ctrl+B detaches reactive wait back to prompt
            threading.Timer(0.15, agent.request_background_active).start()
            return ({"role": "assistant", "content": "Here is your quick answer while the job runs."}, usage)

        agent._call_model = _fake_call.__get__(agent, DarkwingAgent)  # type: ignore[method-assign]
        res = agent.run(
            "Watch the background job",
            pop_queued_message=lambda: queued.pop(0) if queued else None,
            has_queued_message=lambda: bool(queued),
            on_steer_injected=lambda txt, _n: steered.append(txt),
        )
        assert calls["n"] == 2
        assert steered == ["Quick side question?"]
        assert res["final_response"] == "Here is your quick answer while the job runs."
        assert res["background_detached_by_user"] is True
        assert res["background_jobs_running"] == 1
        assert not res.get("cancelled")
    finally:
        agent.terminal_mgr.cleanup(kill_persistent=True)
        agent.close()


def test_redundant_sleep_is_blocked_while_notifying_bg_job_runs(tmp_path: Path) -> None:
    from darkwing.tools.terminal_tool import _starts_with_sleep_delay

    assert _starts_with_sleep_delay('powershell -NoProfile -Command "Start-Sleep 40; Get-Date"') is True
    assert _starts_with_sleep_delay('bash -c "sleep 20 && echo hi"') is True
    assert _starts_with_sleep_delay("pytest -q") is False

    mgr = TerminalManager(tmp_path, session_id="s_nosleep")
    try:
        # Start a notifying background job
        cmd = f'"{sys.executable}" -c "import time; time.sleep(2); print(\'DONE_REAL\')"'
        started = json.loads(mgr.run_command(cmd, timeout=15, background=True, notify=True))
        assert started["status"] == "running"

        # Reflexive Start-Sleep command MUST be blocked in 0ms without spawning a second bg job
        blocked = json.loads(
            mgr.run_command('powershell -NoProfile -Command "Start-Sleep 30; Get-Date"', timeout=60)
        )
        assert blocked.get("blocked_redundant_sleep") is True
        assert mgr.active_background_count("s_nosleep") == 1
    finally:
        mgr.cleanup(kill_persistent=True)


def test_alternating_two_step_tool_cycle_triggers_loop_guard_without_false_positives(tmp_path: Path) -> None:
    tracker = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Debug hanging app")

    # Rotating bg_xxxx IDs & HH:MM:SS timestamps bypass exact-sig checks, so the 2-step cycle detector must catch A->B->A->B
    g1 = tracker.record_tool_result("terminal", {"command": "check_a"}, json.dumps({"exit_code": 0, "output": "10:01:01 job bg_1111aaaa pending"}))
    g2 = tracker.record_tool_result("terminal", {"command": "check_b"}, json.dumps({"exit_code": 0, "output": "10:01:05 still waiting on bg_1111aaaa"}))
    g3 = tracker.record_tool_result("terminal", {"command": "check_a"}, json.dumps({"exit_code": 0, "output": "10:01:10 job bg_2222bbbb pending"}))
    g4 = tracker.record_tool_result("terminal", {"command": "check_b"}, json.dumps({"exit_code": 0, "output": "10:01:15 still waiting on bg_2222bbbb"}))
    g5 = tracker.record_tool_result("terminal", {"command": "check_a"}, json.dumps({"exit_code": 0, "output": "10:01:20 job bg_3333cccc pending"}))

    assert g1 is None and g2 is None and g3 is None
    assert g4 is not None and "alternating 2-step tool cycle" in g4
    assert g5 is not None and "alternating 2-step tool cycle" in g5

    # Distinct timestamped query ARGUMENTS must NOT be collapsed into a false-positive cycle
    tracker_args = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Inspect snapshots")
    for idx, ts in enumerate(("10:01:01", "10:01:02", "10:01:03", "10:01:04", "10:01:05", "10:01:06")):
        cmd = f"inspect_{'a' if idx % 2 == 0 else 'b'} {ts}"
        assert tracker_args.record_tool_result("terminal", {"command": cmd}, json.dumps({"exit_code": 0, "output": "ok"})) is None

    # Output changing ONLY past char 240 must NOT be treated as no-progress
    hdr = "FIXED_HEADER_" * 22
    tracker_tail = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Tail diffs")
    assert tracker_tail.record_tool_result("terminal", {"command": "tail_a"}, json.dumps({"exit_code": 0, "output": hdr + "result_1"})) is None
    assert tracker_tail.record_tool_result("terminal", {"command": "tail_b"}, json.dumps({"exit_code": 0, "output": hdr + "result_2"})) is None
    assert tracker_tail.record_tool_result("terminal", {"command": "tail_a"}, json.dumps({"exit_code": 0, "output": hdr + "result_3"})) is None
    assert tracker_tail.record_tool_result("terminal", {"command": "tail_b"}, json.dumps({"exit_code": 0, "output": hdr + "result_4"})) is None

    # Revision bump between alternating steps invalidates the 4-step window directly (even without extra receipt in window)
    tracker2 = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Fix tests")
    assert tracker2.record_tool_result("terminal", {"command": "check_a"}, json.dumps({"exit_code": 0, "output": "10:02:01 ok"})) is None
    assert tracker2.record_tool_result("terminal", {"command": "check_b"}, json.dumps({"exit_code": 0, "output": "10:02:02 ok"})) is None
    tracker2._revision += 1
    assert tracker2.record_tool_result("terminal", {"command": "check_a"}, json.dumps({"exit_code": 0, "output": "10:02:03 ok"})) is None
    assert tracker2.record_tool_result("terminal", {"command": "check_b"}, json.dumps({"exit_code": 0, "output": "10:02:04 ok"})) is None


def test_custom_listening_server_auto_demotes_notify_on_elastic_detach_and_background(tmp_path: Path) -> None:
    import time
    from darkwing.tools.terminal_tool import _is_explicit_script_server_command, _is_test_runner_command

    assert _is_test_runner_command("pytest -q") is True
    assert _is_test_runner_command("uv run pytest tests/") is True
    assert _is_test_runner_command("python.exe -m pytest -q") is True
    assert _is_test_runner_command("python test_fixture.py") is True
    assert _is_test_runner_command("python cloudsrv.py") is False
    assert _is_explicit_script_server_command("python cloudsrv.py") is True
    assert _is_explicit_script_server_command("cdb.exe -cf cdb_cmds.txt target.exe") is False
    assert _is_explicit_script_server_command("python debug_trace.py") is False

    srv_script = tmp_path / "cloudsrv.py"
    srv_script.write_text(
        "import socket, time\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "s.bind(('127.0.0.1', 0))\n"
        "s.listen(1)\n"
        "print(f'LISTENING:{s.getsockname()[1]}', flush=True)\n"
        "time.sleep(15)\n",
        encoding="utf-8",
    )
    mgr = TerminalManager(tmp_path, session_id="s_srv")
    try:
        # 1. Foreground elastic detach detects live listening port immediately -> notify=False, detected_server=True
        cmd = f'"{sys.executable}" "{srv_script}"'
        res1 = json.loads(mgr.run_command(cmd, timeout=20, elastic_detach_s=0.6))
        assert res1["status"] == "running"
        assert res1.get("detected_server") is True
        assert res1.get("notify") is False
        assert res1.get("timeout_s") is None
        assert res1.get("listening_ports") and isinstance(res1["listening_ports"][0], int)
        assert mgr.has_pending_notifying_jobs("s_srv") is False

        # 2. Explicit background=True (with default notify=True) auto-demotes once _watch_job detects LISTEN socket
        res2 = json.loads(mgr.run_command(cmd, timeout=20, background=True, notify=True))
        assert res2["status"] == "running"
        jid2 = res2["job_id"]
        # wait_for_next_notification must wake quickly (<4s) once the watcher detects the server socket, NOT time out at 5s!
        t_wait = time.monotonic()
        events = mgr.wait_for_next_notification(timeout=5.0, session_id="s_srv")
        assert time.monotonic() - t_wait < 4.0
        assert events == []
        assert mgr.has_pending_notifying_jobs("s_srv") is False
        st2 = json.loads(mgr.manage_process("status", job_id=jid2))
        assert st2.get("listening_ports") and isinstance(st2["listening_ports"][0], int)
        # Explicit process_manage(action='wait') also returns immediately with detected_server=True
        t_exp = time.monotonic()
        w2 = json.loads(mgr.manage_process("wait", job_id=jid2, timeout=10))
        assert time.monotonic() - t_exp < 2.0
        assert w2.get("detected_server") is True and w2.get("listening_ports")
        # Killing clears cached listening_ports once finished
        mgr.manage_process("kill", job_id=jid2)
        deadline_done = time.monotonic() + 3.0
        while time.monotonic() < deadline_done:
            st_end = json.loads(mgr.manage_process("status", job_id=jid2))
            if st_end.get("done"):
                assert not st_end.get("listening_ports")
                break
            time.sleep(0.05)

        # 3. Non-server script (e.g. debugger/trace wrapper whose child opens an IPC LISTEN socket)
        # MUST keep notify=True and deliver its completion notification when it finishes!
        trace_script = tmp_path / "trace_runner.py"
        trace_script.write_text(
            "import socket, time\n"
            "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
            "s.bind(('127.0.0.1', 0))\n"
            "s.listen(1)\n"
            "time.sleep(1.8)\n"
            "s.close()\n"
            "print('TRACE_FINISHED_OK', flush=True)\n",
            encoding="utf-8",
        )
        res3 = json.loads(mgr.run_command(f'"{sys.executable}" "{trace_script}"', timeout=15, elastic_detach_s=0.4))
        assert res3["status"] == "running"
        assert res3.get("notify") is True
        assert not res3.get("detected_server")
        events3 = mgr.wait_for_next_notification(timeout=6.0, session_id="s_srv")
        assert len(events3) == 1 and "TRACE_FINISHED_OK" in events3[0]["output"]
    finally:
        mgr.cleanup(kill_persistent=True)




