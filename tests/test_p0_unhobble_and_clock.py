"""Tests for P0 Unhobbling & Live Elapsed-Time Clock improvements:
- KV-cache-safe live `[clock: ...]` footer (0 extra bytes when wall_budget_s == 0)
- General 75% wall-clock Landing Gear even when deliverable filename isn't backticked
- Plain-prose output filename extraction (`output ... titled primers.fasta` without false-matching inputs)
- `unwrap_deferred_tool_call` rescuing double-wrapped / flattened `tool_call` payloads
- `process_manage(wait/status/list/output)` exemption from false identical-output `loop_guard`
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from darkwing.config import AgentSettings
from darkwing.core.agent import DarkwingAgent
from darkwing.core.verifier import (
    TurnEvidenceTracker,
    extract_prompt_deliverables,
    format_wall_clock_footer,
)
from darkwing.tools.registry import ToolRegistry, unwrap_deferred_tool_call
from darkwing.tools.terminal_tool import TerminalManager


def test_wall_clock_footer_zero_overhead_when_inactive_and_formats_when_active(monkeypatch) -> None:
    # Inactive when wall_budget_s < 60
    assert format_wall_clock_footer(elapsed_s=12.0, wall_budget_s=0.0, iteration=3, max_iterations=200) == ""
    assert format_wall_clock_footer(elapsed_s=12.0, wall_budget_s=30.0, iteration=3, max_iterations=200) == ""

    # Active when wall_budget_s >= 60
    footer = format_wall_clock_footer(elapsed_s=252.0, wall_budget_s=1800.0, iteration=14, max_iterations=200)
    assert footer == "\n[clock: 4m12s / 30m00s (14% used, 25m48s left) | iter 14/200]"

    # Env kill-switch disables cleanly
    monkeypatch.setenv("DARKWING_WALL_CLOCK", "0")
    assert format_wall_clock_footer(elapsed_s=252.0, wall_budget_s=1800.0, iteration=14, max_iterations=200) == ""


def test_prose_output_deliverable_extraction_skips_inputs_and_catches_outputs() -> None:
    prompt = (
        "The file titled sequences.fasta contains input sequences.\n"
        "The output fasta file should be titled primers.fasta.\n"
        "Save the final report as summary.md."
    )
    files, _ = extract_prompt_deliverables(prompt)
    assert "primers.fasta" in files
    assert "summary.md" in files
    assert "sequences.fasta" not in files


def test_unwrap_deferred_tool_call_rescues_double_wrapped_and_flat_payloads(tmp_path: Path) -> None:
    # Normal call unchanged
    name, args = unwrap_deferred_tool_call({"name": "code_mode", "arguments": {"code": "x = 1"}})
    assert name == "code_mode" and args == {"code": "x = 1"}

    # Double-wrapped call (observed in live Qwen4 trajectories!)
    name2, args2 = unwrap_deferred_tool_call({
        "name": "code_mode",
        "arguments": {"name": "code_mode", "arguments": {"code": "dw.emit('hi')"}},
    })
    assert name2 == "code_mode" and args2 == {"code": "dw.emit('hi')"}

    # Flattened call without `arguments` wrapper
    name3, args3 = unwrap_deferred_tool_call({"name": "view_image", "path": "/app/cutsite.png"})
    assert name3 == "view_image" and args3 == {"path": "/app/cutsite.png"}

    # Tool with its own `name` parameter (save_skill) MUST NOT be corrupted
    name4, args4 = unwrap_deferred_tool_call({
        "name": "save_skill",
        "arguments": {"name": "my-skill", "description": "desc", "content": "body"},
    })
    assert name4 == "save_skill"
    assert args4 == {"name": "my-skill", "description": "desc", "content": "body"}

    # End-to-end dispatch through ToolRegistry executes rescued code_mode cleanly
    mgr = TerminalManager(tmp_path, session_id="s_unwrap")
    try:
        reg = ToolRegistry(cwd=str(tmp_path), terminal_mgr=mgr)
        raw_out = reg.dispatch(
            "tool_call",
            {
                "name": "code_mode",
                "arguments": {"name": "code_mode", "arguments": {"code": "dw.emit('rescued_ok')"}},
            },
        )
        data = json.loads(raw_out)
        assert data.get("ok") is True
        assert "rescued_ok" in str(data.get("output") or "")
    finally:
        mgr.cleanup(kill_persistent=True)


def test_process_manage_wait_heartbeats_do_not_trigger_false_loop_guard(tmp_path: Path) -> None:
    tracker = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Wait for job")
    still_running = json.dumps({"job_id": "bg_1", "done": False, "still_running": True, "elapsed_s": 90.0})
    assert tracker.record_tool_result("process_manage", {"action": "wait", "job_id": "bg_1", "timeout": 90}, still_running) is None
    assert tracker.record_tool_result("process_manage", {"action": "wait", "job_id": "bg_1", "timeout": 90}, still_running) is None
    assert tracker.record_tool_result("process_manage", {"action": "wait", "job_id": "bg_1", "timeout": 90}, still_running) is None


def test_agent_emits_live_clock_and_general_wall_landing_gear_without_backticked_file(tmp_path: Path, monkeypatch) -> None:
    seen_tool_contents: list[str] = []
    fake_now = {"t": 5000.0}
    monkeypatch.setattr("darkwing.core.agent.time.monotonic", lambda: fake_now["t"])
    calls = {"n": 0}

    def _fake_call(self, *, full_messages, **kwargs):
        calls["n"] += 1
        for m in full_messages:
            if m.get("role") == "tool":
                seen_tool_contents.append(str(m.get("content") or ""))
        usage = {"prompt_tokens": 100, "completion_tokens": 10, "cached_tokens": 0}
        if calls["n"] == 1:
            fake_now["t"] = 5300.0  # 5m / 30m (17%)
            return (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "search_files", "arguments": json.dumps({"pattern": "a"})}}
                    ],
                },
                usage,
            )
        if calls["n"] == 2:
            fake_now["t"] = 6400.0  # 23m20s / 30m (78% -> triggers general wall Landing Gear even with no filename in prompt!)
            return (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c2", "type": "function", "function": {"name": "search_files", "arguments": json.dumps({"pattern": "b"})}}
                    ],
                },
                usage,
            )
        return ({"role": "assistant", "content": "Done."}, usage)

    agent = DarkwingAgent(
        settings=AgentSettings(
            provider="custom-openai",
            model="fake",
            base_url="http://127.0.0.1:9999/v1",
            api_key="k",
            max_iterations=200,
        ),
        cwd=str(tmp_path),
        home=tmp_path / ".dw",
        client=SimpleNamespace(),
    )
    try:
        agent._call_model = _fake_call.__get__(agent, DarkwingAgent)  # type: ignore[method-assign]
        res = agent.run("Analyze the workspace and finish the task.", wall_budget_s=1800.0)
        assert res.get("landing_gear_triggered") is True
        assert any("[clock: 5m00s / 30m00s (17% used, 25m00s left) | iter 1/200]" in c for c in seen_tool_contents)
        assert any("[budget_checkpoint: 1400s/1800s wall-clock budget used." in c for c in seen_tool_contents)
        assert any("[clock: 23m20s / 30m00s (78% used, 6m40s left) | iter 2/200]" in c for c in seen_tool_contents)
    finally:
        agent.close()
