"""Tests for incremental trajectory checkpointing, wall-clock Landing Gear, test-convergence stall exit, and secret redaction."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from darkwing.config import AgentSettings
from darkwing.core.agent import DarkwingAgent
from darkwing.core.verifier import TurnEvidenceTracker, extract_failed_test_count
from darkwing.tools.file_ops import read_file_tool
from darkwing.tools.file_safety import is_sensitive_env_file, redact_secrets
from darkwing.tools.output_distiller import distill_terminal_output


def test_incremental_trajectory_checkpoint_survives_mid_run_error(tmp_path: Path) -> None:
    traj_path = tmp_path / "logs" / "darkwing-trajectory.json"
    calls = {"n": 0}

    def _fake_call(self, *, full_messages, **kwargs):
        calls["n"] += 1
        usage = {"prompt_tokens": 50, "completion_tokens": 12, "cached_tokens": 0}
        if calls["n"] == 1:
            return (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "search_files", "arguments": json.dumps({"pattern": "hello"})},
                        }
                    ],
                },
                usage,
            )
        raise RuntimeError("simulated timeout crash on turn 2")

    agent = DarkwingAgent(
        settings=AgentSettings(
            provider="custom-openai",
            model="fake",
            base_url="http://127.0.0.1:9999/v1",
            api_key="k",
            max_iterations=10,
        ),
        cwd=str(tmp_path),
        home=tmp_path / ".dw",
        client=SimpleNamespace(),
    )
    try:
        agent._call_model = _fake_call.__get__(agent, DarkwingAgent)  # type: ignore[method-assign]
        res = agent.run("Inspect files", trajectory_out=traj_path)
        assert res.get("error")
        assert traj_path.is_file()
        snap = json.loads(traj_path.read_text(encoding="utf-8"))
        assert snap["finish_reason"] == "in_progress"
        assert snap["api_calls"] >= 1
        assert snap["tool_call_count"] >= 1
    finally:
        agent.close()


def test_wall_clock_landing_gear_triggers_before_iter_cap(tmp_path: Path, monkeypatch) -> None:
    seen_tool_contents: list[str] = []
    fake_now = {"t": 1000.0}
    monkeypatch.setattr("darkwing.core.agent.time.monotonic", lambda: fake_now["t"])
    calls = {"n": 0}

    def _fake_call(self, *, full_messages, **kwargs):
        calls["n"] += 1
        for m in full_messages:
            if m.get("role") == "tool":
                seen_tool_contents.append(str(m.get("content") or ""))
        usage = {"prompt_tokens": 80, "completion_tokens": 10, "cached_tokens": 0}
        if calls["n"] == 1:
            # Advance clock past 75% of 100s wall budget on iteration 1 (well below max_iterations=200!)
            fake_now["t"] = 1080.0
            return (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "w1",
                            "type": "function",
                            "function": {"name": "search_files", "arguments": json.dumps({"pattern": "x"})},
                        }
                    ],
                },
                usage,
            )
        (tmp_path / "solution.txt").write_text("n\nget bag\n", encoding="utf-8")
        return ({"role": "assistant", "content": "Wrote solution.txt."}, usage)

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
        res = agent.run("Write `solution.txt` with all moves.", wall_budget_s=100.0)
        assert res.get("landing_gear_triggered") is True
        assert any("80s/100s wall-clock budget" in c and "solution.txt" in c for c in seen_tool_contents)
    finally:
        agent.close()


def test_convergence_stall_exit_detects_flat_and_worsening_failures_only(tmp_path: Path) -> None:
    assert extract_failed_test_count("2 failed, 8 passed in 0.12s") == 2
    assert extract_failed_test_count("FAILED (failures=1, errors=2)") == 3
    assert extract_failed_test_count("10 passed in 0.05s") == 0

    tracker = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Fix tests")
    # Shrinking failures (5 -> 3 -> 1) MUST NOT trigger stall!
    assert tracker.record_tool_result("terminal", {"command": "pytest -q"}, json.dumps({"exit_code": 1, "output": "5 failed, 1 passed"})) is None
    assert tracker.record_tool_result("terminal", {"command": "pytest -q"}, json.dumps({"exit_code": 1, "output": "3 failed, 3 passed"})) is None
    assert tracker.record_tool_result("terminal", {"command": "pytest -q"}, json.dumps({"exit_code": 1, "output": "1 failed, 5 passed"})) is None
    # Passing test clears history
    assert tracker.record_tool_result("terminal", {"command": "pytest -q"}, json.dumps({"exit_code": 0, "output": "6 passed"})) is None

    # Flat/worsening failures across 3 distinct outputs (4 -> 4 -> 5) MUST trigger stall pivot!
    assert tracker.record_tool_result("terminal", {"command": "pytest -q"}, json.dumps({"exit_code": 1, "output": "run A\n4 failed, 2 passed"})) is None
    assert tracker.record_tool_result("terminal", {"command": "pytest -q"}, json.dumps({"exit_code": 1, "output": "run B\n4 failed, 2 passed"})) is None
    stall = tracker.record_tool_result("terminal", {"command": "pytest -q"}, json.dumps({"exit_code": 1, "output": "run C\n5 failed, 1 passed"}))
    assert stall is not None and "test-convergence stall (4 -> 4 -> 5" in stall


def test_secret_redaction_scrubs_keys_and_env_secrets_without_false_positives(tmp_path: Path) -> None:
    # Unambiguous secrets get redacted
    sample = (
        "OPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuvwxyz123456\n"
        "GH=ghp_1234567890abcdefghij1234567890abcd\n"
        "HF=hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234\n"
        "AWS=AKIAIOSFODNN7EXAMPLE\n"
        "SHA256=bee26a133f103b9ecda444c70ec22cafef6e31a3de7af6d047974dc90ce3defe\n"
    )
    redacted, count = redact_secrets(sample)
    assert count == 4
    assert "[REDACTED:OPENAI_KEY]" in redacted
    assert "[REDACTED:GH_TOKEN]" in redacted
    assert "[REDACTED:HF_TOKEN]" in redacted
    assert "[REDACTED:AWS_KEY]" in redacted
    # SHA-256 hash MUST stay 100% untouched!
    assert "bee26a133f103b9ecda444c70ec22cafef6e31a3de7af6d047974dc90ce3defe" in redacted

    # .env file masks secret values while keeping non-secret config readable; .env.example stays untouched
    env_file = tmp_path / ".env"
    env_file.write_text("PORT=8080\nDATABASE_URL=postgres://user:supersecret@db/prod\nMY_API_KEY=plain_secret_999\n", encoding="utf-8")
    ex_file = tmp_path / ".env.example"
    ex_file.write_text("PORT=8080\nMY_API_KEY=your_key_here\n", encoding="utf-8")

    assert is_sensitive_env_file(env_file) is True
    assert is_sensitive_env_file(ex_file) is False

    r_env = json.loads(read_file_tool(".env", cwd=str(tmp_path)))
    assert "PORT=8080" in r_env["content"]
    assert "supersecret" not in r_env["content"]
    assert "plain_secret_999" not in r_env["content"]
    assert "[REDACTED:ENV_SECRET]" in r_env["content"]
    assert r_env.get("secrets_redacted", 0) >= 2

    r_ex = json.loads(read_file_tool(".env.example", cwd=str(tmp_path)))
    assert "your_key_here" in r_ex["content"]
    assert "secrets_redacted" not in r_ex

    # Terminal output distiller also redacts leaked tokens
    out_txt, _ = distill_terminal_output("env", "TOKEN=hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234\n", 0)
    assert "ABCDEFGHIJKLMNOPQRSTUVWXYZ" not in out_txt
    assert "[REDACTED:HF_TOKEN]" in out_txt
