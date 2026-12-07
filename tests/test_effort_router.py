"""Tests for harmonized auto-effort v2, PLE-derived harness upgrades, and Web UI effort control."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace

from darkwing.config import AgentSettings
from darkwing.core.agent import DarkwingAgent, _is_transient_api_error
from darkwing.core.epoch_archive import DEFAULT_MIN_ITEM_CHARS, EpochArchiveStore
from darkwing.runtime.adaptive_thinking import (
    apply_adaptive_thinking_kwargs,
    classify_task_effort,
    decide_thinking,
    step_down_effort,
)
from darkwing.tools.archive_tool import read_archive_tool
from darkwing.tools.output_distiller import DEFAULT_CLEAN_OUTPUT_MAX_CHARS, distill_terminal_output
from darkwing.tools.registry import DEFAULT_DEFERRED, ToolRegistry
from darkwing.tools.terminal_tool import TerminalManager
from darkwing.tools.view_image import view_image_tool
from darkwing.web.server import _INDEX_HTML


def test_classify_task_effort_safe_by_default_v2() -> None:
    # Whitelist-only fast lane -> off
    assert classify_task_effort("hi", qwen4=True)[0] == "off"
    assert classify_task_effort("Thanks!", qwen4=True)[0] == "off"
    assert classify_task_effort("rename foo to bar", qwen4=True)[0] == "off"
    assert classify_task_effort("fix typo in README.md", qwen4=True)[0] == "off"
    assert classify_task_effort("What is the version in pyproject.toml?", qwen4=True, has_tools=False)[0] == "off"
    # With tools attached, never drop non-trivial conversational tool tasks to off (fixes FAST54 Tool-Eval-4)
    assert classify_task_effort("Book a flight from NYC to LAX for next Tuesday", qwen4=True, has_tools=True)[0] == "high"
    # Multiple-choice logic & strict constraints stay at high (fixes FAST54 ARC-18 & IFEval-27)
    assert classify_task_effort("Which gas is most abundant in Earth's atmosphere?\nA) O2\nB) N2\nC) CO2\nD) Ar", qwen4=True)[0] == "high"
    assert classify_task_effort("Write exactly 3 paragraphs in all lowercase without using the letter e.", qwen4=True)[0] == "high"
    # Normal coding stays at high on Qwen4
    assert classify_task_effort("Add a clamp(x, lo, hi) helper to math_utils.py and run pytest", qwen4=True)[0] == "high"
    # Ambient workspace_files XML stripped before checking trivial edit
    with_ambient = (
        "rename foo to bar\n\n"
        "<workspace_files count=\"5\">\na.py\nb.py\nc.py\nd.py\ne.py\n</workspace_files>"
    )
    assert classify_task_effort(with_ambient, qwen4=True)[0] == "off"
    # Hard reasoning cues -> xhigh
    assert classify_task_effort("Find the race condition and deadlock in store.py", qwen4=True)[0] == "xhigh"
    assert classify_task_effort("Perform a security audit of auth.py", qwen4=True)[0] == "xhigh"


def test_monotonic_kv_safe_pinning_ratchet_and_recovery_step_down() -> None:
    msgs = [
        {"role": "user", "content": "Add a clamp helper to math_utils.py"},
        {"role": "assistant", "content": "Reading file."},
        {"role": "tool", "content": '{"ok": true}'},
    ]
    d1 = decide_thinking(msgs[:1], iteration=1, effort_mode="auto", qwen4=True, pinned_effort=None, has_tools=True)
    assert d1.reasoning_effort == "high"

    # Turn 2 stays pinned at high (KV-cache safe)
    d2 = decide_thinking(msgs, iteration=2, effort_mode="auto", qwen4=True, pinned_effort=d1.reasoning_effort, has_tools=True)
    assert d2.reasoning_effort == "high"
    assert d2.reason == "pinned_kv_stable"

    # Loop-guard rescue ratchets monotonically high -> xhigh
    msgs_loop = [*msgs, {"role": "tool", "content": "[loop_guard: identical call repeated 2x]"}]
    d3 = decide_thinking(msgs_loop, iteration=3, effort_mode="auto", qwen4=True, pinned_effort=d2.reasoning_effort, has_tools=True)
    assert d3.reasoning_effort == "xhigh"
    assert d3.reason == "loop_rescue"

    # Temporary recovery step-down overrides even explicit high/xhigh
    assert step_down_effort("xhigh", strike=1, qwen4=True) == "high"
    assert step_down_effort("high", strike=1, qwen4=True) == "low"
    assert step_down_effort("high", strike=1, qwen4=False) == "medium"
    assert step_down_effort("high", strike=2, qwen4=False) == "low"

    kw = {"model": "qwen4-35b-a3b"}
    d_rec = apply_adaptive_thinking_kwargs(
        kw,
        msgs[:1],
        base_url="http://127.0.0.1:18080/v1",
        iteration=2,
        effort_mode="high",
        recovery_effort_override="medium",  # Qwen4 clamps medium -> low
    )
    assert d_rec.reasoning_effort == "low"
    assert kw["extra_body"]["chat_template_kwargs"]["reasoning_effort"] == "low"


def test_apply_adaptive_kwargs_routes_cloud_auto_effort() -> None:
    kw = {"model": "claude-sonnet-4-5"}
    dec = apply_adaptive_thinking_kwargs(
        kw,
        [{"role": "user", "content": "Find the race condition in cache.py"}],
        base_url="https://api.anthropic.com/v1",
        iteration=1,
        effort_mode="auto",
    )
    assert dec.reasoning_effort == "xhigh"
    assert "extra_body" not in kw


def test_distiller_preserves_clean_output_up_to_24kb_and_pages_above(tmp_path: Path) -> None:
    assert DEFAULT_CLEAN_OUTPUT_MAX_CHARS == 24_000
    assert DEFAULT_MIN_ITEM_CHARS == 24_000
    store = EpochArchiveStore(tmp_path / "archive.sqlite3")

    # Clean 10 KB stdout must stay 100% verbatim inline (not distilled at 3.5 KB!), while still archived losslessly
    clean_10k = "\n".join(f"row_{i:04d}: value={i * 7}" for i in range(400))
    assert len(clean_10k) > 5_000 and len(clean_10k) < 24_000
    out_clean, dig_clean = distill_terminal_output("python inspect.py", clean_10k, 0, store=store)
    assert out_clean == clean_10k
    assert dig_clean is not None

    # Clean 30 KB stdout gets line-aligned head+tail paging + lossless line-based read_archive recall
    clean_30k = "\n".join(f"item_{i:04d}: payload={'x' * 40}" for i in range(600))
    assert len(clean_30k) > 24_000
    out_big, dig_big = distill_terminal_output("python dump.py", clean_30k, 0, store=store)
    assert dig_big is not None
    assert "Paged clean terminal output" in out_big
    assert "start_line=" in out_big

    # Line-based read_archive slices cleanly
    sliced = json.loads(read_archive_tool(store, mode="read", digest=dig_big[:12], start_line=10, max_lines=5))
    assert sliced["start_line"] == 10
    assert sliced["end_line"] == 14
    assert sliced["total_lines"] == 600
    assert "L10: item_0009:" in sliced["content"]
    assert sliced["has_more"] is True
    assert sliced["next_start_line"] == 15

    # Failing 8 KB pytest output still triggers error distillation
    failing_8k = "\n".join(f"ok line {i} {'z' * 50}" for i in range(140)) + "\nFAILED tests/test_a.py::test_x\nAssertionError: boom\n1 failed"
    out_fail, dig_fail = distill_terminal_output("pytest -q", failing_8k, 1, store=store)
    assert dig_fail is not None
    assert "Distilled terminal output" in out_fail
    assert "AssertionError: boom" in out_fail


def test_view_image_deferred_tool_and_receipt(tmp_path: Path) -> None:
    assert "view_image" in DEFAULT_DEFERRED
    reg = ToolRegistry(cwd=str(tmp_path), terminal_mgr=TerminalManager(cwd=str(tmp_path)))
    hot_names = {t["function"]["name"] for t in reg.active_schemas()}
    assert "view_image" not in hot_names

    # 1x1 valid PNG
    png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    img = tmp_path / "chart.png"
    img.write_bytes(base64.b64decode(png_b64))
    raw = view_image_tool("chart.png", cwd=str(tmp_path))
    rec = json.loads(raw)
    assert rec["ok"] is True
    assert rec["width"] == 1 and rec["height"] == 1
    assert Path(rec["image_path"]).is_file()

    bad = json.loads(view_image_tool("notes.txt", cwd=str(tmp_path)))
    assert bad["ok"] is False


def test_transient_error_classifier_and_starvation_recovery(tmp_path: Path, monkeypatch) -> None:
    assert _is_transient_api_error(RuntimeError("Anthropic API error HTTP 429: rate_limit")) is True
    assert _is_transient_api_error(RuntimeError("Anthropic API error HTTP 529: overloaded")) is True
    assert _is_transient_api_error(RuntimeError("Local LLM endpoint http://127.0.0.1:18080/v1 is not listening (connection refused).")) is False
    assert _is_transient_api_error(ValueError("bad argument")) is False

    # End-to-end agent test: 1st call fails with 429, 2nd call hits empty length starvation, 3rd call succeeds at stepped-down effort
    monkeypatch.setattr("darkwing.core.agent._TRANSIENT_RETRY_WAITS", (0.01, 0.01))
    settings = AgentSettings(
        base_url="https://api.openai.com/v1",
        model="gpt-5",
        api_key="test-key",
        thinking_effort="high",
        enable_thinking=True,
        cwd=str(tmp_path),
    )
    agent = DarkwingAgent(settings=settings, home=tmp_path / "home")
    calls_seen: list[str | None] = []

    def fake_call_model(**kwargs):
        calls_seen.append(kwargs.get("recovery_effort_override"))
        n = len(calls_seen)
        if n == 1:
            err = Exception("HTTP 429 Too Many Requests")
            err.status_code = 429
            raise err
        if n == 2:
            return {"role": "assistant", "content": "", "reasoning_content": "thinking forever..."}, {
                "prompt_tokens": 100,
                "completion_tokens": 4096,
                "cached_tokens": 0,
                "finish_reason": "length",
            }
        return {"role": "assistant", "content": "Recovered cleanly!"}, {
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "cached_tokens": 80,
            "finish_reason": "stop",
        }

    monkeypatch.setattr(agent, "_call_model", fake_call_model)
    try:
        res = agent.run("Solve this carefully")
    finally:
        agent.close()

    assert res["final_response"] == "Recovered cleanly!"
    assert res["transient_retries"] == 1
    assert res["starvation_recoveries"] == 1
    assert calls_seen == [None, None, "medium"]


def test_web_ui_has_five_mode_effort_select() -> None:
    assert 'id="thinkingSelect"' in _INDEX_HTML
    for opt in ('value="auto"', 'value="off"', 'value="low"', 'value="high"', 'value="xhigh"'):
        assert opt in _INDEX_HTML
    assert "setThinkingEffort" in _INDEX_HTML
    _ = SimpleNamespace(ok=True)


def test_terminal_detached_child_pipe_cutoff_fast_and_preserves_stdout(tmp_path: Path) -> None:
    import sys
    import time

    import psutil

    script = tmp_path / "spawn_child.py"
    script.write_text(
        "import subprocess, sys\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)'], close_fds=False)\n"
        "print('PIPE_OK_PID=' + str(p.pid), flush=True)\n",
        encoding="utf-8",
    )
    mgr = TerminalManager(cwd=tmp_path)
    pids: list[int] = []
    try:
        t0 = time.monotonic()
        fg = json.loads(mgr.run_command(f'"{sys.executable}" spawn_child.py', timeout=10))
        fg_dt = time.monotonic() - t0
        assert fg["exit_code"] == 0
        assert "PIPE_OK_PID=" in fg["output"]
        assert fg_dt < 1.0
        pids.append(int(fg["output"].split("PIPE_OK_PID=")[1].split()[0]))

        t1 = time.monotonic()
        mgr.run_command(f'"{sys.executable}" spawn_child.py', background=True, notify=True)
        ev = mgr.wait_for_next_notification(timeout=2.0)
        bg_dt = time.monotonic() - t1
        assert len(ev) == 1
        assert "PIPE_OK_PID=" in ev[0]["output"]
        assert bg_dt < 1.2
        pids.append(int(ev[0]["output"].split("PIPE_OK_PID=")[1].split()[0]))
    finally:
        mgr.cleanup()
        for pid in pids:
            try:
                psutil.Process(pid).kill()
            except Exception:
                pass


def test_headless_cli_harbor_metering_proxy_contract(tmp_path: Path, monkeypatch) -> None:
    """Verify Darkwing CLI matches Harness Leaderboard / Harbor metering-proxy requirements end-to-end."""
    import http.server
    import threading

    from darkwing.cli.main import main as cli_main

    captured_bodies: list[dict] = []

    class _MockMeterHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            captured_bodies.append(body)
            reply = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "HARBOR_OK"},
                }],
                "usage": {"prompt_tokens": 120, "completion_tokens": 10},
            }
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockMeterHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    traj_file = tmp_path / "traj.json"
    monkeypatch.setenv("DARKWING_HOME", str(tmp_path / "dw_home"))
    try:
        rc = cli_main([
            "-p", "Say ok",
            "--cwd", str(tmp_path),
            "--provider", "custom-openai",
            "--base-url", f"http://127.0.0.1:{port}/v1",
            "--api-key", "hlb-sandbox-test",
            "--model", "deepseek-ai/DeepSeek-V4.1-Flash",
            "--reasoning-effort", "high",
            "--context-window", "262144",
            "--max-output-tokens", "0",
            "--supports-vision", "false",
            "--max-iterations", "0",
            "--no-stream",
            "--trajectory-out", str(traj_file),
        ])
    finally:
        srv.shutdown()
        srv.server_close()

    assert rc == 0
    assert len(captured_bodies) == 1
    sent = captured_bodies[0]
    assert sent["model"] == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert sent.get("reasoning_effort") == "high"
    assert "max_tokens" not in sent
    assert "chat_template_kwargs" not in sent
    assert "dry_multiplier" not in sent

    traj = json.loads(traj_file.read_text(encoding="utf-8"))
    assert traj["schema_version"] == "darkwing-trajectory-v1"
    assert traj["finish_reason"] == "completed"
    assert traj["tool_call_count"] == 0
    assert traj["final_response"] == "HARBOR_OK"
    assert traj["context_length"] == 262144
    assert traj["max_output_tokens"] == 0
    assert traj["supports_vision"] is False


def test_normalize_prompt_argv_handles_leading_dash_and_stdin():
    from darkwing.cli.main import _normalize_prompt_argv

    assert _normalize_prompt_argv(["-p", "- Fix the bug", "--no-stream"]) == ["-p=- Fix the bug", "--no-stream"]
    assert _normalize_prompt_argv(["--prompt", "--step 1"]) == ["--prompt=--step 1"]
    assert _normalize_prompt_argv(["-p", "-"]) == ["-p", "-"]
    assert _normalize_prompt_argv(["--no-stream", "--", "-p", "- raw"]) == ["--no-stream", "--", "-p", "- raw"]


def test_harbor_leading_dash_prompt_no_at_expand_and_temperature_zero(tmp_path, monkeypatch):
    """Verify Pi/Harbor edge cases: leading-dash prompt after '--', --no-at-expand, and falsy temperature=0.0."""
    import http.server
    import json
    import threading
    from darkwing.cli.main import main as cli_main

    (tmp_path / "secret.txt").write_text("DO_NOT_INJECT", encoding="utf-8")
    captured_bodies = []

    class _MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            captured_bodies.append(json.loads(self.rfile.read(n).decode("utf-8")))
            reply = {
                "id": "chatcmpl-test2",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "DASH_OK"},
                }],
                "usage": {"prompt_tokens": 50, "completion_tokens": 5},
            }
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    traj_file = tmp_path / "traj2.json"
    monkeypatch.setenv("DARKWING_HOME", str(tmp_path / "dw_home"))
    try:
        rc = cli_main([
            "--cwd", str(tmp_path),
            "--provider", "custom-openai",
            "--base-url", f"http://127.0.0.1:{port}/v1",
            "--api-key", "harbor-key",
            "--model", "Qwen/Qwen4-35B-A3B",
            "--reasoning-effort", "off",
            "--temperature", "0.0",
            "--no-at-expand",
            "--no-stream",
            "--trajectory-out", str(traj_file),
            "--", "- Fix issue in @secret.txt",
        ])
    finally:
        srv.shutdown()
        srv.server_close()

    assert rc == 0
    assert len(captured_bodies) == 1
    sent = captured_bodies[0]
    assert sent["temperature"] == 0.0
    user_msgs = [m["content"] for m in sent["messages"] if m.get("role") == "user"]
    assert user_msgs[-1].startswith("- Fix issue in @secret.txt")
    assert "[Attached workspace @file references]" not in user_msgs[-1]
    assert "DO_NOT_INJECT" not in user_msgs[-1]

    traj = json.loads(traj_file.read_text(encoding="utf-8"))
    assert traj["temperature"] == 0.0
    assert traj["finish_reason"] == "completed"
    assert traj["final_response"] == "DASH_OK"
