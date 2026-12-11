"""Focused regression checks for CLI state, rendering and recovery."""
import io
import json
import subprocess
import time
from unittest.mock import Mock

import pytest
from rich.cells import cell_len
from rich.console import Console

from darkwing.cli.main import expand_at_mentions
from darkwing.cli.ui import DarkwingUI, _git_info, git_dirty_snapshot
from darkwing.config import AgentSettings
from darkwing.core.agent import DarkwingAgent
from darkwing.core.trajectory import write_trajectory
from darkwing.runtime import local_qwen
from darkwing.tools.search_tool import search_files_tool


def test_offline_hub_takes_one_snapshot_per_refresh(tmp_path, monkeypatch):
    monkeypatch.setenv("DARKWING_HOME", str(tmp_path))
    snapshot = Mock(return_value=set())
    monkeypatch.setattr(local_qwen, "_listening_ports", snapshot)
    hub = local_qwen.LocalEngineHub()
    assert all(st["state"] == "off" for st in hub.statuses().values())
    snapshot.assert_called_once()
    snapshot.return_value = {hub.qwen35.port}
    monkeypatch.setattr(local_qwen, "_query_served_models", lambda *a, **k: [local_qwen.QWEN35_ALIAS])
    assert hub.statuses()["qwen35"]["state"] == "ready"


@pytest.mark.parametrize("width", [12, 24, 40, 60, 80, 120, 180])
def test_toolbar_width_and_literal_markup(width, tmp_path):
    ui = DarkwingUI(history_path=tmp_path / "history")
    ui._flash_notice = ("a < b & [x] 中文", time.monotonic() + 5)
    ui.pending_images = [tmp_path / "sample.png"]
    toolbar = ui.build_toolbar(model="m<&> 世界", width=width, hybrid_on=True, web_on=True,
                               last_ctx_tokens=75000, sharpen_on=True, undo_depth=7)
    text = "".join(value for _, value in toolbar.__pt_formatted_text__())
    assert cell_len(text) < width
    if width >= 80:
        assert "a < b & [x] 中文" in text
        assert "HYBRID WEB" in text
    if width >= 120:
        assert "m<&> 世界" in text


def test_annotated_receipt_and_literal_errors(tmp_path):
    ui = DarkwingUI(history_path=tmp_path / "history", verbose_tools=True)
    output = io.StringIO()
    ui.console = Console(file=output, width=100, force_terminal=False)
    ui.start_turn_display()
    ui.show_tool_call("terminal", {"command": "sample"})
    ui.show_tool_result("terminal", '{"exit_code":2,"elapsed_s":1}\n[clock: 1s]')
    ui.finish_turn({"prefinish_gate_triggered": True, "session_save_error": "disk full"},
                   ctx_limit=8192)
    ui.error("failure [/b] [red]literal[/red]")
    assert ui.last_tool_steps[0]["status"] == "err"
    assert "verified" not in output.getvalue()
    assert "disk full" in output.getvalue()
    assert "[/b] [red]literal[/red]" in output.getvalue()


def test_redirected_stdout_does_not_open_windows_console(tmp_path, monkeypatch):
    import sys
    from darkwing.cli import ui

    monkeypatch.setattr(sys, "stdin", Mock(isatty=lambda: True))
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    session = Mock(side_effect=AssertionError("no terminal"))
    monkeypatch.setattr(ui, "PromptSession", session)
    assert DarkwingUI(history_path=tmp_path / "history")._ptk_session is None
    session.assert_not_called()


def test_stream_keeps_bounded_preview_and_full_reply(tmp_path):
    ui = DarkwingUI(history_path=tmp_path / "history")
    output = io.StringIO()
    ui.console = Console(file=output, width=80, height=20, force_terminal=False)
    ui.start_turn_display()
    for fragment in ["first-line\n" + "line\n" * 2000, "last-line\n", "tail\n"]:
        ui._last_stream_render_ts = 0
        ui.on_token(fragment)
    assert ui._preview.endswith("last-line\ntail\n")
    assert len(ui._preview) < 200
    assert "".join(ui._stream_buf).startswith("first-line")
    ui.finish_turn({"final_response": "Final reply"}, ctx_limit=8192)
    assert ui._preview == ""
    assert output.getvalue().count("Final reply") == 1


def test_search_and_mentions_use_read_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("DARKWING_REDACT_SECRETS", "1")
    (tmp_path / ".env").write_text("SERVICE_TOKEN=sample-value\n", encoding="utf-8")
    (tmp_path / "id_rsa").write_text("do not attach", encoding="utf-8")
    (tmp_path / "data.bin").write_bytes(b"\0hidden")
    (tmp_path / "report.txt").write_text("foo\nmiddle\nend\n", encoding="utf-8")
    prompt, paths = expand_at_mentions("See @.env @id_rsa @data.bin", str(tmp_path))
    assert paths == [".env", "data.bin"]
    assert "sample-value" not in prompt and "hidden" not in prompt
    assert "REDACTED" in prompt
    matches = json.loads(search_files_tool("^middle$", cwd=str(tmp_path)))["matches"]
    assert matches == [{"file": "report.txt", "line": 2, "text": "middle"}]
    output = search_files_tool("TOKEN", cwd=str(tmp_path))
    assert "REDACTED" in output and "sample-value" not in output


def test_git_unicode_rename(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-b", "sample")
    (tmp_path / "old").write_text("content", encoding="utf-8")
    git("add", "old")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org",
        "-c", "commit.gpgsign=false", "commit", "-m", "initial")
    git("mv", "old", "two café.txt")
    assert _git_info(str(tmp_path)) == ("sample", 1)
    assert git_dirty_snapshot(str(tmp_path)) == {"two café.txt": "R "}


def test_failed_publication_preserves_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "trace.json"
    write_trajectory(path, AgentSettings(), {"messages": []}, "in_progress")
    original = path.read_bytes()

    def fail(*args):
        raise PermissionError("in use")

    monkeypatch.setattr("darkwing.core.trajectory.os.replace", fail)
    with pytest.raises(PermissionError):
        write_trajectory(path, AgentSettings(), {"messages": [{"role": "user"}]}, "completed")
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_switch_failure_preserves_client_and_configuration(tmp_path, monkeypatch):
    old = Mock()
    agent = DarkwingAgent(client=old, settings=AgentSettings(api_key="test-key", profile="test"),
                          home=tmp_path, cwd=str(tmp_path), enable_sessions=False)
    build = Mock(side_effect=RuntimeError("unavailable"))
    monkeypatch.setattr("darkwing.core.agent.build_harmonized_client", build)
    try:
        with pytest.raises(RuntimeError):
            agent.switch_backend(base_url="http://127.0.0.1:4040/v1", model="next")
        assert agent._client is old
        assert agent.settings.model != "next"
        old.close.assert_not_called()
        build.side_effect = None
        agent.switch_backend(base_url="http://127.0.0.1:4040/v1", model="next", max_output_tokens=0)
        assert agent.settings.model == "next"
        assert agent.settings.max_output_tokens == 0
        assert not build.call_args.kwargs["api_key"]
        assert not build.call_args.kwargs["profile_name"]
        old.close.assert_called_once()
    finally:
        agent.close()


def test_unlimited_profile_round_trip():
    from darkwing.providers import ModelProfile

    profile = ModelProfile.from_dict("test", {"model": "model", "max_output_tokens": 0})
    assert profile.to_config_dict()["max_output_tokens"] == 0


def test_ollama_metadata_overlaps_and_preserves_order(monkeypatch):
    from threading import Barrier
    from darkwing.providers import discovery

    ready = Barrier(3, timeout=5)
    names = ["z", "b", "a"]

    def get(url, **kwargs):
        rows = names if url.endswith("/tags") else names[:1]
        return 200, {"models": [{"name": name} for name in rows]}

    def post(url, payload, **kwargs):
        ready.wait()
        return 200, {"model_info": {"a.context_length": ord(payload["name"])}}

    monkeypatch.setattr(discovery, "_http_get_json", get)
    monkeypatch.setattr(discovery, "_http_post_json", post)
    models = discovery._probe_ollama()
    assert [m.model for m in models] == names
    assert [m.context_length for m in models] == list(map(ord, names))
    assert [m.loaded for m in models] == [True, False, False]


def test_web_annotated_receipt_and_session_save_failure(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from darkwing.web.server import create_app

    agent = DarkwingAgent(client=Mock(), home=tmp_path / "home", cwd=str(tmp_path))

    def run(prompt, **kwargs):
        agent.on_tool_result("terminal", '{"exit_code":1}\n[clock: 1s]')
        return {"final_response": "ok", "session_save_error": "disk full"}

    monkeypatch.setattr(agent, "run", run)
    try:
        with TestClient(create_app(agent=agent, home=agent.home, cwd=str(tmp_path))) as client:
            response = client.post("/api/chat", json={"message": "sample"})
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
            assert events[0]["type"] == "tool_result" and events[0]["ok"] is False
            assert events[-1]["session_save_error"] == "disk full"
    finally:
        agent.close()
