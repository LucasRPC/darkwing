"""Regression tests for Darkwing-Clean hardening, Qwen4 clean path, Web UI safety, and CLI gauges."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.error
import urllib.request

from fastapi.testclient import TestClient
import psutil
import pytest
from rich.console import Console

from darkwing.cli.ui import DarkwingUI
from darkwing.config import AgentSettings
from darkwing.core.agent import DarkwingAgent
from darkwing.core.sessions import SessionConflictError, SessionStore
from darkwing.core.skills import SkillInfo, format_skills_index
from darkwing.runtime.adaptive_thinking import build_auxiliary_thinking_kwargs
from darkwing.runtime.hybrid_router import HybridRouteDecision, prepare_luna_kwargs
from darkwing.runtime.llamacpp_guard import (
    clear_probe_cache,
    measure_exact_local_context,
    wait_for_slot_idle,
)
from darkwing.tools.code_mode import CodeModeKernel
from darkwing.tools.terminal_tool import TerminalManager
from darkwing.tools.turn_undo import TurnUndoManager
from darkwing.tools.web_fetch import _SafeRedirectHandler, web_fetch_tool
from darkwing.web.server import _INDEX_HTML, _query_gpu_vram, clear_vram_cache, create_app


def test_web_fetch_blocks_ssrf_redirect_to_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    handler = _SafeRedirectHandler()
    req = urllib.request.Request("https://example.com/start")
    with pytest.raises(urllib.error.URLError, match="Blocked redirect target"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1:8084/v1/models")

    # End-to-end via web_fetch_tool with a real local HTTP server returning 302 -> 127.0.0.1
    class _Redir(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:1/private")
            self.end_headers()

        def log_message(self, *_args: object) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _Redir)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("DARKWING_WEB_FETCH", "1")
        monkeypatch.delenv("DARKWING_LOCAL_ONLY", raising=False)
        real_validate = __import__("darkwing.tools.web_fetch", fromlist=["validate_public_url"]).validate_public_url

        def _allow_initial_only(url: str) -> tuple[bool, str]:
            if url == f"http://127.0.0.1:{port}/start":
                return True, url
            return real_validate(url)

        monkeypatch.setattr("darkwing.tools.web_fetch.validate_public_url", _allow_initial_only)
        res = json.loads(web_fetch_tool(f"http://127.0.0.1:{port}/start"))
        assert "error" in res
        assert "Blocked redirect target" in res["error"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_code_mode_blocks_private_key_and_serializes_concurrent_cwd(tmp_path: Path) -> None:
    dir_a = tmp_path / "ws_a"
    dir_b = tmp_path / "ws_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "id_rsa").write_text("SECRET-KEY", encoding="utf-8")
    (dir_a / "marker.txt").write_text("ALPHA", encoding="utf-8")
    (dir_b / "marker.txt").write_text("BETA", encoding="utf-8")

    tm_a = TerminalManager(str(dir_a))
    tm_b = TerminalManager(str(dir_b))
    ka = CodeModeKernel(cwd=str(dir_a), terminal_mgr=tm_a)
    kb = CodeModeKernel(cwd=str(dir_b), terminal_mgr=tm_b)

    # Private key blocked for both read() and read_bytes()
    r1 = json.loads(ka.execute("dw.read('id_rsa')"))
    assert r1["ok"] is False and "PermissionError" in r1["error"]
    r2 = json.loads(ka.execute("dw.read_bytes('id_rsa')"))
    assert r2["ok"] is False and "PermissionError" in r2["error"]

    # Concurrent execution across two distinct cwds must not cross-contaminate cwd or stdout
    snippet = (
        "import os, time\n"
        "c0 = os.getcwd()\n"
        "time.sleep(0.05)\n"
        "c1 = os.getcwd()\n"
        "print(c0 == c1, open('marker.txt').read().strip())\n"
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(ka.execute, snippet)
        fb = pool.submit(kb.execute, snippet)
        out_a = json.loads(fa.result())
        out_b = json.loads(fb.result())

    assert out_a["ok"] is True and out_a["output"].strip() == "True ALPHA"
    assert out_b["ok"] is True and out_b["output"].strip() == "True BETA"


def test_terminal_manager_kills_child_process_tree(tmp_path: Path) -> None:
    child_pid_file = tmp_path / "child.pid"
    launcher = tmp_path / "spawn_child.py"
    launcher.write_text(
        "import subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    tm = TerminalManager(str(tmp_path))
    try:
        started = json.loads(tm.run_command(f'"{sys.executable}" "{launcher}"', background=True))
        job_id = str(started["job_id"])
        deadline = time.monotonic() + 5.0
        while not child_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert child_pid_file.exists(), "Child process did not write its PID"
        child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
        assert psutil.pid_exists(child_pid)

        killed = json.loads(tm.manage_process("kill", job_id=job_id))
        assert killed["stopped"] is True

        wait_dead = time.monotonic() + 3.0
        while psutil.pid_exists(child_pid) and time.monotonic() < wait_dead:
            time.sleep(0.05)
        assert not psutil.pid_exists(child_pid), "Child process survived parent kill"
    finally:
        tm.cleanup()


def test_session_store_wal_upsert_and_dual_compaction_with_system(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions.db")
    with store._connect() as conn:
        mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
    assert mode == "wal"

    sid = "sess-wal-1"
    store.create_session(session_id=sid, title="initial", model="qwen4", cwd=str(tmp_path))
    _, rev1 = store.save_messages_with_revision(
        sid,
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}],
        expected_revision=0,
        base_message_count=0,
    )
    assert rev1 == 1

    # Re-calling create_session on existing session must NOT reset revision to 0
    store.create_session(session_id=sid, title="updated", model="qwen4", cwd=str(tmp_path))
    row = store.get_session(sid)
    assert row is not None and row["revision"] == 1

    # Dual compaction conflict even when both sides share a leading `system` message
    store.save_messages_with_revision(
        sid,
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "[Compacted session context]\nSummary A"},
            {"role": "assistant", "content": "ok A"},
        ],
        expected_revision=1,
        base_message_count=3,
    )
    with pytest.raises(SessionConflictError, match="changed concurrently"):
        store.save_messages_with_revision(
            sid,
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "[Compacted session context]\nSummary B"},
                {"role": "assistant", "content": "ok B"},
            ],
            expected_revision=1,
            base_message_count=3,
        )


def test_qwen4_clean_sampling_aux_kwargs_probe_cache_and_luna_strip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Auxiliary thinking helper
    eb_q4 = build_auxiliary_thinking_kwargs("qwen4-35b-a3b-ud-iq4_xs", base_url="http://127.0.0.1:8084/v1", enable_thinking=True, reasoning_budget=2048)
    assert eb_q4 == {"chat_template_kwargs": {"reasoning_effort": "high"}}
    eb_q4_off = build_auxiliary_thinking_kwargs("qwen4-35b-a3b-ud-iq4_xs", enable_thinking=False, reasoning_budget=0)
    assert eb_q4_off == {"chat_template_kwargs": {"reasoning_effort": "off"}}
    assert build_auxiliary_thinking_kwargs("gpt-6-luna", base_url="http://127.0.0.1:8084/v1", enable_thinking=True) == {}
    assert build_auxiliary_thinking_kwargs("qwen4-35b-a3b", base_url="https://api.example.com/v1", enable_thinking=True) == {}
    eb_27 = build_auxiliary_thinking_kwargs("huihui", base_url="http://127.0.0.1:8080/v1", enable_thinking=False, reasoning_budget=0)
    assert eb_27["chat_template_kwargs"]["enable_thinking"] is False
    assert eb_27["reasoning_budget"] == 0 and eb_27["reasoning_budget_tokens"] == 0

    # 2. prepare_luna_kwargs strips reasoning_budget_tokens
    luna_kw = prepare_luna_kwargs(
        {
            "model": "qwen4-35b-a3b",
            "presence_penalty": 0.1,
            "extra_body": {
                "chat_template_kwargs": {"reasoning_effort": "high"},
                "reasoning_budget": 2048,
                "reasoning_budget_tokens": 2048,
                "dry_multiplier": 0.2,
                "top_k": 20,
                "custom_keep": 1,
            },
        },
        HybridRouteDecision(target="luna", reason="test", model="gpt-6-luna"),
    )
    assert "presence_penalty" not in luna_kw
    assert luna_kw["extra_body"] == {"custom_keep": 1}

    # 3. agent._call_model uses official Qwen4 sampling (no llama.cpp DRY params)
    captured: list[dict] = []

    class _FakeResp:
        def __init__(self) -> None:
            self.choices = [type("C", (), {"message": type("M", (), {"content": "ok", "tool_calls": None})()})()]
            self.usage = None

    class _FakeClient:
        def __init__(self) -> None:
            self.chat = type("Ch", (), {"completions": type("Co", (), {"create": lambda _s, **kw: (captured.append(kw), _FakeResp())[1]})()})()

    monkeypatch.setattr("darkwing.core.agent.is_loopback_listening", lambda *_a, **_k: True)
    monkeypatch.setattr("darkwing.core.agent.wait_for_slot_idle", lambda *_a, **_k: True)

    ag = DarkwingAgent(
        settings=AgentSettings(
            model="qwen4-35b-a3b-ud-iq4_xs",
            base_url="http://127.0.0.1:8084/v1",
            api_key="local",
            context_length=262144,
            max_output_tokens=32768,
            thinking_effort="high",
        ),
        cwd=str(tmp_path),
        home=tmp_path / "home",
        client=_FakeClient(),
        auto_init_project_md=False,
    )
    try:
        # Thinking ON -> FAST54 Pareto-optimal Qwen4 sampling: temp=0.3, top_p=0.90, top_k=20, no presence_penalty, no DRY
        ag._call_model(full_messages=[{"role": "user", "content": "hi"}], tools=[], iteration=1, user_text="hi")
        assert len(captured) == 1
        kw = captured[0]
        assert kw["temperature"] == 0.3 and kw["top_p"] == 0.90
        assert "presence_penalty" not in kw
        eb = kw.get("extra_body") or {}
        assert eb.get("top_k") == 20
        assert "dry_multiplier" not in eb
        assert "dry_base" not in eb
        assert "dry_allowed_length" not in eb
        assert eb["chat_template_kwargs"] == {"reasoning_effort": "high"}

        # Thinking OFF -> temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5
        ag.settings.thinking_effort = "off"
        ag._call_model(full_messages=[{"role": "user", "content": "hi"}], tools=[], iteration=1, user_text="hi")
        kw_off = captured[1]
        assert kw_off["temperature"] == 0.7 and kw_off["top_p"] == 0.80
        assert kw_off["presence_penalty"] == 1.5
        assert kw_off["extra_body"]["top_k"] == 20
        assert kw_off["extra_body"]["chat_template_kwargs"] == {"reasoning_effort": "off"}
    finally:
        ag.close()

    # 4. llamacpp_guard caches 404 probes per host/port/path
    clear_probe_cache()
    hits: dict[str, int] = {"/props": 0, "/slots": 0}

    class _StrataLike404(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits[self.path] = hits.get(self.path, 0) + 1
            self.send_response(404)
            self.end_headers()

        def log_message(self, *_args: object) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _StrataLike404)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}/v1"
        for _ in range(3):
            assert measure_exact_local_context(base, [{"role": "user", "content": "hi"}]) is None
            assert wait_for_slot_idle(base) is True
        assert hits["/props"] == 1
        assert hits["/slots"] == 1
    finally:
        clear_probe_cache()
        srv.shutdown()
        srv.server_close()


def test_web_ui_xss_thinking_sync_busy_409_and_vram_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Zero dynamic innerHTML interpolation for tool rows or thumbs
    assert "row.innerHTML" not in _INDEX_HTML
    assert "d.innerHTML" not in _INDEX_HTML
    assert 'id="engineSelect"' in _INDEX_HTML
    assert "/api/engines/load" in _INDEX_HTML

    # 2. VRAM cache deduplicates rapid nvidia-smi calls
    clear_vram_cache()
    calls = 0

    def _fake_subproc(*_a: object, **_k: object) -> object:
        nonlocal calls
        calls += 1
        return type("R", (), {"returncode": 0, "stdout": "4096, 24576, 12, 40\n"})()

    monkeypatch.setattr("darkwing.web.server.subprocess.run", _fake_subproc)
    v1 = _query_gpu_vram()
    v2 = _query_gpu_vram()
    assert v1 == v2 and v1["used_mib"] == 4096
    assert calls == 1
    clear_vram_cache()

    # 3. /api/thinking syncs thinking_effort & busy state returns 409 on state-mutating routes
    started_ev = threading.Event()
    release_ev = threading.Event()
    ag = DarkwingAgent(
        settings=AgentSettings(model="qwen4-35b-a3b-ud-iq4_xs", base_url="http://127.0.0.1:8084/v1"),
        cwd=str(tmp_path),
        home=tmp_path / "home",
        auto_init_project_md=False,
    )

    def _blocking_run(_prompt: str, **_kw: object) -> dict:
        started_ev.set()
        release_ev.wait(timeout=5.0)
        return {"final_response": "done", "elapsed_s": 0.1, "api_calls": 1, "prompt_tokens": 10, "cached_tokens": 0}

    monkeypatch.setattr(ag, "run", _blocking_run)
    try:
        app = create_app(cwd=str(tmp_path), home=tmp_path / "home", agent=ag)
        with TestClient(app) as client:
            r_on = client.post("/api/thinking?enabled=true").json()
            assert r_on == {"enable_thinking": True, "thinking_effort": "high"}
            assert ag.settings.thinking_effort == "high"

            r_off = client.post("/api/thinking?enabled=false").json()
            assert r_off == {"enable_thinking": False, "thinking_effort": "auto"}
            assert ag.settings.thinking_effort == "auto"

            r_xh = client.post("/api/thinking?effort=xhigh").json()
            assert r_xh == {"enable_thinking": True, "thinking_effort": "xhigh"}

            # Trigger an in-flight /api/chat turn in a background thread so run_lock is held
            chat_done = threading.Event()

            def _do_chat() -> None:
                with client.stream("POST", "/api/chat", json={"message": "work"}):
                    pass
                chat_done.set()

            th = threading.Thread(target=_do_chat, daemon=True)
            th.start()
            assert started_ev.wait(timeout=3.0)
            try:
                assert client.post("/api/undo", json={"turns": 1}).status_code == 409
                assert client.post("/api/compress").status_code == 409
                assert client.post("/api/resume", json={"session_id": "x"}).status_code == 409
            finally:
                release_ev.set()
                assert chat_done.wait(timeout=3.0)
    finally:
        ag.close()


def test_cli_gauges_turn_count_mmu_blob_count_and_skills_truncation(tmp_path: Path) -> None:
    # 1. TurnUndoManager.turn_count & savepoint pruning
    f1 = tmp_path / "a.py"
    f2 = tmp_path / "b.py"
    f1.write_text("x = 1\n", encoding="utf-8")
    f2.write_text("y = 2\n", encoding="utf-8")

    mgr = TurnUndoManager(enabled=True, max_turns=2)
    mgr.begin_turn("t1")
    mgr.record_before_write(f1)
    f1.write_text("x = 2\n", encoding="utf-8")
    mgr.begin_turn("t2")
    mgr.record_before_write(f2)
    assert mgr.turn_count == 2
    assert len(mgr._savepoints) == 2

    # Undoing t2 prunes f2's savepoint while keeping f1's savepoint
    mgr.undo_turns(1)
    assert mgr.turn_count == 1
    assert os.path.normcase(str(f2.resolve())) not in mgr._savepoints
    assert os.path.normcase(str(f1.resolve())) in mgr._savepoints

    # 2. SQLiteMMUStore.blob_count() + DarkwingUI.render_status displays real gauges
    ag = DarkwingAgent(
        settings=AgentSettings(model="qwen4-35b-a3b-ud-iq4_xs", base_url="http://127.0.0.1:8084/v1"),
        cwd=str(tmp_path),
        home=tmp_path / "home",
        auto_init_project_md=False,
    )
    try:
        ag.undo_mgr.begin_turn("t1")
        ag.undo_mgr.record_before_write(f1)
        assert ag.mmu is not None
        ag.mmu.log_page_limit = 50
        ag.mmu.intercept_tool_result("terminal", {"command": "echo hi"}, "x" * 200)
        assert ag.mmu.blob_count() == 1

        buf = io.StringIO()
        ui = DarkwingUI(history_path=tmp_path / "hist.txt")
        ui.console = Console(file=buf, force_terminal=False, width=120)
        ui.render_cockpit_status(
            agent=ag,
            statuses={"qwen4": {"state": "ready"}, "qwen": {"state": "off"}, "strata": {"state": "off"}},
            last_ctx_tokens=4096,
            web_on=False,
            hybrid_on=False,
            local_only=False,
            sharpen_on=False,
        )
        rendered = buf.getvalue()
        assert "undo_points=1" in rendered
        assert "mmu_blobs=1" in rendered
    finally:
        ag.close()

    # 3. Skills index truncates verbose descriptions cleanly while keeping path intact
    long_desc = "A" * 220
    idx = format_skills_index([SkillInfo(name="demo", description=long_desc, path=tmp_path / "SKILL.md", body="")])
    assert "SKILL.md" in idx
    assert "…" in idx
    assert "A" * 130 not in idx


def test_local_engine_hub_serializes_concurrent_switches(tmp_path: Path) -> None:
    """Two simultaneous switch_to() calls must serialize so two 24 GB models never end up ready at once."""
    from darkwing.runtime.local_qwen import LocalEngineHub

    class _SlowFakeCtrl:
        def __init__(self, backend: str, port: int, model: str) -> None:
            self.backend = backend
            self.port = port
            self.model = model
            self._state = "off"
            self._lock = threading.Lock()

        def status(self) -> dict:
            with self._lock:
                return {"state": self._state, "backend": self.backend, "port": self.port}

        def ensure_running(self, *, start_if_stopped: bool = True, timeout: float = 120.0) -> dict:
            # Simulate realistic GPU weight load latency so unserialized callers would race
            time.sleep(0.08)
            with self._lock:
                self._state = "ready"
            return {
                "state": "ready",
                "backend": self.backend,
                "port": self.port,
                "model": self.model,
                "base_url": f"http://127.0.0.1:{self.port}/v1",
                "n_ctx": 262144 if self.backend == "qwen4" else 65536,
                "max_output_tokens": 32768 if self.backend == "qwen4" else 12288,
                "started_by_call": True,
            }

        def stop(self) -> dict:
            with self._lock:
                self._state = "off"
                return {"state": "off", "backend": self.backend, "port": self.port}

    q4 = _SlowFakeCtrl("qwen4", 8084, "qwen4-35b-a3b-ud-iq4_xs")
    q27 = _SlowFakeCtrl("qwen", 8082, "huihui")
    fl = _SlowFakeCtrl("strata", 8080, "qwen3.8-flash-next-iq3_xxs")
    hub = LocalEngineHub(qwen4=q4, qwen=q27, strata=fl, lock_root=tmp_path / "gpu-switch")

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(hub.switch_to, "qwen4")
        f2 = pool.submit(hub.switch_to, "strata")
        f1.result()
        f2.result()

    ready_engines = [k for k, c in (("qwen4", q4), ("qwen", q27), ("strata", fl)) if c.status()["state"] == "ready"]
    assert len(ready_engines) == 1, f"Expected strictly 1 active GPU engine, got {ready_engines}"


def test_cli_auto_qwen_binds_model_and_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--auto-qwen must bind DarkwingAgent to the started 27B engine instead of leaving a stale saved profile."""
    import darkwing.cli.main as cli_main

    class _FakeCtrl:
        def __init__(self, backend: str, port: int, model: str) -> None:
            self.backend = backend
            self.port = port
            self.model = model
            self._state = "off"
            self.stopped = False

        def status(self) -> dict:
            return {"state": self._state}

        def ensure_running(self, *, start_if_stopped: bool = True, timeout: float = 120.0) -> dict:
            self._state = "ready"
            return {
                "state": "ready",
                "model": self.model,
                "base_url": f"http://127.0.0.1:{self.port}/v1",
                "n_ctx": 131072,
                "max_output_tokens": 12288,
                "started_by_call": True,
            }

        def stop(self) -> dict:
            self._state = "off"
            return {"state": "off"}

        def stop_if_started(self, launch: dict) -> dict:
            self.stopped = True
            return self.stop()

    q4 = _FakeCtrl("qwen4", 8084, "qwen4-35b-a3b-ud-iq4_xs")
    q27 = _FakeCtrl("qwen", 8082, "huihui")
    fl = _FakeCtrl("strata", 8080, "qwen3.8-flash-next-iq3_xxs")

    seen_agent_kwargs: dict = {}

    class _FakeAgent:
        def __init__(self, **kw) -> None:
            seen_agent_kwargs.update(kw)
            self.cwd = kw.get("cwd", str(tmp_path))

        def run(self, _prompt: str, **_kw) -> dict:
            return {"final_response": "ok"}

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli_main, "save_default_config_if_missing", lambda: None)
    monkeypatch.setattr(cli_main, "load_config", lambda: {
        "model": {"name": "qwen3.8-flash-next-iq3_xxs", "base_url": "http://127.0.0.1:8080/v1", "context_length": 65536},
    })
    monkeypatch.setattr(cli_main, "Qwen4Control", lambda: q4)
    monkeypatch.setattr(cli_main, "QwenControl", lambda: q27)
    monkeypatch.setattr(cli_main, "StrataControl", lambda: fl)
    monkeypatch.setattr(cli_main, "DarkwingAgent", _FakeAgent)
    monkeypatch.setattr("darkwing.runtime.local_qwen.get_darkwing_home", lambda: tmp_path / "home")

    rc = cli_main.main(["--auto-qwen", "-q", "ping", "--cwd", str(tmp_path)])
    assert rc == 0
    assert seen_agent_kwargs["model"] == "huihui"
    assert seen_agent_kwargs["base_url"] == "http://127.0.0.1:8082/v1"
    assert seen_agent_kwargs["config"]["model"]["context_length"] == 131072
    assert q27.stopped is True


def test_cli_web_forwards_engine_qwen4_and_binds_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`darkwing --web --engine qwen4` must pass engine='qwen4' to run_web_server and bind the web agent."""
    import darkwing.cli.main as cli_main
    import darkwing.web.server as web_server

    captured_web_call: dict = {}

    def _fake_run_web(**kw) -> None:
        captured_web_call.update(kw)

    monkeypatch.setattr(cli_main, "save_default_config_if_missing", lambda: None)
    monkeypatch.setattr(web_server, "run_web_server", _fake_run_web)

    rc = cli_main.main(["--web", "--engine", "qwen4", "--port", "8799", "--cwd", str(tmp_path)])
    assert rc == 0
    assert captured_web_call["engine"] == "qwen4"
    assert captured_web_call["port"] == 8799

    # Also verify run_web_server(engine='qwen4') switches hub and binds app.state.agent
    monkeypatch.undo()

    class _FakeQ4:
        port = 8084
        started = False
        stopped = False

        def status(self) -> dict:
            return {"state": "ready" if self.started else "off"}

        def ensure_running(self, *, start_if_stopped: bool = True, timeout: float = 240.0) -> dict:
            self.started = True
            return {
                "state": "ready",
                "model": "qwen4-35b-a3b-ud-iq4_xs",
                "base_url": "http://127.0.0.1:8084/v1",
                "n_ctx": 262144,
                "max_output_tokens": 32768,
                "started_by_call": True,
            }

        def stop(self) -> dict:
            self.started = False
            return {"state": "off"}

        def stop_if_started(self, launch: dict) -> dict:
            self.stopped = True
            return self.stop()

    class _OffCtrl:
        port = 8080

        def status(self) -> dict:
            return {"state": "off"}

        def stop(self) -> dict:
            return {"state": "off"}

    fq4 = _FakeQ4()
    bound_backend: dict = {}

    class _FakeWebApp:
        class _FakeAgent:
            def switch_backend(self, **kw) -> None:
                bound_backend.update(kw)

        state = type("S", (), {"agent": _FakeAgent()})()

    import uvicorn
    monkeypatch.setattr(web_server, "Qwen4Control", lambda: fq4)
    monkeypatch.setattr(web_server, "QwenControl", lambda: _OffCtrl())
    monkeypatch.setattr(web_server, "StrataControl", lambda: _OffCtrl())
    monkeypatch.setattr(web_server, "create_app", lambda **_kw: _FakeWebApp())
    monkeypatch.setattr(web_server.threading, "Timer", lambda *_a, **_k: type("T", (), {"start": lambda _s: None})())
    monkeypatch.setattr(uvicorn, "run", lambda *_a, **_k: None)
    monkeypatch.setattr("darkwing.runtime.local_qwen.get_darkwing_home", lambda: tmp_path / "home")

    web_server.run_web_server(cwd=str(tmp_path), port=8799, engine="qwen4")
    assert bound_backend["model"] == "qwen4-35b-a3b-ud-iq4_xs"
    assert bound_backend["base_url"] == "http://127.0.0.1:8084/v1"
    assert bound_backend["context_length"] == 262144
    assert bound_backend["max_output_tokens"] == 32768
    assert fq4.stopped is True

