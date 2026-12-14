"""Regression tests for Qwen4-35B-A3B runtime integration, 3-way VRAM hub, Web API, and Flight Deck CLI."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import socket
import threading

from fastapi.testclient import TestClient
from rich.console import Console

from darkwing.cli import main as cli_main
from darkwing.cli.ui import DarkwingUI, _fuel_bar
from darkwing.core.agent import DarkwingAgent
from darkwing.runtime.local_qwen import (
    ENGINE_SPECS,
    LocalEngineHub,
    Qwen4Control,
    build_qwen4_command,
    resolve_engine_key,
)
from darkwing.web.server import create_app


class _FakeCtrl:
    def __init__(self, key: str, *, state: str = "off", port: int = 8084, model: str = "m", n_ctx: int = 262144, max_out: int = 16384):
        self.key = key
        self.state = state
        self.port = port
        self.model = model
        self.n_ctx = n_ctx
        self.max_out = max_out
        self.stop_calls = 0
        self.ensure_calls = 0
        self.stop_if_started_calls = 0
        self.status_calls = 0

    def status(self) -> dict:
        self.status_calls += 1
        return {"state": self.state, "owned": self.state == "ready", "backend": self.key, "port": self.port}

    def ensure_running(self, *, start_if_stopped: bool = True, timeout: float = 240.0) -> dict:
        self.ensure_calls += 1
        was_off = self.state == "off"
        self.state = "ready"
        return {
            "state": "ready",
            "owned": True,
            "started_by_call": was_off,
            "instance_id": f"inst-{self.key}",
            "backend": self.key,
            "port": self.port,
            "base_url": f"http://127.0.0.1:{self.port}/v1",
            "model": self.model,
            "n_ctx": self.n_ctx,
            "max_output_tokens": self.max_out,
            "kv_cache": "int8",
            "vision_enabled": True,
        }

    def stop(self, timeout: float = 20.0, *, expected_instance=None) -> dict:
        self.stop_calls += 1
        self.state = "off"
        return self.status()

    def stop_if_started(self, launch: dict, timeout: float = 20.0) -> dict:
        self.stop_if_started_calls += 1
        if launch.get("started_by_call"):
            return self.stop()
        return self.status()


def test_qwen4_control_rejects_wrong_model_on_port(tmp_path: Path) -> None:
    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"data": [{"id": "unrelated-other-model"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    srv = HTTPServer(("127.0.0.1", port), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        ctrl = Qwen4Control(port=port, state_root=tmp_path / "q4state")
        st = ctrl.status()
        assert st["state"] == "occupied"
        assert st["backend"] == "qwen4"
        assert st.get("served_models") == ["unrelated-other-model"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_build_qwen4_command_and_engine_aliases() -> None:
    cmd = build_qwen4_command(port=8099)
    assert "--engine" in cmd and "strata" in cmd
    assert "--port" in cmd and "8099" in cmd
    assert resolve_engine_key("qwen4") == "qwen4"
    assert resolve_engine_key("q4") == "qwen4"
    assert resolve_engine_key("huihui") == "qwen"
    assert resolve_engine_key("flash") == "strata"
    assert resolve_engine_key("unknown-xyz") is None
    assert ENGINE_SPECS["qwen4"]["context_length"] == 262144
    spec = ENGINE_SPECS["qwen4"]
    if spec["thinking_effort"] == "xhigh":
        assert spec["max_output_tokens"] == 16384
        assert Qwen4Control()._extra_env()["STRATA_KV_GROW_INIT"]
    else:
        assert spec["max_output_tokens"] == 32768


def test_load_qwen4_restores_xs_defaults_after_auto(tmp_path: Path, monkeypatch) -> None:
    from darkwing.runtime import local_qwen

    model = "qwen4-35b-a3b-abliterated-ud-iq4_xs"
    monkeypatch.setattr(local_qwen, "_TUNED_XS", True)
    monkeypatch.setattr(local_qwen, "QWEN4_MODEL", model)
    monkeypatch.setitem(ENGINE_SPECS, "qwen4", dict(
        ENGINE_SPECS["qwen4"], model=model, max_output_tokens=16384, thinking_effort="xhigh",
    ))
    monkeypatch.delenv("STRATA_KV_GROW_INIT", raising=False)
    ctrl = Qwen4Control(state_root=tmp_path / "service")
    assert ctrl._extra_env()["STRATA_KV_GROW_INIT"] == "40960"
    monkeypatch.setenv("STRATA_KV_GROW_INIT", "8192")
    assert ctrl._extra_env()["STRATA_KV_GROW_INIT"] == "8192"

    ui = DarkwingUI(history_path=tmp_path / "history", cwd_getter=lambda: str(tmp_path))
    ui.console = Console(file=io.StringIO(), force_terminal=False)
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), enable_memory=False, enable_sessions=False)
    commands = iter(["/load qwen4", "/think auto", "/load qwen4", "/load qwen", "/exit"])
    seen = []

    def prompt(toolbar):
        s = agent.settings
        seen.append((s.model, s.thinking_effort, s.enable_thinking, s.max_output_tokens))
        return next(commands)

    uninstalled_seppia = _FakeCtrl("seppia", state="off", port=8085, model="swift-heretic")
    uninstalled_seppia.is_installed = lambda: False  # type: ignore[attr-defined]
    monkeypatch.setattr(ui, "prompt_user", prompt)
    try:
        assert cli_main._run_repl(
            agent, ui, seppia=uninstalled_seppia, qwen4=_FakeCtrl("qwen4", model=model),
            qwen=_FakeCtrl("qwen", model="huihui", port=8082, max_out=12288),
            strata=_FakeCtrl("strata", port=8080), pause_watch=threading.Event(),
        ) == 0
    finally:
        agent.close()
    assert seen[1:] == [
        (model, "xhigh", True, 16384),
        (model, "auto", False, 16384),
        (model, "xhigh", True, 16384),
        ("huihui", "auto", False, 12288),
    ]


def test_load_qwen4_prefers_seppia_heretic_when_installed(tmp_path: Path, monkeypatch) -> None:
    ui = DarkwingUI(history_path=tmp_path / "history", cwd_getter=lambda: str(tmp_path))
    ui.console = Console(file=io.StringIO(), force_terminal=False)
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), enable_memory=False, enable_sessions=False)
    sep = _FakeCtrl("seppia", state="off", port=8085, model="swift-qwen4-35b-a3b-heretic-ud-iq4_xs", n_ctx=262144, max_out=32768)
    sep.is_installed = lambda: True  # type: ignore[attr-defined]
    q4 = _FakeCtrl("qwen4", state="off", port=8084, model="swift-qwen4-35b-a3b-miniplus-abliterated", n_ctx=262144, max_out=32768)
    q4.is_installed = lambda: True  # type: ignore[attr-defined]
    commands = iter(["/load qwen4", "/load miniplus", "/qwen4 load", "/qwen4 unload", "/exit"])
    seen = []

    def prompt(toolbar):
        seen.append((agent.settings.model, agent.settings.base_url))
        return next(commands)

    monkeypatch.setattr(ui, "prompt_user", prompt)
    try:
        assert cli_main._run_repl(
            agent, ui, seppia=sep, qwen4=q4,
            qwen=_FakeCtrl("qwen", model="huihui", port=8082, max_out=12288),
            strata=_FakeCtrl("strata", port=8080), pause_watch=threading.Event(),
        ) == 0
    finally:
        agent.close()
    assert seen[1:4] == [
        ("swift-qwen4-35b-a3b-heretic-ud-iq4_xs", "http://127.0.0.1:8085/v1"),
        ("swift-qwen4-35b-a3b-miniplus-abliterated", "http://127.0.0.1:8084/v1"),
        ("swift-qwen4-35b-a3b-heretic-ud-iq4_xs", "http://127.0.0.1:8085/v1"),
    ]
    assert sep.stop_calls >= 2
    assert resolve_engine_key("strata-qwen4") == "qwen4"


def test_custom_managed_launch_keeps_routing_and_media_caps_in_sync(tmp_path, monkeypatch):
    from darkwing.config import AgentSettings

    monkeypatch.setenv("DARKWING_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(cli_main, "save_default_config_if_missing", lambda: None)
    monkeypatch.setattr(cli_main, "load_config", lambda: {
        "active_profile": "other",
        "model": {"provider": "anthropic", "protocol": "anthropic", "api_key_env": "OTHER_KEY",
                  "api_key": "fixture", "profile": "other", "supports_vision": True},
    })
    engine = _FakeCtrl("qwen4", model="local-experiment", port=18348, n_ctx=16384, max_out=6144)
    ensure = engine.ensure_running
    monkeypatch.setattr(engine, "ensure_running", lambda **kw: dict(ensure(**kw), vision_enabled=False))
    monkeypatch.setattr(cli_main, "Qwen4Control", lambda: engine)
    monkeypatch.setattr(LocalEngineHub, "stop_others", lambda *a: None)
    seen = []

    def session(args, cfg, *a, **kw):
        seen.append(AgentSettings.from_config(cfg, model=args.model, base_url=args.base_url,
                                              provider=args.provider, api_key=args.api_key))
        return 0

    monkeypatch.setattr(cli_main, "_run_cli_session", session)
    for extra in ([], ["--provider", "strata"]):
        assert cli_main.main(["--engine", "qwen4", "-q", "test", *extra]) == 0
        settings = seen[-1]
        assert settings.base_url == "http://127.0.0.1:18348/v1"
        assert (settings.provider, settings.protocol, settings.model) == ("strata", "openai", engine.model)
        assert not settings.supports_vision
        assert not settings.api_key_env and not settings.profile and settings.api_key == "local-only"
        assert (settings.context_length, settings.max_output_tokens) == (16384, 6144)
    assert cli_main.main(["--engine", "qwen4", "--provider", "strata", "-q", "test", "--api-key", "explicit",
                          "--supports-vision", "true", "--context-window", "8192", "--max-output-tokens", "4096",
                          "--reasoning-effort", "xhigh"]) == 0
    assert (seen[-1].context_length, seen[-1].max_output_tokens) == (8192, 4096)
    assert seen[-1].supports_vision and seen[-1].api_key == "explicit" and seen[-1].thinking_effort == "xhigh"
    explicit_url = "http://127.0.0.1:17927/v1"
    assert cli_main.main(["--engine", "qwen4", "--provider", "strata", "--model", "manual",
                          "--base-url", explicit_url, "-q", "test"]) == 0
    assert (seen[-1].base_url, seen[-1].model) == (explicit_url, "manual")

    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), enable_memory=False, enable_sessions=False)
    try:
        hub = LocalEngineHub(qwen4=engine)
        hub.switch_to("qwen4", agent=agent)
        assert agent.settings.base_url == settings.base_url
        assert agent.settings.provider == settings.provider
        assert not agent.settings.supports_vision
    finally:
        agent.close()


def test_local_engine_hub_enforces_3way_vram_mutual_exclusion(tmp_path: Path) -> None:
    q4 = _FakeCtrl("qwen4", state="off", port=8084, model="qwen4-35b-a3b-ud-iq4_xs", n_ctx=262144, max_out=16384)
    q27 = _FakeCtrl("qwen", state="ready", port=8082, model="huihui", n_ctx=131072, max_out=12288)
    fl = _FakeCtrl("strata", state="loading", port=8080, model="qwen3.8-flash-next-iq3_xxs", n_ctx=65536, max_out=12288)
    hub = LocalEngineHub(qwen4=q4, qwen=q27, strata=fl)

    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), enable_memory=False, enable_sessions=False)
    try:
        st = hub.switch_to("qwen4", agent=agent)
        assert st["state"] == "ready"
        assert q27.stop_calls == 1 and q27.state == "off"
        assert fl.stop_calls == 1 and fl.state == "off"
        assert q4.ensure_calls == 1 and q4.state == "ready"
        assert agent.settings.model == "qwen4-35b-a3b-ud-iq4_xs"
        assert agent.settings.context_length == 262144
        assert agent.settings.max_output_tokens == 16384
    finally:
        agent.close()


def test_web_api_qwen4_load_and_mutual_exclusion(tmp_path: Path) -> None:
    q4 = _FakeCtrl("qwen4", state="off", port=8084, model="qwen4-35b-a3b-ud-iq4_xs", n_ctx=262144, max_out=16384)
    q27 = _FakeCtrl("qwen", state="ready", port=8082, model="huihui", n_ctx=131072, max_out=12288)
    fl = _FakeCtrl("strata", state="off", port=8080, model="qwen3.8-flash-next-iq3_xxs", n_ctx=65536, max_out=12288)
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), enable_memory=False, enable_sessions=False)
    app = create_app(cwd=str(tmp_path), home=tmp_path / "home", qwen4=q4, qwen=q27, strata=fl, agent=agent)
    client = TestClient(app)
    try:
        r = client.post("/api/qwen4/load")
        assert r.status_code == 200
        assert q27.stop_calls == 1
        assert q4.ensure_calls == 1
        assert agent.settings.model == "qwen4-35b-a3b-ud-iq4_xs"
        assert agent.settings.context_length == 262144
        assert agent.settings.max_output_tokens == 16384

        st = client.get("/api/status").json()
        assert st["qwen4"]["state"] == "ready"
        assert st["qwen"]["state"] == "off"

        u = client.post("/api/model/unload")
        assert u.status_code == 200
        assert q4.stop_calls == 1
    finally:
        agent.close()


def test_expand_at_mentions_resolves_workspace_files_and_blocks_traversal(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "hello.py").write_text("print('hi')\n", encoding="utf-8")
    (ws / "big.txt").write_text("x\n" * 3000, encoding="utf-8")
    secret = tmp_path / "outside.txt"
    secret.write_text("TOP_SECRET", encoding="utf-8")

    prompt, attached = cli_main.expand_at_mentions("Check @hello.py and @big.txt and @../outside.txt", str(ws))
    assert attached == ["hello.py", "big.txt"]
    assert "print('hi')" in prompt
    assert "use read_file to inspect sections" in prompt
    assert "TOP_SECRET" not in prompt


def test_flight_deck_ui_renders_cleanly_without_markup_leaks(tmp_path: Path) -> None:
    buf = io.StringIO()
    ui = DarkwingUI(history_path=tmp_path / "hist.txt", cwd_getter=lambda: str(tmp_path))
    ui.console = Console(file=buf, force_terminal=False, width=120, highlight=False)

    ui.render_banner(
        model="qwen4-35b-a3b-ud-iq4_xs",
        cwd=str(tmp_path),
        engine_statuses={"qwen4": {"state": "ready"}, "qwen": {"state": "off"}, "strata": {"state": "off"}},
        active_engine="qwen4",
        ctx_limit=262144,
        max_output_tokens=16384,
    )
    ui.start_turn_display()
    ui.on_reasoning("Step 1: analyze module structure")
    ui.show_tool_call("read_file", {"path": "foo.py"})
    ui.show_tool_result("read_file", json.dumps({"success": True}))
    ui.finish_turn(
        {"elapsed_s": 1.2, "api_calls": 1, "prompt_tokens": 2000, "cached_tokens": 1500, "completion_tokens": 300, "final_response": "Done."},
        ctx_limit=262144,
        touched_files=["foo.py"],
        undo_depth=2,
    )
    ui.render_thoughts()
    ui.render_trace()
    ui.render_engines({"qwen4": {"state": "ready"}, "qwen": {"state": "off"}, "strata": {"state": "off"}}, "qwen4-35b-a3b-ud-iq4_xs")

    out = buf.getvalue()
    assert "DARKWING" in out
    assert "Qwen4 35B" in out
    assert "256K ctx" in out
    assert "Touched: foo.py" in out
    assert "[dim]" not in out  # Regression check against old literal markup leak
    assert "Step 1: analyze module structure" in out
    assert _fuel_bar(10)[1] == "#38bdf8"
    assert _fuel_bar(65)[1] == "#fbbf24"
    assert _fuel_bar(90)[1] == "#f87171"


def test_repl_commands_use_shell_escape_status_and_export(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("DARKWING_LOCAL_ONLY", raising=False)
    monkeypatch.delenv("DARKWING_HYBRID_ROUTER", raising=False)
    buf = io.StringIO()
    ui = DarkwingUI(history_path=tmp_path / "hist.txt", cwd_getter=lambda: str(tmp_path))
    ui.console = Console(file=buf, force_terminal=False, width=120, highlight=False)

    q4 = _FakeCtrl("qwen4", state="off", port=8084, model="qwen4-35b-a3b-ud-iq4_xs", n_ctx=262144, max_out=16384)
    q27 = _FakeCtrl("qwen", state="off", port=8082, model="huihui", n_ctx=131072, max_out=12288)
    fl = _FakeCtrl("strata", state="off", port=8080, model="qwen3.8-flash-next-iq3_xxs", n_ctx=65536, max_out=12288)
    sep = _FakeCtrl("seppia", state="off", port=8085, model="swift-heretic")
    sep.is_installed = lambda: False  # type: ignore[attr-defined]

    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), enable_memory=False, enable_sessions=False)
    commands = iter([
        "/use",
        "/use qwen4",
        "/status",
        "/local on",
        "/local off",
        "/hybrid off",
        "!python -c \"print('SHELL_OK_123')\"",
        f"/export {tmp_path / 'out.md'}",
        "/use off",
        "/exit",
    ])
    toolbar_calls: list[int] = []

    def _fake_prompt(tb_fn):
        # Simulate 25 rapid keystrokes calling bottom_toolbar on every keypress
        before_q4 = q4.status_calls
        for _ in range(25):
            tb_fn()
        toolbar_calls.append(q4.status_calls - before_q4)
        return next(commands)

    monkeypatch.setattr(ui, "prompt_user", _fake_prompt)

    try:
        rc = cli_main._run_repl(
            agent,
            ui,
            qwen=q27,
            strata=fl,
            qwen4=q4,
            seppia=sep,
            pause_watch=threading.Event(),
        )
    finally:
        monkeypatch.delenv("DARKWING_LOCAL_ONLY", raising=False)
        monkeypatch.delenv("DARKWING_HYBRID_ROUTER", raising=False)
    assert rc == 0
    assert toolbar_calls and all(delta == 0 for delta in toolbar_calls), f"Toolbar probed status on keystrokes: {toolbar_calls}"
    assert q4.ensure_calls == 1
    assert q4.stop_calls == 1
    assert agent.settings.model == "qwen4-35b-a3b-ud-iq4_xs"
    assert (tmp_path / "out.md").is_file()
    out = buf.getvalue()
    assert "SHELL_OK_123" in out
    assert "Flight Deck" in out


def test_real_prompt_toolkit_e2e_keystroke_latency_and_bindings(tmp_path: Path) -> None:
    """True E2E interactive test driving the real prompt_toolkit PromptSession + completer + toolbar + keybindings."""
    import time

    from prompt_toolkit import PromptSession
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output.defaults import DummyOutput

    from darkwing.cli.ui import _DarkwingCompleter

    (tmp_path / "sample_mod.py").write_text("x = 1\n", encoding="utf-8")
    ui = DarkwingUI(history_path=tmp_path / "hist.txt", cwd_getter=lambda: str(tmp_path))
    toggled = {"think": False, "verbose": False}
    ui._on_toggle_think = lambda: (toggled.__setitem__("think", not toggled["think"]) or "Thinking: DEEP")
    ui._on_toggle_verbose = lambda: (toggled.__setitem__("verbose", not toggled["verbose"]) or "Tools: VERBOSE")

    def toolbar():
        return ui.build_toolbar(
            model="qwen4-35b-a3b-ud-iq4_xs",
            qwen_ready=True,
            active_engine="qwen4",
            last_ctx_tokens=8192,
            ctx_limit=262144,
            thinking_on=toggled["think"],
            undo_depth=1,
        )

    with create_pipe_input() as pipe_in:
        sess = PromptSession(
            input=pipe_in,
            output=DummyOutput(),
            completer=_DarkwingCompleter(lambda: str(tmp_path)),
            complete_while_typing=True,
            key_bindings=ui._build_keybindings(),
        )
        result_box: list[str] = []
        err_box: list[Exception] = []

        def _run() -> None:
            try:
                result_box.append(sess.prompt("◈ ❯ ", bottom_toolbar=toolbar))
            except Exception as exc:
                err_box.append(exc)

        th = threading.Thread(target=_run, daemon=True)
        th.start()
        time.sleep(0.05)

        keys = list("/use qwen4") + ["\x7f"] * 10 + list("edit @sample") + ["\x14", "\x1b", "l", "\x0a"] + list("line2") + ["\r"]
        t0 = time.perf_counter()
        for ch in keys:
            pipe_in.send_text(ch)
            time.sleep(0.002)
        th.join(timeout=5.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert not err_box, f"PromptSession raised: {err_box}"
    assert not th.is_alive(), "PromptSession hung under real keystrokes"
    assert result_box == ["edit @sample\nline2"]
    assert toggled["think"] is True
    assert toggled["verbose"] is True
    # 41 real keystrokes + completions + toolbar redraws must complete well under 1.5s (regression guard vs 5s/key lag)
    assert elapsed_ms < 1500.0, f"Interactive prompt too slow: {elapsed_ms:.1f}ms for {len(keys)} keys"


def test_streaming_8k_tokens_and_width_adaptive_toolbar_stress(tmp_path: Path) -> None:
    """Stress test 7K+ streamed tokens (reasoning + Markdown/code) and 1-line toolbar across 80-150 cols."""
    import time

    from darkwing.cli.ui import git_dirty_snapshot

    buf = io.StringIO()
    ui = DarkwingUI(history_path=tmp_path / "hist.txt", cwd_getter=lambda: str(tmp_path))
    ui.console = Console(file=buf, force_terminal=True, width=100, height=30, highlight=False)

    ui.start_turn_display()
    t0 = time.perf_counter()
    for i in range(4000):
        ui.on_reasoning(f"r{i} " if i % 20 else f"\nstep {i}: ")
    code_lines = ["```python\n"] + [f"def f_{i}(x): return x + {i}\n" for i in range(400)] + ["```\nFINAL_SENTINEL_XYZ"]
    chunks = [s[j : j + 4] for s in code_lines for j in range(0, len(s), 4)]
    for tok in chunks:
        ui.on_token(tok)
    stream_ms = (time.perf_counter() - t0) * 1000.0
    ui.finish_turn(
        {"elapsed_s": 5.0, "api_calls": 1, "prompt_tokens": 5000, "cached_tokens": 4000, "completion_tokens": 7100},
        ctx_limit=262144,
    )
    assert "FINAL_SENTINEL_XYZ" in buf.getvalue()
    assert stream_ms < 500.0, f"Streaming UI overhead too high: {stream_ms:.1f}ms"

    # Toolbar must stay on 1 single line at 80, 100, 120, and 150 columns
    for cols in (80, 100, 120, 150):
        tb = ui.build_toolbar(
            model="qwen4-35b-a3b-ud-iq4_xs",
            active_engine="qwen4",
            last_ctx_tokens=48000,
            ctx_limit=262144,
            thinking_on=True,
            hybrid_on=True,
            undo_depth=3,
            width=cols,
        )
        plain = "".join(t for _, t in tb.__pt_formatted_text__())
        assert len(plain) <= cols, f"Toolbar overflowed {cols} cols (len={len(plain)}): {plain!r}"

    # Non-git directory snapshot must short-circuit in < 10ms without spawning git.exe
    t_g = time.perf_counter()
    assert git_dirty_snapshot(str(tmp_path)) == {}
    assert (time.perf_counter() - t_g) * 1000.0 < 10.0


def test_fast_stream_stop_live_then_finish_turn_never_duplicates_output(tmp_path: Path) -> None:
    """Regression: trailing tokens arriving within the 50ms throttle window must flush in-place, not duplicate."""
    buf = io.StringIO()
    ui = DarkwingUI(history_path=tmp_path / "hist.txt", cwd_getter=lambda: str(tmp_path))
    ui.console = Console(file=buf, force_terminal=False, width=100, height=30, highlight=False)

    ui.start_turn_display()
    ui.on_token("UNIQUE_ANSWER_77: st**")
    ui.on_token("r**awbe**rr**y.")
    # Simulate _run_with_cancel_keys finally: stop_live(), followed immediately by finish_turn()
    ui.stop_live()
    ui.finish_turn(
        {"elapsed_s": 0.2, "api_calls": 1, "prompt_tokens": 50, "cached_tokens": 0, "completion_tokens": 12, "final_response": "UNIQUE_ANSWER_77: st**r**awbe**rr**y."},
        ctx_limit=262144,
    )
    out = buf.getvalue()
    assert "strawberry." in out
    assert out.count("UNIQUE_ANSWER_77") == 1, f"Duplicate streamed line detected:\n{out}"


def test_qwen4_native_effort_routing_and_zero_2k_cap() -> None:
    from darkwing.runtime.adaptive_thinking import apply_adaptive_thinking_kwargs, next_thinking_effort

    # 1. Explicit Qwen4 native modes: clean reasoning_effort, NO enable_thinking conflict, NO 2K cap
    for mode in ("off", "low", "high", "xhigh"):
        kw = {"model": "qwen4-35b-a3b-ud-iq4_xs", "extra_body": {"reasoning_budget_tokens": 2048, "chat_template_kwargs": {"enable_thinking": True}}}
        dec = apply_adaptive_thinking_kwargs(
            kw,
            [{"role": "user", "content": "hello"}],
            base_url="http://127.0.0.1:8084/v1",
            effort_mode=mode,
        )
        assert dec.reasoning_effort == mode
        assert dec.thinking_budget is None
        ctk = kw["extra_body"]["chat_template_kwargs"]
        assert ctk == {"reasoning_effort": mode}
        assert "reasoning_budget_tokens" not in kw["extra_body"]

    # 2. Qwen4 AUTO adaptive sweet-spot routing
    kw_fast = {"model": "qwen4-35b-a3b-ud-iq4_xs"}
    d_fast = apply_adaptive_thinking_kwargs(kw_fast, [{"role": "user", "content": "rename x to y"}], base_url="http://127.0.0.1:8084/v1", effort_mode="auto")
    assert d_fast.reasoning_effort == "off" and kw_fast["extra_body"]["chat_template_kwargs"]["reasoning_effort"] == "off"

    kw_rescue = {"model": "qwen4-35b-a3b-ud-iq4_xs"}
    d_rescue = apply_adaptive_thinking_kwargs(
        kw_rescue,
        [
            {"role": "user", "content": "fix tests"},
            {"role": "tool", "content": "Exit code: 1\nAssertionError"},
            {"role": "tool", "content": "Exit code: 1\nAssertionError"},
        ],
        base_url="http://127.0.0.1:8084/v1",
        effort_mode="auto",
    )
    assert d_rescue.reasoning_effort == "high" and d_rescue.thinking_budget is None
    assert kw_rescue["extra_body"]["chat_template_kwargs"]["reasoning_effort"] == "high"

    kw_hard = {"model": "qwen4-35b-a3b-ud-iq4_xs"}
    d_hard = apply_adaptive_thinking_kwargs(
        kw_hard,
        [{"role": "user", "content": "perform a security audit and prove why this race condition happens"}],
        base_url="http://127.0.0.1:8084/v1",
        effort_mode="auto",
    )
    assert d_hard.reasoning_effort == "xhigh" and d_hard.thinking_budget is None
    assert kw_hard["extra_body"]["chat_template_kwargs"]["reasoning_effort"] == "xhigh"

    # 3. Legacy 27B still uses enable_thinking + bounded budget
    kw_27 = {"model": "huihui"}
    d_27 = apply_adaptive_thinking_kwargs(kw_27, [{"role": "user", "content": "hi"}], base_url="http://127.0.0.1:8082/v1", effort_mode="high")
    assert d_27.enable_thinking is True and d_27.thinking_budget == 2048
    assert kw_27["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
    assert kw_27["extra_body"]["reasoning_budget_tokens"] == 2048

    # 4. Ctrl+T cycle order
    seq = ["auto"]
    for _ in range(5):
        seq.append(next_thinking_effort(seq[-1]))
    assert seq == ["auto", "low", "high", "xhigh", "off", "auto"]
