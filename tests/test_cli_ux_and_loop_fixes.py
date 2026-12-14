"""Regression & E2E tests for CLI screenshot paste, live type-ahead/steering, and verifier/vision token burn fixes."""

from __future__ import annotations

import io
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any

from rich.console import Console

from darkwing.cli.main import _TurnInputController, _run_repl
from darkwing.cli.ui import DarkwingUI
from darkwing.core.agent import DarkwingAgent, _prune_superseded_web_inspect_images
from darkwing.core.verifier import (
    TurnEvidenceTracker,
    _VERIFIER_SYSTEM,
    collect_workspace_diff,
    should_run_fresh_audit,
)


def test_collect_workspace_diff_preserves_tail_with_explicit_truncation_marker(tmp_path: Path) -> None:
    """Large HTML files must keep both head & closing tags + explicit truncation marker (no false-positive truncation FAILs)."""
    html = tmp_path / "solar.html"
    body = "<!DOCTYPE html>\n<html>\n<body>\n" + ("  <div class='planet'>orbit</div>\n" * 1800) + "</script>\n</body>\n</html>\n"
    html.write_text(body, encoding="utf-8")
    assert len(body) > 45_000

    diff = collect_workspace_diff(str(tmp_path), target_files=["solar.html"], max_chars=8000)
    assert len(diff) <= 8500
    assert "<!DOCTYPE html>" in diff
    assert "</html>" in diff
    assert "[DIFF VIEWER TRUNCATED:" in diff
    assert "DO NOT report the file as truncated" in diff
    assert "[DIFF VIEWER TRUNCATED]" in _VERIFIER_SYSTEM


def test_should_run_fresh_audit_accepts_clean_web_inspect_on_frontend_html(tmp_path: Path) -> None:
    """Clean web_inspect (0 console errors, 0 failed requests, 0 issues) skips redundant audit loops on HTML/CSS."""
    page = tmp_path / "helios.html"
    page.write_text("<!DOCTYPE html><html><body><h1>Helios</h1></body></html>\n", encoding="utf-8")
    tracker = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Build an HTML solar system")
    tracker.record_tool_result("write_file", {"path": "helios.html"}, json.dumps({"success": True, "path": str(page)}))
    # Before browser check -> audit needed
    assert should_run_fresh_audit(cwd=str(tmp_path), tracker=tracker, home=tmp_path) is True

    # Browser inspection with issues -> still needs audit
    tracker.record_tool_result(
        "web_inspect",
        {"target": str(page)},
        json.dumps({"ok": True, "console_errors": [], "failed_requests": [], "issue_count": 2, "screenshots": []}),
    )
    assert should_run_fresh_audit(cwd=str(tmp_path), tracker=tracker, home=tmp_path) is True

    # Clean browser inspection (0 issues, 0 errors) -> skip redundant adversarial loop!
    tracker.record_tool_result(
        "web_inspect",
        {"target": str(page)},
        json.dumps({"ok": True, "console_errors": [], "failed_requests": [], "issue_count": 0, "screenshots": []}),
    )
    assert should_run_fresh_audit(cwd=str(tmp_path), tracker=tracker, home=tmp_path) is False

    # Subsequent edit invalidates browser verification
    tracker.record_tool_result("patch", {"path": "helios.html"}, json.dumps({"success": True, "path": str(page)}))
    assert should_run_fresh_audit(cwd=str(tmp_path), tracker=tracker, home=tmp_path) is True


def test_prune_superseded_web_inspect_images_keeps_user_and_view_image() -> None:
    """Older web_inspect screenshots are replaced with compact text while user/view_image references remain intact."""
    msgs: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,USER_REF"}},
                {"type": "text", "text": "Build this solar system"},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,VIEW_IMG"}},
                {"type": "text", "text": "[view_image attached: ref.jpg. Inspect carefully.]"},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,OLD_SHOT_1"}},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,OLD_SHOT_2"}},
                {"type": "text", "text": "[web_inspect screenshots attached: desktop_top, mobile. Visually inspect.]"},
            ],
        },
    ]
    pruned = _prune_superseded_web_inspect_images(msgs)
    assert pruned == 1
    assert isinstance(msgs[0]["content"], list) and msgs[0]["content"][0]["image_url"]["url"].endswith("USER_REF")
    assert isinstance(msgs[1]["content"], list) and msgs[1]["content"][0]["image_url"]["url"].endswith("VIEW_IMG")
    assert isinstance(msgs[2]["content"], str) and "superseded" in msgs[2]["content"]


def test_prompt_toolkit_alt_v_and_ctrl_v_smart_paste_e2e(tmp_path: Path) -> None:
    """Real prompt_toolkit E2E: Alt+V attaches image, Ctrl+V attaches image OR falls back to text, Alt+X clears."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output.defaults import DummyOutput

    fake_img = tmp_path / "clip_test.png"
    fake_img.write_bytes(b"\x89PNG\r\n\x1a\n")
    clip_state: dict[str, Any] = {"img": fake_img, "text": "pasted-hello"}

    ui = DarkwingUI(
        history_path=tmp_path / "hist.txt",
        cwd_getter=lambda: str(tmp_path),
        on_paste_image=lambda: clip_state["img"],
        on_paste_text=lambda: clip_state["text"],
    )

    with create_pipe_input() as pipe_in:
        sess = PromptSession(
            input=pipe_in,
            output=DummyOutput(),
            key_bindings=ui._build_keybindings(),
        )
        out: list[str] = []
        errs: list[Exception] = []

        def _run() -> None:
            try:
                out.append(sess.prompt("◈ ❯ "))
            except Exception as exc:
                errs.append(exc)

        th = threading.Thread(target=_run, daemon=True)
        th.start()
        time.sleep(0.05)

        # 1) Alt+V attaches image #1
        pipe_in.send_text("\x1bv")
        time.sleep(0.03)
        # 2) Ctrl+V while image is on clipboard attaches image #2
        pipe_in.send_text("\x16")
        time.sleep(0.03)
        # 3) Clear image on clipboard -> Ctrl+V now pastes clipboard text cleanly!
        clip_state["img"] = None
        pipe_in.send_text("\x16")
        time.sleep(0.03)
        pipe_in.send_text(" world\r")
        th.join(timeout=5.0)

    assert not errs, f"PromptSession raised: {errs}"
    assert out == ["pasted-hello world"]
    assert len(ui.pending_images) == 2
    assert ui.pop_pending_images() == [str(fake_img), str(fake_img)]
    assert ui.pending_images == []


def test_turn_input_controller_typeahead_arrows_and_cancel(tmp_path: Path) -> None:
    """Verify live typing while thinking: Enter queues, arrows don't cancel, Esc clears draft before cancelling."""
    cancelled = {"n": 0}
    updates: list[tuple[str, list[str], int, str]] = []
    fake_img = tmp_path / "shot.png"
    fake_img.write_bytes(b"\x89PNG\r\n\x1a\n")

    ctrl = _TurnInputController(
        on_cancel=lambda: cancelled.__setitem__("n", cancelled["n"] + 1),
        on_ui_update=lambda d, q, ni, note: updates.append((d, q, ni, note)),
        paste_image_fn=lambda: fake_img,
        paste_text_fn=lambda: "clip-txt",
    )

    # Type "add plutx", Backspace, "o", press Arrow-Up (\x1b[A) -> MUST NOT CANCEL!
    for ch in "add plutx":
        ctrl.feed_char(ch)
    ctrl.feed_char("\x08")
    ctrl.feed_char("o")
    seq_iter = iter(["[", "A"])
    ctrl.feed_char("\x1b", peek_next=lambda: next(seq_iter, None))
    assert cancelled["n"] == 0

    # Alt+V attaches image while thinking, then Enter commits to queue
    alt_v_iter = iter(["v"])
    ctrl.feed_char("\x1b", peek_next=lambda: next(alt_v_iter, None))
    ctrl.feed_char("\r")
    assert cancelled["n"] == 0
    assert ctrl.pop_queued() == ("add pluto", [str(fake_img)])

    # Type unfinished draft; standalone Esc clears draft WITHOUT cancelling; second Esc cancels!
    for ch in "wait stop":
        ctrl.feed_char(ch)
    ctrl.feed_char("\x1b", peek_next=lambda: None)
    assert cancelled["n"] == 0
    ctrl.feed_char("\x1b", peek_next=lambda: None)
    assert cancelled["n"] == 1
    assert ctrl.cancelled is True


def test_agent_mid_turn_live_steering_injects_between_tool_steps(tmp_path: Path) -> None:
    """Queued follow-up typed during tool execution is delivered immediately before the next LLM call."""
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    seen_prompts: list[list[dict[str, Any]]] = []
    steer_events: list[tuple[str, int]] = []
    queued: list[tuple[str, list[str]]] = [("also add saturn rings", [])]

    class _SteerFakeClient:
        def __init__(self) -> None:
            self.calls = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs: Any) -> Any:
            self.calls += 1
            seen_prompts.append(list(kwargs.get("messages") or []))
            if self.calls == 1:
                tc = SimpleNamespace(
                    id="call_1",
                    function=SimpleNamespace(name="read_file", arguments=json.dumps({"path": "note.txt"})),
                )
                msg = SimpleNamespace(content="", reasoning_content=None, tool_calls=[tc])
            else:
                msg = SimpleNamespace(content="Added Saturn rings as steered!", reasoning_content=None, tool_calls=None)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, prompt_tokens_details=None),
                timings=None,
            )

    agent = DarkwingAgent(
        home=tmp_path / "dw_home",
        cwd=str(tmp_path),
        model="fake-local",
        base_url="https://fake.local.test/v1",
        client=_SteerFakeClient(),
        enable_sessions=False,
        enable_memory=False,
    )
    try:
        res = agent.run(
            "Read note.txt",
            pop_queued_message=lambda: queued.pop(0) if queued else None,
            on_steer_injected=lambda txt, n_img: steer_events.append((txt, n_img)),
        )
    finally:
        agent.close()

    assert res["final_response"] == "Added Saturn rings as steered!"
    assert res.get("steered_messages") == 1
    assert steer_events == [("also add saturn rings", 0)]
    assert len(seen_prompts) == 2
    assert any(
        m.get("role") == "user" and "also add saturn rings" in str(m.get("content") or "")
        for m in seen_prompts[1]
    )


def test_repl_unload_with_engine_arg_does_not_call_llm(tmp_path: Path) -> None:
    """`/unload qwen4` must stop the engine locally instead of sending '/unload qwen4' to the LLM."""
    llm_calls = {"n": 0}

    class _NoCallAgent:
        cwd = str(tmp_path)
        home = tmp_path / "home"
        skills: list[Any] = []
        project_context = SimpleNamespace(path=None, created=False)
        undo_mgr = SimpleNamespace(turn_count=0)
        memory_store = None
        session_store = None
        settings = SimpleNamespace(
            model="qwen4",
            provider="strata",
            protocol="openai",
            base_url="http://127.0.0.1:8084/v1",
            api_key_env="",
            profile="",
            context_length=262144,
            max_output_tokens=32768,
            supports_vision=True,
            enable_thinking=False,
            thinking_effort="auto",
            session_id="s1",
        )
        _force_local_only = False

        def run(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            llm_calls["n"] += 1
            return {"final_response": "SHOULD NOT RUN"}

        def close(self) -> None:
            pass

    class _FakeCtrl:
        def __init__(self, key: str, port: int) -> None:
            self.key = key
            self.port = port
            self.stops = 0

        def status(self) -> dict[str, Any]:
            return {"state": "off", "backend": self.key, "port": self.port}

        def stop(self) -> dict[str, Any]:
            self.stops += 1
            return {"state": "off"}

    q4 = _FakeCtrl("qwen4", 8084)
    q27 = _FakeCtrl("qwen", 8082)
    fl = _FakeCtrl("strata", 8083)
    sep = _FakeCtrl("seppia", 8085)
    sep.is_installed = lambda: False  # type: ignore[attr-defined]

    ui = DarkwingUI(history_path=tmp_path / "hist.txt", cwd_getter=lambda: str(tmp_path))
    ui.console = Console(file=io.StringIO(), force_terminal=False, width=100)
    inputs = iter(["/unload qwen4", "/exit"])
    ui.prompt_user = lambda _tb, default="": next(inputs)  # type: ignore[method-assign]

    rc = _run_repl(
        _NoCallAgent(),  # type: ignore[arg-type]
        ui,
        qwen=q27,  # type: ignore[arg-type]
        qwen4=q4,  # type: ignore[arg-type]
        strata=fl,  # type: ignore[arg-type]
        seppia=sep,  # type: ignore[arg-type]
        pause_watch=threading.Event(),
    )
    assert rc == 0
    assert llm_calls["n"] == 0, "/unload qwen4 fell through to the LLM!"
    assert q4.stops == 1
