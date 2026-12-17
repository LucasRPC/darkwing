import io
import time

import pytest
from rich.console import Console

from darkwing.cli.ui import DarkwingUI


@pytest.mark.parametrize("width", [24, 48, 80, 120])
def test_live_input_stays_visible_and_fits(tmp_path, width):
    ui = DarkwingUI(history_path=tmp_path / "history")
    ui.console = Console(file=io.StringIO(), width=width)
    ui._typeahead_enabled = True
    ui._typeahead_notice = ("Draft cleared", time.monotonic() + 3)
    empty = ui._build_typeahead_rows()
    assert "Type " in empty[-2].plain and "▌" in empty[-2].plain
    assert "Enter" in empty[-1].plain and "Esc cancel" in empty[-1].plain
    segments = [s for s in ui.console.render(empty[-2]) if s.text.strip()]
    assert segments and all(s.style.bgcolor and not s.style.dim for s in segments)
    ui.update_typeahead(draft="x\n" + "世界" * 70 + " end", queued=["first"], draft_images=1)
    active = ui._build_typeahead_rows()
    assert "end▌" in active[-2].plain and "1 img" in active[-2].plain
    assert "Esc clear" in active[-1].plain
    assert all(row.cell_len < width and "\n" not in row.plain for row in [*empty, *active])


def test_wrapped_output_does_not_crop_input(tmp_path, monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    ui = DarkwingUI(history_path=tmp_path / "history")
    output = io.StringIO()
    ui.console = Console(file=output, force_terminal=True, width=64, height=10)
    ui._typeahead_enabled = True
    try:
        ui.on_token("long paragraph " * 120)
        assert "Type a follow-up" in output.getvalue()
        ui.update_typeahead(draft="new direction", queued=[])
        assert "new direction" in output.getvalue()
    finally:
        ui.stop_live()


def test_no_interactive_hint_without_keyboard_listener(tmp_path):
    ui = DarkwingUI(history_path=tmp_path / "history")
    ui._typeahead_enabled = False
    assert not ui._build_typeahead_rows()


def test_paste_store_collapses_coalesces_expands_and_preserves_literals():
    from darkwing.cli.ui import PasteStore

    store = PasteStore(min_chars=200, min_lines=4, coalesce_window_s=0.25)

    # Short single-line paste stays inline
    del_n, ins, bid, collapsed = store.record_paste("https://example.com", before_cursor="check ", now=10.0)
    assert (del_n, ins, bid, collapsed) == (0, "https://example.com", None, False)

    # Multiline paste collapses into pill and expands verbatim
    multi = "line 1\nline 2\nline 3\nline 4\nline 5"
    del_n, pill1, bid1, collapsed = store.record_paste(multi, before_cursor="summarize: ", now=20.0)
    assert collapsed and bid1 == 1 and del_n == 0 and pill1 == "[Pasted text #1 +5 lines]"

    # Windows ConPTY rapid continuation chunk coalesces into the SAME pill #1
    cont = "\nline 6\nline 7"
    del_n2, pill1_upd, bid1_upd, collapsed2 = store.record_paste(
        cont, before_cursor=f"summarize: {pill1}", now=20.05
    )
    assert collapsed2 and bid1_upd == 1 and del_n2 == len(pill1) and pill1_upd == "[Pasted text #1 +7 lines]"
    assert store.expand(f"summarize: {pill1_upd} please") == f"summarize: {multi}{cont} please"

    # Long single-line paste collapses with +N chars and gets #2
    long_line = "a" * 350
    del_n3, pill2, bid2, collapsed3 = store.record_paste(long_line, before_cursor="compare ", now=25.0)
    assert collapsed3 and bid2 == 2 and del_n3 == 0 and pill2 == "[Pasted text #2 +350 chars]"

    # Multiple pills expand in one pass; unknown literal pills stay untouched
    prompt = f"{pill1_upd} vs {pill2} and [Pasted text #999 +10 lines]"
    assert store.expand(prompt) == f"{multi}{cont} vs {long_line} and [Pasted text #999 +10 lines]"

    # Non-recursive expansion: pasted text mentioning pill #1 does not re-expand
    tricky = f"quoted {pill1_upd}\n" * 4
    _, pill3, bid3, _ = store.record_paste(tricky, before_cursor="", now=30.0)
    assert bid3 == 3
    assert store.expand(pill3) == tricky

    # Trailing pill detection for 1-tap Backspace
    assert store.trailing_pill(f"hello {pill2}") == pill2
    assert store.trailing_pill(f"hello {pill2} ") is None
    assert store.trailing_pill("literal [Pasted text #999 +4 lines]") is None


def test_paste_store_upgrades_rapid_inline_chunks_crossing_threshold():
    from darkwing.cli.ui import PasteStore

    store = PasteStore(min_chars=200, min_lines=4, coalesce_window_s=0.25)
    c1 = "first chunk " * 10  # 120 chars (below threshold)
    c2 = "second chunk " * 10  # +130 chars -> 250 chars total (crosses threshold)
    d1, ins1, b1, col1 = store.record_paste(c1, before_cursor="x ", now=1.0)
    assert not col1 and d1 == 0 and b1 is None and ins1 == c1
    d2, ins2, b2, col2 = store.record_paste(c2, before_cursor="x " + ins1, now=1.04)
    assert col2 and b2 == 1 and d2 == len(c1) and ins2 == f"[Pasted text #1 +{len(c1) + len(c2)} chars]"
    assert store.expand("x " + ins2) == "x " + c1 + c2


def test_prompt_toolkit_bracketed_paste_and_atomic_backspace(tmp_path):
    from types import SimpleNamespace
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.keys import Keys

    ui = DarkwingUI(history_path=tmp_path / "history")
    kb = ui._build_keybindings()
    buf = Buffer()
    invalidated = {"n": 0}
    fake_app = SimpleNamespace(invalidate=lambda: invalidated.__setitem__("n", invalidated["n"] + 1))

    # Find BracketedPaste handler and fire it with a 6-line paste
    bp_bindings = [b for b in kb.bindings if b.keys == (Keys.BracketedPaste,)]
    assert bp_bindings
    raw_paste = "\n".join(f"paragraph line {i}" for i in range(1, 7))
    event = SimpleNamespace(current_buffer=buf, app=fake_app, data=raw_paste)
    buf.insert_text("review: ")
    bp_bindings[0].handler(event)

    assert buf.text == "review: [Pasted text #1 +6 lines]"
    assert ui.expand_pasted_blocks(buf.text) == f"review: {raw_paste}"

    # 1-tap Backspace deletes the entire pill cleanly
    bs_bindings = [b for b in kb.bindings if b.keys == (Keys.ControlH,)]
    assert bs_bindings
    bs_bindings[0].handler(event)
    assert buf.text == "review: "


def test_turn_input_controller_bracketed_paste_and_handoff(tmp_path):
    from darkwing.cli.main import _TurnInputController

    ui = DarkwingUI(history_path=tmp_path / "history")
    ctrl = _TurnInputController(on_cancel=lambda: None, paste_store=ui.paste_store)

    # Simulate ESC[200~ ... multiline paste ... ESC[201~ during an active turn
    body = "line one\nline two\nline three\nline four\nline five"
    seq = iter(f"[200~{body}\x1b[201~")
    ctrl.feed_char("\x1b", peek_next=lambda: next(seq, None))

    # Must NOT have submitted early on embedded newlines, and must collapse into a pill in draft
    assert ctrl.pop_queued() is None
    assert "".join(ctrl._draft) == "[Pasted text #1 +5 lines]"

    # Hitting Enter expands the pill into the queued follow-up verbatim
    ctrl.feed_char("\r")
    queued = ctrl.pop_queued()
    assert queued == (body, [])

    # Unsubmitted leftover draft hands off cleanly to DarkwingUI via shared paste_store
    ctrl.feed_paste("a\nb\nc\nd\ne\nf")
    _, rem_draft, _ = ctrl.drain_remaining()
    assert rem_draft == "[Pasted text #2 +6 lines]"
    assert ui.expand_pasted_blocks(rem_draft) == "a\nb\nc\nd\ne\nf"

    # 1-tap Backspace during active turn removes entire pill cleanly AND invalidates it
    ctrl.feed_paste("1\n2\n3\n4\n5")
    assert "".join(ctrl._draft) == "[Pasted text #3 +5 lines]"
    ctrl.feed_char("\x08")
    assert "".join(ctrl._draft) == ""
    assert ui.expand_pasted_blocks("[Pasted text #3 +5 lines]") == "[Pasted text #3 +5 lines]"


def test_paste_store_astra_challenge_edge_cases(tmp_path):
    from darkwing.cli.main import _TurnInputController
    from darkwing.cli.ui import PasteStore

    # 1. Split CRLF across ConPTY chunks (`"abc\r"` + `"\ndef\nghi"`) must NOT create phantom blank lines
    s = PasteStore(min_chars=10, min_lines=4, coalesce_window_s=0.25)
    _, p1, _, _ = s.record_paste("line1\r\nline2\r\nline3\r\nabc\r", before_cursor="", now=1.0)
    _, p2, _, _ = s.record_paste("\ndef\nghi", before_cursor=p1, now=1.02)
    assert p1 != p2
    assert s.expand(p2) == "line1\nline2\nline3\nabc\ndef\nghi"
    # Undo consistency: old pill p1 stays immutable until clear/submit
    assert s.expand(p1) == "line1\nline2\nline3\nabc\n"

    # 2. Exact pill matching + invalidation after submit (prevents cross-session history collision & deleted-pill resurrection)
    assert s.expand("[Pasted text #1 +99 lines]") == "[Pasted text #1 +99 lines]"
    assert s.expand(p2, clear_after=True) == "line1\nline2\nline3\nabc\ndef\nghi"
    assert s.expand(p2) == p2  # Cleared after submit; stale history pill cannot expand

    # 3. Persistent bracketed-paste state machine survives input gaps & never submits embedded CR/LF
    ui = DarkwingUI(history_path=tmp_path / "history")
    ctrl = _TurnInputController(on_cancel=lambda: None, paste_store=ui.paste_store)
    part1 = iter("[200~chunkA\r\nchunkB\r\n")  # gap: peek_next runs out before ESC[201~
    ctrl.feed_char("\x1b", peek_next=lambda: next(part1, None))
    assert ctrl._in_bracketed_paste and ctrl.pop_queued() is None
    for ch in "chunkC\r\nchunkD\r\n\x1b[201~":
        ctrl.feed_char(ch)
    assert not ctrl._in_bracketed_paste and ctrl.pop_queued() is None
    assert "".join(ctrl._draft) == "[Pasted text #1 +5 lines]"
    ctrl.feed_char("\r")
    assert ctrl.pop_queued() == ("chunkA\nchunkB\nchunkC\nchunkD", [])

    # 4. Windows extended scan-code prefix \xe0 (arrow keys) never injects scan code letter into draft
    seq_arrow = iter("K")
    ctrl.feed_char("\xe0", peek_next=lambda: next(seq_arrow, None))
    assert "".join(ctrl._draft) == ""


def test_verbose_tools_keeps_live_composer_active_and_finish_turn_uses_decode_tps(tmp_path, monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    buf = io.StringIO()
    ui = DarkwingUI(history_path=tmp_path / "history", verbose_tools=True)
    ui.console = Console(file=buf, force_terminal=True, width=100, height=25)
    ui.start_turn_display(typeahead=True)
    try:
        ui.show_tool_call("terminal", {"command": "pytest -q"})
        assert ui._live is not None, "verbose_tools=True must keep Live composer running during tool calls"
        ui.update_typeahead(draft="steer while running", queued=["next task"])
        assert "steer while running" in buf.getvalue()
        ui.show_tool_result("terminal", '{"exit_code": 0, "elapsed_s": 12.0}')
        assert ui._live is not None, "verbose_tools=True must keep Live composer running after tool result"
        # Even if Live were stopped temporarily, typing must re-open it when typeahead is enabled
        ui.stop_live()
        ui.update_typeahead(draft="typed after stop", queued=[])
        assert ui._live is not None
    finally:
        ui.stop_live()

    # finish_turn must report true LLM decode tok/s using llm_decode_tokens / llm_decode_s (excluding compaction tokens!)
    buf2 = io.StringIO()
    ui.console = Console(file=buf2, force_terminal=False, width=120)
    ui.finish_turn(
        {
            "final_response": "All set.",
            "elapsed_s": 100.0,
            "llm_decode_s": 10.0,
            "llm_decode_tokens": 2000,
            "api_calls": 3,
            "prompt_tokens": 50000,
            "cached_tokens": 48000,
            "completion_tokens": 3000,
        },
        ctx_limit=262144,
    )
    rendered = buf2.getvalue()
    assert "200 tok/s" in rendered and "300 tok/s" not in rendered and "30 tok/s" not in rendered


def test_turn_input_controller_ctrl_b_triggers_background_callback(tmp_path):
    from darkwing.cli.main import _TurnInputController

    notices: list[str] = []
    calls: list[str] = []
    ctrl = _TurnInputController(
        on_cancel=lambda: None,
        on_background=lambda: (calls.append("bg") or "foreground"),
        on_ui_update=lambda _d, _q, _n, note: notices.append(note),
    )
    ctrl.feed_char("\x02")
    assert calls == ["bg"]
    assert any("background" in n.lower() for n in notices)


def test_agy_style_checklist_bg_pill_and_toolbar_status(tmp_path):
    ui = DarkwingUI(history_path=tmp_path / "history", verbose_tools=False)
    ui.console = Console(file=io.StringIO(), force_terminal=False, width=100, height=30)
    ui._typeahead_enabled = True
    ui._bg_jobs_getter = lambda: [{"job_id": "bg_1234", "command": "pytest -q", "elapsed_s": 12.0}]

    # 1. todo tool updates live Flight Deck checklist (✓ done, ● in_progress, ○ pending)
    ui.show_tool_call("todo", {"action": "write"})
    ui.show_tool_result(
        "todo",
        '{"total": 3, "done": 1, "items": ['
        '{"id": "1", "task": "Audit session", "status": "done"}, '
        '{"id": "2", "task": "Patch UI", "status": "in_progress"}, '
        '{"id": "3", "task": "Run tests", "status": "pending"}'
        ']}',
    )
    cl_rows = [r.plain for r in ui._checklist_rows()]
    assert any("✓ Audit session" in r for r in cl_rows)
    assert any("● Patch UI" in r for r in cl_rows)
    assert any("○ Run tests" in r for r in cl_rows)

    # 2. Composer includes hairline divider + live background job pill while preserving field at [-2] and hints at [-1]
    t_rows = ui._build_typeahead_rows()
    assert any("bg_1234" in r.plain for r in t_rows)
    assert any("────" in r.plain for r in t_rows)
    assert "▌" in t_rows[-2].plain
    assert "Enter" in t_rows[-1].plain

    # 3. Idle bottom toolbar surfaces running & completed background jobs cleanly
    tb_run = ui.build_toolbar(model="qwen4", bg_running=1, width=120)
    assert any("1 bg running" in txt for _, txt in tb_run)
    tb_done = ui.build_toolbar(model="qwen4", bg_ready=1, width=120)
    assert any("1 bg done" in txt for _, txt in tb_done)
    ui.end_turn_display()


def test_settings_persistence_and_verbose_paragraph_reasoning(tmp_path):
    from darkwing.config import load_config, update_config_feature, update_config_model_setting

    dw_home = tmp_path / "dw_home"
    update_config_feature("verbose_tools", True, home=dw_home)
    update_config_feature("auto_verify", True, home=dw_home)
    update_config_model_setting("thinking_effort", "xhigh", home=dw_home)

    cfg = load_config(home=dw_home)
    assert cfg["features"]["verbose_tools"] is True
    assert cfg["features"]["auto_verify"] is True
    assert cfg["model"]["thinking_effort"] == "xhigh"

    # Verbose mode flushes reasoning as readable wrapped paragraphs in scrollback
    buf = io.StringIO()
    ui = DarkwingUI(history_path=tmp_path / "history", verbose_tools=True)
    ui.console = Console(file=buf, force_terminal=False, width=100, height=25)
    ui.start_turn_display(typeahead=False)
    ui.on_reasoning("Line one of thought.\nLine two of same paragraph.\n\nSecond paragraph reasoning.")
    ui.show_tool_call("read_file", {"path": "app.py"})
    ui.show_tool_result("read_file", '{"content": "ok"}')
    ui.finish_turn({"final_response": "All done."}, ctx_limit=32000)
    out = buf.getvalue()
    assert "Thinking" in out
    assert "Line one of thought. Line two of same paragraph." in out
    assert "Second paragraph reasoning." in out


def test_slash_prefix_completion_expands_unambiguous_commands():
    from darkwing.cli.ui import resolve_slash_prefix

    assert resolve_slash_prefix("/lear") == "/learn"
    assert resolve_slash_prefix("/thou") == "/thoughts"
    assert resolve_slash_prefix("/verb") == "/verbose"
    assert resolve_slash_prefix("/verb on") == "/verbose on"
    # Exact commands and commands with args stay untouched (never rewritten)
    assert resolve_slash_prefix("/learn") is None
    assert resolve_slash_prefix("/bg") is None
    assert resolve_slash_prefix("/load qwen4") is None
    assert resolve_slash_prefix("hello world") is None


def test_live_tok_s_uses_exact_server_decode_usage_including_tool_call_tokens(tmp_path):
    ui = DarkwingUI(history_path=tmp_path / "history", verbose_tools=False)
    ui.console = Console(file=io.StringIO(), force_terminal=False, width=100)
    ui.start_turn_display(typeahead=False)
    try:
        # Simulate short reasoning + long tool-call JSON decode: server reports 266 tokens in 1.13s (~235 tok/s)
        ui.on_reasoning("Short thought.")
        ui.on_usage({
            "completion_tokens": 266,
            "decode_s": 1.131,
            "total_decode_tokens": 266,
            "total_decode_s": 1.131,
        })
        tps = ui._live_tok_s()
        assert 230.0 <= tps <= 240.0
    finally:
        ui.end_turn_display()


def test_compact_mode_displays_interim_status_live_without_flooding_scrollback(tmp_path):
    buf = io.StringIO()
    ui = DarkwingUI(history_path=tmp_path / "history", verbose_tools=False)
    ui.console = Console(file=buf, force_terminal=False, width=100, height=25)
    ui.start_turn_display(typeahead=False)
    try:
        ui.on_token("Fixing the guard in dumpinfo5.py and re-running.")
        ui.show_tool_call("patch", {"path": "dumpinfo5.py"})
        rows = ui.console.render_lines(ui._live.renderable, pad=False)
        live_txt = "\n".join("".join(s.text for s in row) for row in rows)
        assert "Fixing the guard in dumpinfo5.py" in live_txt
        ui.show_tool_result("patch", '{"success": true}')
        ui.finish_turn({"final_response": "All fixed."}, ctx_limit=32000)
        assert "Fixing the guard in dumpinfo5.py" not in buf.getvalue()
    finally:
        ui.end_turn_display()


def test_live_composer_slash_menu_tab_complete_and_safe_midturn_execution(tmp_path):
    from darkwing.cli.main import _TurnInputController

    ui = DarkwingUI(history_path=tmp_path / "history", verbose_tools=False)
    ui.console = Console(file=io.StringIO(), force_terminal=False, width=100, height=25)
    ui._typeahead_enabled = True

    # 1. Typing '/' opens live slash suggestions right above the composer while preserving [-2] field & [-1] hints
    ui.update_typeahead(draft="/ver", queued=[])
    rows = ui._build_typeahead_rows()
    assert any("/verbose" in r.plain for r in rows[:-2])
    assert "/ver▌" in rows[-2].plain
    assert "Tab complete" in rows[-1].plain

    # 2. Tab completes top match; live-handled slash commands execute immediately without polluting LLM steer queue;
    # non-live slash commands queue for post-turn REPL execution (NEVER injected as raw LLM prompt!)
    handled: list[str] = []
    notices: list[str] = []

    def _on_slash(cmd: str):
        if cmd.startswith("/verbose"):
            handled.append(cmd)
            return "Verbose toggled"
        return None

    ctrl = _TurnInputController(
        on_cancel=lambda: None,
        on_slash_command=_on_slash,
        on_ui_update=lambda _d, _q, _n, note: notices.append(note),
    )
    for ch in "/ver":
        ctrl.feed_char(ch)
    ctrl.feed_char("\t")
    assert "".join(ctrl._draft).startswith("/ver")
    ctrl.feed_char("\r")
    assert handled == ["/verbose on"] or handled == ["/verify"]
    assert ctrl.pop_queued() is None  # Never sent to LLM!

    for ch in "/lear":
        ctrl.feed_char(ch)
    ctrl.feed_char("\r")
    assert ctrl.pop_queued() is None  # Held for post-turn REPL, NEVER steered into LLM!
    rem_q, _, _ = ctrl.drain_remaining()
    assert rem_q == [("/learn", [])]
    ui.end_turn_display()


def test_live_composer_arrow_history_and_no_win32_scancode_leak(tmp_path):
    from darkwing.cli.main import _TurnInputController

    hist_file = tmp_path / "history.txt"
    ui = DarkwingUI(history_path=hist_file)
    ui.record_prompt_history("first prompt")
    ui.record_prompt_history("second prompt")
    assert ui.get_prompt_history() == ["first prompt", "second prompt"]

    ctrl = _TurnInputController(
        on_cancel=lambda: None,
        history=ui.get_prompt_history(),
        on_record_history=ui.record_prompt_history,
    )

    # 1. Start typing a partial draft, press Win32 Up Arrow (\xe0 + 'H') twice -> recalls older prompts
    for ch in "wip":
        ctrl.feed_char(ch)
    ctrl.feed_char("\xe0", peek_next=lambda: "H")
    assert "".join(ctrl._draft) == "second prompt"
    # Even if \xe0 arrives with peek_next=None (split across feed_char calls), 'H' MUST NOT leak into draft!
    ctrl.feed_char("\xe0", peek_next=None)
    ctrl.feed_char("H")
    assert "".join(ctrl._draft) == "first prompt"

    # 2. Press Win32 Down Arrow (\xe0 + 'P') twice -> moves forward and restores saved draft
    ctrl.feed_char("\xe0", peek_next=lambda: "P")
    assert "".join(ctrl._draft) == "second prompt"
    ctrl.feed_char("\xe0", peek_next=None)
    ctrl.feed_char("P")
    assert "".join(ctrl._draft) == "wip"

    # 3. Other Win32 scan codes (\xe0K Left, \xe0M Right, \x00< F2) never leak letters into draft
    ctrl.feed_char("\xe0", peek_next=lambda: "K")
    ctrl.feed_char("\xe0", peek_next=None)
    ctrl.feed_char("M")
    ctrl.feed_char("\x00", peek_next=None)
    ctrl.feed_char("<")
    assert "".join(ctrl._draft) == "wip"

    # 4. ANSI/VT100 arrow sequences (ESC[A / ESC[B / ESCOA / ESCOB) also navigate history cleanly
    seq_up = iter("[A")
    ctrl.feed_char("\x1b", peek_next=lambda: next(seq_up, None))
    assert "".join(ctrl._draft) == "second prompt"
    seq_up2 = iter("OA")
    ctrl.feed_char("\x1b", peek_next=lambda: next(seq_up2, None))
    assert "".join(ctrl._draft) == "first prompt"
    seq_dn = iter("[B")
    ctrl.feed_char("\x1b", peek_next=lambda: next(seq_dn, None))
    assert "".join(ctrl._draft) == "second prompt"
    seq_dn2 = iter("OB")
    ctrl.feed_char("\x1b", peek_next=lambda: next(seq_dn2, None))
    assert "".join(ctrl._draft) == "wip"

    # 5. Submitting a follow-up persists to DarkwingUI history so idle & future turns both see it
    ctrl.feed_char("\r")
    assert ctrl.pop_queued() == ("wip", [])
    assert ui.get_prompt_history() == ["first prompt", "second prompt", "wip"]

    # 6. Literal Unicode 'à' (\xe0 with is_extended_prefix=False) inserts 'à' without eating next key
    ctrl.feed_char("\xe0", is_extended_prefix=False)
    ctrl.feed_char("x")
    assert "".join(ctrl._draft) == "\xe0x"


def test_live_composer_win32_alt_v_and_alt_x_image_paste(tmp_path):
    from darkwing.cli.main import _TurnInputController

    shot = tmp_path / "clip_test.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\n")
    notices: list[str] = []
    img_counts: list[int] = []

    ctrl = _TurnInputController(
        on_cancel=lambda: None,
        on_ui_update=lambda _d, _q, n_img, note: (img_counts.append(n_img), notices.append(note)),
        paste_image_fn=lambda: shot,
    )

    # 1. Win32 console Alt+V (\x00 + '/') attaches clipboard screenshot without leaking '/' into draft
    ctrl.feed_char("\x00", peek_next=lambda: "/")
    assert "".join(ctrl._draft) == ""
    assert img_counts[-1] == 1
    assert "clip_test.png" in notices[-1]

    # 2. Split Win32 Alt+V (\x00 then '/') also attaches cleanly
    ctrl.feed_char("\x00", peek_next=None)
    ctrl.feed_char("/")
    assert "".join(ctrl._draft) == ""
    assert img_counts[-1] == 2

    # 3. Win32 console Alt+X (\x00 + '-') clears attached draft images without leaking '-'
    ctrl.feed_char("\x00", peek_next=lambda: "-")
    assert "".join(ctrl._draft) == ""
    assert img_counts[-1] == 0
    assert "cleared" in notices[-1].lower()

    # 4. Re-attach via Alt+V, add text, press Enter -> queued steer carries image path
    ctrl.feed_char("\x00", peek_next=lambda: "/")
    for ch in "check this":
        ctrl.feed_char(ch)
    ctrl.feed_char("\r")
    assert ctrl.pop_queued() == ("check this", [str(shot)])









