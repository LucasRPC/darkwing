"""Replay a long tool loop without starting a model, shell or browser."""
import io

from rich.console import Console

from darkwing.cli.ui import DarkwingUI


def display(tmp_path, *, verbose=False):
    ui = DarkwingUI(history_path=tmp_path / "history", verbose_tools=verbose)
    ui.console = Console(file=io.StringIO(), force_terminal=False, width=80, height=20, highlight=False)
    ui.start_turn_display(typeahead=True)
    return ui


def test_progress_is_transient_but_trace_and_failures_survive(tmp_path):
    ui = display(tmp_path)
    try:
        for i in range(24):
            ui.on_token(f"Progress {i:02d} — checking the orbit again.")
            ui.show_tool_call("patch", {"path": "solar_system.html"})
            ui.show_tool_result("patch", '{"error":"no match"}' if i == 4 else '{"success":true}')
        ui.on_token("FINAL ANSWER")
        ui.finish_turn({"final_response": "FINAL ANSWER"}, ctx_limit=32000)
        screen = ui.console.file.getvalue()
        assert "Progress" not in screen
        assert screen.count("FINAL ANSWER") == 1
        assert "no match" in screen and "/trace" in screen
        assert len(screen.strip().splitlines()) <= 10
        assert len(ui.last_tool_steps) == 24
        ui.render_trace()
        trace = ui.console.file.getvalue()[len(screen):]
        assert "Progress 00" in trace and "Progress 23" in trace
    finally:
        ui.stop_live()


def test_compact_preview_retains_input_and_real_action(tmp_path):
    ui = display(tmp_path)
    try:
        ui.on_token("Checking the last change.")
        ui.show_tool_call("read_file", {"path": "first.py"})
        ui.show_tool_call("read_file", {"path": "second.py"})
        ui.show_tool_result("read_file", '{"error":"not found"}')
        ui.show_tool_result("read_file", '{"content":"pass"}')
        ui.update_typeahead(draft="use meters", queued=[])
        ui.on_token("Checking units.")
        rows = ui.console.render_lines(ui._live.renderable, pad=False)
        preview = "\n".join("".join(s.text for s in row) for row in rows)
        assert "first.py" in preview and "not found" in preview
        assert "use meters" in preview and "Checking units." in preview
        ui.finish_turn({"cancelled": True}, ctx_limit=32000)
        assert [s["status"] for s in ui.last_tool_steps] == ["err", "ok"]
        assert ui.console.file.getvalue().count("Checking units.") == 1
        assert "Turn cancelled" in ui.console.file.getvalue()
    finally:
        ui.stop_live()


def test_verbose_mode_keeps_full_transcript(tmp_path):
    ui = display(tmp_path, verbose=True)
    try:
        ui.on_token("Checking the old orbit.")
        ui.show_tool_call("read_file", {"path": "index.html"})
        ui.show_tool_result("read_file", '{"content":"ok"}')
        ui.finish_turn({"final_response": "Done"}, ctx_limit=32000)
        assert ui.console.file.getvalue().count("Checking the old orbit.") == 1
    finally:
        ui.stop_live()
