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
