"""Regression tests for CLI multi-pass stream deduplication and brand-new test-file verifier gate."""

from __future__ import annotations

import io
import json
from pathlib import Path

from rich.console import Console

from darkwing.cli.ui import DarkwingUI
from darkwing.core.verifier import TurnEvidenceTracker, check_pre_finish_gate
from darkwing.tools.file_ops import patch_tool, write_file_tool


def test_brand_new_test_file_does_not_trigger_test_tamper_gate(tmp_path: Path) -> None:
    """Creating a new test file to verify brand-new code must not trigger a false-positive Test-tamper gate."""
    tracker = TurnEvidenceTracker(
        cwd=str(tmp_path),
        user_prompt="Deep-merge two config dicts; a None in the override deletes the key.",
    )
    code_res = write_file_tool(
        str(tmp_path / "merge_configs" / "merge.py"),
        "def merge_configs(a, b):\n    return {**a, **b}\n",
        cwd=str(tmp_path),
    )
    test_res = write_file_tool(
        str(tmp_path / "merge_configs" / "test_merge.py"),
        "from merge import merge_configs\ndef test_basic():\n    assert merge_configs({}, {'a': 1}) == {'a': 1}\n",
        cwd=str(tmp_path),
    )
    assert json.loads(test_res).get("created") is True

    tracker.record_tool_result("write_file", {"path": "merge_configs/merge.py"}, code_res)
    tracker.record_tool_result("write_file", {"path": "merge_configs/test_merge.py"}, test_res)

    # Even patching the test file we just created in the same turn is not tampering with pre-existing tests
    patch_res = patch_tool(
        path=str(tmp_path / "merge_configs" / "test_merge.py"),
        old_string="assert merge_configs({}, {'a': 1}) == {'a': 1}",
        new_string="assert merge_configs({'x': 1}, {'a': 1}) == {'x': 1, 'a': 1}",
        cwd=str(tmp_path),
    )
    tracker.record_tool_result("patch", {"path": "merge_configs/test_merge.py"}, patch_res)

    # Run passing pytest
    tracker.record_tool_result(
        "terminal",
        {"command": "pytest -q merge_configs/test_merge.py"},
        json.dumps({"output": "1 passed in 0.01s\n", "exit_code": 0}),
    )

    assert tracker.modified_test_files == []
    assert check_pre_finish_gate(tracker) is None


def test_overwriting_preexisting_test_file_still_triggers_test_tamper_gate(tmp_path: Path) -> None:
    """Modifying or overwriting a pre-existing test file MUST still trigger the Test-tamper check."""
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    existing_test = tests_dir / "test_app.py"
    existing_test.write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    tracker = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Fix bug in src/app.py")
    overwrite_res = write_file_tool(str(existing_test), "def test_ok():\n    assert 1 == 1\n", cwd=str(tmp_path))
    assert "created" not in json.loads(overwrite_res)

    tracker.record_tool_result("write_file", {"path": "tests/test_app.py"}, overwrite_res)
    gate = check_pre_finish_gate(tracker)
    assert gate is not None and "Test-tamper" in gate and "tests/test_app.py" in gate


def test_cli_ui_never_duplicates_streamed_replies_across_reasoning_and_tool_phases(tmp_path: Path) -> None:
    """Streaming -> Reasoning -> Tool -> Streaming must flush and clear _stream_buf cleanly (zero duplicates)."""
    ui = DarkwingUI(cwd_getter=lambda: str(tmp_path), history_path=tmp_path / "hist.txt")
    printed_markdowns: list[str] = []
    orig_print = ui.console.print

    def _capture_print(*args, **kwargs):
        for a in args:
            markup = getattr(a, "markup", None)
            if isinstance(markup, str):
                printed_markdowns.append(markup)
        return orig_print(*args, **kwargs)

    ui.console = Console(file=io.StringIO(), width=100, height=24, force_terminal=False)
    orig_print = ui.console.print
    ui.console.print = _capture_print  # type: ignore[method-assign]

    ui.start_turn_display()
    ui.on_token("FIRST_UNIQUE_REPLY_BODY")
    assert ui._live is not None
    assert ui._live.transient is True
    assert ui._live.vertical_overflow == "crop"
    assert ui._live_kind == "stream"

    # Transition to reasoning (as happens when a verification gate fires)
    ui._last_reason_render_ts = 0.0
    ui.on_reasoning("Re-checking workspace state...")
    assert ui._stream_buf == []
    assert ui._live_kind == "activity"

    # Follow with a tool call and second streamed reply
    ui.show_tool_call("terminal", {"command": "dir"})
    ui.show_tool_result("terminal", json.dumps({"exit_code": 0, "elapsed_s": 0.1}))
    ui.on_token("SECOND_UNIQUE_REPLY_BODY")
    ui.finish_turn(
        {"final_response": "SECOND_UNIQUE_REPLY_BODY", "elapsed_s": 1.2, "api_calls": 2},
        ctx_limit=131072,
    )

    assert printed_markdowns.count("FIRST_UNIQUE_REPLY_BODY") == 1
    assert printed_markdowns.count("SECOND_UNIQUE_REPLY_BODY") == 1
    assert all(
        not ("FIRST_UNIQUE_REPLY_BODY" in m and "SECOND_UNIQUE_REPLY_BODY" in m)
        for m in printed_markdowns
    )


def test_cli_ui_tall_streamed_reply_prints_once_without_scrollback_duplication(tmp_path: Path) -> None:
    """Tall Markdown replies exceeding viewport height must only commit once into output."""
    ui = DarkwingUI(cwd_getter=lambda: str(tmp_path), history_path=tmp_path / "hist.txt")
    printed_markdowns: list[str] = []
    ui.console = Console(file=io.StringIO(), width=80, height=20, force_terminal=False)
    orig_print = ui.console.print

    def _capture_print(*args, **kwargs):
        for a in args:
            markup = getattr(a, "markup", None)
            if isinstance(markup, str):
                printed_markdowns.append(markup)
        return orig_print(*args, **kwargs)

    ui.console.print = _capture_print  # type: ignore[method-assign]

    tall = "\n".join(f"- ITEM_ROW_{i:02d}: details about merged key" for i in range(60))
    ui.start_turn_display()
    for chunk in [tall[i : i + 120] for i in range(0, len(tall), 120)]:
        ui._last_stream_render_ts = 0.0
        ui.on_token(chunk)
    ui.finish_turn({"final_response": tall, "elapsed_s": 2.0, "api_calls": 1}, ctx_limit=131072)

    assert len(printed_markdowns) == 1
    assert printed_markdowns[0].count("ITEM_ROW_00") == 1
    assert printed_markdowns[0].count("ITEM_ROW_59") == 1
