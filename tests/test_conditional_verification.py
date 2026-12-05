import json

import pytest

from darkwing.core.verifier import TurnEvidenceTracker, classify_command
from darkwing.tools.code_mode import CodeModeKernel
from darkwing.tools.terminal_tool import TerminalManager


@pytest.mark.parametrize("route", ["terminal", "code_mode"])
@pytest.mark.parametrize("command, runs", [
    ("echo ready || python -m pytest -q", False),
    ("python --version || python -m pytest -q", False),
    ("python -m pytest -q --collect-only", False),
    ("python -m pytest --version", False),
    ("echo ready || echo fallback && python -m pytest -q", True),
    ("echo ready || echo fallback | python -m pytest -q", False),
    ("echo ready || (echo fallback && python -m pytest -q)", False),
    ("echo ready || echo fallback; python -m pytest -q", True),
    ("python -m pytest -q && echo complete", True),
])
def test_skipped_test_process_never_counts_as_completed(tmp_path, route, command, runs):
    (tmp_path / "test_real.py").write_text(
        "from pathlib import Path\ndef test_real():\n    Path('test-ran').touch()\n"
    )
    manager = TerminalManager(tmp_path)
    if route == "terminal":
        receipt = manager.run_command(command)
        assert json.loads(receipt)["exit_code"] == 0
    else:
        receipt = CodeModeKernel(cwd=str(tmp_path), terminal_mgr=manager).execute(f"dw.sh({command!r})")
        assert json.loads(receipt)["commands_run"][0]["exit_code"] == 0
    assert (tmp_path / "test-ran").exists() is runs
    tracker = TurnEvidenceTracker(str(tmp_path), "Edit the project and run pytest.")
    tracker.verified_after_last_edit = False
    tracker.record_tool_result(route, {"command": command}, receipt)
    assert tracker.verified_after_last_edit is runs
    assert ("pytest" in tracker.completed_cmd_deliverables) is runs


def test_quoted_operators_and_trailing_separator_preserve_verification():
    assert classify_command("echo 'x || y' && python -m pytest -q;")["deliverables"] == ["pytest"]


@pytest.mark.parametrize("command,expected", [
    ("BUILD_MODE=smoke || pytest", False),
    ("echo ready # optional && pytest", False),
    ("echo ready # optional || ignored\npytest", True),
    ("pytest && echo ok || echo recovered", False),
    ("pytest && echo done | cat", True),
    ("echo ready || pytest && echo ok", False),
    ("echo ready || echo fallback && pytest && echo ok", True),
])
def test_exit_status_only_certifies_required_shell_segments(command, expected):
    assert ("pytest" in classify_command(command)["deliverables"]) is expected


def test_requested_collection_and_test_execution_have_separate_receipts(tmp_path):
    tracker = TurnEvidenceTracker(str(tmp_path), "Run `pytest tests --co` and then `pytest -q`.")
    assert tracker.prompt_cmd_deliverables == ["pytest --collect-only", "pytest"]
    tracker.verified_after_last_edit = False
    tracker.record_tool_result("terminal", {"command": "python -B -m pytest tests --collect-only"}, '{"exit_code":0}')
    assert not tracker.verified_after_last_edit and tracker.completed_cmd_deliverables == {"pytest --collect-only"}
    tracker.record_tool_result("terminal", {"command": "python -m pytest -q"}, '{"exit_code":0}')
    assert tracker.verified_after_last_edit and tracker.completed_cmd_deliverables == {"pytest", "pytest --collect-only"}


@pytest.mark.parametrize("command", ["python -m unittest", "python report.py -m pytest", "python -c 'pass' -m pytest"])
def test_other_python_entrypoints_cannot_fulfill_an_explicit_pytest_run(command):
    assert "pytest" not in classify_command(command)["deliverables"]
