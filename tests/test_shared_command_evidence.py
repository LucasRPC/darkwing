import json

import pytest

from darkwing.core.verifier import TurnEvidenceTracker
from darkwing.tools.code_mode import CodeModeKernel
from darkwing.tools.terminal_tool import TerminalManager


def test_relative_workdir_is_based_on_project_even_when_launcher_has_same_folder(tmp_path, monkeypatch):
    project, launcher = tmp_path / "project", tmp_path / "launcher"
    for root, label in ((project, "project"), (launcher, "launcher")):
        nested = root / "nested"
        nested.mkdir(parents=True)
        (nested / "location.py").write_text(f"print('{label}')")
    monkeypatch.chdir(launcher)
    manager = TerminalManager(project)
    direct = json.loads(manager.run_command("python location.py", workdir="nested"))
    kernel = CodeModeKernel(cwd=str(project), terminal_mgr=manager)
    composed = json.loads(kernel.execute("dw.emit(dw.sh('python location.py', workdir='nested').output)"))
    assert direct["output"].strip() == composed["output"].strip() == "project"


@pytest.mark.parametrize("sequence,expected", [("test edit", False), ("edit test", True),
                                               ("edit test edit", False), ("test note", True)])
def test_verifier_uses_actual_order_of_composed_operations(tmp_path, sequence, expected):
    (tmp_path / "check_value.py").write_text("print('ok')")
    kernel = CodeModeKernel(cwd=str(tmp_path), terminal_mgr=TerminalManager(tmp_path))
    snippets = {"test": "dw.sh('python check_value.py')", "edit": "dw.write('value.py', 'value=1')",
                "note": "dw.write('summary.txt', 'complete')"}
    receipt = kernel.execute("\n".join(snippets[action] for action in sequence.split()))
    assert json.loads(receipt)["ok"]
    tracker = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Update value.py")
    tracker.record_tool_result("code_mode", {}, receipt)
    assert tracker.verified_after_last_edit is expected


@pytest.mark.parametrize("route", ["terminal", "code_mode"])
def test_failure_summary_survives_log_shortening(tmp_path, route):
    (tmp_path / "check_value.py").write_text("print('1 failed')\nfor i in range(180): print('later progress',i,'x'*50)")
    manager = TerminalManager(tmp_path)
    kernel = CodeModeKernel(cwd=str(tmp_path), terminal_mgr=manager)
    cmd = "python check_value.py"
    result = manager.run_command(cmd) if route == "terminal" else kernel.execute(f"dw.sh({cmd!r})")
    tracker = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Verify the change")
    tracker.verified_after_last_edit = False
    tracker.record_tool_result(route, {"command": cmd}, result)
    assert not tracker.verified_after_last_edit
    assert tracker.terminal_runs[-1]["exit_code"] != 0


@pytest.mark.parametrize("suffix,expected", [(" || echo done", False), ("", True)])
def test_code_mode_classifies_entire_long_command(tmp_path, suffix, expected):
    (tmp_path / "check_value.py").write_text("print('ok')")
    cmd = "python check_value.py " + "x"*130 + suffix
    kernel = CodeModeKernel(cwd=str(tmp_path), terminal_mgr=TerminalManager(tmp_path))
    receipt = kernel.execute(f"dw.sh({cmd!r})")
    assert json.loads(receipt)["ok"]
    tracker = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Check the change")
    tracker.verified_after_last_edit = False
    tracker.record_tool_result("code_mode", {}, receipt)
    assert tracker.verified_after_last_edit is expected


def test_failing_rerun_invalidates_prior_pytest_credit(tmp_path):
    tracker = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Run pytest")
    for rc in (0, 1, 0):
        tracker.record_tool_result("terminal", {"command": "python -m pytest"}, json.dumps({"exit_code": rc}))
        assert tracker.verified_after_last_edit is (rc == 0)
        assert ("pytest" in tracker.completed_cmd_deliverables) is (rc == 0)


def test_mixed_legacy_receipt_cannot_certify_order(tmp_path):
    tracker = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Run pytest")
    tracker.record_tool_result("code_mode", {}, json.dumps({
        "files_modified": ["module.py"], "commands_run": [{"command": "python -m pytest", "exit_code": 0}],
    }))
    assert not tracker.verified_after_last_edit
    assert "pytest" not in tracker.completed_cmd_deliverables
