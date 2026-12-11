"""No model server required. Exercise real patch, checker, handoff and undo paths."""

import json
from pathlib import Path
from threading import Event

import pytest

from darkwing.core.agent import DarkwingAgent
from darkwing.core.evidence import SessionEvidence
from darkwing.core.receipts import archive_summary
from darkwing.core.verifier import TurnEvidenceTracker
from darkwing.tools.file_ops import patch_tool
from darkwing.tools.speculate_tool import repair_trial
from darkwing.tools.terminal_tool import TerminalManager


CHECK = "python check_total.py"


def project(root):
    (root / "check_total.py").write_text(
        "from pathlib import Path\nassert Path('total.txt').read_text() == '7', 'incorrect total'\n"
    )
    target = root / "total.txt"
    target.write_text("0")
    return target


def test_retry_after_failure_promotes_once_and_is_undoable(tmp_path, monkeypatch):
    ws = tmp_path / "project"
    ws.mkdir()
    target = project(ws)
    received, calls = [], []
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(ws), enable_memory=False, enable_sessions=False,
                          base_url="https://fake.local.test/v1", api_key="test", model="fake-local",
                          on_tool_result=lambda name, raw: received.append((target.read_text(), json.loads(raw))))
    actions = [("terminal", {"command": CHECK})] + [
        ("patch", dict(path=target.name, old_string="0", new_string=n, verify_command=CHECK))
        for n in ("9", "9", "7")]
    terminal = agent.registry.terminal_mgr
    run = terminal.run_command

    def observe(*args, **kwargs):
        calls.append(kwargs.get("workdir"))
        return run(*args, **kwargs)

    def reply(**kwargs):
        message = {"role": "assistant", "content": "Finished."}
        if actions:
            name, args = actions.pop(0)
            message.update(content="", tool_calls=[dict(id=str(len(actions)), type="function",
                           function=dict(name=name, arguments=json.dumps(args)))])
        return message, dict(prompt_tokens=0, completion_tokens=0, cached_tokens=0)

    monkeypatch.setattr(terminal, "run_command", observe)
    monkeypatch.setattr(agent, "_call_model", reply)
    try:
        result = agent.run("Correct total.txt and check it", max_iterations=6)
        assert not result.get("error") and not result.get("verification_gap")
        assert [value for value, _ in received] == ["0", "0", "0", "7"]
        assert len(calls) == 3 and calls[0] is None
        assert all(path and not Path(path).exists() for path in calls[1:])
        assert received[2][1]["reused_failure"] and "verification" not in received[2][1]
        assert received[3][1]["verification"]["isolated"]
        assert agent._last_turn_tracker.terminal_runs[-1]["kind"] == "speculate_verify"
        assert agent.registry.repair_tracker is None
        agent.undo_mgr.undo_turns()
        assert target.read_text() == "0"
    finally:
        agent.close()


@pytest.mark.parametrize("event", ["live", "copy", "cancel", "switch", "false_green", "timeout", "missing"])
def test_trial_never_publishes_stale_or_partial_results(tmp_path, event):
    target = project(tmp_path)
    cancel = Event()
    terminal = TerminalManager(tmp_path, cancel_event=cancel)

    def run(command, workdir, **kwargs):
        assert command == CHECK and kwargs["elastic_detach_s"] == 0
        assert (Path(workdir) / target.name).read_text() == "7" and target.read_text() == "0"
        if event == "live":
            target.write_text("external")
        elif event == "copy":
            (Path(workdir) / "check_total.py").write_text("pass")
        elif event == "cancel":
            cancel.set()
        elif event == "switch":
            terminal.cancel_event = Event()
        elif event == "missing":
            return "{}"
        return json.dumps(dict(exit_code=0, reported_test_failure=event == "false_green", timed_out=event == "timeout"))

    terminal.run_command = run
    trial = repair_trial(str(tmp_path), CHECK, terminal, {})
    result = json.loads(patch_tool(cwd=str(tmp_path), path=target.name, old_string="0", new_string="7", trial=trial))
    assert result["error"] and "verification" not in result
    assert target.read_text() == ("external" if event == "live" else "0")


def test_trial_loop_cannot_advance_live_browser_revision(tmp_path):
    tracker = TurnEvidenceTracker(str(tmp_path), "Repair the page")
    for n in range(4):
        tracker.record_tool_result("patch", {"path": "page.html"}, json.dumps(
            dict(status="rejected", check=CHECK, candidate=str(n), error="bad value")))
        tracker.record_tool_result("web_inspect", {"target": "page.html"}, '{"ok": true, "issue_count": 1}')
    assert "trials" in tracker.stop_reason and not tracker.edited_files
    assert all(item["revision"] == 0 for item in tracker.browser_observations)


def test_rejected_candidate_is_retried_on_input_change(tmp_path):
    target = project(tmp_path)
    probe = repair_trial(str(tmp_path), CHECK, TerminalManager(tmp_path), {})
    assert probe(target, b"9")["error"]
    (tmp_path / "check_total.py").write_text("assert open('total.txt').read() == '9'")
    assert probe(target, b"9")["exit_code"] == 0
    assert target.read_text() == "0"


def test_trial_scope_is_bounded(tmp_path, monkeypatch):
    target = project(tmp_path)
    for command in ("python ../check_total.py", CHECK + " && echo x", "python server.py", "pytest"):
        assert repair_trial(str(tmp_path), command, None, {}) is None
    probe = repair_trial(str(tmp_path), CHECK, TerminalManager(tmp_path), {})
    assert probe(tmp_path / "check_total.py", b"pass") is None
    (tmp_path / ".env").touch()
    assert probe(target, b"9") is None
    (tmp_path / ".env").unlink()
    with (tmp_path / "big").open("wb") as stream:
        stream.truncate(8 << 20)
    assert probe(target, b"9") is None
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert repair_trial(str(tmp_path), CHECK, None, {}) is None


def test_only_noop_directory_change_can_clear_a_failure(tmp_path):
    history = SessionEvidence()
    tracker = TurnEvidenceTracker(str(tmp_path), "Run pytest")
    for cmd, rc, unresolved in [("pytest -q", 1, True), ("cd other && pytest", 0, True),
                                ("cd . && python -m pytest -v", 0, False)]:
        args, run = {"command": cmd}, {"exit_code": rc}
        history.observe("terminal", args, run)
        tracker.record_tool_result("terminal", args, json.dumps(run))
        assert bool(history.unresolved()) == unresolved
        assert tracker.verified_after_last_edit != unresolved


def test_open_checks_survive_noise_and_close_only_on_matching_pass():
    evidence = SessionEvidence()
    evidence.observe("terminal", {"command": "python -m pytest -q a.py"},
                     {"exit_code": 1, "output": "E   AssertionError: mismatch\n1 failed in 1s"})
    page = {"target": "app.html"}
    key = "sk-" + "a" * 40
    browser = dict(ok=True, console_errors=["TypeError: bad key " + key], failed_requests=[])
    evidence.observe("web_inspect", page, json.loads(archive_summary(browser)))
    evidence.observe("patch", {"path": "a.py"}, {"success": True})
    for i in range(8):
        evidence.observe("terminal", {"command": f"pytest other{i}.py"}, {"exit_code": 0})
    command, error = evidence.unresolved()
    assert "mismatch" in command and "before later edits" in command
    assert "TypeError" in error and key not in error
    evidence.observe("terminal", {"command": "pytest -v a.py"}, {"exit_code": 0})
    assert evidence.unresolved() == [error]
    evidence.observe("web_inspect", page, dict(ok=True, issue_count=1, issues=["optional"]))
    assert not evidence.unresolved() and "Recovery observed" in evidence.recovery
