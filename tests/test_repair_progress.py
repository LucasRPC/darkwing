"""Shared progress across native tools, fused checks, browser observations and cancellation."""

import json
import os
from types import SimpleNamespace

import pytest

from darkwing.core.agent import DarkwingAgent
from darkwing.core.receipts import archive_summary
from darkwing.core.verifier import TurnEvidenceTracker, check_pre_finish_gate
from darkwing.tools.file_ops import read_file_tool
from darkwing.tools.file_safety import resolve_safe_path
from darkwing.tools.terminal_tool import TerminalManager
from darkwing.tools.web_inspect import _resolve_target, find_chromium_binary, web_inspect_tool


def record(t, kind, args, **result):
    return t.record_tool_result(kind, args, json.dumps(result))


def edit(t, path="index.html", i=0):
    return record(t, "patch", {"path": path, "new_string": str(i)}, success=True, path=path)


def inspect(t, count, target="index.html", left=-160, **extra):
    return record(t, "web_inspect", {"target": target}, ok=True, issue_count=count,
                  mobile={"edge_cramped": [{"left": left, "rightGap": 400}] if count else []},
                  issues=["mobile_edge_cramp"] if count else [], **extra)


def test_browser_progress_survives_interleaving_but_resets_on_recovery(tmp_path):
    t = TurnEvidenceTracker(str(tmp_path), "fix the mobile controls")
    for i, left in enumerate([-170, -120, -60, -60, -60, -20, 0]):
        edit(t, i=i)
        inspect(t, int(left != 0), left=left)
        record(t, "read_file", {"path": "index.html"}, content=str(i))
        assert not t.stop_reason
    assert t.browser_verified_after_last_edit
    assert not t.verification_gap()
    assert not t._outcomes


def test_only_matching_page_can_cover_an_edit_and_later_failure_revokes_it(tmp_path):
    t = TurnEvidenceTracker(str(tmp_path), "fix index.html")
    edit(t)
    inspect(t, 0, "other.html")
    assert not t.browser_verified_after_last_edit and "index.html" in check_pre_finish_gate(t)
    assert check_pre_finish_gate(t) is None
    inspect(t, 0, (tmp_path / "index.html").as_uri())
    assert t.browser_verified_after_last_edit
    inspect(t, 1, console_errors=["ReferenceError: x is undefined"])
    assert not t.verified_after_last_edit and not t.browser_verified_after_last_edit
    assert "ReferenceError" in t.verification_gap()
    assert "Everything works" not in t.checked_reply("Everything works")
    inspect(t, 0)
    edit(t)
    assert "latest edit" in t.verification_gap()


def test_goal_repair_is_separate_from_optional_audit(tmp_path):
    t = TurnEvidenceTracker(str(tmp_path), "File is not readable")
    inspect(t, 2)
    assert "permissions" in t.goal_note and not t.stop_reason
    assert not t.verification_gap()
    assert "No clipping" not in t.checked_reply("No clipping or issues")
    assert t.checked_reply("The browser loaded the file.") == "The browser loaded the file."


def test_empty_browser_receipt_cannot_prove_success(tmp_path):
    t = TurnEvidenceTracker(str(tmp_path), "check the page")
    edit(t)
    record(t, "web_inspect", {"target": "index.html"}, ok=True)
    assert not t.browser_verified_after_last_edit
    assert "incomplete" in t.verification_gap()


def test_repeated_checks_without_changes_are_not_repairs(tmp_path):
    t = TurnEvidenceTracker(str(tmp_path), "fix failing tests")
    for i in range(8):
        inspect(t, 2)
        record(t, "terminal", {"command": "pytest -q"}, exit_code=1, output=f"1 failed in {i}s")
    assert not t.stop_reason


def test_test_runner_stalls_across_code_mode_and_terminal(tmp_path):
    t = TurnEvidenceTracker(str(tmp_path), "fix failing tests")
    for i in range(4):
        edit(t, "app.py", i)
        if i % 2:
            record(t, "code_mode", {}, ok=True, commands_run=[
                {"command": "python -m pytest -q", "exit_code": 1, "tail": "2 failed"}])
        else:
            record(t, "terminal", {"command": "pytest -q"}, exit_code=1, output="2 failed")
        record(t, "terminal", {"command": "pytest other.py"}, exit_code=0, output="3 passed")
        assert bool(t.stop_reason) == (i == 3)
    assert "pytest" in t.stop_reason


def test_distinct_browser_errors_and_honest_handoff_are_preserved(tmp_path):
    t = TurnEvidenceTracker(str(tmp_path), "fix the app")
    for i in range(5):
        edit(t, i=i)
        inspect(t, 1, console_errors=[f"ReferenceError: var{i} is undefined"])
        assert not t.stop_reason
    text = "The page is not working. I have not verified the last change."
    assert t.checked_reply(text) == text


def test_distinct_command_exceptions_reset_stall_while_repeats_still_stop(tmp_path):
    t = TurnEvidenceTracker(str(tmp_path), "generate gates.txt")
    # 4 genuinely distinct sequential Python errors (as in iterative script debugging) must NOT abort.
    distinct_outputs = [
        'Traceback (most recent call last):\n  File "/app/gen.py", line 42\n    put(ZERO)\nNameError: name \'ZERO\' is not defined\n',
        'Traceback (most recent call last):\n  File "/app/gen.py", line 28\n    gate[idx] = text\nNameError: name \'gate\' is not defined\n',
        'Traceback (most recent call last):\n  File "/app/gen.py", line 260\n    return vec[0]\nIndexError: list index out of range\n',
        'Traceback (most recent call last):\n  File "/app/gen.py", line 104\n    zip(a, b)\nTypeError: \'int\' object is not iterable\n',
        'Traceback (most recent call last):\n  File "/app/gen.py", line 120\n    assert len(out) == 32\n           ^^^^^^^^^^^^^^\nAssertionError\n',
        'Traceback (most recent call last):\n  File "/app/gen.py", line 135\n    assert out[-1] == 1\n           ^^^^^^^^^^^^\nAssertionError\n',
    ]
    for i, out in enumerate(distinct_outputs):
        edit(t, "gen.py", i)
        record(t, "terminal", {"command": "python3 gen.py"}, exit_code=1, output=out)
        assert not t.stop_reason, f"False progress stop on distinct error #{i}: {t.stop_reason}"

    # Repeating the SAME bare AssertionError (even if its line number shifts) must still trigger stop_reason after 3 stalls.
    for j in range(3):
        edit(t, "gen.py", 100 + j)
        shifted = (
            f'Traceback (most recent call last):\n  File "/app/gen.py", line {136 + j}\n'
            '    assert out[-1] == 1\n           ^^^^^^^^^^^^\nAssertionError\n'
        )
        record(t, "terminal", {"command": "python3 gen.py"}, exit_code=1, output=shifted)
        assert bool(t.stop_reason) == (j == 2)
    assert "AssertionError" in t.stop_reason


def test_alternating_command_errors_still_trigger_progress_stop(tmp_path):
    t = TurnEvidenceTracker(str(tmp_path), "fix design.py")
    err_a = 'Traceback (most recent call last):\n  File "/app/design.py", line 16\nValueError: bad unpack\n'
    err_b = 'Traceback (most recent call last):\n  File "/app/design.py", line 21\nTypeError: bad type\n'
    # First occurrence of A and B are new; oscillating back to A -> B -> A must stop on the 3rd stalled revision.
    seq = [err_a, err_b, err_a, err_b, err_a]
    for i, out in enumerate(seq):
        edit(t, "design.py", i)
        record(t, "terminal", {"command": "python3 design.py"}, exit_code=1, output=out)
        assert bool(t.stop_reason) == (i == 4)


def test_command_cause_hardening_all_edge_cases(tmp_path):
    # 1. Secret / DSN in exception payload must NEVER leak into stop_reason.
    t_sec = TurnEvidenceTracker(str(tmp_path), "fix db.py")
    secret_dsn = "postgres://admin:SuperSecretPass99@db.internal:5432/prod"
    for i in range(4):
        edit(t_sec, "db.py", i)
        record(t_sec, "terminal", {"command": "python3 db.py"}, exit_code=1,
               output=f"ValueError: cannot connect to {secret_dsn}\n")
    assert t_sec.stop_reason and "ValueError" in t_sec.stop_reason
    assert "SuperSecretPass99" not in t_sec.stop_reason and "postgres://" not in t_sec.stop_reason

    # 2. Code Mode propagates pre-truncation failure_cause for compiler errors followed by >6 lines.
    from darkwing.core.verifier import extract_command_cause
    t_cm = TurnEvidenceTracker(str(tmp_path), "fix main.c")
    for i, sym in enumerate(("foo", "bar", "baz", "qux")):
        edit(t_cm, "main.c", i)
        full_gcc = f"main.c:12:5: error: '{sym}' undeclared\n" + "\n".join(f"note: context line {k}" for k in range(8))
        sig, lbl = extract_command_cause(full_gcc)
        assert sig
        record(t_cm, "code_mode", {}, ok=True, commands_run=[{
            "command": "gcc main.c", "exit_code": 1,
            "tail": "\n".join(full_gcc.splitlines()[-6:]),
            "failure_cause": sig, "failure_label": lbl,
        }])
        assert not t_cm.stop_reason

    # 3. Shifting compiler line numbers & ephemeral localhost ports must STILL stall and stop on revision 4.
    t_loc = TurnEvidenceTracker(str(tmp_path), "fix app.c")
    for i in range(4):
        edit(t_loc, "app.c", i)
        record(t_loc, "terminal", {"command": "gcc app.c"}, exit_code=1,
               output=f"app.c:{10 + i}:5: error: expected ';' before 'return'\n")
        assert bool(t_loc.stop_reason) == (i == 3)

    t_port = TurnEvidenceTracker(str(tmp_path), "fix client.py")
    for i in range(4):
        edit(t_port, "client.py", i)
        record(t_port, "terminal", {"command": "python3 client.py"}, exit_code=1,
               output=f"ConnectionError: failed to reach http://127.0.0.1:{50000 + i}/health\n")
        assert bool(t_port.stop_reason) == (i == 3)

    # 4. Pytest order permutations stall, while changing the 4th failing test resets stalls.
    t_pt = TurnEvidenceTracker(str(tmp_path), "fix tests")
    perms = [
        ["FAILED tests/t.py::test_a", "FAILED tests/t.py::test_b", "FAILED tests/t.py::test_c"],
        ["FAILED tests/t.py::test_c", "FAILED tests/t.py::test_a", "FAILED tests/t.py::test_b"],
        ["FAILED tests/t.py::test_b", "FAILED tests/t.py::test_c", "FAILED tests/t.py::test_a"],
        ["FAILED tests/t.py::test_a", "FAILED tests/t.py::test_c", "FAILED tests/t.py::test_b"],
    ]
    for i, lines in enumerate(perms):
        edit(t_pt, "app.py", i)
        record(t_pt, "terminal", {"command": "pytest -q"}, exit_code=1, output="\n".join(lines) + "\n3 failed\n")
        assert bool(t_pt.stop_reason) == (i == 3)

    t_pt4 = TurnEvidenceTracker(str(tmp_path), "fix 4 tests")
    for i in range(4):
        edit(t_pt4, "app.py", i)
        out = "\n".join([
            "FAILED tests/t.py::test_1", "FAILED tests/t.py::test_2",
            "FAILED tests/t.py::test_3", f"FAILED tests/t.py::test_extra_{i}", "4 failed",
        ])
        record(t_pt4, "terminal", {"command": "pytest -q"}, exit_code=1, output=out)
        assert not t_pt4.stop_reason

    # 5. Browser distinct errors are NOT capped at 8.
    t_br = TurnEvidenceTracker(str(tmp_path), "fix frontend")
    for i in range(11):
        edit(t_br, "index.html", i)
        inspect(t_br, 1, console_errors=[f"ReferenceError: v{i} is not defined"])
        assert not t_br.stop_reason

    # 6. Rerunning unchanged command without edit (transient error) must NOT reset accumulated stalls.
    t_rerun = TurnEvidenceTracker(str(tmp_path), "fix flaky.py")
    for i in range(3):
        edit(t_rerun, "flaky.py", i)
        record(t_rerun, "terminal", {"command": "python3 flaky.py"}, exit_code=1, output="ValueError: same\n")
    # Now stalled == 2; rerun WITHOUT edit getting a transient TimeoutError must keep stalled == 2.
    record(t_rerun, "terminal", {"command": "python3 flaky.py"}, exit_code=1, output="TimeoutError: transient\n")
    edit(t_rerun, "flaky.py", 99)
    record(t_rerun, "terminal", {"command": "python3 flaky.py"}, exit_code=1, output="ValueError: same\n")
    assert t_rerun.stop_reason

    # 7. Short hex opcodes stay distinct (not collapsed to <addr>).
    t_hex = TurnEvidenceTracker(str(tmp_path), "fix vm.py")
    for i in range(1, 5):
        edit(t_hex, "vm.py", i)
        record(t_hex, "terminal", {"command": "python3 vm.py"}, exit_code=1,
               output=f"ValueError: unsupported opcode 0x0{i}\n")
        assert not t_hex.stop_reason

    # 8. Bare Exception, TS error, MSVC error, and POSIX shell errors are recognized.
    t_diag = TurnEvidenceTracker(str(tmp_path), "fix build")
    diag_outputs = [
        "Exception: stage one broken\n",
        "src/app.ts(10,2): error TS1005: ';' expected.\n",
        "main.cpp(42): error C2065: 'foo': undeclared identifier\n",
        "/bin/sh: 1: cmake: not found\n",
        "/bin/sh: 1: ninja: not found\n",
    ]
    for i, out in enumerate(diag_outputs):
        edit(t_diag, "Makefile", i)
        record(t_diag, "terminal", {"command": "make build"}, exit_code=1, output=out)
        assert not t_diag.stop_reason


def test_stream_cannot_leak_claims_about_cancelled_turn(tmp_path):
    tokens = []

    def create(**kwargs):
        for part in ["Everything ", "works."]:
            delta = SimpleNamespace(content=part)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), client=client, on_token=tokens.append,
                          base_url="https://fake.local.test/v1",
                          enable_sessions=False, enable_memory=False, model="fake-local")
    try:
        agent.messages.extend([{"role": "user", "content": "Fix the site."},
                               {"role": "assistant", "content": "[Cancelled by user]"}])
        result = agent.run("thanks", max_iterations=1)
        assert "cancelled" in result["final_response"]
        assert "".join(tokens) == result["final_response"]
    finally:
        agent.close()


def test_local_identity_and_rejection(tmp_path):
    page = tmp_path / "demo page.html"
    page.write_text("sample")
    for name in (str(page), page.as_uri(), page.as_posix()):
        assert json.loads(read_file_tool(path=name, cwd=str(tmp_path), line_numbers=False))["content"] == "sample"
        assert _resolve_target(name, cwd=str(tmp_path))[:2] == ("demo%20page.html", tmp_path.resolve())
        if os.name == "nt":
            for verb in ("dir", "ls", "type", "cat"):
                result = json.loads(TerminalManager(tmp_path).run_command(verb + " " + name))
                assert result["exit_code"] == 0
                assert ("sample" if verb in ("cat", "type") else page.name) in result["output"]
    for name in ("file://remote/a", "file:////remote/a", "file:relative", "file:///%00"):
        with pytest.raises(ValueError):
            resolve_safe_path(name, tmp_path)


@pytest.mark.skipif(not find_chromium_binary(), reason="requires installed Chromium")
def test_browser_reports_original_exception_and_transformed_parent(tmp_path):
    page = tmp_path / "demo.html"
    page.write_text("""<html lang=en><head><meta name=viewport content="width=device-width, initial-scale=1"><title>Test</title></head>
<style>h1{position:absolute;width:1px;height:1px;clip:rect(0,0,0,0);overflow:hidden} #controls{position:fixed;bottom:0;left:0;transform:translateX(-50%)} button{width:128px;height:40px}</style>
<h1>A hidden heading</h1><div id="controls"><button>Test</button></div>
<script>let comets=[];let comets=[];</script>""")
    data = json.loads(web_inspect_tool(page.as_uri(), cwd=str(tmp_path), capture_screenshots=False))
    assert data["ok"] and not data["desktop"]["clipped_headings"]
    error = data["console_errors"][0]
    assert "SyntaxError" in error and "comets" in error and "demo.html:4:" in error
    assert "SyntaxError" in archive_summary(data)
    item = data["mobile"]["edge_cramped"][0]
    assert item["container"] == "#controls" and "-64" in item["css"]["transform"]


def call(name, **args):
    return {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def scripted(tmp_path, monkeypatch, steps):
    monkeypatch.setenv("DARKWING_AUTO_VERIFY", "0")
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), enable_sessions=False,
                          base_url="https://fake.local.test/v1", api_key="fake",
                          enable_memory=False, model="fake-local")
    seq = iter(steps)

    def model(**kwargs):
        item = next(seq)
        msg = {"role": "assistant", "content": item if isinstance(item, str) else ""}
        if not isinstance(item, str):
            msg["tool_calls"] = item
        return msg, {"prompt_tokens": 1, "completion_tokens": 1, "cached_tokens": 0}

    monkeypatch.setattr(agent, "_call_model", model)
    return agent


def test_agent_stops_before_next_write_in_same_batch(tmp_path, monkeypatch):
    steps = []
    for i in range(4):
        steps.append([call("write_file", path="demo.html", content=str(i))])
        calls = [call("web_inspect", target="demo.html")]
        if i == 3:
            calls.append(call("write_file", path="unwanted.txt", content="bad"))
        steps.append(calls)
        steps.append([call("read_file", path="demo.html")])
    agent = scripted(tmp_path, monkeypatch, steps)
    real = agent.registry.dispatch

    def dispatch(name, args):
        if name == "web_inspect":
            return json.dumps({"ok": True, "issue_count": 1, "issues": ["mobile_edge_cramp"]})
        return real(name, args)

    monkeypatch.setattr(agent.registry, "dispatch", dispatch)
    try:
        result = agent.run("Fix mobile controls", max_iterations=15)
        assert result["progress_stop"] == result["final_response"]
        assert "demo.html" in result["progress_stop"]
        assert not (tmp_path / "unwanted.txt").exists()
        assert (tmp_path / "demo.html").read_text() == "3"
        assert result["messages"][-2]["tool_call_id"] == "write_file"
    finally:
        agent.close()


def test_agent_unverified_finish_and_cancelled_followup(tmp_path, monkeypatch):
    agent = scripted(tmp_path, monkeypatch, [
        [call("write_file", path="a.html", content="test")], "Everything works.", "Everything works.",
        [call("write_file", path="b.html", content="test")], "Everything works. No clipping.",
    ])
    try:
        result = agent.run("Edit a.html", max_iterations=4)
        assert result["prefinish_gate_triggered"]
        assert "Verification pending" in result["final_response"]
        assert result["messages"][-1]["content"] == result["final_response"]
        agent.on_tool_result = lambda *_: agent.cancel()
        result = agent.run("Edit b.html", max_iterations=4)
        assert result["cancelled"]
        agent.on_tool_result = None
        result = agent.run("its good thanks", max_iterations=1)
        assert "cancelled" in result["final_response"] and "Everything works" not in result["final_response"]
    finally:
        agent.close()
