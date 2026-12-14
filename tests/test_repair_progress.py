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


def test_parse_verification_measurement_and_false_positive_guardrails():
    from darkwing.core.verifier import parse_verification_measurement

    # Complete expected-vs-actual comparison records (e.g. exit-0 custom verifier)
    comp = parse_verification_measurement(
        "N=1 exp=1 got=0 FAIL\nN=3 exp=1 got=0 FAIL\nN=208 exp=377 got=0 FAIL\n"
    )
    assert comp is not None and comp["kind"] == "comparison" and comp["failed"] == 3 and comp["total"] == 3

    # Must ignore bare FAIL, build percentages, progress bars, and quoted/commented examples
    assert parse_verification_measurement("FAIL\n") is None
    assert parse_verification_measurement("[ 42%] Building CXX object foo.cpp.o\n[100%] Built target app\n") is None
    assert parse_verification_measurement("# N=1 exp=1 got=0 FAIL\n> expected=5 got=2 FAIL\n") is None

    # Explicit labeled quality metrics & pass ratios
    m_sim = parse_verification_measurement("Solution similarity is 49.93%\n")
    assert m_sim is not None and m_sim["kind"] == "metric" and m_sim["value"] == 49.93
    m_ratio = parse_verification_measurement("Evaluation summary: 4/10 cases passed\n")
    assert m_ratio is not None and m_ratio["kind"] == "ratio" and m_ratio["passed"] == 4 and m_ratio["failed"] == 6


def test_strategy_checkpoint_stagnation_lifecycle_and_healthy_control(tmp_path):
    # 1. Exit-0 comparison failures across renamed debug scripts emit advisory on stall #2 and #4, NEVER hard-stop
    t = TurnEvidenceTracker(str(tmp_path), "build circuit")
    notes = []
    for i in range(6):
        edit(t, "gen.py", i)
        cmd = f"python3 dbg{i}.py"
        # Distinct debug trace & wrong outputs each revision (evades near-duplicate text guard, still 3/3 failing)
        fail_out = (
            f"cycle_trace_rev={i} ring=10{i}01 sel={i % 2}\n"
            f"N=1 exp=1 got={10 + i} FAIL\n"
            f"N=4 exp=1 got={20 + i} FAIL\n"
            f"N=208 exp=377 got={30 + i} FAIL\n"
        )
        loop_note = record(t, "terminal", {"command": cmd}, exit_code=0, output=fail_out)
        assert loop_note is None  # never counts as loop_guard
        assert not t.stop_reason  # never hard-stops
        notes.append(t.strategy_note)
    assert not notes[0] and not notes[1]
    assert "[strategy_checkpoint:" in notes[2] and "2 code revisions" in notes[2]
    assert not notes[3]
    assert "[strategy_checkpoint:" in notes[4] and "4 code revisions" in notes[4]
    assert not notes[5]
    assert "Active evaluation plateau" in t.strategy_summary_line()

    # Improvement clears stagnation & summary line
    edit(t, "gen.py", 99)
    record(t, "terminal", {"command": "python3 dbg_next.py"}, exit_code=0,
           output="N=1 exp=1 got=1 PASS\nN=4 exp=1 got=1 PASS\nN=208 exp=377 got=0 FAIL\n")
    assert not t.strategy_note and not t.strategy_summary_line()

    # 2. Falling failure counts (20 -> 12 -> 4 -> 1) never trigger advisory
    t_imp = TurnEvidenceTracker(str(tmp_path), "fix suite")
    for i, nfail in enumerate((20, 12, 4, 1)):
        edit(t_imp, "app.py", i)
        record(t_imp, "terminal", {"command": "pytest -q"}, exit_code=1, output=f"{nfail} failed\n")
        assert not t_imp.strategy_note

    # 3. Healthy long compilation (79 calls, progress percentages, no failed evaluations) emits ZERO advisories
    t_ok = TurnEvidenceTracker(str(tmp_path), "compile project")
    for i in range(25):
        edit(t_ok, "src/mod.c", i)
        record(t_ok, "terminal", {"command": "make -j4"}, exit_code=0,
               output=f"[{min(100, (i + 1) * 4)}%] Building C object mod.o\n")
        assert not t_ok.strategy_note and not t_ok.stop_reason

    # 4. Same-revision reruns without edits never trigger strategy checkpoint
    t_same = TurnEvidenceTracker(str(tmp_path), "check metric")
    edit(t_same, "model.py", 0)
    for _ in range(6):
        record(t_same, "terminal", {"command": "python3 eval.py"}, exit_code=0, output="accuracy: 50.0%\n")
        assert not t_same.strategy_note


def test_agent_delivers_strategy_checkpoint_outside_loop_guard(tmp_path, monkeypatch):
    steps = []
    for i in range(4):
        steps.append([call("write_file", path="gen.py", content=f"x={i}")])
        steps.append([call("terminal", command=f"python3 check_{i}.py")])
    steps.append("Pivoting architecture.")
    agent = scripted(tmp_path, monkeypatch, steps)
    real = agent.registry.dispatch
    run_idx = {"n": 0}

    def dispatch(name, args):
        if name == "terminal":
            k = run_idx["n"]
            run_idx["n"] += 1
            out = f"debug_trace_variant_{k} state=0x{k:02x}\nN=1 exp=1 got={k + 2} FAIL\nN=208 exp=377 got={k + 5} FAIL\n"
            return json.dumps({"exit_code": 0, "output": out})
        return real(name, args)

    monkeypatch.setattr(agent.registry, "dispatch", dispatch)
    try:
        res = agent.run("Solve circuit", max_iterations=12)
        assert res["strategy_checkpoints_emitted"] == 1
        assert res["loop_guards_triggered"] == 0
        assert not res.get("progress_stop")
        tool_texts = [str(m.get("content", "")) for m in res["messages"] if m.get("role") == "tool"]
        assert any("[strategy_checkpoint:" in txt for txt in tool_texts)
    finally:
        agent.close()


def test_strategy_checkpoint_astra_hardening_all_13_cases(tmp_path):
    from darkwing.core.micro_compact import build_working_state_brief
    from darkwing.core.verifier import parse_verification_measurement

    # 1. Exit-0 comparison failure & partial ratio must NOT grant verification credit
    t1 = TurnEvidenceTracker(str(tmp_path), "fix solver")
    edit(t1, "solver.py", 0)
    record(t1, "terminal", {"command": "python3 dbg.py"}, exit_code=0, output="N=1 exp=1 got=0 FAIL\n")
    assert not t1.verified_after_last_edit and not t1.behavioral_verified_after_last_edit
    assert check_pre_finish_gate(t1) is not None

    t1b = TurnEvidenceTracker(str(tmp_path), "fix solver2")
    edit(t1b, "solver.py", 0)
    record(t1b, "terminal", {"command": "python3 eval.py"}, exit_code=0, output="4/10 cases passed\n")
    assert not t1b.verified_after_last_edit

    # 2. Improving exit-1 evaluations (1/10 -> 4/10 passed) must NEVER hard-stop
    t2 = TurnEvidenceTracker(str(tmp_path), "improve eval")
    for i in range(1, 5):
        edit(t2, "app.py", i)
        record(t2, "terminal", {"command": "python3 eval.py"}, exit_code=1, output=f"{i}/10 cases passed\n")
        assert not t2.stop_reason

    # 4 & 11. Pathological whitespace/huge digits don't stall or crash; .5 vs 5 & quoted multiword stay unequal
    import time
    t0 = time.monotonic()
    assert parse_verification_measurement("expected" + (" " * 4000) + "1\n") is None
    assert (time.monotonic() - t0) < 0.25
    assert parse_verification_measurement("1/" + ("9" * 5000) + " cases passed\n") is None
    m_dec = parse_verification_measurement("case1 exp=.5 got=5 FAIL\ncase2 exp=\"foo bar\" got=\"foo baz\" FAIL\n")
    assert m_dec is not None and m_dec["failed"] == 2
    assert parse_verification_measurement("case1 exp=1 got=1 PASS\ncase2 exp=2 got=2 FAIL\n") is None

    # 5. Unrelated datasets reporting 4/10 cases passed do NOT collide; verdict-first keys stay distinct
    t5 = TurnEvidenceTracker(str(tmp_path), "multi dataset")
    for i, ds in enumerate(("ds_a", "ds_b", "ds_c", "ds_d")):
        edit(t5, "model.py", i)
        record(t5, "terminal", {"command": f"python3 eval.py --data {ds}"}, exit_code=0, output="4/10 cases passed\n")
        assert not t5.strategy_note
    m_va = parse_verification_measurement("FAIL case_A exp=1 got=0\nFAIL case_B exp=2 got=0\n")
    m_vb = parse_verification_measurement("FAIL case_X exp=1 got=0\nFAIL case_Y exp=2 got=0\n")
    assert m_va and m_vb and m_va["population"] != m_vb["population"]

    # 6. Source search commands (rg) & grep-prefixed lines never trigger strategy checkpoints
    assert parse_verification_measurement("src/demo.py:12: # accuracy: 91%\n") is None
    t6 = TurnEvidenceTracker(str(tmp_path), "search code")
    for i in range(4):
        edit(t6, "app.py", i)
        record(t6, "terminal", {"command": "rg -n accuracy src/"}, exit_code=0, output="accuracy: 91%\n")
        assert not t6.strategy_note

    # 7. Non-code edits (README.md) do NOT advance code revisions for strategy checkpoints
    t7 = TurnEvidenceTracker(str(tmp_path), "update docs")
    for i in range(4):
        edit(t7, "README.md", i)
        record(t7, "terminal", {"command": "python3 eval.py"}, exit_code=0, output="accuracy: 50.0%\n")
        assert not t7.strategy_note

    # 8. Unrelated metric does NOT erase active plateau summary
    t8 = TurnEvidenceTracker(str(tmp_path), "two metrics")
    for i in range(4):
        edit(t8, "model.py", i)
        record(t8, "terminal", {"command": "python3 eval_acc.py"}, exit_code=0,
               output=f"run={i}\naccuracy: 50.0%\n")
    assert "accuracy=50.0%" in t8.strategy_summary_line()
    record(t8, "terminal", {"command": "python3 eval_sim.py"}, exit_code=0, output="similarity: 60.0%\n")
    assert "accuracy=50.0%" in t8.strategy_summary_line()

    # 9. Compaction brief with mmu_snapshot="" keeps Goal & Edited files alongside strategy_context
    msgs = [
        {"role": "user", "content": "Fix the solver"},
        {"role": "assistant", "content": "", "tool_calls": [call("write_file", path="solver.py", content="x=1")]},
        {"role": "tool", "tool_call_id": "write_file", "name": "write_file",
         "content": json.dumps({"success": True, "path": "solver.py"})},
    ]
    brief = build_working_state_brief(msgs, mmu_snapshot="", strategy_context="Active evaluation plateau (3/3 fail)")
    assert "- Goal: Fix the solver" in brief
    assert "- Edited files: solver.py" in brief
    assert "- Strategy status: Active evaluation plateau" in brief

    # 10. Resolved code_mode batch clears pending strategy_note from earlier command in the same batch
    t10 = TurnEvidenceTracker(str(tmp_path), "batch resolve")
    for i in range(3):
        edit(t10, "model.py", i)
        record(t10, "terminal", {"command": "python3 eval.py"}, exit_code=0, output=f"r={i}\naccuracy: 50.0%\n")
    edit(t10, "model.py", 99)
    record(t10, "code_mode", {}, ok=True, commands_run=[
        {"command": "python3 eval.py", "exit_code": 0, "tail": "accuracy: 50.0%",
         "verification_measurement": {"kind": "metric", "metric": "accuracy", "value": 50.0, "population": "", "reliable_population": False}},
        {"command": "python3 eval.py", "exit_code": 0, "tail": "accuracy: 100.0%",
         "verification_measurement": {"kind": "metric", "metric": "accuracy", "value": 100.0, "population": "", "reliable_population": False}},
    ])
    assert not t10.strategy_note and not t10.strategy_summary_line()

    # 12. Failed custom evaluator (exit code 1) emits strategy checkpoint at stall #2 BEFORE hard-stop at #3
    t12 = TurnEvidenceTracker(str(tmp_path), "custom eval")
    t12_notes = []
    for i in range(3):
        edit(t12, "app.py", i)
        record(t12, "terminal", {"command": "./run_check"}, exit_code=1, output=f"iter={i}\n4/10 cases passed\n")
        t12_notes.append(t12.strategy_note)
    assert not t12_notes[0] and not t12_notes[1]
    assert "[strategy_checkpoint:" in t12_notes[2] and "2 code revisions" in t12_notes[2]
    # Clean exit-0 pass without metrics clears the plateau summary
    edit(t12, "app.py", 99)
    record(t12, "terminal", {"command": "./run_check"}, exit_code=0, output="ALL TESTS PASSED!\n")
    assert not t12.strategy_summary_line()


def test_strategy_checkpoint_challenge_audit_regressions(tmp_path):
    from darkwing.core.micro_compact import build_working_state_brief
    from darkwing.core.verifier import is_inspection_command, parse_verification_measurement

    # A. Renamed debug scripts never poison _failed_checks; dbg_final.py cleanly verifies
    t = TurnEvidenceTracker(str(tmp_path), "fix circuit")
    edit(t, "gen.py", 0)
    record(t, "terminal", {"command": "python3 dbg0.py"}, exit_code=0, output="N=1 exp=1 got=0 FAIL\n")
    assert not t.verified_after_last_edit
    assert not t._failed_checks
    edit(t, "gen.py", 1)
    record(t, "terminal", {"command": "python3 dbg_final.py"}, exit_code=0, output="N=1 exp=1 got=1 PASS\n")
    assert t.verified_after_last_edit
    assert check_pre_finish_gate(t) is None

    # B. Passing pytest -s with fixture strings and "0/10 matched" and historical lines stay verified
    t_suite = TurnEvidenceTracker(str(tmp_path), "run pytest")
    edit(t_suite, "app.py", 0)
    record(
        t_suite,
        "terminal",
        {"command": "pytest -s tests/test_parser.py"},
        exit_code=0,
        output="fixture: N=1 exp=1 got=0 FAIL\n4/10 cases passed\n1 passed in 0.04s\n",
    )
    assert t_suite.verified_after_last_edit
    assert parse_verification_measurement("0/10 matched\n") is None
    assert parse_verification_measurement("Previous run: 4/10 cases passed\n10 passed\n") is None
    m_mix = parse_verification_measurement("N=1 exp=1 got=1 PASS\n4/10 cases passed\n")
    assert m_mix is not None and m_mix["kind"] == "ratio" and m_mix["failed"] == 6

    # C. Intermediate SyntaxError crash never overwrites counted failure best score -> improving run never hard-stops
    t_syn = TurnEvidenceTracker(str(tmp_path), "fix solver")
    for idx, (out,) in enumerate([
        ("1/10 cases passed\n",),
        ("SyntaxError: invalid syntax\n",),
        ("3/10 cases passed\n",),
        ("5/10 cases passed\n",),
        ("8/10 cases passed\n",),
    ]):
        edit(t_syn, "solver.py", idx)
        record(t_syn, "terminal", {"command": "python3 eval.py"}, exit_code=1, output=out)
        assert not t_syn.stop_reason

    # D. Growing denominators (1/3 -> 2/4 -> 4/6 -> 7/8) and rising metrics (40% -> 43% -> 46% -> 49%) never hard-stop
    t_den = TurnEvidenceTracker(str(tmp_path), "expand cases")
    for idx, txt in enumerate(("1/3 cases passed\n", "2/4 cases passed\n", "4/6 cases passed\n", "7/8 cases passed\n")):
        edit(t_den, "solver.py", idx)
        record(t_den, "terminal", {"command": "python3 eval.py"}, exit_code=1, output=txt)
        assert not t_den.stop_reason
    t_met = TurnEvidenceTracker(str(tmp_path), "improve accuracy")
    for idx, acc in enumerate((40.0, 43.0, 46.0, 49.0)):
        edit(t_met, "model.py", idx)
        record(t_met, "terminal", {"command": "python3 eval.py"}, exit_code=1, output=f"accuracy: {acc}%\n")
        assert not t_met.stop_reason

    # E. Real source files starting with 'v' (verifier.py, validator.py) advance _code_revision; tests/helper.py does not
    t_rev = TurnEvidenceTracker(str(tmp_path), "edit verifier")
    edit(t_rev, "darkwing/core/verifier.py", 0)
    assert t_rev._code_revision == 1
    edit(t_rev, "validator.py", 0)
    assert t_rev._code_revision == 2
    edit(t_rev, "tests/helper.py", 0)
    assert t_rev._code_revision == 2
    edit(t_rev, "v2_probe.py", 0)
    assert t_rev._code_revision == 2

    # F. Piped evaluators (`python3 eval.py | tail -n 30`) and mixed chains (`ls && python eval.py`) are NOT inspection
    assert not is_inspection_command("python3 eval.py | tail -n 30")
    assert not is_inspection_command("cd /app && python3 eval.py | head -n 50")
    assert not is_inspection_command("ls && python eval.py")
    assert is_inspection_command("cd /app && rg -n accuracy src/")
    assert is_inspection_command("cat report.txt | head -n 20")

    # F2. Compound inspection + failing evaluator must NOT grant verification credit
    t_ls = TurnEvidenceTracker(str(tmp_path), "run eval after ls")
    edit(t_ls, "solver.py", 0)
    record(t_ls, "terminal", {"command": "ls && python eval.py"}, exit_code=0, output="4/10 cases passed\n")
    assert not t_ls.verified_after_last_edit
    assert check_pre_finish_gate(t_ls) is not None

    # F3. Non-suite commands mentioning 'pytest' as an arg or chained with another script get NO suite exemption
    for bad_cmd in ("python eval.py --mode pytest", "pytest && python eval.py"):
        t_ns = TurnEvidenceTracker(str(tmp_path), "non-suite eval")
        edit(t_ns, "solver.py", 0)
        record(t_ns, "terminal", {"command": bad_cmd}, exit_code=0, output="4/10 cases passed\n")
        assert not t_ns.verified_after_last_edit
        assert not t_ns.test_suite_verified_after_last_edit

    # F4. Inline pre-comparison verdict (`case_A FAIL exp=1 got=0`) & indented historical lines
    m_mid = parse_verification_measurement("case_A FAIL exp=1 got=0\n")
    assert m_mid is not None and m_mid["kind"] == "comparison" and m_mid["failed"] == 1
    assert parse_verification_measurement("  Previous run: 4/10 cases passed\n10 passed\n") is None

    # F5. Mixed scoring units (`9 failed, 1 passed` + `1/10` -> `2/10` -> `3/10` -> `4/10`) never false-hard-stop
    t_mix = TurnEvidenceTracker(str(tmp_path), "mixed units")
    for idx, out in enumerate([
        "9 failed, 1 passed\n1/10 cases passed\n",
        "2/10 cases passed\n",
        "3/10 cases passed\n",
        "4/10 cases passed\n",
    ]):
        edit(t_mix, "solver.py", idx)
        record(t_mix, "terminal", {"command": "python3 eval.py"}, exit_code=1, output=out)
        assert not t_mix.stop_reason

    # F6. Unit switch from raw count (`9 failed`) to improving ratio (`2/10` -> `3/10` -> `4/10`) never false-hard-stops
    t_sw = TurnEvidenceTracker(str(tmp_path), "unit switch")
    for idx, out in enumerate([
        "9 failed\n",
        "2/10 cases passed\n",
        "3/10 cases passed\n",
        "4/10 cases passed\n",
    ]):
        edit(t_sw, "solver.py", idx)
        record(t_sw, "terminal", {"command": "python3 eval.py"}, exit_code=1, output=out)
        assert not t_sw.stop_reason

    # G. Compaction brief with strategy_context obeys max_chars when mmu_snapshot=""
    msgs = [
        {"role": "user", "content": "Fix solver " + ("x" * 600)},
        {"role": "assistant", "content": "", "tool_calls": [call("write_file", path="solver.py", content="x=1")]},
        {"role": "tool", "tool_call_id": "write_file", "name": "write_file",
         "content": json.dumps({"success": True, "path": "solver.py"})},
    ]
    bounded = build_working_state_brief(
        msgs, max_chars=240, mmu_snapshot="", strategy_context="Active evaluation plateau (3/3 fail)"
    )
    assert len(bounded) <= 240
    assert "- Strategy status: Active evaluation plateau" in bounded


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
