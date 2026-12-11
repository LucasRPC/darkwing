import json
from unittest.mock import Mock

import pytest

from darkwing.core.agent import DarkwingAgent
from darkwing.core.compactor import compact_conversation
from darkwing.core.micro_compact import mask_aged_observations
from darkwing.core.sessions import extract_session_digest


def history(*events):
    msgs = [{"role": "user", "content": "Fix rates.py rounding tax_cents"}]
    for i, (name, args, result) in enumerate(events):
        fn = {"name": name, "arguments": json.dumps(args)}
        msgs.append({"role": "assistant", "tool_calls": [{"id": str(i), "function": fn}]})
        msgs.append({"role": "tool", "tool_call_id": str(i), "name": name,
                     "content": json.dumps(result) + "\n[hud: 8%]"})
    return msgs + [{"role": "assistant", "content": "I think it works."},
                   {"role": "user", "content": "Review tax_cents in rates.py"}]


EDIT = ("patch", {"path": "rates.py"}, {"success": True})
FAIL = ("terminal", {"command": "pytest -q"}, {"exit_code": 1, "output": "bad rounding"})
PASS = ("terminal", {"command": "pytest -q"}, {"exit_code": 0})
READ = ("read_file", {"path": "rates.py"}, {"content": "# other\n" * 160 + "def tax_cents(): return 729"})


@pytest.mark.parametrize("events,expected", [
    ([EDIT, PASS], "Passed"),
    ([PASS, EDIT], "Stale"),
    ([EDIT], "Unverified"),
    ([EDIT, FAIL], "Failed"),
    ([EDIT, ("terminal", {"command": "pytest -q"}, {"exit_code": 0, "reported_test_failure": True})], "Failed"),
    ([EDIT, ("terminal", {"command": "echo ok"}, {"exit_code": 0})], "Unverified"),
])
def test_claims_and_observations_have_distinct_status(events, expected):
    summary, files = extract_session_digest(history(*events))
    assert files == "rates.py"
    assert expected in summary and "Assistant report" in summary


def test_no_phantom_files_in_search():
    summary, files = extract_session_digest(history(
        ("patch", {"path": "ghost.py"}, {"error": "missing"}),
        ("tool_call", {"name": "code_mode", "arguments": {}},
         {"ok": False, "error": "late failure", "files_modified": ["real.py"]}),
    ))
    assert files == "real.py" and "ghost.py" not in summary


@pytest.mark.parametrize("events,learn", [
    ([FAIL, EDIT, PASS], True),
    ([FAIL, EDIT, ("terminal", {"command": "pytest -q other"}, {"exit_code": 0})], False),
    ([FAIL, PASS], False),
    ([FAIL, EDIT, PASS, FAIL], False),
    ([FAIL, EDIT, PASS, EDIT], False),
    ([FAIL, ("patch", {"path": "rates.py"}, {"error": "miss"}), PASS], False),
    ([FAIL, ("patch", {"path": "rates.py"}, {"success": True,
                                              "verification": {"command": "pytest -q", "exit_code": 0}})], True),
])
def test_recovery_requires_same_check_and_intervening_edit(events, learn):
    msgs = history(*events)
    summary, _ = extract_session_digest(msgs)
    compact = compact_conversation(msgs, protect_tail=2, mmu_snapshot="Memory")
    assert compact.compacted and compact.api_calls == 0
    for text in [summary, compact.messages[0]["content"]]:
        assert ("Recovery" in text) is learn
        if learn:
            assert all(word in text for word in ["bad rounding", "rates.py", "pytest -q"])


@pytest.mark.parametrize("later,goal,restore", [
    ([], "Review tax_cents in rates.py", True),
    ([EDIT], "Review tax_cents in rates.py", False),
    ([], "Review docs.md", False),
    ([], "Review rates.py.old", False),
    ([("patch", {"path": "rates.py"}, {"error": "no match"})], "Review tax_cents in rates.py", True),
])
def test_resume_retrieves_one_relevant_archived_excerpt(tmp_path, later, goal, restore):
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), client=Mock())
    try:
        sid = agent.settings.session_id
        masked = mask_aged_observations(history(READ, *later), agent.archive_store, protect_tail=2)
        assert masked.compacted_count == 1
        agent.session_store.save_messages(sid, masked.messages, title="Billing", cwd=str(tmp_path))
        agent.reset_conversation()
        assert agent.load_session(sid)
        agent._call_model = Mock(return_value=({"role": "assistant", "content": "Done"}, {}))
        agent.run(goal, max_iterations=1)
        assert agent._call_model.call_count == 1
        messages = agent._call_model.call_args.kwargs["full_messages"]
        assert ("return 729" in str(messages)) is restore
        assert "return 729" not in str(agent.messages[-2:])
        if restore:
            assert "Historical" in str(messages)
        agent.reset_conversation()
        agent.run(goal, max_iterations=1)
        assert "return 729" not in str(agent._call_model.call_args.kwargs["full_messages"])
    finally:
        agent.close()
