"""The endurance grader must see only real tool results from the retrieval turn."""

import json

from benchmarks.endurance_1h import _capture_retrieval_evidence, _grade_retrieval_receipts
from darkwing.core.agent import DarkwingAgent


def test_turn_scoped_evidence_survives_chat_replacement(tmp_path, monkeypatch):
    monkeypatch.setenv("DARKWING_LIVE_HUD", "1")
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), enable_memory=False)
    store = agent.archive_store
    secret = "fixture-value"
    digest = store.put("terminal", f"line {secret}")
    registry = agent.registry
    request = {"name": "read_archive", "arguments": {"mode": "search", "digest": digest, "query": secret}}
    def grade(records):
        return _grade_retrieval_receipts(records, secret, ["tool_call"], archive_store=store)

    replies = iter([{"role": "assistant", "content": "", "tool_calls": [
        {"id": "lookup", "type": "function", "function": {"name": "tool_call", "arguments": json.dumps(request)}}]},
        {"role": "assistant", "content": secret}])
    monkeypatch.setattr(agent, "_call_model", lambda **_: (next(replies), {
        "prompt_tokens": 100, "completion_tokens": 6, "cached_tokens": 0}))

    def replace_after_tool(tools, stats, messages):
        if messages[-1]["role"] == "tool":
            assert "[hud:" in messages[-1]["content"]
            messages[:] = [{"role": "user", "content": "[Compacted session context]"}]

    monkeypatch.setattr(agent, "_apply_context_hygiene", replace_after_tool)
    with _capture_retrieval_evidence(registry) as records:
        result = agent.run("Retrieve the value")
    assert not result.get("error") and result["final_response"] == secret
    assert all(m["role"] != "tool" for m in agent.messages)
    assert [entry[0] for entry in records] == ["read_archive"]
    assert grade(records) == (True, True)
    with _capture_retrieval_evidence(registry) as next_turn:
        assert grade(next_turn) == (True, False)
        registry.dispatch("tool_call", {"name": "read_archive", "arguments": {"digest": "bad"}})
        assert grade(next_turn) == (True, False)
        registry.dispatch("tool_call", {"name": "read_file", "arguments": {"path": "missing"}})
        assert grade(next_turn) == (False, False)
    assert len(records) == 1
    agent.close()
