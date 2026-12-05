from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from darkwing.core.agent import DarkwingAgent
from darkwing.core.sessions import SessionConflictError, SessionStore


def test_crashed_first_turn_is_discoverable_and_recovers_once(tmp_path):
    db = tmp_path / "sessions.sqlite3"
    store = SessionStore(db)
    store.seed_checklist("different-session", [{"id":"1","task":"private","status":"pending"}])
    fixture = """
from darkwing.core.sessions import SessionStore
import os, sys
SessionStore(sys.argv[1]).checkpoint_intent('first', '[local-only] post ticket 34', 'code_mode',
                                            model='huihui', cwd=sys.argv[2])
os._exit(73)
"""
    code = subprocess.run([sys.executable, "-c", fixture, str(db), str(tmp_path)],
                          cwd=Path(__file__).resolve().parents[1], timeout=10).returncode
    assert code == 73
    assert store.list_sessions()[0]["session_id"] == "first"
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(store.recover_interrupted, ["first", "first"]))
    messages, revision = store.load_messages_with_revision("first")
    assert revision == 1
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "[local-only] post ticket 34"
    assert "without a saved outcome" in messages[1]["content"]
    assert "saved checklist" not in messages[1]["content"]


def test_first_turn_checklist_survives_process_death(tmp_path, monkeypatch):
    monkeypatch.setenv("DARKWING_EXPERIMENTAL_TOOL_RECOVERY", "1")
    worker = """
import json, os, sys
from darkwing.core.agent import DarkwingAgent
a = DarkwingAgent(home=sys.argv[1], cwd=sys.argv[2], session_id="plan", enable_memory=False)
args = {"name":"todo","arguments":{"action":"write","items":[{"id":"a","task":"inspect build"}]}}
call = {"id":"plan-1","type":"function","function":{"name":"tool_call","arguments":json.dumps(args)}}
a._call_model = lambda **_: ({"role":"assistant","content":"","tool_calls":[call]},
                              {"prompt_tokens":10,"completion_tokens":5,"cached_tokens":0})
a.on_tool_result = lambda name, receipt: os._exit(73)
raise RuntimeError(str(a.run("Record the build plan.", max_iterations=1)))
"""
    home = tmp_path / "home"
    proc = subprocess.run([sys.executable, "-c", worker, str(home), str(tmp_path)],
                          cwd=Path(__file__).resolve().parents[1], timeout=20, capture_output=True)
    assert proc.returncode == 73, proc.stderr
    agent = DarkwingAgent(home=home, cwd=str(tmp_path), enable_memory=False)
    try:
        assert agent.load_session("plan")
        assert agent.messages[0]["content"] == "Record the build plan."
        assert "todo(action='read')" in agent.messages[1]["content"]
        assert json.loads(agent.registry.dispatch("todo", {"action":"read"}))["items"] == [
            {"id":"a","task":"inspect build","status":"pending"}
        ]
    finally:
        agent.close()


def test_checkpoint_lives_until_its_own_transcript_commits(tmp_path):
    db = tmp_path / "sessions.sqlite3"
    store = SessionStore(db)
    def pending_ids():
        with sqlite3.connect(db) as conn:
            return {row[0] for row in conn.execute("SELECT turn_id FROM pending_turns")}

    sid = "shared"
    a = store.checkpoint_intent(sid, "client A", "terminal", model="test", cwd=str(tmp_path))
    b = store.checkpoint_intent(sid, "client B", "code_mode", model="test", cwd=str(tmp_path))
    store.recover_interrupted(sid)
    assert store.load_messages(sid) == []
    assert pending_ids() == {a, b}
    first = [{"role": "user", "content": "client A"}]
    store.save_messages(sid, first, pending_turn_id=a)
    assert pending_ids() == {b}
    with pytest.raises(SessionConflictError):
        store.save_messages(sid, [{"role": "user", "content": "unmergeable"}],
                            expected_revision=0, pending_turn_id=b)
    assert pending_ids() == {b}
    store.save_messages(sid, first + [{"role": "user", "content": "client B"}], pending_turn_id=b)
    assert pending_ids() == set()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("name,args", [("terminal", {"command": "python --version"}),
                                       ("code_mode", {"code": "print(42)"})])
def test_live_dispatch_checkpoint_is_opt_in(tmp_path, monkeypatch, enabled, name, args):
    monkeypatch.setenv("DARKWING_EXPERIMENTAL_TOOL_RECOVERY", "1" if enabled else "0")
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), enable_memory=False)
    seen = []
    def observe(tool, _args):
        with sqlite3.connect(agent.session_store.db_path) as conn:
            seen.extend(conn.execute("SELECT first_tool,prompt FROM pending_turns").fetchall())

    usage = {"prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 0}
    call = {"id": "one", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    replies = iter([{"role": "assistant", "content": "", "tool_calls": [call]},
                    {"role": "assistant", "content": "done"}])
    monkeypatch.setattr(agent, "_call_model", lambda **_: (next(replies), usage))
    agent.on_tool_call = observe
    try:
        result = agent.run("Read the requested value")
        assert result["tools_used"] == [name]
        assert seen == ([(name, "Read the requested value")] if enabled else [])
        with sqlite3.connect(agent.session_store.db_path) as conn:
            assert conn.execute("SELECT count(*) FROM pending_turns").fetchone()[0] == 0
    finally:
        agent.close()


@pytest.mark.parametrize("progress", ["", "Inspecting the current workspace."])
def test_iteration_limit_only_reports_current_turn_text(tmp_path, monkeypatch, progress):
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), enable_memory=False)
    agent.messages = [{"role": "user", "content": "Earlier task"},
                      {"role": "assistant", "content": "Earlier private receipt."}]
    call = {"id": "one", "type": "function", "function": {"name": "code_mode", "arguments": '{"code":"print(42)"}'}}
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 0}
    monkeypatch.setattr(agent, "_call_model", lambda **_: ({"role": "assistant", "content": progress, "tool_calls": [call]}, usage))
    try:
        result = agent.run("Check the workspace", max_iterations=1)
        assert result["max_iterations_reached"]
        note = "[Stopped after reaching max_iterations=1. Send another message to continue or adjust strategy.]"
        assert result["final_response"] == (progress + "\n\n" + note if progress else note)
    finally:
        agent.close()
