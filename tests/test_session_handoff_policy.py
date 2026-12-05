"""Exercise session switches through SQLite and the provider's actual request boundary."""
import json
from types import SimpleNamespace

import pytest

from darkwing.core.agent import DarkwingAgent


@pytest.fixture
def rig(tmp_path, monkeypatch):
    calls = []

    def client(**_):
        def create(**kw):
            calls.append((kw["model"], json.dumps(kw["messages"])))
            message = SimpleNamespace(content="PASS", tool_calls=None, reasoning_content=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr("darkwing.core.agent.OpenAI", client)
    monkeypatch.setattr("darkwing.core.agent.is_loopback_listening", lambda *a, **k: True)
    monkeypatch.setattr("darkwing.core.agent.wait_for_slot_idle", lambda *a, **k: True)
    monkeypatch.setattr("darkwing.core.agent.detect_local_context_length", lambda *a, **k: 131072)
    monkeypatch.setenv("DARKWING_EXACT_LOCAL_ADMISSION", "0")
    monkeypatch.setenv("DARKWING_HYBRID_ROUTER", "0")
    monkeypatch.setenv("DARKWING_EPOCH_ARCHIVE", "1")
    agents = []

    def open_agent(model="huihui"):
        a = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), model=model,
                          base_url="http://127.0.0.1:19732/v1", enable_memory=False)
        agents.append(a)
        return a

    yield open_agent, calls
    for agent in agents:
        agent.close()


def chat(agent, msg):
    result = agent.run(msg, max_iterations=2)
    assert not result.get("error"), result.get("error")
    return result


def test_checklist_guidance_follows_luna_backend_without_rewriting_history(rig):
    open_agent, calls = rig
    agent = open_agent()
    policy = "On multi-step tasks, track deliverables"
    question = f"Quote this text exactly: {policy}"
    for model in ("huihui", "gpt-6-luna", "huihui"):
        agent.switch_backend(model=model, base_url="http://127.0.0.1:19732/v1")
        chat(agent, question)
        actual_model, raw = calls[-1]
        messages = json.loads(raw)
        assert actual_model == model
        assert (policy in messages[0]["content"]) == (model == "huihui")
        assert ("For a self-contained change" in messages[0]["content"]) == (model == "gpt-6-luna")
        assert any(m["role"] == "user" and m["content"] == question for m in messages)
        assert policy in agent.system_prompt


@pytest.mark.parametrize("switch", ["new", "resume"])
def test_verify_cannot_reuse_evidence_from_another_session(rig, switch, tmp_path):
    open_agent, calls = rig
    agent = open_agent()
    chat(agent, "Public workspace")
    public_id = agent.settings.session_id
    agent.reset_conversation()
    chat(agent, "[local-only] Private workspace")
    chat(agent, "Inspect canary HANDOFF_819 in this workspace")
    private_id = agent.settings.session_id
    if switch == "new":
        agent.reset_conversation()
    else:
        assert agent.load_session(public_id)
    agent.switch_backend(model="gpt-6-luna", base_url="http://127.0.0.1:19732/v1")
    (tmp_path / "public.py").write_text("count = 1\n")
    requests = len(calls)
    agent.verify_last_turn(["public.py"])
    assert len(calls) == requests + 1
    assert "HANDOFF_819" not in calls[-1][1]

    reopened = open_agent("gpt-6-luna")
    assert reopened.load_session(private_id)
    requests = len(calls)
    assert reopened.run("Continue the review").get("error")
    assert len(calls) == requests
    reopened.reset_conversation()
    chat(reopened, "Public control")
    assert len(calls) == requests + 1 and "HANDOFF_819" not in calls[-1][1]


def test_resumed_registry_uses_session_network_policy(rig, monkeypatch):
    open_agent, _ = rig
    agent = open_agent()
    chat(agent, "[local-only] Check my notes")
    sid = agent.settings.session_id
    resumed = open_agent()
    assert resumed.load_session(sid)
    monkeypatch.setenv("DARKWING_WEB_FETCH", "1")
    checks = []

    def record(url):
        checks.append(url)
        return False, "test intercepted the URL before DNS"

    monkeypatch.setattr("darkwing.tools.web_fetch.validate_public_url", record)
    for stage in ["immediately after resume", "after an untagged follow-up"]:
        if stage.startswith("after"):
            chat(resumed, "Continue")
        reply = resumed.registry.dispatch("tool_call", {"name": "web_fetch", "arguments": {"url": "https://example.invalid/doc"}})
        assert "local-only" in reply and checks == [], stage
    resumed.reset_conversation()
    resumed.registry.dispatch("web_fetch", {"url": "https://example.invalid/doc"})
    assert checks == ["https://example.invalid/doc"]


def test_background_result_stays_with_owning_session(rig, tmp_path):
    open_agent, calls = rig
    agent = open_agent()
    chat(agent, "[local-only] Start build")
    sid = agent.settings.session_id
    # Release the real child after switching sessions so its watcher runs in the new session.
    script = tmp_path / "background.py"
    script.write_text("from pathlib import Path\nimport time\n"
                      "for i in range(400):\n"
                      "    if Path('resume-job').exists(): break\n"
                      "    time.sleep(.025)\n"
                      "print('BACKGROUND_819' * 400)\n")
    job = json.loads(agent.terminal_mgr.run_command("python background.py", background=True))["job_id"]
    agent.reset_conversation()
    public_archive = agent.archive_store
    agent.switch_backend(model="gpt-6-luna", base_url="http://127.0.0.1:19732/v1")
    (tmp_path / "resume-job").touch()
    assert json.loads(agent.terminal_mgr.manage_process("list"))["jobs"] == []
    assert "error" in json.loads(agent.terminal_mgr.manage_process("output", job))
    chat(agent, "Public control")
    assert all("BACKGROUND_819" not in wire for model, wire in calls if model == "gpt-6-luna")
    assert agent.load_session(sid)
    events = agent.terminal_mgr.wait_for_next_notification(timeout=8)
    assert len(events) == 1 and "BACKGROUND_819" in events[0]["output"]
    digest = events[0]["digest"]
    assert digest and "error" in public_archive.read_page(digest)
    assert "error" not in agent.archive_store.read_page(digest)
    assert agent.terminal_mgr.drain_notifications() == []
    assert json.loads(agent.terminal_mgr.manage_process("output", job))["done"]


def test_checklist_resume_legacy_and_concurrent_updates(rig):
    from concurrent.futures import ThreadPoolExecutor

    first, _ = rig
    a = first()
    sid = a.settings.session_id
    items = [{"id":str(i), "task":f"step {i}", "status":"pending"} for i in range(2)]
    # An older, wrapped tool call with a genuine receipt and a host footer.
    legacy = [
        {"role":"assistant", "tool_calls":[{"id":"plan", "type":"function", "function":{
            "name":"tool_call", "arguments":json.dumps({"name":"todo","arguments":{"action":"write"}})}}]},
        {"role":"tool", "name":"tool_call", "tool_call_id":"plan",
         "content":json.dumps({"total":2,"done":0,"items":items})+"\n[host footer]"},
        {"role":"assistant", "tool_calls":[{"id":"shell", "type":"function", "function":{
            "name":"terminal","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"shell","content":json.dumps({"total":0,"done":0,"items":[]})},
    ]
    a.session_store.save_messages(sid, legacy, cwd=a.cwd)
    b = first()
    assert a.load_session(sid) and b.load_session(sid)

    def tool(agent, action, changes=None):
        return json.loads(agent.registry.dispatch("todo", {"action":action,"items":changes}))

    assert tool(a,"read")["items"] == items
    with ThreadPoolExecutor(max_workers=2) as pool:
        writes = [pool.submit(tool, worker, "update", [{"id":str(i),"status":"done"}])
                  for i, worker in enumerate((a,b))]
        assert all("error" not in f.result() for f in writes)
    assert tool(b,"read")["done"] == 2
    # The old receipt still says pending, and must never resurrect a cleared plan.
    assert b.load_session(sid) and tool(b,"read")["done"] == 2
    a.session_store.save_messages(sid, [{"role":"user","content":"Compacted history"}], cwd=a.cwd)
    assert a.load_session(sid) and tool(a,"read")["done"] == 2
    a.reset_conversation()
    assert tool(a,"read")["items"] == []
    assert a.load_session(sid) and tool(a,"clear")["items"] == []
    a.session_store.save_messages(sid, legacy, cwd=a.cwd)
    assert b.load_session(sid) and tool(b,"read")["items"] == []

