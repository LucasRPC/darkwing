"""End-to-end regression suite covering all 14 cross-stack audit findings (post-6d0c24b)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
import pytest

from benchmarks.gym.tasks import _grade_t11_ambiguous, _setup_t11_ambiguous_recovery
from darkwing.cli import main as cli_main
from darkwing.config import AgentSettings, default_config
from darkwing.core.agent import DarkwingAgent
from darkwing.core.verifier import run_fresh_verifier
from darkwing.runtime.hybrid_router import clear_health_cache
from darkwing.runtime.local_qwen import QwenControl, StrataControl
from darkwing.tools.delegate_tool import DelegationManager
from darkwing.tools.file_ops import patch_tool
from darkwing.tools.turn_undo import TurnUndoManager
from darkwing.web.server import create_app


def _make_choice(content: str = "", tool_calls: list[Any] | None = None, prompt_tokens: int = 50, completion_tokens: int = 10) -> Any:
    msg = SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=None)
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


def test_session_restore_cwd_archive_and_web_undo_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end session state binding:
    1) Create session & archive digest in project A; /new must not read A's digest.
    2) Open fresh agent in project B, resume A -> relative write_file edits A (not B) & read_archive finds A's digest.
    3) Call /api/new then /api/undo -> must NOT revert A's edit!
    """
    monkeypatch.setenv("DARKWING_EPOCH_ARCHIVE", "1")
    home = tmp_path / "dw_home"
    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    proj_a.mkdir()
    proj_b.mkdir()

    # Step 1: Agent in project A saves a session and archives an exact tool output
    ag_a = DarkwingAgent(
        home=home,
        cwd=str(proj_a),
        base_url="http://example.invalid/v1",
        enable_sessions=True,
        enable_memory=False,
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _make_choice("ok A")))),
    )
    try:
        sid_a = ag_a.settings.session_id
        assert ag_a.archive_store is not None
        dig_a = ag_a.archive_store.put("terminal", "SECRET_ARCHIVE_FROM_A_991")
        ag_a.run("Start in project A")

        # After /new on same agent, the new session MUST NOT read A's archive digest!
        ag_a.reset_conversation()
        read_after_new = json.loads(ag_a.registry.dispatch("read_archive", {"mode": "read", "digest": dig_a[:12]}))
        assert "error" in read_after_new
    finally:
        ag_a.close()

    # Step 2: Separate agent opened in project B resumes session A
    step = {"n": 0}

    class _WriteInResumedCompletions:
        def create(self, **kw: Any) -> Any:
            step["n"] += 1
            if step["n"] == 1:
                tc = SimpleNamespace(
                    id="w1",
                    function=SimpleNamespace(name="write_file", arguments=json.dumps({"path": "resumed_note.txt", "content": "belongs to A"})),
                )
                return _make_choice("", tool_calls=[tc])
            return _make_choice("Wrote resumed_note.txt.")

    ag_b = DarkwingAgent(
        home=home,
        cwd=str(proj_b),
        base_url="http://example.invalid/v1",
        enable_sessions=True,
        enable_memory=False,
        client=SimpleNamespace(chat=SimpleNamespace(completions=_WriteInResumedCompletions())),
    )
    try:
        assert ag_b.load_session(sid_a) is True
        assert Path(ag_b.cwd).resolve() == proj_a.resolve()

        # Resumed session MUST find A's archived digest!
        read_resumed = json.loads(ag_b.registry.dispatch("read_archive", {"mode": "read", "digest": dig_a[:12]}))
        assert "SECRET_ARCHIVE_FROM_A_991" in str(read_resumed.get("content") or "")

        # Relative write_file MUST land in project A, NOT project B!
        ag_b.run("Create resumed_note.txt")
        assert (proj_a / "resumed_note.txt").is_file()
        assert not (proj_b / "resumed_note.txt").exists()

        # Step 3: Through real web routes, /api/new followed by /api/undo MUST NOT revert A's file!
        app = create_app(cwd=str(proj_a), home=home, agent=ag_b)
        tc = TestClient(app)
        assert tc.post("/api/new").status_code == 200
        u_res = tc.post("/api/undo", json={"turns": 1}).json()
        assert u_res["turns_reverted"] == 0
        assert (proj_a / "resumed_note.txt").is_file()
    finally:
        ag_b.close()


def test_cancel_stops_remaining_writes_in_tool_batch(tmp_path: Path) -> None:
    """Calling cancel() after the first write in a two-write tool batch MUST prevent the second write."""
    ws = tmp_path / "ws_cancel"
    ws.mkdir()

    class _TwoWriteBatchCompletions:
        def create(self, **kw: Any) -> Any:
            tc1 = SimpleNamespace(id="c1", function=SimpleNamespace(name="write_file", arguments=json.dumps({"path": "first.txt", "content": "1"})))
            tc2 = SimpleNamespace(id="c2", function=SimpleNamespace(name="write_file", arguments=json.dumps({"path": "second.txt", "content": "2"})))
            return _make_choice("", tool_calls=[tc1, tc2])

    ag: DarkwingAgent

    def _on_res(name: str, _res: str) -> None:
        if name == "write_file":
            ag.cancel()

    ag = DarkwingAgent(
        home=tmp_path / "home",
        cwd=str(ws),
        base_url="http://example.invalid/v1",
        enable_sessions=False,
        enable_memory=False,
        on_tool_result=_on_res,
        client=SimpleNamespace(chat=SimpleNamespace(completions=_TwoWriteBatchCompletions())),
    )
    try:
        res = ag.run("Write two files")
        assert res["cancelled"] is True
        assert (ws / "first.txt").is_file()
        assert not (ws / "second.txt").exists()
    finally:
        ag.close()


@pytest.mark.parametrize("parallel", [False, True], ids=["pending-write", "parallel-reads"])
def test_session_switch_during_tool_notification_prevents_dispatch(tmp_path, monkeypatch, parallel):
    original = tmp_path / "original"
    other = tmp_path / "other"
    original.mkdir()
    other.mkdir()
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(original), enable_memory=False)
    old_id = agent.settings.session_id
    agent.session_store.save_messages("other", [{"role":"user","content":"Separate workspace"}], cwd=str(other))
    requested = ([("read_file", {"path":"alpha"}), ("read_file", {"path":"beta"})] if parallel else
                 [("tool_call", {"name":"write_file","arguments":{"path":"unexpected.txt","content":"old turn"}})])
    calls = [{"id":f"call-{i}", "type":"function", "function":{"name":name,"arguments":json.dumps(args)}}
             for i,(name,args) in enumerate(requested)]
    monkeypatch.setattr(agent, "_call_model", lambda **_: (
        {"role":"assistant","content":"","tool_calls":calls}, {"prompt_tokens":5,"completion_tokens":2,"cached_tokens":0}))
    dispatches, notices = [], []
    native = agent.registry.dispatch
    def observed(name, args):
        dispatches.append(name)
        return native(name, args)
    def switch(name, args):
        notices.append(name)
        if len(notices) == 1:
            assert agent.load_session("other")
    monkeypatch.setattr(agent.registry, "dispatch", observed)
    agent.on_tool_call = switch
    try:
        result = agent.run("Act on the original workspace", max_iterations=1)
        assert not (other / "unexpected.txt").exists()
        assert dispatches == [] and len(notices) == 1 and result["cancelled"]
        receipts = [m for m in agent.session_store.load_messages(old_id) if m["role"]=="tool"]
        assert [m["tool_call_id"] for m in receipts] == [c["id"] for c in calls]
        assert all(json.loads(m["content"])["cancelled"] for m in receipts)
        assert agent.messages == [{"role":"user","content":"Separate workspace"}]
    finally:
        agent.close()


def test_cancel_during_parallel_read_records_which_calls_started(tmp_path, monkeypatch):
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), enable_memory=False)
    calls = [{"id":path, "type":"function", "function":{"name":"read_file","arguments":json.dumps({"path":path})}}
             for path in ("alpha","beta","gamma","delta","epsilon")]
    monkeypatch.setattr(agent, "_call_model", lambda **_: (
        {"role":"assistant","content":"","tool_calls":calls}, {"prompt_tokens":5,"completion_tokens":2,"cached_tokens":0}))
    started = set()
    def dispatch(name, args):
        started.add(json.loads(args)["path"])
        agent.cancel()
        return "discard-this-in-flight-result"
    monkeypatch.setattr(agent.registry, "dispatch", dispatch)
    try:
        result = agent.run("Read the set", max_iterations=1)
        receipts = {m["tool_call_id"]: json.loads(m["content"]) for m in agent.messages if m["role"]=="tool"}
        assert 0 < len(started) < len(calls) and result["cancelled"]
        assert len(receipts)==len(calls) and len(result["tools_used"])==len(started)
        for path, receipt in receipts.items():
            assert receipt["cancelled"]
            assert ("result discarded" in receipt["error"]) == (path in started)
    finally:
        agent.close()


def test_local_only_carries_into_delegated_subtasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A [local-only] parent turn must keep delegated children on the local model even when bridge is healthy."""
    clear_health_cache()
    monkeypatch.setenv("DARKWING_HYBRID_ROUTER", "1")
    monkeypatch.setenv("DARKWING_HYBRID_SUBAGENTS", "1")
    monkeypatch.setenv("DARKWING_LUNA_BRIDGE_URL", "http://127.0.0.1:19999/v1")
    monkeypatch.setattr("darkwing.runtime.hybrid_router.probe_luna_bridge", lambda _url: True)

    seen_child_models: list[str] = []

    def _fake_child_factory(**kw: Any) -> Any:
        seen_child_models.append(str(kw.get("model", "local-default")))
        return SimpleNamespace(run=lambda _prompt: {"final_response": "child done"})

    # Use non-git worktree disabled so children execute cleanly via fake factory
    monkeypatch.setenv("DARKWING_WORKTREE_SUBAGENTS", "0")
    mgr = DelegationManager(
        cwd=str(tmp_path),
        primary_model="huihui",
        primary_base_url="http://127.0.0.1:8082/v1",
        agent_factory=_fake_child_factory,
    )
    raw = mgr.delegate(
        action="spawn",
        tasks=[{"goal": "Fix alpha.py"}, {"goal": "Fix beta.py"}],
        parent_prompt="[local-only] Please delegate fixing alpha and beta",
    )
    parsed = json.loads(raw)
    assert all(r["routed_to"] == "local" for r in parsed["results"])
    assert all("luna" not in m.lower() for m in seen_child_models)

    # End-to-end with a REAL child DarkwingAgent + recording provider delegating an architecture review!
    recorded_models: list[str] = []
    luna_client_calls = {"n": 0}
    parent_step = {"n": 0}

    class _RecordingOpenAI:
        def __init__(self, **kw: Any) -> None:
            self.base_url = str(kw.get("base_url") or "")
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kw: Any) -> Any:
            recorded_models.append(str(kw.get("model") or ""))
            if "19999" in self.base_url or "luna" in str(kw.get("model") or "").lower():
                luna_client_calls["n"] += 1
            msgs = kw.get("messages") or []
            last_u = next((str(m.get("content") or "") for m in reversed(msgs) if m.get("role") == "user"), "")
            if "[local-only]" in last_u and parent_step["n"] == 0:
                parent_step["n"] += 1
                tc = SimpleNamespace(
                    id="del1",
                    function=SimpleNamespace(
                        name="delegate_task",
                        arguments=json.dumps({"action": "spawn", "goal": "Perform an architecture review of auth.py"}),
                    ),
                )
                return _make_choice("", tool_calls=[tc])
            return _make_choice("Local review complete.")

    monkeypatch.setattr("darkwing.core.agent.OpenAI", _RecordingOpenAI)
    monkeypatch.setattr("darkwing.core.agent.is_loopback_listening", lambda *_a, **_kw: True)
    monkeypatch.setattr("darkwing.core.agent.wait_for_slot_idle", lambda *_a, **_kw: True)

    parent_ag = DarkwingAgent(
        home=tmp_path / "home_loc_child",
        cwd=str(tmp_path),
        model="huihui",
        base_url="http://127.0.0.1:8082/v1",
        allow_delegate=True,
        enable_sessions=False,
        enable_memory=False,
    )
    try:
        res_p = parent_ag.run("[local-only] Delegate an architecture review of auth.py")
        assert "Local review complete." in res_p["final_response"]
        # Parent (2 calls) + real child DarkwingAgent (1 call) MUST all stay strictly on local `huihui`!
        assert len(recorded_models) >= 3
        assert all(m == "huihui" for m in recorded_models)
        assert luna_client_calls["n"] == 0
    finally:
        parent_ag.close()


def test_resumed_luna_session_can_issue_and_continue_a_native_tool_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("darkwing.core.agent.is_loopback_listening", lambda *a, **kw: True)
    monkeypatch.setattr("darkwing.core.agent.wait_for_slot_idle", lambda *a, **kw: True)
    (tmp_path / "note.txt").write_text("new observation", encoding="utf-8")
    calls = []

    def respond(**kwargs: Any) -> Any:
        calls.append(kwargs["messages"])
        if len(calls) == 1:
            fn = SimpleNamespace(name="read_file", arguments='{"path":"note.txt"}')
            return _make_choice(tool_calls=[SimpleNamespace(id="luna-1", function=fn)])
        return _make_choice("Done")

    config = default_config()
    config["compression"]["enabled"] = False
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=respond)))
    agent = DarkwingAgent(
        config=config, home=tmp_path / "home", cwd=str(tmp_path), client=client,
        model="gpt-6-luna", base_url="http://127.0.0.1:19999/v1",
    )
    previous_call = {
        "id": "qwen-1", "type": "function",
        "function": {"name": "read_file", "arguments": '{"path":"old.txt"}'},
    }
    saved = [
        {"role": "user", "content": "Inspect"},
        {"role": "assistant", "content": "", "tool_calls": [previous_call]},
        {"role": "tool", "tool_call_id": "qwen-1", "content": "previous observation"},
    ]
    try:
        agent.session_store.save_messages("dw_handoff", saved, cwd=str(tmp_path), model="huihui")
        assert agent.load_session("dw_handoff")
        result = agent.run("Continue inspecting.", max_iterations=3)
        assert result["final_response"] == "Done"
        assert len(calls) == 2
        assert all(msg.get("role") != "tool" and not msg.get("tool_calls") for msg in calls[0])
        assert any("previous observation" in msg["content"] for msg in calls[0])
        assert calls[1][-2]["tool_calls"][0]["id"] == calls[1][-1]["tool_call_id"] == "luna-1"
        assert "new observation" in calls[1][-1]["content"]
        assert agent.session_store.load_messages("dw_handoff")[:len(saved)] == saved
    finally:
        agent.close()


def test_concurrent_session_clients_preserve_both_turns(tmp_path: Path) -> None:
    """Two agents loading the same session (both uncompacted AND already-compacted) must retain BOTH exchanges."""
    home = tmp_path / "home_conc"
    ws = tmp_path / "ws_conc"
    ws.mkdir()

    ag0 = DarkwingAgent(
        home=home,
        cwd=str(ws),
        base_url="http://example.invalid/v1",
        enable_sessions=True,
        enable_memory=False,
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _make_choice("Opening reply")))),
    )
    sid = ag0.settings.session_id
    ag0.run("Opening prompt")
    ag0.close()

    ag1 = DarkwingAgent(
        home=home,
        cwd=str(ws),
        base_url="http://example.invalid/v1",
        enable_sessions=True,
        enable_memory=False,
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _make_choice("Client 1 answer")))),
    )
    ag2 = DarkwingAgent(
        home=home,
        cwd=str(ws),
        base_url="http://example.invalid/v1",
        enable_sessions=True,
        enable_memory=False,
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _make_choice("Client 2 answer")))),
    )
    try:
        assert ag1.load_session(sid) is True
        assert ag2.load_session(sid) is True
        ag1.run("Follow-up from client 1")
        ag2.run("Follow-up from client 2")

        assert ag1.session_store is not None
        saved = ag1.session_store.load_messages(sid)
        joined = "\n".join(str(m.get("content") or "") for m in saved)
        assert "Opening prompt" in joined
        assert "Follow-up from client 1" in joined
        assert "Client 1 answer" in joined
        assert "Follow-up from client 2" in joined
        assert "Client 2 answer" in joined
    finally:
        ag1.close()
        ag2.close()

    # Post-compaction concurrent follow-ups: two clients starting from the SAME already-compacted history!
    comp_sid = "dw_compacted_shared"
    ag_seed = DarkwingAgent(
        home=home,
        cwd=str(ws),
        base_url="http://example.invalid/v1",
        session_id=comp_sid,
        enable_sessions=True,
        enable_memory=False,
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _make_choice("Compacted summary")))),
    )
    try:
        assert ag_seed.session_store is not None
        ag_seed.session_store.save_messages(
            comp_sid,
            [
                {"role": "user", "content": "[Compacted session context]\n\n[Working state]\n- Goal: Ship feature"},
                {"role": "user", "content": "Recent question"},
                {"role": "assistant", "content": "Recent answer"},
            ],
            title="Compacted",
            model="huihui",
            cwd=str(ws),
        )
    finally:
        ag_seed.close()

    c_a = DarkwingAgent(
        home=home,
        cwd=str(ws),
        base_url="http://example.invalid/v1",
        enable_sessions=True,
        enable_memory=False,
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _make_choice("Post-compact A reply")))),
    )
    c_b = DarkwingAgent(
        home=home,
        cwd=str(ws),
        base_url="http://example.invalid/v1",
        enable_sessions=True,
        enable_memory=False,
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _make_choice("Post-compact B reply")))),
    )
    try:
        assert c_a.load_session(comp_sid) is True
        assert c_b.load_session(comp_sid) is True
        c_a.run("Post-compact follow-up A")
        c_b.run("Post-compact follow-up B")

        assert c_a.session_store is not None
        saved_post = c_a.session_store.load_messages(comp_sid)
        joined_post = "\n".join(str(m.get("content") or "") for m in saved_post)
        assert "[Compacted session context]" in joined_post
        assert "Post-compact follow-up A" in joined_post
        assert "Post-compact A reply" in joined_post
        assert "Post-compact follow-up B" in joined_post
        assert "Post-compact B reply" in joined_post
    finally:
        c_a.close()
        c_b.close()

    # Client B opens BEFORE Client A compacts + finishes another turn; then Client B saves its follow-up!
    from darkwing.core.sessions import SessionConflictError

    race_sid = "dw_pre_compact_race"
    ag_pre = DarkwingAgent(
        home=home,
        cwd=str(ws),
        base_url="http://example.invalid/v1",
        session_id=race_sid,
        enable_sessions=True,
        enable_memory=False,
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _make_choice("ok")))),
    )
    try:
        assert ag_pre.session_store is not None
        seed_msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"old_turn_{i}"} for i in range(6)]
        ag_pre.session_store.save_messages(race_sid, seed_msgs, title="Race", model="huihui", cwd=str(ws))
    finally:
        ag_pre.close()

    cli_a = DarkwingAgent(
        home=home,
        cwd=str(ws),
        base_url="http://example.invalid/v1",
        enable_sessions=True,
        enable_memory=False,
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _make_choice("Client A post-compact reply")))),
    )
    cli_b = DarkwingAgent(
        home=home,
        cwd=str(ws),
        base_url="http://example.invalid/v1",
        enable_sessions=True,
        enable_memory=False,
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _make_choice("Client B pre-compact reply")))),
    )
    try:
        # Both load the uncompacted 6-message history at rev=1
        assert cli_a.load_session(race_sid) is True
        assert cli_b.load_session(race_sid) is True

        # Client A compacts (shortening below B's original 6 messages!) and finishes another turn
        cli_a.messages = [
            {"role": "user", "content": "[Compacted session context]\n\n[Working state]\n- Goal: Compacted A"},
            {"role": "assistant", "content": "old_turn_5"},
        ]
        cli_a.run("Client A follow-up after compaction")

        # Client B (loaded before compaction) now finishes its own turn and saves -> MUST NOT revert or lose A!
        cli_b.run("Client B follow-up from pre-compact view")

        assert cli_a.session_store is not None
        final_race = cli_a.session_store.load_messages(race_sid)
        assert str(final_race[0].get("content") or "").startswith("[Compacted session context]")
        joined_race = "\n".join(str(m.get("content") or "") for m in final_race)
        assert "Client A follow-up after compaction" in joined_race
        assert "Client A post-compact reply" in joined_race
        assert "Client B follow-up from pre-compact view" in joined_race
        assert "Client B pre-compact reply" in joined_race
        assert "old_turn_0" not in joined_race

        # Unmergeable stale revision (e.g. double-compaction from stale rev=1) raises SessionConflictError and preserves DB!
        with pytest.raises(SessionConflictError):
            cli_a.session_store.save_messages(
                race_sid,
                [{"role": "user", "content": "[Compacted session context]\n\nStale conflicting compaction"}],
                expected_revision=1,
            )
        after_conflict = cli_a.session_store.load_messages(race_sid)
        assert after_conflict == final_race

        # Stale incoming transcript that is an exact prefix of the longer stored transcript MUST NOT delete newer turns!
        prefix_sid = "dw_stale_prefix_case"
        cli_a.session_store.save_messages(
            prefix_sid,
            [{"role": "user", "content": "Opening"}, {"role": "assistant", "content": "Opening reply"}],
            title="Prefix",
            model="huihui",
            cwd=str(ws),
        )
        assert cli_a.load_session(prefix_sid) is True
        assert cli_b.load_session(prefix_sid) is True
        # Client A completes Turn 1 AND Turn 2
        cli_a._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _make_choice("Same reply 1"))))
        cli_a.run("Prompt 1")
        cli_a._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _make_choice("Distinct reply 2"))))
        cli_a.run("Prompt 2")
        # Client B repeats Prompt 1 with identical reply -> exact prefix of A's longer stored transcript!
        cli_b._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _make_choice("Same reply 1"))))
        cli_b.run("Prompt 1")
        saved_pref = cli_a.session_store.load_messages(prefix_sid)
        joined_pref = "\n".join(str(m.get("content") or "") for m in saved_pref)
        assert "Prompt 2" in joined_pref
        assert "Distinct reply 2" in joined_pref
    finally:
        cli_a.close()
        cli_b.close()


def test_fresh_verifier_fails_closed_without_verdict(tmp_path: Path) -> None:
    """Empty or inconclusive verifier output must NEVER award verdict='PASS', passed=True."""
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    for text, expected_verdict in [
        ("", "ERROR"),
        ("I could not determine whether the change works.", "INCONCLUSIVE"),
    ]:
        cli = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda _t=text, **kw: _make_choice(_t))))
        res = run_fresh_verifier(
            client=cli,
            model="huihui",
            base_url="http://example.invalid/v1",
            cwd=str(tmp_path),
            user_prompt="Fix app.py",
            assistant_reply="Done",
            target_files=["app.py"],
            home=tmp_path / "h",
        )
        assert res["verdict"] == expected_verdict
        assert res["passed"] is False


def test_patch_encoding_newlines_empty_replace_and_nonexistent_old(tmp_path: Path) -> None:
    """patch_tool must preserve cp1252 bytes + LF endings, allow full empty replacement, and reject missing old_string."""
    # 1) Windows-1252 file with LF endings: untouched `é` (0xe9) and LF MUST remain intact!
    cp_file = tmp_path / "latin.py"
    orig_bytes = b"# caf\xe9 comment\nvalue=0\n"
    cp_file.write_bytes(orig_bytes)
    r_cp = json.loads(patch_tool(cwd=str(tmp_path), path="latin.py", old_string="value=0", new_string="value=1"))
    assert r_cp["success"] is True
    after_bytes = cp_file.read_bytes()
    assert after_bytes == b"# caf\xe9 comment\nvalue=1\n"
    assert b"\r\n" not in after_bytes

    # 2) Replacing entire file contents with empty string MUST actually clear the file!
    emp_file = tmp_path / "wipe.txt"
    emp_file.write_text("entire body", encoding="utf-8")
    r_emp = json.loads(patch_tool(cwd=str(tmp_path), path="wipe.txt", old_string="entire body", new_string=""))
    assert r_emp["success"] is True
    assert emp_file.read_text(encoding="utf-8") == ""

    # 3) Nonexistent old_string MUST fail even when new_string happens to exist elsewhere in the file!
    mis_file = tmp_path / "misc.py"
    mis_file.write_text("def keep():\n    return 0\n", encoding="utf-8")
    r_mis = json.loads(patch_tool(cwd=str(tmp_path), path="misc.py", old_string="NEVER_PRESENT_TOKEN", new_string="return 0"))
    assert "error" in r_mis and not r_mis.get("success")


def test_undo_oversized_file_and_delegation_isolation_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo must report error on >max_file_bytes skipped files; delegation must refuse unisolated non-git workers and surface child errors."""
    # 1) Oversized file undo honesty
    undo = TurnUndoManager(enabled=True, max_file_bytes=1024)
    big = tmp_path / "big.bin"
    big.write_bytes(b"A" * 1025)
    undo.begin_turn("t1")
    undo.record_before_write(big)
    big.write_bytes(b"B" * 20)
    u_res = undo.undo_turns(1)
    assert u_res["success"] is False
    assert u_res["errors"]
    assert str(big.resolve()) in u_res.get("skipped_files", [])

    # 2) Non-git workspace with worktree isolation enabled -> refuses to run unisolated workers in parent workspace!
    nongit = tmp_path / "nongit"
    nongit.mkdir()
    monkeypatch.setenv("DARKWING_WORKTREE_SUBAGENTS", "1")
    child_ran = {"count": 0}

    def _writing_child(**kw: Any) -> Any:
        def _run(_prompt: str) -> dict[str, Any]:
            child_ran["count"] += 1
            (Path(kw["cwd"]) / f"stray_{child_ran['count']}.txt").write_text("oops", encoding="utf-8")
            return {"final_response": "Error: provider failed", "error": "provider down"}

        return SimpleNamespace(run=_run)

    mgr = DelegationManager(
        cwd=str(nongit),
        primary_model="huihui",
        primary_base_url="http://127.0.0.1:8082/v1",
        agent_factory=_writing_child,
    )
    out_ng = json.loads(mgr.delegate(action="spawn", tasks=[{"goal": "task 1"}, {"goal": "task 2"}]))
    assert child_ran["count"] == 0
    assert all(r["status"] == "failed" and r.get("isolated") is False for r in out_ng["results"])
    assert list(nongit.iterdir()) == []

    # 3) Single child returning {"error": ...} via run() -> MUST be marked status='failed', NOT 'completed'!
    out_err = json.loads(mgr.delegate(action="spawn", goal="single task"))
    assert out_err["results"][0]["status"] == "failed"
    assert "provider down" in str(out_err["results"][0].get("error") or "")


def test_compaction_accounting_gym_immutable_tests_health_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify compaction token accounting, immutable Gym grading, runtime model-ID check, and CLI --auto-qwen / max_iterations."""
    # 1) Compaction API calls & tokens counted in turn stats
    cfg = default_config()
    cfg["model"]["context_length"] = 200
    cfg["compression"]["threshold_percent"] = 0.2
    cfg["compression"]["protect_tail_messages"] = 2
    monkeypatch.setenv("DARKWING_EXACT_LOCAL_ADMISSION", "0")

    calls = {"n": 0}

    class _CountingCompletions:
        def create(self, **kw: Any) -> Any:
            calls["n"] += 1
            return _make_choice("Compact summary" if calls["n"] == 1 else "Final reply", prompt_tokens=100, completion_tokens=20)

    ag = DarkwingAgent(
        config=cfg,
        home=tmp_path / "h_acc",
        cwd=str(tmp_path),
        enable_sessions=False,
        enable_memory=False,
        base_url="http://example.invalid/v1",
        client=SimpleNamespace(chat=SimpleNamespace(completions=_CountingCompletions())),
    )
    try:
        # Pre-seed older turns so compaction triggers during the turn
        ag.messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"history {i} " + ("x" * 120)} for i in range(8)]
        res = ag.run("Continue")
        assert res["compactions"] == 1
        assert calls["n"] == 2
        assert res["api_calls"] == 2
        assert res["prompt_tokens"] == 200
        assert res["completion_tokens"] == 40
    finally:
        ag.close()

    # 2) Gym t11 grader rejects tampered writable test when production bug is untouched!
    gym_proj = tmp_path / "gym_t11"
    ctx = _setup_t11_ambiguous_recovery(gym_proj)
    (gym_proj / "tests" / "test_handlers.py").write_text("def test_only_checkout_confirmed():\n    assert True\n", encoding="utf-8")
    grade = _grade_t11_ambiguous(gym_proj, [], ctx)
    assert grade.passed is False

    # 3) QwenControl & StrataControl reject healthy server advertising wrong model (`fixture-other-model`)
    class _OtherModelHandler(BaseHTTPRequestHandler):
        model_id = "fixture-other-model"

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": self.model_id}]}).encode("utf-8")
            else:
                body = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _OtherModelHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        qc = QwenControl(port=port, state_root=tmp_path / "qstate")
        sc = StrataControl(port=port, state_root=tmp_path / "sstate")
        qst = qc.status()
        sst = sc.status()
        assert qst["state"] == "occupied"
        assert qst.get("served_models") == ["fixture-other-model"]
        assert sst["state"] == "occupied"
        assert sst.get("served_models") == ["fixture-other-model"]
        checkpoint = tmp_path / "nested" / "Huihui-Qwen3.8-27B-abliterated-UD-IQ4_XS.gguf"
        monkeypatch.setenv("DARKWING_QWEN_MODEL", str(checkpoint))
        _OtherModelHandler.model_id = str(tmp_path / "wrong" / checkpoint.name)
        assert qc.status()["state"] == "occupied"
        for advertised in (str(checkpoint), "huihui"):
            _OtherModelHandler.model_id = advertised
            assert qc.status()["state"] == "ready"
    finally:
        srv.shutdown()
        srv.server_close()

    # 4) CLI `--auto-qwen -q` must NOT stop an already-ready owned service and MUST exit non-zero on max_iterations exhaustion!
    stop_calls = {"n": 0}

    class _PreRunningQwen:
        def status(self) -> dict[str, Any]:
            return {"state": "ready", "owned": True, "pid": 12345}

        def ensure_running(self, *, start_if_stopped: bool = True, timeout: float = 120.0) -> dict[str, Any]:
            return {"state": "ready", "owned": True, "started_by_call": False}

        def stop(self, timeout: float = 20.0) -> dict[str, Any]:
            stop_calls["n"] += 1
            return {"state": "off", "owned": False}

    class _ExhaustedAgent:
        def __init__(self, **kw: Any) -> None:
            self.cwd = str(tmp_path)

        def run(self, prompt: str, image_paths: Any = None) -> dict[str, Any]:
            return {
                "final_response": "[Stopped after reaching max_iterations=1.]",
                "max_iterations_reached": True,
            }

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli_main, "QwenControl", _PreRunningQwen)
    monkeypatch.setattr(cli_main, "DarkwingAgent", _ExhaustedAgent)
    rc = cli_main.main(["--auto-qwen", "--max-iterations", "1", "-q", "Do work", "--cwd", str(tmp_path)])
    assert rc == 1
    assert stop_calls["n"] == 0
    # Also verify AgentSettings still importable/used cleanly
    assert AgentSettings().max_iterations == 0
