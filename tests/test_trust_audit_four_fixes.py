"""Regression tests for the 4 trust & privacy audit findings:
1. Fuzzy patch (`replace` and V4A `patch`) preserves untouched context lines (e.g. em-dashes stay em-dashes).
2. `/undo` never deletes a file Darkwing failed to create during a concurrent creation race.
3. Lossless observation masking refuses to mask when archive_store is absent or raises on write.
4. `[local-only]` privacy restriction follows session digests into MemoryStore and blocks cloud-backed sessions.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from darkwing.config import AgentSettings
from darkwing.core.agent import DarkwingAgent
from darkwing.core.memory_store import MemoryStore
from darkwing.core.micro_compact import mask_aged_observations
from darkwing.core.sessions import SessionStore
from darkwing.tools.file_ops import patch_tool, write_file_tool
from darkwing.tools.turn_undo import TurnUndoManager


def test_fuzzy_patch_preserves_untouched_context_em_dash_in_replace_and_v4a(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    original = 'TITLE = "Darkwing \u2014 Fast"\ncount = 1\nFOOTER = "End \u2014 Done"\n'
    target.write_text(original, encoding="utf-8")

    # 1. V4A patch where model wrote ASCII hyphens in untouched context lines
    v4a = (
        "*** Begin Patch\n"
        "*** Update File: app.py\n"
        "@@\n"
        ' TITLE = "Darkwing - Fast"\n'
        "-count = 1\n"
        "+count = 2\n"
        ' FOOTER = "End - Done"\n'
        "*** End Patch\n"
    )
    res_v4a = json.loads(patch_tool(cwd=str(tmp_path), mode="patch", patch=v4a))
    assert res_v4a.get("success") is True
    after_v4a = target.read_text(encoding="utf-8")
    assert "count = 2" in after_v4a
    assert 'TITLE = "Darkwing \u2014 Fast"' in after_v4a
    assert 'FOOTER = "End \u2014 Done"' in after_v4a

    # 2. mode="replace" fuzzy unicode match also preserves untouched context em-dashes
    res_rep = json.loads(
        patch_tool(
            cwd=str(tmp_path),
            mode="replace",
            path="app.py",
            old_string='TITLE = "Darkwing - Fast"\ncount = 2\nFOOTER = "End - Done"',
            new_string='TITLE = "Darkwing - Fast"\ncount = 3\nFOOTER = "End - Done"',
        )
    )
    assert res_rep.get("success") is True
    after_rep = target.read_text(encoding="utf-8")
    assert "count = 3" in after_rep
    assert 'TITLE = "Darkwing \u2014 Fast"' in after_rep
    assert 'FOOTER = "End \u2014 Done"' in after_rep


def test_undo_never_deletes_concurrently_created_file_after_failed_write(tmp_path: Path, monkeypatch) -> None:
    undo = TurnUndoManager(enabled=True)
    undo.begin_turn("t1", label="create file")
    raced = tmp_path / "raced.txt"

    # Simulate another process creating `raced.txt` right after record_before_write sees it absent!
    orig_record_before = undo.record_before_write

    def _race_record_before(path):
        ok = orig_record_before(path)
        raced.write_text("created-by-other-process\n", encoding="utf-8")
        return ok

    monkeypatch.setattr(undo, "record_before_write", _race_record_before)

    # write_file_tool must fail cleanly via open("xb") AND discard the uncommitted snapshot
    res = json.loads(write_file_tool("raced.txt", "darkwing-bytes\n", cwd=str(tmp_path), undo_mgr=undo))
    assert "error" in res
    assert raced.read_text(encoding="utf-8") == "created-by-other-process\n"

    # Undoing (even with force=True!) must NEVER delete the file Darkwing never created
    u_res = undo.undo_turns(1)
    assert raced.is_file()
    assert raced.read_text(encoding="utf-8") == "created-by-other-process\n"
    assert str(raced) not in (u_res.get("removed_files") or [])

    # Defense-in-depth: even if a raw uncommitted `existed=False` snapshot survived directly in TurnUndoManager,
    # `_check_undo_conflict` refuses to delete it.
    undo2 = TurnUndoManager(enabled=True)
    undo2.begin_turn("t2")
    other = tmp_path / "other_owner.txt"
    assert undo2.record_before_write(other) is True
    other.write_text("external-owner\n", encoding="utf-8")
    u2 = undo2.undo_turns(1)
    assert u2["success"] is False
    assert u2["conflicts"]
    assert other.is_file()
    assert other.read_text(encoding="utf-8") == "external-owner\n"


def test_lossless_masking_refuses_to_mask_when_archive_write_fails() -> None:
    class _FailingArchive:
        def put_many(self, items):
            raise OSError("disk full")

        def put(self, kind, content):
            raise OSError("disk full")

    big_body = json.dumps({"path": "notes.txt", "content": "A" * 2400})
    messages = [
        {"role": "user", "content": "Read notes"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"notes.txt"}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": big_body},
        {"role": "assistant", "content": "Tail 1"},
        {"role": "user", "content": "Tail 2"},
        {"role": "assistant", "content": "Tail 3"},
        {"role": "user", "content": "Tail 4"},
    ]

    # Archive write error -> NO mask (original 2,400 chars preserved verbatim)
    res_fail = mask_aged_observations(messages, archive_store=_FailingArchive(), protect_tail=4, min_item_chars=400)
    assert res_fail.compacted_count == 0
    assert res_fail.messages[2]["content"] == big_body

    # No archive_store at all -> NO mask when message has no pre-existing archive digest
    res_none = mask_aged_observations(messages, archive_store=None, protect_tail=4, min_item_chars=400)
    assert res_none.compacted_count == 0
    assert res_none.messages[2]["content"] == big_body


def test_local_only_session_digest_blocked_from_cloud_sessions_but_available_locally(tmp_path: Path) -> None:
    sessions = SessionStore(tmp_path / "sessions.sqlite3")
    sessions.save_messages(
        "s_private",
        [
            {"role": "user", "content": "[local-only] Analyze confidential payroll formula"},
            {"role": "assistant", "content": "Confidential payroll bonus factor is ZEBRA_LOCAL_771."},
        ],
        title="Private payroll",
        cwd=str(tmp_path),
        local_only=True,
    )
    sessions.save_messages(
        "s_public",
        [
            {"role": "user", "content": "Fix README typo"},
            {"role": "assistant", "content": "Fixed public README typo cleanly (PUBLIC_NOTE_101)."},
        ],
        title="Public README",
        cwd=str(tmp_path),
        local_only=False,
    )

    mem = MemoryStore(home=tmp_path)
    # Default fail-closed search (include_local_only=False) MUST hide local-only digest!
    blocked = mem.search("ZEBRA_LOCAL_771", target="all")
    assert blocked["count"] == 0
    # Public digest still searchable
    pub = mem.search("PUBLIC_NOTE_101", target="all")
    assert pub["count"] == 1

    # Explicit local-only-capable search CAN retrieve it
    allowed = mem.search("ZEBRA_LOCAL_771", target="all", include_local_only=True)
    assert allowed["count"] == 1
    assert allowed["results"][0]["session_id"] == "s_private"
    assert allowed["results"][0].get("local_only") is True

    # End-to-end via DarkwingAgent: cloud-backed agent MUST NOT retrieve local-only digest via memory tool!
    class _FakeCloudClient:
        chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None))], usage=None)))

    cloud_agent = DarkwingAgent(
        settings=AgentSettings(
            provider="openai",
            model="gpt-5",
            base_url="https://api.openai.com/v1",
            api_key="sk-test",
        ),
        home=tmp_path,
        cwd=str(tmp_path),
        client=_FakeCloudClient(),
    )
    try:
        cloud_agent.run("hello")
        raw_cloud = cloud_agent.registry.dispatch("memory", {"action": "search", "content": "ZEBRA_LOCAL_771"})
        assert json.loads(raw_cloud)["count"] == 0
    finally:
        cloud_agent.close()

    # Local loopback agent (without hybrid cloud escalation) CAN retrieve it
    local_agent = DarkwingAgent(
        settings=AgentSettings(
            provider="custom-openai",
            model="qwen4-35b-a3b-abliterated-ud-q4_k_xl",
            base_url="http://127.0.0.1:8084/v1",
            api_key="local",
        ),
        home=tmp_path,
        cwd=str(tmp_path),
        client=_FakeCloudClient(),
    )
    try:
        local_agent.run("hello")
        raw_local = local_agent.registry.dispatch("memory", {"action": "search", "content": "ZEBRA_LOCAL_771"})
        assert json.loads(raw_local)["count"] == 1
    finally:
        local_agent.close()


def test_universal_engine_catalog_and_web_api_has_no_hardcoded_qwen4_buttons(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from darkwing.runtime.local_qwen import LocalEngineHub, resolve_engine_key
    from darkwing.web.server import _INDEX_HTML, create_app

    # qwen35 aliases resolve cleanly
    assert resolve_engine_key("qwen35") == "qwen35"
    assert resolve_engine_key("qwen3.5-9b") == "qwen35"
    assert resolve_engine_key("9b") == "qwen35"

    # Web UI HTML uses dynamic <select id="engineSelect"> instead of hardcoded "Load Qwen4" buttons
    assert 'id="engineSelect"' in _INDEX_HTML
    assert "Load Qwen4 35B" not in _INDEX_HTML
    assert "/api/engines/load" in _INDEX_HTML

    # Catalog hides uninstalled engines cleanly
    class _FakeCtrl:
        def __init__(self, port: int, installed: bool, state: str = "off") -> None:
            self.port = port
            self._installed = installed
            self._state = state

        def is_installed(self) -> bool:
            return self._installed

        def status(self) -> dict:
            return {"state": self._state, "owned": False}

        def stop(self) -> dict:
            self._state = "off"
            return {"state": "off", "owned": False}

    hub = LocalEngineHub(
        seppia=_FakeCtrl(8085, False, "off"),  # type: ignore[arg-type]
        glimmer=_FakeCtrl(8087, False, "off"),  # type: ignore[arg-type]
        qwen4=_FakeCtrl(8084, True, "off"),  # type: ignore[arg-type]
        qwen35=_FakeCtrl(8086, True, "ready"),  # type: ignore[arg-type]
        qwen=_FakeCtrl(8082, False, "off"),  # type: ignore[arg-type]
        strata=_FakeCtrl(8083, False, "off"),  # type: ignore[arg-type]
        lock_root=tmp_path / "locks",
    )
    cat = hub.catalog()
    assert [c["key"] for c in cat] == ["qwen4", "qwen35"]
    assert cat[1]["state"] == "ready"

    app = create_app(cwd=str(tmp_path), home=tmp_path / ".dw")
    client = TestClient(app)
    st = client.get("/api/status").json()
    assert "engines" in st and isinstance(st["engines"], list)
    bad = client.post("/api/engines/load", json={"engine": "nonexistent_engine_xyz"})
    assert bad.status_code == 400

