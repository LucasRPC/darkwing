import hashlib
import json
import re
import sqlite3

import pytest

from darkwing.core.agent import DarkwingAgent
from darkwing.core.compactor import compact_conversation
from darkwing.core.epoch_archive import EpochArchiveStore, default_archive_path
from darkwing.core.sessions import SessionStore
from darkwing.tools.file_ops import patch_receipt_sink, patch_tool


@pytest.mark.parametrize("tool", ["patch", "tool_call", "code_mode"])
@pytest.mark.parametrize("enabled", [False, True])
def test_normal_patch_receipt_binds_encoded_bytes_to_own_turn(tmp_path, monkeypatch, tool, enabled):
    monkeypatch.setenv("DARKWING_EXPERIMENTAL_TOOL_RECOVERY", str(int(enabled)))
    ws = tmp_path / "project"
    ws.mkdir()
    target = ws / "data.txt"
    target.write_bytes("café\r\nEND\r\n".encode("cp1252"))
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(ws), enable_memory=False)
    args = {"path": "data.txt", "old_string": "END", "new_string": "inserted\nEND"}
    if tool == "tool_call":
        args = {"name": "patch", "arguments": args}
    elif tool == "code_mode":
        args = {"code": "dw.patch('data.txt', 'END', 'inserted\\nEND')"}
    call = {"id": "edit", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}
    replies = iter([{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "assistant", "content": "Done"}])
    monkeypatch.setattr(agent, "_call_model", lambda **_: (next(replies), {"prompt_tokens": 1, "completion_tokens": 1, "cached_tokens": 0}))
    seen = []
    def inspect(_name, raw):
        receipt = json.loads(raw)
        with sqlite3.connect(agent.session_store.db_path) as db:
            seen.append((receipt, db.execute("SELECT path,sha256 FROM pending_patch_receipts").fetchall()))
    agent.on_tool_result = inspect
    try:
        result = agent.run("Insert one record")
        assert not result.get("error") and len(seen) == 1
        assert target.read_bytes() == "café\r\ninserted\r\nEND\r\n".encode("cp1252")
        expected = hashlib.sha256(target.read_bytes()).hexdigest()
        raw, rows = seen[0]
        assert rows == ([(str(target), expected)] if enabled else [])
        records = raw.get("write_receipts", []) if tool == "code_mode" else [raw["write_receipt"]] if "write_receipt" in raw else []
        assert [record["sha256"] for record in records] == ([expected] if enabled else [])
        assert all(rec["saved"] for rec in records)
        assert patch_receipt_sink.get() is None
        with sqlite3.connect(agent.session_store.db_path) as db:
            assert db.execute("SELECT count(*) FROM pending_patch_receipts").fetchone()[0] == 0
    finally:
        agent.close()


def test_resume_spills_receipts_in_order_to_the_correct_session_archive(tmp_path):
    store = SessionStore(tmp_path / "sessions.sqlite3")
    turn = store.checkpoint_intent("first", "update", "code_mode", model="test", cwd=str(tmp_path))
    peer = store.checkpoint_intent("other", "another", "patch", model="test", cwd=str(tmp_path))
    hashes = [hashlib.sha256(bytes([i])).hexdigest() for i in range(6)]
    for i, digest in enumerate(hashes):
        assert store.record_patch_receipt(turn, f"file-{i}", digest)
    assert store.record_patch_receipt(peer, "peer", hashes[0])
    with sqlite3.connect(store.db_path) as db:
        db.execute("UPDATE pending_turns SET owner_started=-1 WHERE turn_id=?", (turn,))
    archive_path = default_archive_path(tmp_path, "first")
    store.recover_interrupted("first", archive_path=archive_path)
    note = store.load_messages("first")[-1]["content"]
    assert "3 of 6 writes" in note and "file-0" not in note and "file-5" in note
    handle = re.search(r"read_archive digest ([0-9a-f]{64})", note).group(1)
    archived = EpochArchiveStore(archive_path).read_page(handle)
    assert [row["sha256"] for row in json.loads(archived["content"])["writes"]] == hashes
    assert not store.record_patch_receipt(turn, "late", hashes[0])
    assert not store.load_messages("other")
    with sqlite3.connect(store.db_path) as db:
        assert db.execute("SELECT path FROM pending_patch_receipts").fetchall() == [("peer",)]


def test_receipt_storage_failure_leaves_successful_write_honest(tmp_path):
    store = SessionStore(tmp_path / "sessions.sqlite3")
    turn = store.checkpoint_intent("session", "change", "patch", model="test", cwd=str(tmp_path))
    with sqlite3.connect(store.db_path) as db:
        db.execute("CREATE TRIGGER reject_insert BEFORE INSERT ON pending_patch_receipts BEGIN SELECT RAISE(ABORT,'unavailable'); END")
    (tmp_path / "example.txt").write_text("before")
    token = patch_receipt_sink.set(lambda path, digest: store.record_patch_receipt(turn, path, digest))
    try:
        result = json.loads(patch_tool(cwd=str(tmp_path), path="example.txt", old_string="before", new_string="after"))
    finally:
        patch_receipt_sink.reset(token)
    assert result["success"] and not result["write_receipt"]["saved"]
    assert (tmp_path / "example.txt").read_text() == "after"


def test_compaction_preserves_only_real_journal_handles_across_multiple_compactions(tmp_path):
    archive = EpochArchiveStore(tmp_path / "archive.sqlite")
    handles = [archive.put("patch_write_receipts", f"receipt body {i}") for i in range(4)]
    fake = archive.put("terminal", "ordinary stdout")
    history = [{"role": "assistant", "content": "done"}] * 12
    for _ in range(2):
        compacted = compact_conversation(history, protect_tail=2, allow_deterministic_fallback=True,
                                         archive_store=archive, mmu_snapshot="Workspace ready.")
        assert compacted.compacted
        handoff = compacted.messages[0]["content"]
        assert all(h[:12] in handoff for h in handles[1:])
        assert handles[0][:12] not in handoff and fake[:12] not in handoff
        assert "receipt body" not in handoff
        history = compacted.messages + history[-8:]
