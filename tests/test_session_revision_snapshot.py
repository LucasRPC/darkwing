import sqlite3

from darkwing.core.agent import DarkwingAgent
from darkwing.core.sessions import SessionStore


def test_concurrent_compaction_after_save_preserves_new_transcript(tmp_path, monkeypatch):
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), enable_memory=False)
    store = agent.session_store
    sid = agent.settings.session_id
    other = SessionStore(store.db_path)
    summary = {"role": "assistant", "content": "[Compacted session context] Keep the corrected unit."}
    completed = []

    class InterleavedSave(sqlite3.Connection):
        writing_transcript = False

        def execute(self, sql, *args, **kwargs):
            if sql.startswith("DELETE FROM messages"):
                self.writing_transcript = True
            return super().execute(sql, *args, **kwargs)

        def close(self):
            super().close()
            if self.writing_transcript and not completed:
                other.save_messages(sid, [summary])
                completed.append(True)

    def connect():
        conn = sqlite3.connect(store.db_path, factory=InterleavedSave)
        conn.row_factory = sqlite3.Row
        return conn

    monkeypatch.setattr(store, "_connect", connect)
    monkeypatch.setattr(agent, "_call_model", lambda **kwargs: (
        {"role": "assistant", "content": "Acknowledged."},
        {"prompt_tokens": 10, "completion_tokens": 2, "cached_tokens": 0},
    ))
    try:
        agent.run("Remember the original unit.")
        assert completed and other.load_messages(sid) == [summary]
        result = agent.run("Record the follow-up.")
        saved = other.load_messages(sid)
        assert not result.get("session_conflict")
        assert saved[0] == summary
        assert [m["content"] for m in saved[1:]] == ["Record the follow-up.", "Acknowledged."]
    finally:
        agent.close()


def test_revision_and_messages_read_from_one_snapshot(tmp_path, monkeypatch):
    store = SessionStore(tmp_path / "sessions.sqlite")
    with sqlite3.connect(store.db_path) as db:
        db.execute("PRAGMA journal_mode=WAL")
    other = SessionStore(store.db_path)
    sid = store.create_session()
    old = [{"role": "user", "content": "old"}]
    new = old + [{"role": "assistant", "content": "new"}]
    store.save_messages(sid, old)
    revision = store.get_session(sid)["revision"]

    class InterleavedRead(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if sql.lstrip().startswith("SELECT payload"):
                other.save_messages(sid, new)
            return super().execute(sql, *args, **kwargs)

    def connect():
        conn = sqlite3.connect(store.db_path, factory=InterleavedRead)
        conn.row_factory = sqlite3.Row
        return conn

    monkeypatch.setattr(store, "_connect", connect)
    assert store.load_messages_with_revision(sid) == (old, revision)
    assert other.load_messages_with_revision(sid) == (new, revision + 1)


def test_resume_uses_the_workspace_from_the_same_revision(tmp_path, monkeypatch):
    folders = [tmp_path / name for name in ("first", "second")]
    for folder in folders:
        folder.mkdir()
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), enable_memory=False, client=object())
    store = agent.session_store
    old = [{"role": "user", "content": "first"}]
    new = [{"role": "user", "content": "second"}]
    store.save_messages_with_revision("s", old, cwd=str(folders[0]), open_pages={"first.html"})
    other = SessionStore(store.db_path)
    count = []

    class InterleavedRead(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if sql.lstrip().startswith("SELECT payload") and len(count) == 1:
                other.create_session(session_id="s", cwd=str(folders[1]))
                other.save_messages_with_revision("s", new, cwd=str(folders[1]), expected_revision=1,
                                                  open_pages={"second.html"})
            return super().execute(sql, *args, **kwargs)

    def connect():
        count.append(1)
        conn = sqlite3.connect(store.db_path, factory=InterleavedRead)
        conn.row_factory = sqlite3.Row
        return conn

    monkeypatch.setattr(store, "_connect", connect)
    try:
        for i, messages in enumerate((old, new)):
            assert agent.load_session("s")
            assert agent.messages == messages
            assert agent._session_revision == i + 1
            assert agent._open_pages == {folders[i].name + ".html"}
            assert agent.cwd == agent.registry.cwd == str(folders[i].resolve())
            assert len(count) == i + 1
    finally:
        agent.close()


def test_append_writes_only_new_rows_and_compaction_replaces_history(tmp_path):
    store = SessionStore(tmp_path / "sessions.sqlite")
    sid = store.create_session()
    original = [{"role": "user", "content": str(i)} for i in range(40)]
    store.save_messages(sid, original)
    with sqlite3.connect(store.db_path) as db:
        db.executescript("""
            CREATE TABLE edits(kind TEXT);
            CREATE TRIGGER count_delete AFTER DELETE ON messages BEGIN INSERT INTO edits VALUES ('delete'); END;
            CREATE TRIGGER count_insert AFTER INSERT ON messages BEGIN INSERT INTO edits VALUES ('insert'); END;
        """)
        turn = original + [{"role": "assistant", "content": "finished"}]
        assert store.save_messages_with_revision(sid, turn) == (turn, 2)
        assert db.execute("SELECT kind FROM edits").fetchall() == [("insert",)]
        assert store.save_messages_with_revision(sid, original, expected_revision=1) == (turn, 2)
        summary = [{"role": "assistant", "content": "[Compacted session context] finished"}]
        store.save_messages(sid, summary, expected_revision=2)
        assert store.load_messages_with_revision(sid) == (summary, 3)
        assert db.execute("SELECT count(*) FROM edits WHERE kind='delete'").fetchone()[0] == len(turn)


def test_append_repairs_sparse_sequences_and_malformed_legacy_rows(tmp_path):
    store = SessionStore(tmp_path / "sessions.sqlite")
    sid = store.create_session()
    original = [{"role": "user", "content": "keep"}]
    store.save_messages(sid, original)
    with sqlite3.connect(store.db_path) as db:
        db.execute("UPDATE messages SET seq=4 WHERE session_id=?", (sid,))
        db.execute("INSERT INTO messages(session_id,seq,payload) VALUES(?,2,'invalid')", (sid,))
    new = original + [{"role": "assistant", "content": "another"}]
    assert store.save_messages_with_revision(sid, new) == (new, 2)
    assert store.load_messages_with_revision(sid) == (new, 2)
    with sqlite3.connect(store.db_path) as db:
        assert db.execute("SELECT seq FROM messages ORDER BY seq").fetchall() == [(0,), (1,)]


def test_empty_stale_snapshot_preserves_new_turn_but_current_revision_can_clear(tmp_path):
    store = SessionStore(tmp_path / "sessions.sqlite")
    sid = store.create_session()
    turn = [{"role": "user", "content": "completed by the other client"}]
    store.save_messages(sid, turn, expected_revision=0)
    assert store.save_messages_with_revision(sid, [], expected_revision=0) == (turn, 1)
    assert store.load_messages_with_revision(sid) == (turn, 1)
    assert store.save_messages_with_revision(sid, [], expected_revision=1) == ([], 2)


def test_saved_transcript_preserves_changed_json_type(tmp_path):
    store = SessionStore(tmp_path / "sessions.sqlite")
    sid = store.create_session()
    store.save_messages(sid, [{"role": "tool", "content": {"verified": 1}}])
    updated = [{"role": "tool", "content": {"verified": True}}, {"role": "assistant", "content": "done"}]
    store.save_messages(sid, updated)
    assert store.load_messages(sid)[0]["content"]["verified"] is True
