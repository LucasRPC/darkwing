"""Fault injection through normal agent dispatch; the subprocess dies during the actual write."""

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from darkwing.core.agent import DarkwingAgent
from darkwing.core.compactor import compact_conversation
from darkwing.core.sessions import SessionStore
from darkwing.core.verifier import TurnEvidenceTracker
from darkwing.tools.patch_publication import prepared_write_journal, publish_patch


def crash_worker(home, project, route, content):
    target = project / "release.cfg"
    before = target.read_text()
    real_open = Path.open

    class KillOnWrite:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.stream.close()

        def __getattr__(self, key):
            return getattr(self.stream, key)

        def write(self, data):
            self.stream.write(data[:7])
            os._exit(77)

    def interrupted_open(path, *args, **kwargs):
        stream = real_open(path, *args, **kwargs)
        if path == target and kwargs.get("buffering") == 0:
            return KillOnWrite(stream)
        return stream

    Path.open = interrupted_open
    name = route
    if route == "patch":
        args = {"path": target.name, "old_string": before, "new_string": content}
    elif route == "code_mode":
        args = {"code": f"dw.write({target.name!r}, {content!r})"}
    else:
        args = {"path": target.name, "content": content}
    call = {"id": "update", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    agent = DarkwingAgent(home=home, cwd=str(project), session_id="release-edit", enable_memory=False)
    agent._call_model = lambda **_: (
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"prompt_tokens": 1, "completion_tokens": 1, "cached_tokens": 0},
    )
    agent.run("Apply the approved release configuration.", max_iterations=1)


@pytest.mark.parametrize("route", ["patch", "write_file", "code_mode"])
def test_resume_identifies_only_its_prepared_write_after_process_death(tmp_path, monkeypatch, route):
    monkeypatch.setenv("DARKWING_EXPERIMENTAL_TOOL_RECOVERY", "1")
    project = tmp_path / "project"
    project.mkdir()
    target = project / "release.cfg"
    before = b"old configuration"
    desired = b"intended configuration"
    target.write_bytes(before)
    alias = project / "alias"
    os.link(target, alias)
    home = tmp_path / "home"
    result = subprocess.run(
        [sys.executable, "-c", "import runpy,sys; from pathlib import Path; "
         "runpy.run_path(sys.argv[1])['crash_worker'](Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],sys.argv[5])",
         str(Path(__file__).resolve()), str(home), str(project), route, desired.decode()],
        cwd=Path(__file__).resolve().parents[1], timeout=25, capture_output=True,
    )
    assert result.returncode == 77, result.stderr.decode(errors="replace")
    assert alias.read_bytes() == desired[:7] + before[7:]
    bundle, = project.glob(".darkwing-patch-*")
    (project / ".darkwing-patch-decoy").mkdir()
    alias.write_bytes(b"independent edit")
    agent = DarkwingAgent(home=home, cwd=str(project), enable_memory=False)
    try:
        assert agent.load_session("release-edit")
        note = agent.messages[-1]["content"]
        row, = json.loads(note.splitlines()[-1])
        assert Path(row["target"]) == target and Path(row["directory"]) == bundle
        assert "decoy" not in note and "Completion and the current target contents are unknown" in note
        for name, payload in (("original", before), ("new", desired)):
            assert (bundle / name).read_bytes() == payload
            assert row[name + "_sha256"] == hashlib.sha256(payload).hexdigest()
        assert os.path.samefile(alias, target) and target.read_bytes() == b"independent edit"
        assert agent.load_session("release-edit") and len(agent.messages) == 2
        history = agent.messages + [{"role": "assistant", "content": "Other work."}] * 10
        result = compact_conversation(history, protect_tail=2, allow_deterministic_fallback=True,
                                      mmu_snapshot="Workspace ready.", archive_store=agent.archive_store)
        assert result.compacted and "[Patch writer evidence]" not in result.messages[0]["content"]
        assert not agent.archive_store.list_entries(limit=1, tool_name="patch_write_receipts")
        lookup = json.loads(agent.registry.dispatch("read_archive", {"mode": "locate", "query": target.name}))
        handle = next(item["digest"] for item in lookup["matches"] if item["tool_name"] == "prepared_in_place_writes")
        receipt = agent.registry.dispatch("read_archive", {"digest": handle})
        journal = json.loads(json.loads(receipt)["content"])
        assert journal["preparations"] == [row] and "writes" not in journal
        tracker = TurnEvidenceTracker(str(project), "Recover the interrupted edit")
        tracker.record_tool_result("read_archive", {"digest": handle}, receipt)
        assert tracker.edited_files == [] and tracker.terminal_runs == []
        assert not agent.mmu.get_read_files()
        assert "Modified files: (none yet)" in agent.mmu.compile_world_state().splitlines()
        with sqlite3.connect(agent.session_store.db_path) as conn:
            assert not conn.execute("SELECT * FROM pending_in_place_writes").fetchall()
    finally:
        agent.close()


def test_preparation_database_failure_precedes_mutation_and_success_retires_record(tmp_path):
    store = SessionStore(tmp_path / "sessions.sqlite3")
    turn = store.checkpoint_intent("session", "edit", "write_file", model="test", cwd=str(tmp_path))
    path = tmp_path / "release.cfg"
    path.write_bytes(b"original")
    os.link(path, tmp_path / "alias")
    for active_turn in ("missing", turn):
        token = prepared_write_journal.set(lambda data: store.journal_prepared_write(active_turn, data))
        try:
            if active_turn == "missing":
                with pytest.raises(OSError, match="journaled"):
                    publish_patch(path, b"updated", path.stat())
                assert path.read_bytes() == b"original"
            else:
                assert publish_patch(path, b"updated", path.stat()) == "in_place_hardlink"
                assert path.read_bytes() == b"updated"
        finally:
            prepared_write_journal.reset(token)
        assert not list(tmp_path.glob(".darkwing-patch-*"))
        with sqlite3.connect(store.db_path) as conn:
            assert not conn.execute("SELECT * FROM pending_in_place_writes").fetchall()
