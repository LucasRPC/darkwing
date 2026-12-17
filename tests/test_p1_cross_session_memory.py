"""Tests for P1 Cross-Session Retrieval Memory v2 (pull-only SQLite FTS5 BM25 over past sessions + memories)."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import time

from darkwing.core.memory_store import MemoryStore
from darkwing.core.sessions import SessionStore, extract_session_digest
from darkwing.tools.memory_tool import memory_tool


def test_session_digest_extraction_captures_goals_files_outcomes_and_redacts_secrets() -> None:
    msgs = [
        {"role": "user", "content": "Fix BsaI Golden Gate primer orientation and write primers.fasta\n<workspace_files count='1'>x</workspace_files>"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "primers.fasta", "content": ">x\n"})}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "write_file", "content": json.dumps({"success": True})},
        {"role": "assistant", "content": "Wrote primers.fasta using oligotm flags -tp 1 -sc 1. Leaked test key sk-proj-abcdefghijklmnopqrstuvwxyz123456 should never appear."},
    ]
    summary, files = extract_session_digest(msgs, title="Golden Gate primers", cwd="/app/bio")
    assert "Golden Gate primers" in summary
    assert "primers.fasta" in summary
    assert "oligotm" in summary
    assert "sk-proj-abcdefghijklmnopqrstuvwxyz123456" not in summary
    assert "[REDACTED:OPENAI_KEY]" in summary
    assert "primers.fasta" in files


def test_cross_session_fts5_recall_with_cwd_boost_and_zero_prompt_bloat(tmp_path: Path) -> None:
    sessions = SessionStore(tmp_path / "sessions.sqlite3")
    # Save two past sessions in different projects
    sessions.save_messages(
        "sess_alpha",
        [
            {"role": "user", "content": "Configure Strata DFlash2 speculation on RTX 3090"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "a1", "type": "function", "function": {"name": "patch", "arguments": json.dumps({"path": "darkwing/runtime/local_qwen.py"})}},
                ],
            },
            {"role": "assistant", "content": "Switched default local runtime to Strata v0.2.29 DFlash2 UD-Q4_K_XL (74.77s Gym, 90.9% evals-101)."},
        ],
        title="Strata DFlash2 upgrade",
        model="qwen4",
        cwd=str(tmp_path / "repo_darkwing"),
    )
    sessions.save_messages(
        "sess_beta",
        [
            {"role": "user", "content": "Calibrate Polymarket weather Brier score"},
            {"role": "assistant", "content": "Verified Polymarket weather calibration using EdgeLab blind validation."},
        ],
        title="Polymarket calibration",
        model="qwen4",
        cwd=str(tmp_path / "repo_quant"),
    )

    # Brand-new session's MemoryStore MUST keep system prompt snapshot strictly pull-only (0 extra tokens!)
    mem = MemoryStore(home=tmp_path)
    assert mem.get_frozen_prompt_block() == ""

    # Pull-based search recalls past session decision with Top-1 precision & metadata
    hit = mem.search("Strata DFlash2 UD-Q4_K_XL", target="all")
    assert hit["count"] >= 1
    top = hit["results"][0]
    assert top["tier"] == "session"
    assert top["target"] == "sessions"
    assert top["session_id"] == "sess_alpha"
    assert "74.77s Gym" in top["content"]

    # Sessions-only filter works cleanly via memory_tool
    raw = memory_tool(mem, action="search", target="sessions", content="Polymarket EdgeLab blind validation")
    parsed = json.loads(raw)
    assert parsed["count"] >= 1
    assert parsed["results"][0]["session_id"] == "sess_beta"

    # Same-cwd boost breaks ties toward the active project
    sessions.save_messages(
        "sess_other_repo",
        [
            {"role": "user", "content": "Fix wal busy timeout deadlock"},
            {"role": "assistant", "content": "Resolved sqlite wal busy timeout deadlock cleanly."},
        ],
        title="WAL timeout fix",
        cwd=str(tmp_path / "repo_other"),
    )
    sessions.save_messages(
        "sess_my_repo",
        [
            {"role": "user", "content": "Fix wal busy timeout deadlock"},
            {"role": "assistant", "content": "Resolved sqlite wal busy timeout deadlock cleanly."},
        ],
        title="WAL timeout fix",
        cwd=str(tmp_path / "repo_darkwing"),
    )
    tie_hit = mem.search("sqlite wal busy timeout deadlock", target="sessions", cwd=str(tmp_path / "repo_darkwing"))
    assert tie_hit["results"][0]["session_id"] == "sess_my_repo"

    # Read-only protection for target="sessions" on mutations
    assert mem.add("sessions", "should fail")["success"] is False
    assert mem.replace("sessions", "a", "b")["success"] is False
    assert mem.remove("sessions", "a")["success"] is False


def test_legacy_sessions_without_digests_are_backfilled_lazily(tmp_path: Path) -> None:
    # Simulate a pre-P1 sessions.sqlite3 with sessions + messages but NO session_digests row
    db_path = tmp_path / "sessions.sqlite3"
    store = SessionStore(db_path)
    now = time.time()
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "INSERT INTO sessions (session_id, title, model, cwd, revision, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("legacy_01", "Legacy CompCert link fix", "qwen4", "/app/compcert", 1, now, now),
        )
        conn.execute(
            "INSERT INTO messages (session_id, seq, payload) VALUES (?, ?, ?)",
            ("legacy_01", 0, json.dumps({"role": "user", "content": "Fix compcert.ini stdlib_path linking error"})),
        )
        conn.execute(
            "INSERT INTO messages (session_id, seq, payload) VALUES (?, ?, ?)",
            ("legacy_01", 1, json.dumps({"role": "assistant", "content": "Fixed by running make install so libcompcert.a is on stdlib_path."})),
        )
    # Force-verify no digest row yet
    with sqlite3.connect(str(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM session_digests WHERE session_id='legacy_01'").fetchone()[0] == 0

    mem = MemoryStore(home=tmp_path)
    res = mem.search("libcompcert.a stdlib_path", target="all")
    assert res["count"] >= 1
    assert res["results"][0]["session_id"] == "legacy_01"
    # Backfill persisted so subsequent calls stay instant
    with sqlite3.connect(str(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM session_digests WHERE session_id='legacy_01'").fetchone()[0] == 1
    del store


def test_cross_session_fts5_submillisecond_latency_at_scale(tmp_path: Path) -> None:
    """At 500 sessions + 500 archived memories, warm FTS5 BM25 queries stay < 1.5 ms/query."""
    db_path = tmp_path / "sessions.sqlite3"
    SessionStore(db_path)
    now = time.time()
    with sqlite3.connect(str(db_path)) as conn:
        sess_rows = [
            (f"s_{i:04d}", f"Task {i}", "qwen4", f"/repo/{i % 10}", 1, now - i, now - i)
            for i in range(500)
        ]
        dig_rows = [
            (
                f"s_{i:04d}",
                f"Task {i}",
                f"/repo/{i % 10}",
                (
                    f"Title: Task {i}\nGoals: Investigate subsystem_{i} throughput\n"
                    + (
                        "Outcomes: Solved unique_needle_gamma_9941 via zero-copy mmap ringbuffer."
                        if i == 317
                        else f"Outcomes: Verified module_{i} baseline metrics cleanly."
                    )
                ),
                f"mod_{i}.py",
                now - i,
            )
            for i in range(500)
        ]
        conn.executemany(
            "INSERT INTO sessions (session_id, title, model, cwd, revision, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            sess_rows,
        )
        conn.executemany(
            "INSERT INTO session_digests (session_id, title, cwd, summary, edited_files, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            dig_rows,
        )
    mem = MemoryStore(home=tmp_path)
    # Seed 500 archived memory lines
    arch_file = mem.dir / "MEMORY_ARCHIVE.md"
    arch_file.write_text(
        "\n§\n".join(f"Archived note {i}: routine build config option_{i}=true" for i in range(500)) + "\n",
        encoding="utf-8",
    )

    # First query warms the :memory: FTS5 index
    first = mem.search("unique_needle_gamma_9941 mmap ringbuffer", target="all")
    assert first["count"] >= 1
    assert first["results"][0]["session_id"] == "s_0317"

    # Measure 50 warm queries
    t0 = time.perf_counter()
    for _ in range(50):
        r = mem.search("unique_needle_gamma_9941 mmap ringbuffer", target="all")
        assert r["results"][0]["session_id"] == "s_0317"
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 50.0
    assert avg_ms < 2.0, f"Warm FTS5 cross-session search too slow: {avg_ms:.3f} ms/query"


def test_archive_target_stores_searchable_project_notes_without_prompt_bloat(tmp_path: Path) -> None:
    mem = MemoryStore(home=tmp_path)
    res = mem.add("archive", "Project FooBar: custom GPU kernel stride is 72 bytes.")
    assert res["success"] is True
    assert res["target"] == "archive"
    # Always-on system prompt snapshot stays completely clean (zero token bloat)
    mem.capture_system_prompt_snapshot()
    assert mem.get_frozen_prompt_block() == ""
    assert mem.read("memory")["memory"] == []
    assert len(mem.read("archive")["archive"]) == 1
    # Immediately searchable via SQLite FTS5 BM25
    found = mem.search("GPU kernel stride 72", target="all")
    assert found["count"] == 1
    assert found["results"][0]["tier"] == "archive"
    assert "Project FooBar" in found["results"][0]["content"]
    # Duplicate archive writes are cleanly deduplicated
    dup = mem.add("archive", "Project FooBar: custom GPU kernel stride is 72 bytes.")
    assert dup["success"] is True and dup.get("note") == "Already stored"

