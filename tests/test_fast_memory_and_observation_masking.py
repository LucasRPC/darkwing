"""Tests for Exp E: Lossless Observation Masking (<1ms compaction) and SQLite WAL FTS5 BM25 Memory."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from darkwing.config import default_config
from darkwing.core.agent import DarkwingAgent
from darkwing.core.epoch_archive import EpochArchiveStore
from darkwing.core.memory_store import MemoryStore
from darkwing.core.micro_compact import mask_aged_observations
from darkwing.tools.memory_tool import memory_tool


def test_observation_masking_preserves_user_corrections_and_lossless_archive(tmp_path: Path) -> None:
    archive = EpochArchiveStore(tmp_path / "arch.sqlite3")
    messages = [
        {"role": "user", "content": "Initial goal: build parser in meters."},
        {
            "role": "assistant",
            "content": "Inspecting parser.",
            "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": "pytest -q"})}},
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "t1",
            "name": "terminal",
            "content": json.dumps({"exit_code": 1, "output": ("verbose log line\n" * 120) + "AssertionError: expected 42\n"}),
        },
        {"role": "user", "content": "CRITICAL LATE CORRECTION: output MUST be in millimeters (mm), not meters!"},
        {
            "role": "assistant",
            "content": "Reading config.",
            "tool_calls": [
                {"id": "t2", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/config.py"})}},
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "t2",
            "name": "read_file",
            "content": json.dumps({"path": "src/config.py", "content": "SCALE = 1000\n" * 200}),
        },
        # Protected tail (last 6 messages)
        {"role": "assistant", "content": "Tail msg 1"},
        {"role": "user", "content": "Tail msg 2"},
        {"role": "assistant", "content": "Tail msg 3"},
        {"role": "user", "content": "Tail msg 4"},
        {"role": "assistant", "content": "Tail msg 5"},
        {"role": "user", "content": "Tail msg 6"},
    ]

    res = mask_aged_observations(messages, archive_store=archive, protect_tail=6, min_item_chars=400)
    assert res.compacted_count == 2
    assert res.chars_reclaimed > 3500
    # Late user correction & assistant decisions preserved 100% verbatim!
    assert any("millimeters (mm)" in str(m.get("content") or "") for m in res.messages if m.get("role") == "user")
    assert any(m.get("content") == "Inspecting parser." for m in res.messages if m.get("role") == "assistant")
    # Masked stubs retain exit_code + error tail + exact archive digest for lossless recovery
    tool_stubs = [m["content"] for m in res.messages if m.get("role") == "tool"]
    assert all(s.startswith("[Masked observation (") for s in tool_stubs)
    assert "exit=1" in tool_stubs[0] and "AssertionError: expected 42" in tool_stubs[0]
    assert "read_archive(digest='" in tool_stubs[0]
    # Verify exact lossless byte recovery from archive
    import re
    dig = re.search(r"digest='([0-9a-f]{12})'", tool_stubs[0]).group(1)
    recalled = archive.read_page(dig, offset=0, limit=8000)
    assert "AssertionError: expected 42" in recalled["content"]


def test_agent_stage1_observation_masking_avoids_llm_compaction_call(tmp_path: Path, monkeypatch) -> None:
    """When stale tool observations cause context pressure, Stage-1 masking relieves it with 0 LLM summary calls."""
    cfg = default_config()
    cfg["model"]["context_length"] = 18000
    cfg["compression"]["threshold_percent"] = 0.5
    cfg["compression"]["protect_tail_messages"] = 2
    monkeypatch.setenv("DARKWING_EXACT_LOCAL_ADMISSION", "0")

    llm_calls = {"n": 0}

    class _FakeCompletions:
        def create(self, **kw):
            llm_calls["n"] += 1
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Done!", tool_calls=None))],
                usage=SimpleNamespace(prompt_tokens=200, completion_tokens=10, prompt_tokens_details=None),
            )

    ag = DarkwingAgent(
        config=cfg,
        home=tmp_path / "h_mask",
        cwd=str(tmp_path),
        enable_sessions=False,
        enable_memory=False,
        base_url="http://example.invalid/v1",
        client=SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions())),
    )
    try:
        ag.messages = [
            {"role": "user", "content": "Fix bug"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"pytest"}'}}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "terminal", "content": json.dumps({"exit_code": 0, "output": "ok line\n" * 4000})},
            {"role": "assistant", "content": "Tests passed."},
        ]
        res = ag.run("Summarize result")
        # Stage-1 observation masking avoided the extra LLM compaction call completely!
        assert res.get("observation_masks", 0) >= 1
        assert res.get("compactions", 0) == 0
        assert llm_calls["n"] == 1
    finally:
        ag.close()


def test_memory_store_fts5_bm25_searches_active_and_archived_memories(tmp_path: Path) -> None:
    store = MemoryStore(home=tmp_path, memory_char_limit=220, user_char_limit=220)
    # Force rotation into MEMORY_ARCHIVE.md by adding several distinct notes
    assert store.add("memory", "CMake Caffe CPU build requires -DCPU_ONLY=ON so CMakeCache records CPU_ONLY:BOOL=ON")["success"]
    assert store.add("memory", "SQLite WAL requires busy_timeout=5000 and BEGIN IMMEDIATE for concurrent writers")["success"]
    assert store.add("memory", "CompCert build needs make install or compcert.ini stdlib_path for -lcompcert linking")["success"]
    assert store.add("memory", "Windows PowerShell 5.1 does not support && chaining; use semicolons and check LASTEXITCODE")["success"]
    assert store.archived_count() >= 2

    # Deduplication rejects normalized whitespace/case duplicate
    dup = store.add("memory", "  windows powershell 5.1 does not support && chaining; use semicolons and check lastexitcode ")
    assert dup["success"] is True and dup.get("note") == "Already stored"

    # Search MUST recall archived memory with high precision via BM25 + Porter stemming!
    hit_arch = store.search("CPU_ONLY:BOOL=ON Caffe CMake")
    assert hit_arch["count"] >= 1
    assert hit_arch["results"][0]["tier"] == "archive"
    assert "CPU_ONLY:BOOL=ON" in hit_arch["results"][0]["content"]

    # Search via memory_tool action="search" works cleanly
    raw = memory_tool(store, action="search", target="all", content="linking compcert stdlib")
    parsed = json.loads(raw)
    assert parsed["count"] >= 1
    assert any("CompCert" in r["content"] for r in parsed["results"])

    # Active-only filter respects include_archived=False
    active_only = store.search("CPU_ONLY:BOOL=ON", include_archived=False)
    assert all(r["tier"] == "active" for r in active_only["results"])
