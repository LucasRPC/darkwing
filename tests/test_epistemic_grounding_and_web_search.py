"""Tests for epistemic grounding guards, transcript recall, HUD compaction truth, and opt-in web_search."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from darkwing.core.agent import DarkwingAgent
from darkwing.core.prompt_builder import build_system_prompt, luna_handoff_prompt, qwen_handoff_prompt
from darkwing.core.verifier import (
    TurnEvidenceTracker,
    check_fabricated_evidence_claim,
    format_live_hud_footer,
)
from darkwing.tools.archive_tool import read_archive_tool
from darkwing.tools.web_fetch import _select_search_sources, web_search_tool


def test_fabricated_tool_claim_guard_catches_fake_exec_and_ignores_negations_and_quotes(tmp_path: Path) -> None:
    # 1. Zero tools executed -> fabricated grep claim is caught once
    tr = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Did I say PAGE_WRITECOPY earlier?")
    nudge = check_fabricated_evidence_claim("I ran grep on the files and confirmed it wasn't there.", tr)
    assert nudge is not None
    assert "Evidence Verification Gate" in nudge
    assert "ZERO inspection/search/command tools" in nudge
    # One-shot: never loops infinitely
    assert check_fabricated_evidence_claim("I ran grep again.", tr) is None

    # 2. Negated / conditional / fenced / quoted phrasing must NOT false-positive
    tr_clean = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Check PAGE_WRITECOPY")
    safe_reply = (
        "I didn't run grep and I haven't checked the docs yet — from memory, VirtualAlloc rejects it.\n"
        "> I ran grep on the logs earlier\n"
        "```text\nI grepped the source and confirmed\n```"
    )
    assert check_fabricated_evidence_claim(safe_reply, tr_clean) is None

    # 3. Once a real evidence tool actually ran in this turn, claiming you searched/checked is allowed
    tr_real = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Check logs")
    tr_real.record_tool_result("search_files", {"query": "VirtualAlloc"}, '{"matches": []}')
    assert check_fabricated_evidence_claim("I searched the files and found no matches.", tr_real) is None


def test_false_truncation_excuse_guard_and_hud_compaction_truth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DARKWING_LIVE_HUD", "1")
    tr = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Why did you misquote me?", session_compactions=0)
    hud0 = format_live_hud_footer(
        prompt_tokens=10_000,
        context_length=128_000,
        cached_tokens=8_000,
        iteration=2,
        max_iterations=20,
        tracker=tr,
    )
    assert "compacted=0" in hud0

    nudge = check_fabricated_evidence_claim(
        "Sorry, my context was truncated so I lost your earlier quote.",
        tr,
    )
    assert nudge is not None
    assert "compacted=0" in nudge
    assert "read_archive(mode='transcript'" in nudge

    # Explicit negation must not false-positive
    tr_neg = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Was context truncated?", session_compactions=0)
    assert check_fabricated_evidence_claim("No context truncation occurred in this session.", tr_neg) is None

    # When compaction ACTUALLY happened (session_compactions > 0), mentioning compaction is truthful
    tr_comp = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Why?", session_compactions=2)
    hud2 = format_live_hud_footer(
        prompt_tokens=20_000,
        context_length=128_000,
        cached_tokens=15_000,
        iteration=2,
        max_iterations=20,
        tracker=tr_comp,
    )
    assert "compacted=2" in hud2
    assert check_fabricated_evidence_claim("My context was compacted earlier.", tr_comp) is None


def test_read_archive_transcript_mode_and_agent_evidence_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DARKWING_PREFINISH_GATE", "1")
    monkeypatch.setenv("DARKWING_INLINE_ANSWERS", "0")

    # Unit check on read_archive_tool(mode='transcript')
    entries = [
        {"turn": 1, "role": "user", "text": "Does VirtualAlloc accept PAGE_WRITECOPY?"},
        {"turn": 2, "role": "assistant", "text": "Yes, VirtualAlloc accepts PAGE_WRITECOPY."},
        {"turn": 3, "role": "user", "text": "Microsoft Learn says it is not supported!"},
    ]
    found = json.loads(
        read_archive_tool(
            None,
            mode="transcript",
            query="PAGE_WRITECOPY",
            transcript_getter=lambda: (entries, 0),
        )
    )
    assert found["compactions"] == 0
    assert found["match_count"] == 2
    assert found["matches"][0]["role"] == "user"
    assert found["matches"][1]["role"] == "assistant"

    # End-to-end DarkwingAgent test: fabricated zero-tool claim triggers one-time Evidence Verification Gate
    from types import SimpleNamespace

    calls = {"n": 0}

    class _FakeCompletions:
        def create(self, **_kwargs: Any) -> Any:
            calls["n"] += 1
            text = (
                "I grepped the transcript and my context was truncated."
                if calls["n"] == 1
                else "Correction: I did not run a search and no compaction occurred; that was unverified recall."
            )
            msg = SimpleNamespace(content=text, tool_calls=None, reasoning_content=None)
            choice = SimpleNamespace(message=msg, finish_reason="stop")
            usage = SimpleNamespace(prompt_tokens=500, completion_tokens=20, prompt_tokens_details=None)
            return SimpleNamespace(choices=[choice], usage=usage)

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))

    agent = DarkwingAgent(
        model="test-local",
        base_url="https://api.example.invalid/v1",
        cwd=str(tmp_path),
        home=tmp_path / "home",
        client=fake_client,
        auto_init_project_md=False,
    )
    res = agent.run("Explain why you said PAGE_WRITECOPY works with VirtualAlloc.")
    assert calls["n"] == 2
    assert res.get("evidence_claim_gate_triggered") is True
    assert "unverified recall" in res["final_response"]

    # Transcript search on the agent recalls both the user prompt and the corrected assistant reply
    t_res = json.loads(agent.registry.dispatch("read_archive", {"mode": "transcript", "query": "PAGE_WRITECOPY"}))
    assert t_res["compactions"] == 0
    assert t_res["match_count"] >= 1
    assert any(m["role"] == "user" and "PAGE_WRITECOPY" in m["snippet"] for m in t_res["matches"])


def test_web_search_privacy_routing_parsing_and_schema_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Privacy gates: disabled by default, blocked under [local-only]
    monkeypatch.delenv("DARKWING_WEB_FETCH", raising=False)
    monkeypatch.delenv("DARKWING_LOCAL_ONLY", raising=False)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)

    r_off = json.loads(web_search_tool("VirtualAlloc PAGE_WRITECOPY"))
    assert "disabled" in r_off["error"].lower()

    monkeypatch.setenv("DARKWING_WEB_FETCH", "1")
    r_local = json.loads(web_search_tool("VirtualAlloc PAGE_WRITECOPY", user_prompt="check docs [local-only]"))
    assert "local-only" in r_local["error"].lower()
    r_force = json.loads(web_search_tool("VirtualAlloc PAGE_WRITECOPY", force_local_only=True))
    assert "local-only" in r_force["error"].lower()

    # 2. Smart source routing
    assert _select_search_sources("VirtualAlloc PAGE_WRITECOPY") == ["ms_learn", "stackoverflow"]
    assert _select_search_sources("JavaScript AbortController fetch API") == ["mdn", "stackoverflow"]
    assert _select_search_sources("anything", domain="learn.microsoft.com") == ["ms_learn"]
    assert _select_search_sources("anything", domain="developer.mozilla.org") == ["mdn"]

    # 3. Mocked official API response parsing & deduplication
    def _fake_fetch_json(url: str, **_kw: Any) -> dict[str, Any]:
        if "learn.microsoft.com" in url:
            return {
                "results": [
                    {
                        "title": "Memory Protection Constants (WinNT.h)",
                        "url": "https://learn.microsoft.com/en-us/windows/win32/memory/memory-protection-constants",
                        "description": "<b>PAGE_WRITECOPY</b> is not supported by VirtualAlloc.",
                    }
                ]
            }
        return {
            "items": [
                {
                    "title": "VirtualAlloc &amp; PAGE_WRITECOPY question",
                    "link": "https://stackoverflow.com/questions/12345/virtualalloc",
                    "is_answered": True,
                    "score": 42,
                    "tags": ["winapi", "virtualalloc"],
                }
            ]
        }

    monkeypatch.setattr("darkwing.tools.web_fetch._fetch_json_public", _fake_fetch_json)
    res = json.loads(web_search_tool("VirtualAlloc PAGE_WRITECOPY", max_results=4))
    assert res["sources"] == ["ms_learn", "stackoverflow"]
    assert len(res["results"]) == 2
    assert res["results"][0]["source"] == "ms_learn"
    assert "<b>" not in res["results"][0]["snippet"]
    assert "&amp;" not in res["results"][1]["title"]
    assert "web_fetch" in res["hint"]

    # 4. Registry promotes web_search + web_fetch into active schemas ONLY when /web on and not local-only
    agent = DarkwingAgent(
        model="test-local",
        base_url="https://api.example.invalid/v1",
        cwd=str(tmp_path),
        home=tmp_path / "home",
        auto_init_project_md=False,
    )
    hot_on = {s["function"]["name"] for s in agent.registry.active_schemas()}
    assert "web_search" in hot_on and "web_fetch" in hot_on

    agent.registry.force_local_only = True
    hot_local = {s["function"]["name"] for s in agent.registry.active_schemas()}
    assert "web_search" not in hot_local and "web_fetch" not in hot_local

    agent.registry.force_local_only = False
    monkeypatch.setenv("DARKWING_WEB_FETCH", "0")
    hot_off = {s["function"]["name"] for s in agent.registry.active_schemas()}
    assert "web_search" not in hot_off and "web_fetch" not in hot_off


def test_system_prompt_includes_epistemic_calibration_and_keeps_handoffs(tmp_path: Path) -> None:
    sp = build_system_prompt(cwd=str(tmp_path))
    assert "Separate verified evidence from memory" in sp
    assert "read_archive(mode='transcript')" in sp
    assert "compacted>0" in sp
    assert qwen_handoff_prompt(sp) != sp
    assert luna_handoff_prompt(sp) != sp


def test_bg_notification_label_and_read_archive_bg_job_id_hint(tmp_path: Path) -> None:
    from darkwing.core.agent import _format_bg_notifications
    from darkwing.core.epoch_archive import EpochArchiveStore

    note = _format_bg_notifications([{"job_id": "bg_1971479c", "command": "echo hi", "exit_code": 0, "elapsed_s": 12.0, "output": "hi"}])
    assert "Harness System Event" in note and "NOT typed by the user" in note

    store = EpochArchiveStore(tmp_path / "arch.sqlite3")
    err = json.loads(read_archive_tool(store, mode="read", digest="bg_1971479c"))
    assert "process_manage" in err["error"] and "bg_1971479c" in err["error"]

    # Registry dispatch accepts memory(action='search', query=...) alias and auto-routes read_archive(digest='bg_...')
    ag = DarkwingAgent(
        model="test-local",
        base_url="https://api.example.invalid/v1",
        cwd=str(tmp_path),
        home=tmp_path / "home",
        auto_init_project_md=False,
    )
    try:
        ag.registry.dispatch("memory", {"action": "add", "target": "archive", "content": "VirtualAlloc rejects PAGE_WRITECOPY"})
        sr = json.loads(ag.registry.dispatch("memory", {"action": "search", "query": "PAGE_WRITECOPY"}))
        assert "error" not in sr
        assert sr.get("results") or sr.get("matches") is not None

        bg_res = json.loads(ag.registry.dispatch("read_archive", {"digest": "bg_deadbeef"}))
        # Auto-routed to terminal_mgr.manage_process('output', job_id='bg_deadbeef') instead of archive digest error
        assert "archive digest" not in str(bg_res.get("error") or "").lower()
    finally:
        ag.close()

