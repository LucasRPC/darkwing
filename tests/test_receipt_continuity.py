"""The same action should have the same meaning after paging, masking and resume."""

import json
import re

import pytest

from darkwing.core.epoch_archive import EpochArchiveStore, pack_aged_tool_results
from darkwing.core.micro_compact import (
    build_working_state_brief,
    mask_aged_observations,
    micro_compact_superseded_reads,
)
from darkwing.core.mmu import SQLiteMMUStore, decode_tool_receipt
from darkwing.core.trace_refiner import analyze_message_trace
from darkwing.core.verifier import TurnEvidenceTracker
from darkwing.tools.registry import ToolRegistry
from darkwing.tools.terminal_tool import TerminalManager


def history(*events):
    msgs = [{"role": "user", "content": "Fix parser"}]
    for i, (name, args, result) in enumerate(events):
        fn = {"name": name, "arguments": json.dumps(args)}
        msgs.append({"role": "assistant", "tool_calls": [{"id": str(i), "function": fn}]})
        text = result if isinstance(result, str) else json.dumps(result) + "\n[clock: 2s]\n[hud: 5%]"
        msgs.append({"role": "tool", "tool_call_id": str(i), "name": name, "content": text})
    return msgs + [{"role": "user", "content": "Keep unicode"}, {"role": "assistant", "content": "OK"}]


FILE = {"path": "app.py"}
READ = ("read_file", FILE, {"content": "a" * 6000, "start_line": 1, "end_line": 100, "total_lines": 100})


@pytest.mark.parametrize("later,fold", [
    (("patch", FILE, {"success": True}), 1),
    (("patch", FILE, {"error": "no match"}), 0),
    (("write_file", FILE, {"success": False}), 0),
    (("patch", FILE, {"success": False, "savepoint_rollbacks": ["app.py"]}), 0),
    (("patch", FILE, '{"success":true} trailing junk'), 0),
    (("read_file", FILE, {"error": "missing"}), 0),
    (("read_file", FILE, {"content": "end", "start_line": 80, "end_line": 100, "total_lines": 100}), 0),
    (("read_file", FILE, {"content": "a", "truncated": True}), 0),
    (("read_file", {"paths": ["app.py", "b"]}, {"files": [{"error": "missing"}, {"path": "b", "content": "b"}]}), 0),
    (("read_file", FILE, {"content": "all", "start_line": 1, "end_line": 100, "total_lines": 100}), 1),
    (("tool_call", {"name": "code_mode", "arguments": {}}, {"ok": False, "files_modified": ["app.py"]}), 1),
])
def test_only_real_replacements_displace_a_read(later, fold):
    msgs = history(READ, later)
    result = micro_compact_superseded_reads(msgs, protect_tail=2)
    assert result.compacted_count == fold
    assert result.messages[-2:] == msgs[-2:]
    assert "a" * 6000 in msgs[2]["content"]


@pytest.mark.parametrize("stage", ["original", "mask", "epoch"])
def test_history_preserves_decisions(tmp_path, stage):
    msgs = history(
        ("patch", FILE, {"error": "no match", "detail": "x" * 1600}),
        ("tool_call", {"name": "code_mode", "arguments": {}},
         {"ok": False, "output": "x" * 1600, "files_modified": ["real.py"], "error": "late fault"}),
        ("terminal", {"command": "pytest"}, {"output": "x" * 1600 + "\nwrong units", "exit_code": 17}),
        ("memory", {"action": "add", "content": "fiction"}, {"success": False, "error": "full"}),
    )
    if stage != "original":
        store = EpochArchiveStore(tmp_path / "history.db")
        if stage == "mask":
            result = mask_aged_observations(msgs, store, protect_tail=2)
        else:
            result = pack_aged_tool_results(msgs, store, min_item_chars=800, epoch_trigger_chars=1000, protect_tail=2)
        assert result.chars_reclaimed > 3000
        msgs = result.messages
    brief = build_working_state_brief(msgs)
    assert "- Edited files: real.py" in brief.splitlines()
    assert "no match" in brief and "late fault" in brief
    assert "exit=17" in brief and "wrong units" in brief
    assert "fiction" not in brief and "Keep unicode" in brief


@pytest.mark.parametrize("store_enabled", [True, False])
def test_archive_examples_cannot_replace_exact_recall(tmp_path, store_enabled):
    example = "read_archive(digest='123456abcdef')" + "x" * 1200
    msgs = history(("read_file", FILE, {"content": example}))
    store = EpochArchiveStore(tmp_path / "history.db") if store_enabled else None
    result = mask_aged_observations(msgs, store, protect_tail=2)
    if not store_enabled:
        assert result.messages is msgs
        return
    stub = result.messages[2]["content"]
    assert stub.startswith("[Masked observation")
    digest = re.search(r"digest='([0-9a-f]+)'", stub)[1]
    assert store.read_page(digest)["content"] == msgs[2]["content"]


def test_partial_code_mode_write_survives_restart(tmp_path):
    db = dict(session_db_path=tmp_path / "state.db", scar_db_path=tmp_path / "scar.db")
    mmu = SQLiteMMUStore(**db)
    terminal = TerminalManager(cwd=tmp_path)
    try:
        registry = ToolRegistry(cwd=str(tmp_path), terminal_mgr=terminal, allow_delegate=False, mmu=mmu)
        args = {"code": "dw.write('real.py', 'x = 1'); raise ValueError('late fault')"}
        receipt = registry.dispatch("tool_call", {"name": "code_mode", "arguments": args})
        evidence = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Fix parser")
        evidence.record_tool_result("code_mode", args, receipt)
        assert (tmp_path / "real.py").read_text() == "x = 1"
        assert evidence.last_write_paths == ["real.py"]
        mmu.intercept_tool_result("patch", FILE, '{"success":false}')
    finally:
        terminal.cleanup()
        mmu.close()
    restored = SQLiteMMUStore(**db)
    try:
        assert "Modified files: real.py" in restored.compile_world_state().splitlines()
    finally:
        restored.close()


@pytest.mark.parametrize("payload,failed", [
    ({"exit_code": 0, "error": None}, False),
    ({"output": "x" * 1800, "exit_code": 17}, True),
    ({"exit_code": 0, "reported_test_failure": True}, True),
    ({"exit_code": 0, "output": "OK"}, False),
])
def test_refine_uses_outcomes(payload, failed):
    event = ("terminal", {"command": "pytest"}, payload)
    report = analyze_message_trace(history(event, event), source_id="history")
    assert ("repeated_tool_error" in report["tags"]) is failed


def test_history_annotations_are_not_live_evidence():
    assert not decode_tool_receipt('{"success":true}\n[hud: annotation]')
