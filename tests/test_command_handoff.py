"""A command's position relative to a write survives context pressure."""

import json

import pytest

from darkwing.core.compactor import compact_conversation
from darkwing.core.epoch_archive import EpochArchiveStore, pack_aged_tool_results
from darkwing.core.micro_compact import mask_aged_observations


@pytest.mark.parametrize("mmu", ["", "Modified files: app.py"])
@pytest.mark.parametrize("stage", ["full", "mask", "epoch"])
def test_command_order_after_compaction(tmp_path, mmu, stage):
    store = EpochArchiveStore(tmp_path / "archive.db")
    msgs = [{"role": "user", "content": "Fix parser"}]
    events = [
        ("terminal", {"command": "pytest old"}, {"exit_code": 0}),
        ("code_mode", {}, {"ok": True, "files_modified": ["app.py"], "commands_before_last_edit": 1,
                           "commands_run": [{"command": "pytest first", "exit_code": 0},
                                            {"command": "pytest second", "exit_code": 1, "tail": "bad units"}]}),
        ("patch", {"path": "app.py"}, {"success": False, "error": "no match"}),
    ]
    for i, (name, args, result) in enumerate(events):
        fn = {"name": name, "arguments": json.dumps(args)}
        msgs.append({"role": "assistant", "tool_calls": [{"id": str(i), "function": fn}]})
        text = json.dumps(dict(result, output="x" * 2000)) + "\n[hud: 10%]"
        msgs.append({"role": "tool", "name": name, "tool_call_id": str(i), "content": text})
    msgs.extend([{"role": "user", "content": "Keep unicode"}, {"role": "assistant", "content": "OK"}])
    if stage == "mask":
        msgs = mask_aged_observations(msgs, store, protect_tail=2).messages
    if stage == "epoch":
        msgs = pack_aged_tool_results(msgs, store, protect_tail=2, min_item_chars=800, epoch_trigger_chars=1000).messages
    res = compact_conversation(msgs, mmu_snapshot=mmu, protect_tail=2, archive_store=store)
    assert res.compacted and res.api_calls == 0
    summary = res.messages[0]["content"]
    before = next(line for line in summary.splitlines() if "Before last edit" in line)
    after = next(line for line in summary.splitlines() if "After last edit" in line)
    assert "pytest old" in before and "pytest first" in before
    assert "pytest second" in after and "exit=1" in after and "bad units" in summary
    assert "pytest first" not in after and "pytest old" not in after
    if stage != "full":
        assert store.list_entries()[0]["digest"] in summary
