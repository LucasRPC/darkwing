"""An archive transaction must preserve every distinct layer of evidence."""

import json

import pytest

from darkwing.core.epoch_archive import EpochArchiveStore, pack_aged_tool_results
from darkwing.core.micro_compact import build_working_state_brief, mask_aged_observations


def messages(content):
    return [{"role": "user", "content": "Check"},
            {"role": "tool", "name": "terminal", "content": content},
            {"role": "tool", "name": "terminal", "content": content + " "},
            {"role": "user", "content": "Next"}, {"role": "assistant", "content": "OK"}]


@pytest.mark.parametrize("partial", [True, False])
def test_unconfirmed_batch_preserves_originals(partial):
    class Incomplete:
        def put_many(self, items):
            if partial:
                return ["a" * 64]
            raise OSError("disk full")

    msgs = messages("x" * 25000)
    assert pack_aged_tool_results(msgs, Incomplete(), protect_tail=2).messages is msgs
    assert mask_aged_observations(msgs, Incomplete(), protect_tail=2).messages is msgs


def test_compaction_keeps_both_execution_output_and_wrapping_receipt(tmp_path):
    store = EpochArchiveStore(tmp_path / "archive.db")
    execution = store.put("terminal", "full log")[:12]
    receipt = json.dumps({"exit_code": 0, "output": "preview" * 4000, "archive_digest": execution})
    result = pack_aged_tool_results(messages(receipt), store, protect_tail=2)
    assert result.archived_count == 2
    assert len(set(result.digests)) == 2
    brief = build_working_state_brief(result.messages, mmu_snapshot="state")
    assert execution in brief and store.read_page(execution)["content"] == "full log"
    for i, digest in enumerate(result.digests):
        assert digest[:12] in brief
        assert store.read_page(digest, limit=40000)["content"] == receipt + " " * i
