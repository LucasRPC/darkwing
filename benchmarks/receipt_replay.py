"""Offline 100-event replay. Pass the source tree to measure as the first argument."""

import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

sys.path.insert(0, str(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()))
from darkwing.core.epoch_archive import EpochArchiveStore, pack_aged_tool_results  # noqa: E402
from darkwing.core.micro_compact import (  # noqa: E402
    build_working_state_brief, mask_aged_observations, micro_compact_superseded_reads,
)


def replay():
    messages = [{"role": "user", "content": "Repair parser"}]
    for i in range(25):
        path = {"path": f"src/{i}.py"}
        for name, args, data in (
            ("read_file", path, {"content": str(i) + "a" * 6000}),
            ("patch", path, {"success": True} if i % 2 else {"error": "no match"}),
            ("terminal", {"command": "pytest"}, {"output": str(i) + "x" * 1800 + "\nfailed", "exit_code": 17}),
            ("code_mode", {}, {"ok": False, "files_modified": [f"test_{i}.py"], "error": "late fault"}),
        ):
            call = {"id": str(len(messages)), "function": {"name": name, "arguments": json.dumps(args)}}
            messages.append({"role": "assistant", "tool_calls": [call]})
            messages.append({"role": "tool", "name": name, "tool_call_id": call["id"],
                             "content": json.dumps(data) + "\n[clock: 2s]"})
    return messages + [{"role": "user", "content": "Keep unicode"}, {"role": "assistant", "content": "OK"}]


def measure():
    msgs = replay()
    with TemporaryDirectory() as root:
        for key, run in (
            ("idle", lambda: mask_aged_observations(msgs[-3:], store)),
            ("fold", lambda: micro_compact_superseded_reads(msgs, protect_tail=2)),
            ("mask", lambda: mask_aged_observations(msgs, store, protect_tail=2)),
            ("epoch", lambda: pack_aged_tool_results(msgs, store, protect_tail=2, min_item_chars=800)),
        ):
            samples = []
            for i in range(33):
                store = EpochArchiveStore(Path(root) / f"{key}{i}.db")
                start = perf_counter_ns()
                result = run()
                if key != "idle":
                    build_working_state_brief(result.messages)
                samples.append((perf_counter_ns() - start) / 1e6)
            print(f"{key:6} median_ms={median(samples[2:]):.4f} reclaimed={result.chars_reclaimed}")


if __name__ == "__main__":
    measure()
