"""Unit tests for Octopus-SI-OS leaf upgrades and TrajectoryStore content-addressed tracing."""

from __future__ import annotations

import json
from pathlib import Path

from darkwing.core.sessions import SessionStore
from darkwing.runtime.stream_resilience import canonicalize_tools, make_literal_types_explicit
from darkwing.tools.code_mode import CodeModeKernel
from darkwing.tools.file_ops import patch_tool
from darkwing.tools.file_safety import scan_added_diff_lines_for_secrets
from darkwing.tools.output_distiller import distill_terminal_output
from darkwing.tools.terminal_tool import TerminalManager


def test_patch_4pass_rstrip_disambiguates_indented_and_normalizes_unicode_punct(tmp_path: Path) -> None:
    p = tmp_path / "sample.py"
    # Two identical lines at different indentation: rstrip() (pass 2) should match the 4-space one uniquely!
    p.write_text("x = 1\n    x = 1   \n# note — smart ‘quotes’\n", encoding="utf-8")

    res = json.loads(patch_tool(cwd=str(tmp_path), path="sample.py", old_string="    x = 1\n", new_string="    x = 2\n"))
    assert res.get("success") is True
    assert "    x = 2\n" in p.read_text(encoding="utf-8")
    assert p.read_text(encoding="utf-8").startswith("x = 1\n")

    # Pass 4: ASCII dash + ASCII single quotes match Unicode em-dash + curly quotes uniquely
    res2 = json.loads(
        patch_tool(
            cwd=str(tmp_path),
            path="sample.py",
            old_string="# note - smart 'quotes'",
            new_string="# note - plain ascii",
        )
    )
    assert res2.get("success") is True
    assert "# note - plain ascii" in p.read_text(encoding="utf-8")

    # Fail-closed when pass 4 is ambiguous (>1 match)
    p2 = tmp_path / "ambig.py"
    p2.write_text("# a — b\n# a – b\n", encoding="utf-8")
    res3 = json.loads(patch_tool(cwd=str(tmp_path), path="ambig.py", old_string="# a - b", new_string="# fixed"))
    assert "error" in res3 and "unicode-normalized" in res3["error"]


def test_make_literal_types_explicit_injects_const_and_enum_types() -> None:
    schema = {
        "type": "function",
        "function": {
            "name": "demo",
            "parameters": {
                "type": "object",
                "properties": {
                    "flag": {"const": True, "default": {"enum": ["do_not_touch"]}},
                    "level": {"enum": [1, 2, 3]},
                    "mode": {"enum": ["fast", "deep"]},
                },
            },
        },
    }
    fixed = make_literal_types_explicit(schema)
    props = fixed["function"]["parameters"]["properties"]
    assert props["flag"]["type"] == "boolean"
    # Data field `default` must NOT be mutated as a schema!
    assert "type" not in props["flag"]["default"]
    assert props["level"]["type"] == "integer"
    assert props["mode"]["type"] == "string"
    canon = canonicalize_tools([schema])
    assert canon[0]["function"]["parameters"]["properties"]["level"]["type"] == "integer"


def test_output_distiller_reports_token_omission_telemetry() -> None:
    big_clean = "\n".join(f"line_{i}: " + ("x" * 120) for i in range(400))
    display, _ = distill_terminal_output("echo ok", big_clean, exit_code=0)
    assert "tokens) omitted" in display


def test_code_mode_store_load_and_exec_budget_pragma(tmp_path: Path) -> None:
    mgr = TerminalManager(cwd=str(tmp_path))
    kernel = CodeModeKernel(cwd=str(tmp_path), terminal_mgr=mgr)
    r1 = json.loads(kernel.execute("dw.store('parsed', {'n': 7}); dw.emit('saved')"))
    assert r1["ok"] is True and "saved" in r1["output"]

    r2 = json.loads(kernel.execute("dw.emit(dw.load('parsed')['n'], dw.store_keys())"))
    assert r2["ok"] is True and "7 ['parsed']" in r2["output"]

    r3 = json.loads(kernel.execute('# @exec: {"max_output_tokens": 60}\nprint("A" * 2000)'))
    assert r3["ok"] is True and len(r3["output"]) < 600


def test_scan_added_diff_lines_only_flags_added_secrets_and_symlinks() -> None:
    fake_key = "sk-proj-" + ("A1b2C3d4" * 4)
    diff = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        f" unchanged_old_line = '{fake_key}'\n"
        f"-removed_line = '{fake_key}'\n"
        "+safe_line = 42\n"
    )
    assert scan_added_diff_lines_for_secrets(diff) == []

    bad_diff = (
        "diff --git a/leak.py b/leak.py\n"
        "new file mode 120000\n"
        "+++ b/leak.py\n"
        f"+API_KEY = '{fake_key}'\n"
    )
    hits = scan_added_diff_lines_for_secrets(bad_diff)
    kinds = {h["kind"] for h in hits}
    assert "SYMLINK_MODE" in kinds and "OPENAI_KEY" in kinds


def test_trajectory_store_content_addressed_dedup_and_exact_replay(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions.sqlite3")
    sid = store.create_session(title="long-run")
    history: list[dict] = [{"role": "user", "content": "Solve huge task " + ("details " * 200)}]
    for step in range(1, 26):
        history.append({"role": "assistant", "content": f"Step {step} reasoning " + ("r" * 300)})
        history.append({"role": "tool", "content": f"Tool output {step} " + ("x" * 1200)})
        store.record_call_trace(sid, step, history)

    # Simulate compaction on call 26 — call 10 must STILL reconstruct its exact pre-compaction view!
    compacted = [{"role": "user", "content": "[Compacted] summary"}, history[-1]]
    store.record_call_trace(sid, 26, compacted)

    stats = store.trace_storage_stats(sid)
    assert stats["calls"] == 26
    assert stats["compression_ratio"] >= 8.0
    replayed_10 = store.load_call_trace(sid, 10)
    assert len(replayed_10) == 1 + 20
    assert "Step 10" in replayed_10[-2]["content"]
    replayed_26 = store.load_call_trace(sid, 26)
    assert len(replayed_26) == 2 and replayed_26[0]["content"].startswith("[Compacted]")
