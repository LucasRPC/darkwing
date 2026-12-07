"""Unit tests for Darkwing Harmonization pillars (CPU-only, offline)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from darkwing.core.epoch_archive import EpochArchiveStore
from darkwing.core.prompt_builder import build_ambient_repo_map
from darkwing.tools.output_distiller import distill_terminal_output
from darkwing.tools.registry import DEFAULT_DEFERRED, ToolRegistry
from darkwing.tools.terminal_tool import TerminalManager


def test_two_pass_distiller_preserves_top_middle_and_bottom_failures(tmp_path: Path) -> None:
    lines: list[str] = []
    for i in range(1, 261):
        lines.append(f"tests/test_big.py::test_{i:03d} PASSED")
        for j in range(5):
            lines.append(f"[NOISE-{i:03d}-{j}] " + ("x" * 70))
        if i == 17:
            lines.append("FAILED tests/test_big.py::test_017_top - AssertionError: top_bug")
        elif i == 131:
            lines.append("FAILED tests/test_big.py::test_131_mid - AssertionError: mid_bug")
        elif i == 254:
            lines.append("FAILED tests/test_big.py::test_254_bot - ValueError: bot_bug")
    lines.append("3 failed, 257 passed in 1.2s")
    raw = "\n".join(lines)
    assert len(raw) > 90_000

    store = EpochArchiveStore(tmp_path / "ep.sqlite3")
    distilled, digest = distill_terminal_output("pytest -vv -s", raw, 1, store=store)
    assert digest is not None
    assert "test_017_top" in distilled
    assert "test_131_mid" in distilled
    assert "test_254_bot" in distilled
    assert "3 failed, 257 passed" in distilled


def test_batch_read_verbatim_and_edit_verify_fusion(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("def add(x, y):\n    return x - y\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("VALUE = 42\n", encoding="utf-8")
    mgr = TerminalManager(cwd=str(tmp_path))
    try:
        reg = ToolRegistry(cwd=str(tmp_path), terminal_mgr=mgr)
        assert "todo" in DEFAULT_DEFERRED and "code_mode" in DEFAULT_DEFERRED
        hot_names = {s["function"]["name"] for s in reg.active_schemas()}
        assert {"read_file", "write_file", "patch", "search_files", "terminal"}.issubset(hot_names)
        assert "todo" not in hot_names and "code_mode" not in hot_names

        # Batch read returns clean verbatim text (no 1| prefix) for SuffixDrafter v5 synergy
        batch = json.loads(reg.dispatch("read_file", {"paths": ["a.py", "b.py"]}))
        assert batch["count"] == 2
        assert batch["files"][0]["content"] == "def add(x, y):\n    return x - y"
        assert "   1|" not in batch["files"][0]["content"]

        # Patch with verify_command fuses edit + verification into 1 tool call
        verify_cmd = f'"{sys.executable}" -c "import a; assert a.add(2, 3) == 5; print(\'FUSED_OK\')"'
        patched = json.loads(
            reg.dispatch(
                "patch",
                {
                    "path": "a.py",
                    "old_string": "return x - y",
                    "new_string": "return x + y",
                    "verify_command": verify_cmd,
                },
            )
        )
        assert patched["success"] is True
        assert patched["verification"]["exit_code"] == 0
        assert "FUSED_OK" in patched["verification"]["output"]

        # Deferred tool code_mode remains directly callable if explicitly invoked
        cm = json.loads(reg.dispatch("code_mode", {"code": "print('DIRECT_OK')"}))
        assert "DIRECT_OK" in cm.get("output", "")
    finally:
        mgr.cleanup()


def test_ambient_repo_map_compact_and_skips_home(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "state.sqlite3").write_bytes(b"")
    block = build_ambient_repo_map(str(tmp_path))
    assert "src/app.py" in block
    assert "state.sqlite3" not in block
    assert build_ambient_repo_map(str(Path.home())) == ""


def test_mmu_does_not_page_batch_read_file_and_smart_auto_verify_gate(tmp_path: Path) -> None:
    from darkwing.core.mmu import SQLiteMMUStore
    from darkwing.core.verifier import TurnEvidenceTracker, should_run_fresh_audit

    # 1. Batch read_file (~7 KB across 2 code files) must stay inline (not paged into _blob_1)
    mmu = SQLiteMMUStore(session_db_path=tmp_path / "mmu.sqlite3", scar_db_path=tmp_path / "scars.sqlite3")
    try:
        payload = json.dumps({
            "files": [
                {"path": str(tmp_path / "a.py"), "content": "x = 1\n" * 600},
                {"path": str(tmp_path / "b.py"), "content": "y = 2\n" * 600},
            ],
            "count": 2,
        })
        assert len(payload) > 6000
        out = mmu.intercept_tool_result("read_file", {"paths": ["a.py", "b.py"]}, payload)
        assert "_paged_to_ram" not in out
    finally:
        mmu.close()

    # 2. should_run_fresh_audit skips redundant LLM audit when tests already passed cleanly
    (tmp_path / "app.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    tracker = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Fix app.py")
    tracker.record_tool_result("write_file", {"path": "app.py"}, json.dumps({"success": True, "path": str(tmp_path / "app.py")}))
    # Unverified edit -> MUST run fresh audit
    assert should_run_fresh_audit(cwd=str(tmp_path), tracker=tracker, home=tmp_path) is True
    # Passing pytest run after edit -> skip redundant LLM audit
    tracker.record_tool_result("terminal", {"command": "pytest -q"}, json.dumps({"exit_code": 0, "output": "3 passed in 0.02s"}))
    assert should_run_fresh_audit(cwd=str(tmp_path), tracker=tracker, home=tmp_path) is False
    # If test file was modified -> MUST run fresh audit
    tracker.modified_test_files.append("tests/test_app.py")
    assert should_run_fresh_audit(cwd=str(tmp_path), tracker=tracker, home=tmp_path) is True


def test_long_run_scale_hardening_monorepo_microcompact_and_safety_net(tmp_path: Path) -> None:
    from darkwing.core.micro_compact import micro_compact_superseded_reads
    from darkwing.core.mmu import SQLiteMMUStore
    from darkwing.core.verifier import TurnEvidenceTracker, should_run_fresh_audit

    # 1. Large (>120 file) monorepo gets a compact top-level structural overview instead of empty map
    mono = tmp_path / "monorepo"
    (mono / "packages" / "api").mkdir(parents=True)
    (mono / "tests").mkdir(parents=True)
    (mono / "pyproject.toml").write_text("[project]\nname='big'\n", encoding="utf-8")
    for i in range(140):
        (mono / "packages" / "api" / f"mod_{i:03d}.py").write_text(f"X = {i}\n", encoding="utf-8")
    overview = build_ambient_repo_map(str(mono))
    assert "<workspace_overview" in overview
    assert "packages/" in overview and "pyproject.toml" in overview

    # 2. MMU tracks every path in a batch read_file for Host Provenance Linker
    mmu = SQLiteMMUStore(session_db_path=tmp_path / "mmu2.sqlite3", scar_db_path=tmp_path / "scars2.sqlite3")
    try:
        payload = json.dumps({
            "files": [
                {"path": "src/a.py", "content": "def a(): pass\n"},
                {"path": "src/b.py", "content": "def b(): pass\n"},
            ],
            "count": 2,
        })
        mmu.intercept_tool_result("read_file", {"paths": ["src/a.py", "src/b.py"]}, payload)
        reads = mmu.get_read_files()
        assert "src/a.py" in reads and "src/b.py" in reads
    finally:
        mmu.close()

    # 3. Long-session micro-compaction reclaims superseded batch read_file ONLY once all files in batch are touched
    big_batch = json.dumps({"files": [{"path": "a.py", "content": "x" * 3000}, {"path": "b.py", "content": "y" * 3000}]})
    msgs = [
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": json.dumps({"paths": ["a.py", "b.py"]})}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": big_batch},
        {"role": "assistant", "tool_calls": [{"id": "c2", "function": {"name": "patch", "arguments": json.dumps({"path": "a.py"})}}]},
        {"role": "tool", "tool_call_id": "c2", "name": "patch", "content": '{"success": true}'},
        {"role": "assistant", "content": "mid"},
        {"role": "user", "content": "next"},
        {"role": "assistant", "content": "tail1"},
        {"role": "user", "content": "tail2"},
    ]
    # Only a.py touched -> batch read NOT prematurely folded
    res_partial = micro_compact_superseded_reads(msgs, protect_tail=2, epoch_trigger_chars=2000)
    assert res_partial.compacted_count == 0
    # Once b.py is also patched -> entire stale batch read is reclaimed cleanly!
    msgs.insert(4, {"role": "assistant", "tool_calls": [{"id": "c3", "function": {"name": "patch", "arguments": json.dumps({"path": "b.py"})}}]})
    msgs.insert(5, {"role": "tool", "tool_call_id": "c3", "name": "patch", "content": '{"success": true}'})
    res_full = micro_compact_superseded_reads(msgs, protect_tail=2, epoch_trigger_chars=2000)
    assert res_full.compacted_count == 1
    assert res_full.chars_reclaimed > 5000

    # 4. Fresh-audit safety net STILL fires for bare `python -c` checks and large (>250 line) greenfield builds
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "small.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    t_smoke = TurnEvidenceTracker(cwd=str(proj), user_prompt="Fix small.py")
    t_smoke.record_tool_result("write_file", {"path": "small.py"}, json.dumps({"success": True, "path": str(proj / "small.py")}))
    t_smoke.record_tool_result("terminal", {"command": "python -c 'import small'"}, json.dumps({"exit_code": 0, "output": ""}))
    assert should_run_fresh_audit(cwd=str(proj), tracker=t_smoke, home=tmp_path) is True

    (proj / "big.py").write_text("\n".join(f"x_{i} = {i}" for i in range(300)) + "\n", encoding="utf-8")
    t_big = TurnEvidenceTracker(cwd=str(proj), user_prompt="Build big.py")
    t_big.record_tool_result("write_file", {"path": "big.py"}, json.dumps({"success": True, "path": str(proj / "big.py")}))
    t_big.record_tool_result("terminal", {"command": "pytest -q"}, json.dumps({"exit_code": 0, "output": "1 passed"}))
    assert should_run_fresh_audit(cwd=str(proj), tracker=t_big, home=tmp_path) is True

    # 5. Stale earlier pytest -> later edit -> bare `python -c` MUST NOT skip fresh audit
    t_stale = TurnEvidenceTracker(cwd=str(proj), user_prompt="Fix small.py")
    t_stale.record_tool_result("terminal", {"command": "pytest -q"}, json.dumps({"exit_code": 0, "output": "1 passed"}))
    t_stale.record_tool_result("write_file", {"path": "small.py"}, json.dumps({"success": True, "path": str(proj / "small.py")}))
    t_stale.record_tool_result("terminal", {"command": "python -c 'import small'"}, json.dumps({"exit_code": 0, "output": ""}))
    assert should_run_fresh_audit(cwd=str(proj), tracker=t_stale, home=tmp_path) is True


def test_version_single_source_of_truth_and_defensive_read_args(tmp_path: Path) -> None:
    import re
    import darkwing

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), re.MULTILINE)
    assert m is not None
    assert darkwing.__version__ == m.group(1)

    (tmp_path / "x.py").write_text("X = 1\n", encoding="utf-8")
    mgr = TerminalManager(cwd=str(tmp_path))
    try:
        reg = ToolRegistry(cwd=str(tmp_path), terminal_mgr=mgr)
        # Malformed LLM args must degrade safely without raising ValueError/TypeError
        r1 = json.loads(reg.dispatch("read_file", {"path": "x.py", "offset": "bad", "limit": -5}))
        assert r1["content"] == "X = 1"
        r2 = json.loads(reg.dispatch("read_file", {"paths": [None, "", 123]}))
        assert "error" in r2
    finally:
        mgr.cleanup()


def test_mmu_respects_6kb_distilled_logs_and_preserves_fused_verification_on_page(tmp_path: Path) -> None:
    from darkwing.core.mmu import SQLiteMMUStore

    # 1. Default MMU must NOT double-page a 6 KB output already distilled by output_distiller.py
    mmu_default = SQLiteMMUStore(session_db_path=tmp_path / "m_def.sqlite3", scar_db_path=tmp_path / "s_def.sqlite3")
    try:
        distilled_6k = json.dumps({
            "output": "FAILED test_mid\n" + ("x" * 5600) + "\n[Distilled terminal output: 90,000 chars -> 5,620 chars | exit_code=1]",
            "exit_code": 1,
        })
        out = mmu_default.intercept_tool_result("terminal", {"command": "pytest -q"}, distilled_6k)
        assert "_paged_to_ram" not in out
    finally:
        mmu_default.close()

    # 2. When a fused patch+verify output IS paged under a tight limit, verification receipt stays intact
    mmu_tight = SQLiteMMUStore(
        session_db_path=tmp_path / "m_tight.sqlite3",
        scar_db_path=tmp_path / "s_tight.sqlite3",
        log_page_limit=800,
    )
    try:
        fused = json.dumps({
            "success": True,
            "path": "a.py",
            "verification": {"command": "pytest -q", "exit_code": 0, "output": "ok\n" * 600},
        })
        paged = json.loads(mmu_tight.intercept_tool_result("patch", {"path": "a.py", "verify_command": "pytest -q"}, fused))
        assert "_paged_to_ram" in paged
        assert paged["verification"]["command"] == "pytest -q"
        assert paged["verification"]["exit_code"] == 0
    finally:
        mmu_tight.close()


def test_ast_tools_handle_nul_bytes_without_crashing(tmp_path: Path) -> None:
    from darkwing.tools.impact_tool import _py_ast_references
    from darkwing.tools.post_edit_diagnostics import _python_diagnostics
    from darkwing.tools.symbol_nav import _extract_python_symbols

    nul_py = tmp_path / "nul.py"
    nul_py.write_bytes(b"def f():\n    return 1\x00\n")
    text = nul_py.read_text(encoding="utf-8", errors="replace")
    assert _python_diagnostics(nul_py, text) == []
    assert _py_ast_references(text, "f") == []
    assert _extract_python_symbols(str(nul_py), text) == []





