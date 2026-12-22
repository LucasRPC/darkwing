"""Regression tests for long-run stability, memory bounds, isolation, and privacy (C1-C3, H1-H8, M1-M5)."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import psutil
import pytest

from darkwing.core.agent import AgentSettings, DarkwingAgent
from darkwing.core.micro_compact import (
    build_working_state_brief,
    mask_aged_observations,
    micro_compact_superseded_reads,
)
from darkwing.core.mmu import SQLiteMMUStore
from darkwing.core.sessions import SessionConflictError, SessionStore
from darkwing.runtime.local_qwen import LocalEngineHub
from darkwing.tools.code_mode import CodeModeKernel
from darkwing.tools.terminal_tool import (
    TerminalManager,
    _start_nonblocking_pipe_reader,
)


def test_c1_gpu_switch_aborts_if_other_engine_stays_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    """C1: switch_to must refuse to start a second engine if another engine remains alive/ready."""
    hub = LocalEngineHub()
    launched: list[bool] = []

    class _StubbornCtrl:
        port = 8084

        def status(self) -> dict:
            return {"state": "ready", "owned": False}

        def stop(self, timeout: float = 20.0) -> dict:
            return {"state": "ready", "owned": False}

    class _TargetCtrl:
        port = 8081

        def status(self) -> dict:
            return {"state": "off", "owned": False}

        def ensure_running(self, **kw) -> dict:
            launched.append(True)
            return {"state": "ready", "base_url": "http://127.0.0.1:8081/v1", "model": "qwen35"}

    def _fake_ctrl(key: str):
        if key == "qwen4":
            return _StubbornCtrl()
        if key == "qwen35":
            return _TargetCtrl()
        return SimpleNamespace(status=lambda: {"state": "off", "owned": False}, stop=lambda **kw: {"state": "off"})

    monkeypatch.setattr(hub, "controller", _fake_ctrl)
    with pytest.raises(RuntimeError, match="still ready"):
        hub.switch_to("qwen35")
    assert not launched


def test_c2_background_notify_false_does_not_force_persistence(tmp_path: Path) -> None:
    """C2: background=True, notify=False on a normal script must stay pipe-backed and non-persistent."""
    (tmp_path / "work.py").write_text("print('ok')\n", encoding="utf-8")
    mgr = TerminalManager(tmp_path)
    try:
        res = json.loads(mgr.run_command(f'"{sys.executable}" work.py', background=True, notify=False))
        assert res["persist_on_exit"] is False
        assert res["notify"] is False
        done = json.loads(mgr.manage_process("wait", res["job_id"], timeout=5))
        assert done["done"] is True
        assert "ok" in done["output"]
        assert mgr._jobs[res["job_id"]].service_log is None
    finally:
        mgr.cleanup(kill_persistent=True)


def test_c3_luna_loopback_denied_private_memory_and_taint_blocks_cloud_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C3: Loopback gpt-6-luna must not access local-only memories; recalling one taints the session."""
    import darkwing.core.agent as agent_mod

    monkeypatch.setenv("DARKWING_HYBRID_ROUTER", "0")
    monkeypatch.setattr(agent_mod, "is_loopback_listening", lambda *a, **kw: True)
    monkeypatch.setattr(agent_mod, "wait_for_slot_idle", lambda *a, **kw: True)
    ws = tmp_path / "ws"
    ws.mkdir()
    home = tmp_path / "home"

    ok_cli = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None, reasoning_content=None))],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                )
            )
        )
    )
    luna_agent = DarkwingAgent(
        settings=AgentSettings(model="gpt-6-luna", base_url="http://127.0.0.1:8787/v1", cwd=str(ws)),
        cwd=str(ws),
        home=home,
        enable_sessions=False,
        enable_memory=False,
        client=ok_cli,
    )
    try:
        luna_agent.run("hello")
        assert luna_agent.registry.allow_local_only_memory is False
    finally:
        luna_agent.close()

    # Verify private memory retrieval permanently taints a local session against subsequent cloud/Luna calls.
    calls = [0]

    def _mem_create(**kw):
        calls[0] += 1
        if calls[0] == 1:
            tc = SimpleNamespace(
                id="call_mem_1",
                function=SimpleNamespace(name="memory", arguments=json.dumps({"action": "search", "content": "secret"})),
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc], reasoning_content=None))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None, reasoning_content=None))],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5),
        )

    # Seed a real local-only session digest in sessions.sqlite3
    sess_store = SessionStore(home / "sessions.sqlite3")
    sess_store.save_messages_with_revision(
        "priv_s1",
        [
            {"role": "user", "content": "[local-only] Document secret local architecture token ALPHA99"},
            {"role": "assistant", "content": "Stored secret local architecture token ALPHA99 cleanly."},
        ],
        cwd=str(ws),
        local_only=True,
    )

    mem_cli = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_mem_create)))
    local_agent = DarkwingAgent(
        settings=AgentSettings(model="qwen4-35b", base_url="http://127.0.0.1:8084/v1", cwd=str(ws)),
        cwd=str(ws),
        home=home,
        enable_sessions=True,
        enable_memory=True,
        client=mem_cli,
    )
    try:
        assert local_agent.memory_store is not None
        local_agent.run("check past notes")
        assert local_agent._tainted_local_only is True
        # Switching to cloud/Luna must now be refused by _primary_policy_error
        local_agent.settings.model = "gpt-6-luna"
        local_agent.settings.base_url = "http://127.0.0.1:8787/v1"
        err = local_agent._primary_policy_error(local_agent._requires_local(local_agent.messages, "next turn"))
        assert "requires local inference" in err
    finally:
        local_agent.close()


def test_h1_mmu_lazy_bounded_ram_cache_and_resume_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """H1: MMU bounds in-RAM _blob_N cache while transparently reloading evicted blobs from SQLite."""
    monkeypatch.setenv("DARKWING_MMU_RAM_CACHE_BYTES", str(128 * 1024))
    db = tmp_path / "mmu.sqlite3"
    mmu = SQLiteMMUStore(session_db_path=db, log_page_limit=800)
    tm = TerminalManager(tmp_path)
    kernel = CodeModeKernel(cwd=str(tmp_path), terminal_mgr=tm)
    try:
        for i in range(1, 11):
            payload = json.dumps({"output": f"blob-marker-{i}-" + ("X" * 40_000)})
            mmu.intercept_tool_result("terminal", {"command": f"echo {i}"}, payload, code_mode_ns=kernel._ns)
        resident = sum(
            len(v) for k, v in dict.items(kernel._ns)
            if isinstance(k, str) and k.startswith("_blob_") and isinstance(v, str)
        )
        assert resident <= 132 * 1024
        # Evicted _blob_1 must still load transparently inside code_mode exec (both top-level and inside a function)
        out = json.loads(kernel.execute("def peek():\n    return _blob_1[:40]\nprint(peek())"))
        assert out["ok"] is True
        assert "blob-marker-1-" in out["output"]
        assert "_blob_1" in out.get("blobs_read", [])

        # On resume, hydrate_blobs_into registers handles lazily without eagerly pulling blobs into RAM
        kernel._reset_ns()
        count = mmu.hydrate_blobs_into(kernel._ns)
        assert count == 10
        eager_resident = sum(
            len(v) for k, v in dict.items(kernel._ns)
            if isinstance(k, str) and k.startswith("_blob_") and isinstance(v, str)
        )
        assert eager_resident == 0
        assert "_blob_10" in kernel._ns
        out2 = json.loads(kernel.execute("print(_blob_10[:40])"))
        assert out2["ok"] is True
        assert "blob-marker-10-" in out2["output"]
    finally:
        mmu.close()
        tm.cleanup()


def test_h2_completed_bg_jobs_release_proc_and_bound_history(tmp_path: Path) -> None:
    """H2: Completed background jobs cap retained output, release Popen, and evict oldest consumed entries."""
    (tmp_path / "big.py").write_text("print('A' * 40000)\n", encoding="utf-8")
    mgr = TerminalManager(tmp_path)
    try:
        for _ in range(36):
            res = json.loads(mgr.run_command(f'"{sys.executable}" big.py', background=True, notify=True))
            mgr.manage_process("wait", res["job_id"], timeout=5)
        mgr.drain_notifications()
        assert len(mgr._jobs) <= 32
        for j in mgr._jobs.values():
            if j.done:
                assert j.proc is None
                assert len(j.output()) <= 16_384
    finally:
        mgr.cleanup(kill_persistent=True)


def test_h3_elastic_detach_enforces_original_timeout(tmp_path: Path) -> None:
    """H3: Elastic-detached non-persistent commands still enforce original timeout and return exit_code=124."""
    (tmp_path / "hang.py").write_text("import time; print('started', flush=True); time.sleep(30)\n", encoding="utf-8")
    mgr = TerminalManager(tmp_path)
    try:
        res = json.loads(mgr.run_command(f'"{sys.executable}" hang.py', timeout=2, elastic_detach_s=0.25))
        assert res["elastic_detached"] is True
        done = json.loads(mgr.manage_process("wait", res["job_id"], timeout=5))
        assert done["done"] is True
        assert done["exit_code"] == 124
        assert done.get("timed_out") is True
    finally:
        mgr.cleanup(kill_persistent=True)


def test_h4_cancel_snapshot_and_mmu_generation_isolation(tmp_path: Path) -> None:
    """H4: Swapping cancel_event does not lose cancellation; resetting MMU mid-tool blocks stale writes."""
    (tmp_path / "slow.py").write_text("import time; time.sleep(10)\n", encoding="utf-8")
    ev1 = threading.Event()
    mgr = TerminalManager(tmp_path, cancel_event=ev1)
    out: dict = {}

    def _run() -> None:
        out["res"] = json.loads(mgr.run_command(f'"{sys.executable}" slow.py', timeout=15, elastic_detach_s=0))

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    time.sleep(0.3)
    ev1.set()
    mgr.cancel_event = threading.Event()
    th.join(timeout=3.0)
    try:
        assert not th.is_alive()
        assert out["res"]["cancelled"] is True
    finally:
        mgr.cleanup(kill_persistent=True)

    # MMU generation check prevents stale tool interception after switch_session_db/reset_session
    mmu = SQLiteMMUStore(session_db_path=tmp_path / "s1.sqlite3", log_page_limit=800)
    try:
        gen1 = mmu.session_generation
        mmu.switch_session_db(tmp_path / "s2.sqlite3")
        raw = json.dumps({"output": "STALE_RESULT " * 500})
        ns: dict = {}
        returned = mmu.intercept_tool_result("terminal", {"command": "old"}, raw, code_mode_ns=ns, expected_generation=gen1)
        assert returned == raw
        assert ns == {}
        assert mmu.get_blob("_blob_1") is None
    finally:
        mmu.close()


def test_h5_pipe_reader_exits_with_continuous_descendant_writer() -> None:
    """H5: Pipe reader stops within max_drain_s even when a grandchild writes non-stop with zero gaps."""
    code = (
        "import subprocess, sys, time\n"
        "child = 'import sys, time\\nend=time.monotonic()+2.0\\nwhile time.monotonic()<end: sys.stdout.write(\"X\"*4096); sys.stdout.flush()'\n"
        "subprocess.Popen([sys.executable, '-c', child])\n"
        "time.sleep(0.05)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    buf: list[str] = []
    reader, state = _start_nonblocking_pipe_reader(proc, buf, idle_grace_s=0.1, max_drain_s=0.3)
    try:
        proc.wait(timeout=5)
        reader.join(timeout=1.5)
        assert not reader.is_alive()
        assert state["detached_pipe"] is True
    finally:
        try:
            parent = psutil.Process(proc.pid)
            for ch in parent.children(recursive=True):
                ch.kill()
        except Exception:
            pass


def test_h6_secret_redaction_on_timeout_detach_and_poll(tmp_path: Path) -> None:
    """H6: Secrets are redacted across timeout, elastic-detach preview, and manage_process poll/wait paths."""
    secret = "sk-proj-1234567890abcdef1234567890abcdef1234567890abcdef"
    (tmp_path / "leak.py").write_text(f"import time; print('{secret}', flush=True); time.sleep(10)\n", encoding="utf-8")
    mgr = TerminalManager(tmp_path)
    try:
        t_res = json.loads(mgr.run_command(f'"{sys.executable}" leak.py', timeout=1, elastic_detach_s=0))
        assert secret not in t_res["output"]

        d_res = json.loads(mgr.run_command(f'"{sys.executable}" leak.py', timeout=10, elastic_detach_s=0.3))
        assert secret not in d_res["output"]
        poll_res = json.loads(mgr.manage_process("status", d_res["job_id"]))
        assert secret not in poll_res["output"]
        mgr.manage_process("kill", d_res["job_id"])
    finally:
        mgr.cleanup(kill_persistent=True)


def test_h7_malformed_tool_args_produce_receipt_never_orphan_history(tmp_path: Path) -> None:
    """H7: Invalid tool arguments or dispatch exceptions emit a tool error receipt so history stays valid."""
    ws = tmp_path / "ws"
    ws.mkdir()
    home = tmp_path / "home"
    calls = [0]

    def _create(**kw):
        calls[0] += 1
        if calls[0] == 1:
            tc = SimpleNamespace(
                id="call_bad_timeout",
                function=SimpleNamespace(name="terminal", arguments=json.dumps({"command": "echo ok", "timeout": "invalid"})),
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc], reasoning_content=None))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="all good", tool_calls=None, reasoning_content=None))],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5),
        )

    cli = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
    ag = DarkwingAgent(
        settings=AgentSettings(model="gpt-4o-mini", base_url="https://api.openai.com/v1", cwd=str(ws)),
        cwd=str(ws),
        home=home,
        enable_sessions=True,
        enable_memory=False,
        client=cli,
    )
    try:
        res = ag.run("echo ok")
        assert not res.get("error")
        assert ag.session_store is not None
        saved = ag.session_store.load_messages(ag.settings.session_id)
        assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call_bad_timeout" for m in saved)
    finally:
        ag.close()


def test_h8_stale_masked_merge_rejects_duplication_and_orphan_tool_msg(tmp_path: Path) -> None:
    """H8: Stale save that masked historical tool output conflicts instead of duplicating/orphaning history."""
    store = SessionStore(tmp_path / "sessions.sqlite3")
    sid = store.create_session()
    base = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "FULL " * 200},
        {"role": "assistant", "content": "a1"},
    ]
    _, rev1 = store.save_messages_with_revision(sid, base, expected_revision=0, base_message_count=0)
    client_b = [*base, {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]
    store.save_messages_with_revision(sid, client_b, expected_revision=rev1, base_message_count=len(base))

    client_a = list(base)
    client_a[2] = {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "[Masked observation]"}
    client_a.extend([{"role": "user", "content": "q3"}, {"role": "assistant", "content": "a3"}])
    with pytest.raises(SessionConflictError):
        store.save_messages_with_revision(sid, client_a, expected_revision=rev1, base_message_count=len(base))


def test_m1_m2_m3_compaction_bounds_evidence_carry_and_reused_call_ids() -> None:
    """M1/M2/M3: Bounded world state, carried-forward digests across compactions, chronological tool call IDs."""
    # M1: compile_world_state stays bounded even with 200 edited files
    mmu = SQLiteMMUStore()
    try:
        for i in range(200):
            p = f"src/mod_{i:03d}/file_{i:03d}.py"
            mmu.intercept_tool_result("write_file", {"path": p}, json.dumps({"success": True, "path": p}))
        snap = mmu.compile_world_state("large refactor")
        assert len(snap) <= 2_400
        assert "earlier omitted" in snap
    finally:
        mmu.close()

    # M2: build_working_state_brief carries forward digests from prior [Compacted session context]
    compacted_msgs = [
        {
            "role": "user",
            "content": (
                "[Compacted session context]\n\n[Working state]\n"
                "- Goal: Ship v2\n"
                "- Last recorded check: pytest failed (exit 1)\n"
                "- Archived outputs (exact bytes via read_archive): deadbeef1234, cafebabe5678"
            ),
        },
        {"role": "assistant", "content": "continuing"},
    ]
    brief = build_working_state_brief(compacted_msgs)
    assert "deadbeef1234" in brief and "cafebabe5678" in brief
    assert "pytest failed" in brief

    # M3: reused tool_call_id across turns must not fold unrelated earlier read
    msgs = [
        {"role": "user", "content": "read both"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "a.py"})}}]},
        {"role": "tool", "tool_call_id": "call_0", "name": "read_file", "content": json.dumps({"content": "A" * 5000, "start_line": 1, "end_line": 1, "total_lines": 1})},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "b.py"})}}]},
        {"role": "tool", "tool_call_id": "call_0", "name": "read_file", "content": json.dumps({"content": "B" * 5000, "start_line": 1, "end_line": 1, "total_lines": 1})},
        {"role": "user", "content": "t1"},
        {"role": "assistant", "content": "t2"},
        {"role": "user", "content": "t3"},
        {"role": "assistant", "content": "t4"},
    ]
    res = micro_compact_superseded_reads(msgs, min_item_chars=800, epoch_trigger_chars=4000, protect_tail=4)
    assert res.compacted_count == 0

    class _MemArchive:
        def __init__(self) -> None:
            self.items: list[str] = []

        def put(self, tool_name: str, text: str) -> str:
            self.items.append(f"{tool_name}:{text[:20]}")
            return f"{len(self.items):012x}"

    masked = mask_aged_observations(msgs, archive_store=_MemArchive(), protect_tail=4, min_item_chars=800)
    assert masked.compacted_count == 2
    assert "a.py" in masked.messages[2]["content"]
    assert "b.py" in masked.messages[4]["content"]


def test_m4_pipe_reader_preserves_failure_tail_after_cap() -> None:
    """M4: Output exceeding max_chars keeps head + tail and flags test failure."""
    code = (
        "import sys\n"
        "sys.stdout.write('ok line\\n' * 8000)\n"
        "sys.stdout.write('FAILED tests/test_x.py::test_boom\\n')\n"
        "sys.stdout.flush()\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    buf: list[str] = []
    reader, state = _start_nonblocking_pipe_reader(proc, buf, max_chars=20_000)
    proc.wait(timeout=5)
    reader.join(timeout=2)
    text = "".join(buf)
    assert state["truncated"] is True
    assert state["reported_test_failure"] is True
    assert "FAILED tests/test_x.py::test_boom" in text


def test_m5_local_only_and_workspace_scoped_scars(tmp_path: Path) -> None:
    """M5: Local-only sessions skip scar mining; workspace scars redact secrets and stay scoped."""
    scar_db = tmp_path / "scar.sqlite3"
    mmu = SQLiteMMUStore(scar_db_path=scar_db)
    try:
        mmu.set_local_only(True)
        mmu.set_workspace_cwd(str(tmp_path / "ws_private"))
        err = json.dumps({"exit_code": 1, "output": "ValueError: private_secret_module_boom_999"})
        mmu.intercept_tool_result("terminal", {"command": "secret_tool --run"}, err)
        mmu.intercept_tool_result("terminal", {"command": "secret_tool --run"}, err)
        mmu.intercept_tool_result("terminal", {"command": "secret_tool --fixed"}, json.dumps({"exit_code": 0, "output": "ok"}))
        with contextlib.closing(sqlite3.connect(scar_db)) as conn:
            assert conn.execute("SELECT lesson FROM scar_tissue WHERE source='auto'").fetchall() == []

        # Non-local session mines workspace-scoped scar with secret redaction
        mmu.set_local_only(False)
        mmu.set_workspace_cwd(str(tmp_path / "ws_a"))
        secret = "sk-proj-1234567890abcdef1234567890abcdef1234567890abcdef"
        err2 = json.dumps({"exit_code": 1, "output": "RuntimeError: custom_build_graph_cycle_error"})
        mmu.intercept_tool_result("terminal", {"command": f"build --token={secret}"}, err2)
        mmu.intercept_tool_result("terminal", {"command": f"build --token={secret}"}, err2)
        mmu.intercept_tool_result("terminal", {"command": f"build --token={secret} --acyclic"}, json.dumps({"exit_code": 0, "output": "ok"}))
        with contextlib.closing(sqlite3.connect(scar_db)) as conn:
            rows = conn.execute("SELECT lesson, cwd FROM scar_tissue WHERE source='auto'").fetchall()
        assert len(rows) == 1
        assert secret not in rows[0][0]

        # Another workspace must NOT receive ws_a's auto-mined scar
        mmu2 = SQLiteMMUStore(scar_db_path=scar_db)
        try:
            mmu2.set_workspace_cwd(str(tmp_path / "ws_b"))
            out_b = mmu2.intercept_tool_result("terminal", {"command": "build"}, err2)
            assert "Auto-mined" not in out_b
        finally:
            mmu2.close()
    finally:
        mmu.close()


def test_seppia_managed_engine_command_and_aliases(monkeypatch) -> None:
    """Verify Seppia v0.8.1 (384K seal3) + v0.6.4 fallback engine wiring, aliases, and command builder."""
    from darkwing.runtime.local_qwen import (
        ENGINE_ORDER,
        ENGINE_SPECS,
        SeppiaControl,
        build_seppia_command,
        resolve_engine_key,
    )

    assert ENGINE_ORDER[0] == "seppia"
    assert resolve_engine_key("seppia") == "seppia"
    assert resolve_engine_key("swift") == "seppia"
    assert resolve_engine_key("heretic") == "seppia"
    assert ENGINE_SPECS["seppia"]["context_length"] in (262144, 393216)

    # Verify v0.8.1 command flags (384K seal3 + dynamic vision + mmap PLE + auto budgets)
    monkeypatch.setenv("DARKWING_SEPPIA_EXE", r"C:\runtimes\seppia-v0.8.1\bin\seppia.exe")
    cmd_v081 = build_seppia_command(port=8095)
    assert "serve" in cmd_v081
    assert "--port" in cmd_v081 and "8095" in cmd_v081
    assert "--vram-budget" in cmd_v081 and cmd_v081[cmd_v081.index("--vram-budget") + 1] == "auto"
    assert "--moe-host-budget" in cmd_v081 and cmd_v081[cmd_v081.index("--moe-host-budget") + 1] == "auto"
    assert "--kv-host-budget" in cmd_v081 and cmd_v081[cmd_v081.index("--kv-host-budget") + 1] == "1gb"
    assert "--ple-io" in cmd_v081 and cmd_v081[cmd_v081.index("--ple-io") + 1] == "mmap"
    assert "--ctx" in cmd_v081 and cmd_v081[cmd_v081.index("--ctx") + 1] == "393216"
    assert "--embed-host" in cmd_v081
    assert "kv=seal3" in cmd_v081[cmd_v081.index("--quant") + 1]

    # Verify legacy v0.6.4 fallback omits v0.8+ flags and uses 256K int8 + 22gb VRAM cap
    monkeypatch.setenv("DARKWING_SEPPIA_EXE", r"C:\runtimes\seppia-v0.6.4\bin\seppia.exe")
    cmd_v064 = build_seppia_command(port=8095)
    assert "--moe-host-budget" not in cmd_v064
    assert "--ple-io" not in cmd_v064
    assert cmd_v064[cmd_v064.index("--vram-budget") + 1] == "22gb"
    assert cmd_v064[cmd_v064.index("--ctx") + 1] == "262144"
    assert "kv=int8" in cmd_v064[cmd_v064.index("--quant") + 1]
    monkeypatch.delenv("DARKWING_SEPPIA_EXE", raising=False)

    ctrl = SeppiaControl(port=8095)
    assert ctrl.backend_name == "seppia"

    # Verify SeppiaControl._is_healthy() checks Seppia's own model + /health (not Qwen27B's QWEN_ALIAS)
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class _SeppiaMock(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "swift-qwen4-35b-a3b-heretic-ud-iq4_xs"}]}).encode()
            elif self.path == "/health":
                body = json.dumps({"status": "ok"}).encode()
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _SeppiaMock)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        assert SeppiaControl(port=srv.server_address[1])._is_healthy() is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_glimmer_managed_engine_command_thinking_and_sampling(tmp_path: Path, monkeypatch) -> None:
    """Verify Meta Muse Glimmer 1.5 30B engine wiring, LoRA/DFlash2/Vision toggles, effort clamp, and sampling."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from darkwing.runtime.adaptive_thinking import (
        apply_adaptive_thinking_kwargs,
        build_auxiliary_thinking_kwargs,
        is_glimmer_model,
    )
    from darkwing.runtime.local_qwen import (
        ENGINE_ORDER,
        ENGINE_SPECS,
        GlimmerControl,
        build_glimmer_command,
        resolve_engine_key,
    )

    assert "glimmer" in ENGINE_ORDER
    assert resolve_engine_key("glimmer") == "glimmer"
    assert resolve_engine_key("muse") == "glimmer"
    assert resolve_engine_key("muse-glimmer") == "glimmer"
    assert resolve_engine_key("glimmer15") == "glimmer"
    assert ENGINE_SPECS["glimmer"]["context_length"] == 131072
    assert ENGINE_SPECS["glimmer"]["port"] == 8087

    # Create fake GGUF files so command builder tests are 100% deterministic offline/in CI
    fake_srv = tmp_path / "llama-server.exe"
    fake_mdl = tmp_path / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    fake_draft = tmp_path / "dflash.gguf"
    fake_mm = tmp_path / "mmproj.gguf"
    fake_lora = tmp_path / "uncensored-lora.gguf"
    for fp in (fake_srv, fake_mdl, fake_draft, fake_mm, fake_lora):
        fp.write_bytes(b"GGUF")

    monkeypatch.setenv("DARKWING_GLIMMER_SERVER", str(fake_srv))
    monkeypatch.setenv("DARKWING_GLIMMER_MODEL_PATH", str(fake_mdl))
    monkeypatch.setenv("DARKWING_GLIMMER_DRAFT_PATH", str(fake_draft))
    monkeypatch.setenv("DARKWING_GLIMMER_MMPROJ_PATH", str(fake_mm))
    monkeypatch.setenv("DARKWING_GLIMMER_LORA_PATH", str(fake_lora))
    monkeypatch.setenv("DARKWING_GLIMMER_LORA", "1")
    monkeypatch.delenv("DARKWING_GLIMMER_NO_DRAFT", raising=False)
    monkeypatch.delenv("DARKWING_GLIMMER_NO_VISION", raising=False)

    cmd = build_glimmer_command(port=8097)
    assert "--port" in cmd and "8097" in cmd
    assert "-ctk" in cmd and "q8_0" in cmd
    assert "--spec-type" in cmd and "draft-dflash" in cmd
    assert "--model-draft" in cmd and str(fake_draft) in cmd
    assert "--mmproj" in cmd and str(fake_mm) in cmd
    assert "--lora" in cmd and str(fake_lora) in cmd

    # Verify reversible LoRA, vision, and draft toggles cleanly disable optional attachments
    monkeypatch.setenv("DARKWING_GLIMMER_LORA", "0")
    monkeypatch.setenv("DARKWING_GLIMMER_NO_VISION", "1")
    monkeypatch.setenv("DARKWING_GLIMMER_NO_DRAFT", "1")
    cmd_stock = build_glimmer_command(port=8097)
    assert "--lora" not in cmd_stock
    assert "--mmproj" not in cmd_stock
    assert "--model-draft" not in cmd_stock

    # Verify GlimmerControl._is_healthy()
    class _GlimmerMock(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "muse-glimmer-1.5-30b"}]}).encode()
            elif self.path == "/health":
                body = json.dumps({"status": "ok"}).encode()
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _GlimmerMock)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        ctrl = GlimmerControl(port=srv.server_address[1])
        assert ctrl.is_installed() is True
        assert ctrl._is_healthy() is True
    finally:
        srv.shutdown()
        srv.server_close()

    # Verify adaptive thinking strictly clamps 'off' -> 'low' (Jinja raises 500 on 'off') and preserves 'medium'
    assert is_glimmer_model("muse-glimmer-1.5-30b") is True
    assert is_glimmer_model("swift-qwen4-35b") is False

    ak_off: dict = {"model": "muse-glimmer-1.5-30b", "messages": [{"role": "user", "content": "hi"}]}
    dec_off = apply_adaptive_thinking_kwargs(
        ak_off, ak_off["messages"], base_url="http://127.0.0.1:8087/v1", effort_mode="off",
    )
    assert ak_off["extra_body"]["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert "reasoning_budget" not in ak_off["extra_body"]
    assert dec_off.reasoning_effort == "low"

    ak_med: dict = {"model": "muse-glimmer-1.5-30b", "messages": [{"role": "user", "content": "solve"}]}
    dec_med = apply_adaptive_thinking_kwargs(
        ak_med, ak_med["messages"], base_url="http://127.0.0.1:8087/v1", effort_mode="medium",
    )
    assert ak_med["extra_body"]["chat_template_kwargs"] == {"reasoning_effort": "medium"}
    assert dec_med.reasoning_effort == "medium"

    aux_off = build_auxiliary_thinking_kwargs("muse-glimmer-1.5-30b", enable_thinking=False, effort="off")
    assert aux_off == {"chat_template_kwargs": {"reasoning_effort": "low"}}
    aux_med = build_auxiliary_thinking_kwargs("muse-glimmer-1.5-30b", enable_thinking=True, effort="medium")
    assert aux_med == {"chat_template_kwargs": {"reasoning_effort": "medium"}}

    # Verify Glimmer auto Pareto curve (low=8 default -> medium=32 on failures -> high=256 on hard cues/loops)
    ak_auto_code: dict = {"model": "muse-glimmer-1.5-30b", "messages": [{"role": "user", "content": "Implement trap(h) in utils.py"}]}
    dec_code = apply_adaptive_thinking_kwargs(
        ak_auto_code, ak_auto_code["messages"], base_url="http://127.0.0.1:8087/v1", effort_mode="auto", has_tools=True,
    )
    assert dec_code.reasoning_effort == "low"
    assert ak_auto_code["extra_body"]["chat_template_kwargs"] == {"reasoning_effort": "low"}

    ak_auto_fail: dict = {"model": "muse-glimmer-1.5-30b", "messages": [{"role": "user", "content": "Fix AssertionError in test_auth.py"}]}
    dec_fail = apply_adaptive_thinking_kwargs(
        ak_auto_fail, ak_auto_fail["messages"], base_url="http://127.0.0.1:8087/v1", effort_mode="auto", has_tools=True,
    )
    assert dec_fail.reasoning_effort == "medium"

    ak_auto_hard: dict = {"model": "muse-glimmer-1.5-30b", "messages": [{"role": "user", "content": "Run a security audit for deadlock and race condition"}]}
    dec_hard = apply_adaptive_thinking_kwargs(
        ak_auto_hard, ak_auto_hard["messages"], base_url="http://127.0.0.1:8087/v1", effort_mode="auto", has_tools=True,
    )
    assert dec_hard.reasoning_effort == "high"

    # Multi-failure tool recovery escalates low -> medium, loop_guard escalates -> high, and normal iter 2 stays KV-pinned
    msgs_pin = [{"role": "user", "content": "Refactor parser.py"}, {"role": "tool", "content": "ok"}]
    ak_pin: dict = {"model": "muse-glimmer-1.5-30b", "messages": msgs_pin}
    dec_pin = apply_adaptive_thinking_kwargs(
        ak_pin, msgs_pin, base_url="http://127.0.0.1:8087/v1", iteration=2, effort_mode="auto", pinned_effort="low", has_tools=True,
    )
    assert dec_pin.reasoning_effort == "low"

    msgs_loop = [{"role": "user", "content": "Refactor parser.py"}, {"role": "tool", "content": "[loop_guard: repeated read]"}]
    ak_loop: dict = {"model": "muse-glimmer-1.5-30b", "messages": msgs_loop}
    dec_loop = apply_adaptive_thinking_kwargs(
        ak_loop, msgs_loop, base_url="http://127.0.0.1:8087/v1", iteration=2, effort_mode="auto", pinned_effort="low", has_tools=True,
    )
    assert dec_loop.reasoning_effort == "high"

    # Verify llama.cpp b13519 peg-native malformed tool-call errors route to automatic retry_tool_json recovery
    from darkwing.core.agent import _is_tool_json_parse_error, decide_turn_recovery

    peg_exc = RuntimeError("Error code: 500 - The model produced output that does not match the expected peg-native format")
    assert _is_tool_json_parse_error(peg_exc) is True
    rec = decide_turn_recovery(
        peg_exc,
        cancelled=False,
        session_switched=False,
        parse_retry=0,
        max_parse_retries=2,
        reasoning_loop_retries=0,
        max_reasoning_loop_retries=1,
        transient_attempt=0,
        transient_waits=(0.5,),
        has_image_parts=False,
        avail_reply_tokens=None,
        current_max_tokens=4096,
    )
    assert rec.action == "retry_tool_json"


