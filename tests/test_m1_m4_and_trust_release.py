"""Regression & trust tests for M1-M4 TB2.1 upgrades + conflict-safe /undo, truthful verifier, wheel skills, and recovery decisions."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import httpx
import pytest

from darkwing.core.agent import (
    DarkwingAgent,
    _ReasoningLoopAbort,
    _is_transient_api_error,
    decide_turn_recovery,
)
from darkwing.core.memory_store import MemoryStore
from darkwing.core.skills import discover_skills
from darkwing.core.verifier import (
    TurnEvidenceTracker,
    check_pre_finish_gate,
    run_fresh_verifier,
)
from darkwing.integrations.harbor_agent import DarkwingHarborAgent
from darkwing.tools.file_ops import patch_tool, write_file_tool
from darkwing.tools.terminal_tool import TerminalManager
from darkwing.tools.turn_undo import TurnUndoManager
from darkwing.tools.view_image import view_image_tool
from darkwing.web.server import _INDEX_HTML


# ---------------------------------------------------------------------------
# M1: Code-as-Eyes deterministic media transducer
# ---------------------------------------------------------------------------

def test_view_image_text_only_never_claims_attached_and_renders_braille_and_crop(tmp_path):
    PIL = pytest.importorskip("PIL")
    from PIL import Image, ImageDraw

    assert PIL is not None
    img_path = tmp_path / "board.png"
    im = Image.new("RGB", (160, 160), (245, 245, 245))
    draw = ImageDraw.Draw(im)
    for r in range(8):
        for c in range(8):
            if (r + c) % 2 == 0:
                draw.rectangle([c * 20, r * 20, (c + 1) * 20 - 1, (r + 1) * 20 - 1], fill=(20, 20, 20))
    im.save(img_path)

    raw = view_image_tool(str(img_path), cwd=str(tmp_path), supports_vision=False)
    data = json.loads(raw)
    assert data["ok"] is True
    assert data["vision_attached"] is False
    assert "NOT attached" in data["note"]
    assert data["spatial"]["available"] is True
    assert any("\u2800" <= ch <= "\u28ff" for ch in data["spatial"]["braille"])

    cropped = json.loads(
        view_image_tool(str(img_path), cwd=str(tmp_path), supports_vision=False, crop=[20, 20, 40, 40])
    )
    assert cropped["ok"] is True
    assert cropped["width"] == 40 and cropped["height"] == 40
    assert cropped["crop"] == [20, 20, 40, 40]


def test_view_image_vision_enabled_marks_attached(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    img_path = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(img_path)
    data = json.loads(view_image_tool(str(img_path), cwd=str(tmp_path), supports_vision=True))
    assert data["ok"] is True
    assert data["vision_attached"] is True
    assert "Attached" in data["note"]


# ---------------------------------------------------------------------------
# M2 + Truthful Verifier: testless epistemic gate & browser-only reporting
# ---------------------------------------------------------------------------

def test_testless_workspace_epistemic_gate_rejects_trivial_smoke_and_accepts_behavioral_probe(tmp_path):
    (tmp_path / "worker.py").write_text("def cancel_all():\n    return True\n", encoding="utf-8")
    tracker = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Fix async cancellation in worker.py")
    tracker.record_tool_result(
        "write_file",
        {"path": "worker.py"},
        json.dumps({"success": True, "path": str(tmp_path / "worker.py")}),
    )
    # 1. No verification yet -> gate fires even though there is no tests/ dir!
    nudge = check_pre_finish_gate(tracker)
    assert nudge is not None
    assert "no visible test suite" in nudge

    # 2. Trivial import-only smoke check does NOT clear behavioral verification
    tracker.gate_fired = False
    tracker.record_tool_result(
        "terminal",
        {"command": 'python -c "import worker"'},
        json.dumps({"exit_code": 0, "output": ""}),
    )
    assert tracker.behavioral_verified_after_last_edit is False
    nudge2 = check_pre_finish_gate(tracker)
    assert nudge2 is not None

    # 3. Real multi-assertion behavioral check clears the gate
    tracker.gate_fired = False
    tracker.record_tool_result(
        "terminal",
        {"command": 'python -c "import worker; assert worker.cancel_all() is True"'},
        json.dumps({"exit_code": 0, "output": "ok"}),
    )
    assert tracker.behavioral_verified_after_last_edit is True
    assert check_pre_finish_gate(tracker) is None


def test_truthful_verifier_browser_only_never_impersonates_speculate_command(tmp_path):
    (tmp_path / "index.html").write_text("<h1>Hello</h1>\n", encoding="utf-8")
    tracker = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Check the page visually")
    tracker.record_tool_result(
        "web_inspect",
        {"target": "index.html"},
        json.dumps({"ok": True, "url": "http://127.0.0.1:8000", "console_errors": [], "failed_requests": [], "screenshots": []}),
    )
    assert tracker.terminal_runs == []
    assert len(tracker.browser_observations) == 1
    assert tracker.evidence_summary() == "browser inspected; no test command ran"

    captured_prompts: list[str] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            captured_prompts.append(kwargs["messages"][1]["content"])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="VERDICT: PASS\nSUMMARY: Clean render.\nISSUES:\n- none"))]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    vres = run_fresh_verifier(
        client=fake_client,
        model="fake-model",
        base_url="http://127.0.0.1:9999/v1",
        cwd=str(tmp_path),
        user_prompt="Check the page visually",
        assistant_reply="Checked page.",
        tracker=tracker,
    )
    assert captured_prompts
    assert "speculate(" not in captured_prompts[0]
    assert "## Observed Browser Inspections" in captured_prompts[0]
    assert "browser inspected; no test command ran" in captured_prompts[0]
    assert vres["evidence_summary"] == "browser inspected; no test command ran"
    assert "browser inspected; no test command ran" in vres["report"]


# ---------------------------------------------------------------------------
# M3: Parallel build env + elastic foreground-to-background detach
# ---------------------------------------------------------------------------

def test_terminal_build_env_sets_parallel_jobs(tmp_path, monkeypatch):
    for var in ("MAKEFLAGS", "CMAKE_BUILD_PARALLEL_LEVEL", "OPAMJOBS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    mgr = TerminalManager(tmp_path)
    env = mgr._build_env()
    assert env["MAKEFLAGS"].startswith("-j")
    assert int(env["CMAKE_BUILD_PARALLEL_LEVEL"]) >= 1
    assert int(env["OPAMJOBS"]) >= 1
    assert int(env["OPENBLAS_NUM_THREADS"]) >= 1
    assert int(env["OMP_NUM_THREADS"]) >= 1


def test_terminal_elastic_detach_promotes_slow_command_to_notifying_bg_job(tmp_path):
    mgr = TerminalManager(tmp_path, session_id="s1")
    try:
        cmd = f'"{sys.executable}" -c "import time; print(\'boot\', flush=True); time.sleep(0.8); print(\'done\', flush=True)"'
        res = json.loads(mgr.run_command(cmd, timeout=10, elastic_detach_s=0.25))
        assert res.get("elastic_detached") is True
        assert res.get("status") == "running"
        jid = res["job_id"]
        assert mgr.has_pending_notifying_jobs("s1") is True
        events = mgr.wait_for_next_notification(timeout=5.0, session_id="s1")
        assert len(events) == 1
        assert events[0]["job_id"] == jid
        assert events[0]["exit_code"] == 0
        assert "done" in events[0]["output"]
    finally:
        mgr.cleanup()


# ---------------------------------------------------------------------------
# M4 + Pure Recovery Decision: stream drops, cancel priority, no write replay
# ---------------------------------------------------------------------------

def test_transient_api_error_detects_mid_stream_transport_drops():
    assert _is_transient_api_error(httpx.RemoteProtocolError("peer closed connection without sending complete message body"))
    assert _is_transient_api_error(httpx.ReadError("EOF occurred in violation of protocol"))
    assert not _is_transient_api_error(ValueError("bad api key"))
    assert not _is_transient_api_error(RuntimeError("Server not listening (connection refused)"))


def test_decide_turn_recovery_precedence_and_ceilings():
    # 1. Cancellation ALWAYS wins over every recoverable exception
    for exc in (
        _ReasoningLoopAbort("loop"),
        httpx.RemoteProtocolError("peer closed"),
        RuntimeError("maximum context length exceeded"),
    ):
        dec = decide_turn_recovery(exc, cancelled=True, parse_retry=0, transient_attempt=0)
        assert dec.action == "stop_cancelled"

    # 2. Retry ceilings stop retries cleanly
    assert decide_turn_recovery(_ReasoningLoopAbort("loop"), reasoning_loop_retried=True).action == "surface_error"
    assert decide_turn_recovery(httpx.RemoteProtocolError("peer closed"), transient_attempt=5, transient_waits=(1.0, 2.0, 3.0, 4.0, 5.0)).action == "surface_error"

    # 3. Mid-stream drop retries within ceiling
    dec = decide_turn_recovery(httpx.RemoteProtocolError("peer closed"), transient_attempt=0, transient_waits=(0.1, 0.2))
    assert dec.action == "retry_transient"
    assert dec.wait_s == pytest.approx(0.1)


def test_completed_write_is_never_replayed_when_subsequent_stream_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("DARKWING_TRANSIENT_RETRIES", "1")
    monkeypatch.setenv("DARKWING_PREFINISH_GATE", "0")
    monkeypatch.setenv("DARKWING_AUTO_VERIFY", "0")

    target = tmp_path / "note.txt"
    calls = {"llm": 0}

    class _FakeCompletions:
        def create(self, **kwargs):
            calls["llm"] += 1
            if calls["llm"] == 1:
                tc = SimpleNamespace(
                    id="call_write_1",
                    type="function",
                    function=SimpleNamespace(
                        name="write_file",
                        arguments=json.dumps({"path": "note.txt", "content": "hello once\n"}),
                    ),
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]), finish_reason="tool_calls")],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                )
            if calls["llm"] == 2:
                raise httpx.RemoteProtocolError("peer closed connection mid-stream")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Done writing note.txt."), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=8),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    agent = DarkwingAgent(
        home=tmp_path / "home",
        cwd=str(tmp_path),
        client=fake_client,
        model="fake-model",
        base_url="https://api.example.test/v1",
        enable_memory=False,
        enable_sessions=False,
    )
    try:
        # Shrink retry wait so test runs in milliseconds
        monkeypatch.setattr("darkwing.core.agent._TRANSIENT_RETRY_WAITS", (0.05, 0.05))
        res = agent.run("Create note.txt")
        assert res.get("error") is None
        assert res["transient_retries"] == 1
        assert res["tools_used"] == ["write_file"]  # Write executed ONCE, never replayed!
        assert target.read_text(encoding="utf-8") == "hello once\n"
    finally:
        agent.close()


# ---------------------------------------------------------------------------
# T1: Conflict-safe /undo
# ---------------------------------------------------------------------------

def test_conflict_safe_undo_protects_user_edits_and_keeps_history_retryable(tmp_path):
    app = tmp_path / "app.py"
    app.write_text("v = 1\n", encoding="utf-8")
    undo = TurnUndoManager(enabled=True)
    undo.begin_turn("turn-1")

    res = json.loads(patch_tool(cwd=str(tmp_path), path="app.py", old_string="v = 1", new_string="v = 2", undo_mgr=undo))
    assert res["success"] is True

    # User makes a manual correction after Darkwing's edit
    app.write_text("v = 2  # user fix\n", encoding="utf-8")

    out = undo.undo_turns(1)
    assert out["success"] is False
    assert out["turns_reverted"] == 0
    assert len(out["conflicts"]) == 1
    assert app.read_text(encoding="utf-8") == "v = 2  # user fix\n"
    # Entry stays retryable in history!
    assert undo.turn_count == 1

    # Explicit force reverts cleanly
    forced = undo.undo_turns(1, force=True)
    assert forced["success"] is True
    assert forced["turns_reverted"] == 1
    assert app.read_text(encoding="utf-8") == "v = 1\n"
    assert undo.turn_count == 0


def test_conflict_safe_undo_never_deletes_agent_created_file_after_user_edit(tmp_path):
    undo = TurnUndoManager(enabled=True)
    undo.begin_turn("turn-1")
    created = tmp_path / "brand_new.py"
    res = json.loads(write_file_tool("brand_new.py", "x = 1\n", cwd=str(tmp_path), undo_mgr=undo))
    assert res["success"] is True

    # User adds their own code to the newly created file
    created.write_text("x = 1\ny = 2  # user work\n", encoding="utf-8")

    out = undo.undo_turns(1)
    assert out["success"] is False
    assert out["removed_files"] == []
    assert len(out["conflicts"]) == 1
    assert created.is_file()
    assert "user work" in created.read_text(encoding="utf-8")


def test_conflict_safe_undo_reports_partial_restore_and_keeps_only_conflicted_file(tmp_path):
    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    a.write_text("A0\n", encoding="utf-8")
    b.write_text("B0\n", encoding="utf-8")

    undo = TurnUndoManager(enabled=True)
    undo.begin_turn("turn-1")
    write_file_tool("a.py", "A1\n", cwd=str(tmp_path), undo_mgr=undo)
    write_file_tool("b.py", "B1\n", cwd=str(tmp_path), undo_mgr=undo)

    # User edits ONLY b.py
    b.write_text("B1_USER\n", encoding="utf-8")

    out = undo.undo_turns(1)
    assert out["success"] is False
    assert out["partial"] is True
    assert out["turns_reverted"] == 0
    assert str(a.resolve()) in out["restored_files"]
    assert len(out["conflicts"]) == 1
    assert a.read_text(encoding="utf-8") == "A0\n"
    assert b.read_text(encoding="utf-8") == "B1_USER\n"
    assert undo.turn_count == 1  # b.py still tracked for retry


# ---------------------------------------------------------------------------
# T3 + T4: Packaged skills, archived memory wording, Harbor rev check, Web Resume
# ---------------------------------------------------------------------------

def test_bundled_skills_discoverable_with_empty_home(tmp_path):
    skills = {s.name: s for s in discover_skills(home=tmp_path / "empty_home")}
    assert "verify" in skills
    assert "systematic-debugging" in skills


def test_built_wheel_ships_bundled_skills_and_discovers_outside_repo(tmp_path):
    """E2E: build a real wheel, extract to an isolated dir, boot DarkwingAgent from an unrelated cwd + empty home,
    and prove bundled skills (including system-harmonization) are injected into system_prompt and readable via read_file."""
    import importlib.util
    import os
    import subprocess
    import zipfile
    from pathlib import Path

    repo = Path(__file__).resolve().parent.parent
    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    cmd = [sys.executable, "-m", "pip", "wheel", str(repo), "--no-deps", "-w", str(wheel_dir)]
    if importlib.util.find_spec("setuptools") is not None:
        cmd.append("--no-build-isolation")
    r = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    if r.returncode != 0 and "No module named pip" in (r.stderr or ""):
        pytest.skip("pip not installed in current test interpreter")
    assert r.returncode == 0, f"pip wheel failed:\n{r.stdout}\n{r.stderr}"
    whls = list(wheel_dir.glob("darkwing-*.whl"))
    assert len(whls) == 1
    with zipfile.ZipFile(whls[0]) as zf:
        skill_entries = sorted(n for n in zf.namelist() if n.endswith("SKILL.md"))
        assert len(skill_entries) >= 7
        assert any("verify/SKILL.md" in n for n in skill_entries)
        assert any("systematic-debugging/SKILL.md" in n for n in skill_entries)
        assert any("system-harmonization/SKILL.md" in n for n in skill_entries)
        assert not any("harness-harmonization/SKILL.md" in n for n in skill_entries)
        site_dir = tmp_path / "isolated_site"
        zf.extractall(site_dir)

    unrelated_cwd = tmp_path / "unrelated_cwd"
    unrelated_cwd.mkdir()
    empty_home = tmp_path / "empty_darkwing_home"
    empty_home.mkdir()
    probe_script = tmp_path / "e2e_probe.py"
    probe_script.write_text(
        "\n".join([
            "import json, sys",
            f"sys.path.insert(0, {str(site_dir)!r})",
            "from pathlib import Path",
            "from types import SimpleNamespace",
            "from darkwing.core.skills import discover_skills",
            "from darkwing.core.agent import DarkwingAgent",
            f"home = Path({str(empty_home)!r})",
            f"cwd = Path({str(unrelated_cwd)!r})",
            "found = {s.name: str(s.path) for s in discover_skills(home=home)}",
            "for req in ('verify', 'systematic-debugging', 'system-harmonization'):",
            "    assert req in found and 'isolated_site' in found[req], (req, found)",
            "assert 'harness-harmonization' not in found, found",
            "fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: None)))",
            "agent = DarkwingAgent(home=home, cwd=str(cwd), client=fake_client, model='fake', "
            "base_url='https://api.example.test/v1', enable_memory=False, enable_sessions=False)",
            "try:",
            "    assert '**system-harmonization**' in agent.system_prompt, 'missing from system_prompt'",
            "    skill_path = found['system-harmonization']",
            "    assert skill_path in agent.system_prompt, 'skill path missing from system_prompt'",
            "    raw = agent.registry.dispatch('read_file', json.dumps({'path': skill_path}))",
            "    rec = json.loads(raw)",
            "    assert 'error' not in rec, rec",
            "    assert 'System & Workflow Harmonization' in rec.get('content', ''), rec",
            "    print('E2E_OK', sorted(found.keys()))",
            "finally:",
            "    agent.close()",
        ]) + "\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["DARKWING_HOME"] = str(empty_home)
    env["USERPROFILE"] = str(tmp_path / "clean_user")
    env["HOME"] = str(tmp_path / "clean_user")
    env["PYTHONUTF8"] = "1"
    probe = subprocess.run(
        [sys.executable, "-I", str(probe_script)],
        cwd=str(unrelated_cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    assert probe.returncode == 0, f"isolated wheel E2E probe failed:\n{probe.stdout}\n{probe.stderr}"
    assert "E2E_OK" in probe.stdout


def test_memory_store_archived_count_distinguishes_archived_notes(tmp_path):
    store = MemoryStore(home=tmp_path, memory_char_limit=200)
    assert store.archived_count() == 0
    lim = store.memory_char_limit
    first = "First durable note " + ("a" * int(lim * 0.6))
    second = "Second durable note " + ("b" * int(lim * 0.6))
    store.add("memory", first)
    store.add("memory", second)
    assert store.archived_count() >= 1
    # Remove active entry -> active is empty, archived remains on disk
    store.remove("memory", "Second durable note")
    assert store.format_current_block() == ""
    assert store.archived_count() >= 1


def test_harbor_agent_checks_pinned_spec_and_sets_auto_approve():
    agent = DarkwingHarborAgent(
        version="6bbf45a",
        intercept_config={"base_url": "http://127.0.0.1:8000", "api_key": "k", "model": "qwen4"},
    )
    install_cmd = agent.build_install_command()
    assert ".darkwing-install-spec" in install_cmd
    assert "6bbf45a" in install_cmd
    assert "--reinstall" in install_cmd

    _, env = agent.build_run_command("fix bug")
    assert env["DARKWING_AUTO_APPROVE"] == "1"


def test_web_resume_does_not_clear_chat_when_request_fails():
    # Extract resumeSession JS block from server HTML
    start = _INDEX_HTML.index("async function resumeSession(sid)")
    end = _INDEX_HTML.index("async function refreshStatus()", start)
    js_block = _INDEX_HTML[start:end]
    assert "if (!resp.ok || r.error)" in js_block
    assert js_block.index("if (!resp.ok || r.error)") < js_block.index("document.getElementById('chat').innerHTML = ''")


def test_code_mode_env_controls_hot_and_disabled_states(tmp_path, monkeypatch):
    from darkwing.tools.registry import ToolRegistry

    mgr = TerminalManager(tmp_path)
    monkeypatch.setenv("DARKWING_CODE_MODE", "1")
    reg_on = ToolRegistry(cwd=str(tmp_path), terminal_mgr=mgr)
    hot_on = [s["function"]["name"] for s in reg_on.active_schemas()]
    assert "code_mode" in hot_on

    monkeypatch.setenv("DARKWING_CODE_MODE", "0")
    reg_off = ToolRegistry(cwd=str(tmp_path), terminal_mgr=mgr)
    hot_off = [s["function"]["name"] for s in reg_off.active_schemas()]
    assert "code_mode" not in hot_off
    assert "code_mode" not in reg_off.deferred_summary()
    err = json.loads(reg_off.dispatch("code_mode", {"code": "print(1)"}))
    assert "disabled" in err["error"]


def test_cleanup_preserves_persistent_web_server_daemons(tmp_path):
    import psutil

    mgr = TerminalManager(tmp_path, session_id="srv1")
    cmd = f'"{sys.executable}" -m http.server 0 --bind 127.0.0.1'
    res = json.loads(mgr.run_command(cmd, timeout=10, elastic_detach_s=0.25))
    pid = res["pid"]
    try:
        assert res["elastic_detached"] is True
        assert res["persist_on_exit"] is True
        # Persistent service must NOT block turn-end reactive wakeup
        assert mgr.has_pending_notifying_jobs("srv1") is False
        # Normal cleanup() on agent exit preserves the live server!
        mgr.cleanup()
        assert psutil.pid_exists(pid) is True
    finally:
        try:
            proc = psutil.Process(pid)
            for ch in proc.children(recursive=True):
                ch.kill()
            proc.kill()
        except Exception:
            pass


def test_boundary_fidelity_gate_catches_shell_only_transport_shortcut_and_has_zero_false_positives(tmp_path):
    from darkwing.core.verifier import extract_prompt_boundary_contracts

    # 1. Normal coding prompts & emails extract ZERO boundary contracts
    bc_plain = extract_prompt_boundary_contracts("Fix parser bug reported by alice@example.com and run pytest.")
    assert bc_plain == {"principals": [], "protocols": [], "ports": []}

    # 2. Pure-shell infra prompt with SSH principal + HTTP port
    prompt = (
        "Configure a git server so I can run `git clone user@server:/git/server` and push to a webserver "
        "running on port 8080 so `curl http://server:8080/hello.html` returns hello world."
    )
    tracker = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt=prompt)
    assert tracker.prompt_boundary_principals == ["user"]
    assert "ssh" in tracker.prompt_boundary_protocols
    assert "8080" in tracker.prompt_boundary_ports

    # Agent only ran local-path/root shortcut + curl (NO edited_files, NO OS user check, NO sshd/SSH test!)
    tracker.record_tool_result("terminal", {"command": "git clone /git/server /tmp/test && curl -s http://localhost:8080/hello.html"}, '{"exit_code": 0}')
    nudge = check_pre_finish_gate(tracker)
    assert nudge is not None
    assert "Boundary fidelity check" in nudge
    assert "OS user `user`" in nudge
    assert "protocol `ssh`" in nudge
    assert "port `:8080`" not in nudge  # 8080 WAS verified via curl!

    # 3. Once agent verifies OS user + sshd/SSH localhost transport, gate clears cleanly
    tracker.gate_fired = False
    tracker.record_tool_result("terminal", {"command": "id user || useradd -m user && service ssh start"}, '{"exit_code": 0}')
    assert check_pre_finish_gate(tracker) is None
