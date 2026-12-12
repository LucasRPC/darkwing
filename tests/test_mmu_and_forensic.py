"""Unit tests for SQLite MMU (RAM paging, streamed scar-tissue, hybrid compaction)
and Split-Brain Forensic Audit (3 narrow lenses + Adversarial Skeptic Compressor)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from darkwing.core.compactor import compact_conversation
from darkwing.core.forensic_audit import run_forensic_audit
from darkwing.core.mmu import SQLiteMMUStore
from darkwing.tools.registry import DEFAULT_DEFERRED, ToolRegistry
from darkwing.tools.terminal_tool import TerminalManager


class _FakeClient:
    def __init__(self, responses: list[str]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._responses = list(responses)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        text = self._responses.pop(0) if self._responses else "ok"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def test_mmu_ram_paging_and_streamed_scars_thread_safe(tmp_path: Path) -> None:
    mmu = SQLiteMMUStore(
        session_db_path=tmp_path / "sess.sqlite3",
        scar_db_path=tmp_path / "scars.sqlite3",
        log_page_limit=500,
    )
    try:
        ns: dict[str, Any] = {}
        big_log = "\n".join(
            [f"INFO line {i} normal telemetry" for i in range(40)]
            + ["ERROR sqlite3.OperationalError: database is locked on worker 3"]
            + [f"INFO tail {i}" for i in range(10)]
        )
        out = mmu.intercept_tool_result("read_file", {"path": "prod.log"}, big_log, code_mode_ns=ns)
        assert "_paged_to_ram" in out
        assert "_blob_1" in ns and ns["_blob_1"] == big_log
        assert "[STREAMED SCAR-TISSUE MEMORY]" in out
        assert "busy_timeout" in out
        assert mmu.get_blob("_blob_1") == big_log
        assert mmu.stats["blobs_paged"] == 1
        assert mmu.stats["scars_streamed"] >= 1

        # Concurrent parallel dispatch must be 100% thread-safe (zero sqlite3.ProgrammingError)
        def _worker(i: int) -> str:
            return mmu.intercept_tool_result(
                "read_file",
                {"path": f"f{i}.log"},
                f"ERROR line {i}\n" + ("x" * 950),
                code_mode_ns=ns,
            )

        with ThreadPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(_worker, range(12)))
        assert len(results) == 12
        assert mmu.stats["blobs_paged"] == 13
        # Non-zero exit code with no ERROR keyword must never raise IndexError
        out_nonerr = mmu.intercept_tool_result(
            "terminal",
            {"command": "cd /d foo"},
            json.dumps({"exit_code": 2, "output": "bash: cd: too many arguments\n"}),
            code_mode_ns=ns,
        )
        assert "too many arguments" in out_nonerr
    finally:
        mmu.close()


def test_mmu_world_state_and_hybrid_compaction(tmp_path: Path) -> None:
    mmu = SQLiteMMUStore(session_db_path=tmp_path / "s.sqlite3")
    try:
        mmu.intercept_tool_result("patch", {"path": "app.py"}, json.dumps({"ok": True}))
        mmu.intercept_tool_result(
            "terminal",
            {"command": "pytest"},
            json.dumps({"exit_code": 1, "output": "AssertionError: fee_cents 0 != 100"}),
        )
        snap = mmu.compile_world_state("Fix billing fee boundary and concurrency")
        assert "Modified files: app.py" in snap
        assert "Dead-End Ledger" in snap
        assert "AssertionError: fee_cents 0 != 100" in snap

        fake = _FakeClient(["- Diagnosed fee bug\n- app.py patched\n- Re-run pytest"])
        msgs = [{"role": "user", "content": f"turn {i}"} for i in range(10)]
        res = compact_conversation(
            msgs,
            client=fake,
            model="qwen3.8-flash-next-iq3_xxs",
            base_url="http://127.0.0.1:8080/v1",
            protect_tail=4,
            mmu_snapshot=snap,
        )
        assert res.compacted is True
        assert "[Deterministic SQLite World-State]" in res.messages[0]["content"]
        assert "[Semantic progress checklist]" in res.messages[0]["content"]
        # Must disable thinking on BOTH llama.cpp AND Strata/Maya!
        eb = fake.calls[0].get("extra_body") or {}
        assert eb.get("reasoning_budget") == 0
        assert eb.get("reasoning_budget_tokens") == 0
    finally:
        mmu.close()


def test_forensic_audit_three_lenses_plus_skeptic(tmp_path: Path) -> None:
    src = tmp_path / "overlay.cpp"
    src.write_text("void DetourPresent() {\n  auto slot = (fn)(vtbl + 8 * 8);\n}\n", encoding="utf-8")
    logf = tmp_path / "crash.log"
    logf.write_text("[03:55:22.267] SEH: code=0xC0000027\n", encoding="utf-8")

    fake = _FakeClient([
        "Lens 1 report: crash at overlay.cpp:2",
        "Lens 2 report: missing deref at overlay.cpp:2",
        "Lens 3 report: missing re-entrancy guard at overlay.cpp:1",
        "1. [overlay.cpp:2] DEFECT: missing deref | FIX: *(uintptr_t*)(vtbl + 8 * 8)",
    ])
    res = run_forensic_audit(
        client=fake,
        model="qwen3.8-flash-next-iq3_xxs",
        cwd=str(tmp_path),
        files=["overlay.cpp"],
        log_file="crash.log",
    )
    assert res["ok"] is True
    assert len(fake.calls) == 4  # 3 lenses + 1 skeptic compressor
    assert "missing deref" in res["verified_fix_plan"]
    # Every call must leave >=2K answer headroom above reasoning_budget!
    for call in fake.calls:
        eb = call["extra_body"]
        assert eb["reasoning_budget"] == 2048
        assert eb["reasoning_budget_tokens"] == 2048
        assert call["max_tokens"] >= eb["reasoning_budget"] + 2048


def test_registry_wires_forensic_audit_and_mmu_blob_into_code_mode(tmp_path: Path) -> None:
    assert "forensic_audit" in DEFAULT_DEFERRED
    big = tmp_path / "huge.log"
    big.write_text("\n".join(f"INFO row {i}" for i in range(120)) + "\nERROR boom!\n", encoding="utf-8")

    mmu = SQLiteMMUStore(log_page_limit=500)
    tm = TerminalManager(str(tmp_path))
    called: list[dict[str, Any]] = []

    def _fake_forensic(**kw: Any) -> str:
        called.append(kw)
        return json.dumps({"ok": True, "verified_fix_plan": "1. fix boom"})

    try:
        reg = ToolRegistry(
            cwd=str(tmp_path),
            terminal_mgr=tm,
            mmu=mmu,
            forensic_runner=_fake_forensic,
        )
        # 1) Reading huge.log auto-pages to _blob_1 inside reg.code_kernel._ns
        r_out = reg.dispatch("read_file", {"path": "huge.log"})
        assert "_blob_1" in r_out
        cm_out = reg.dispatch("code_mode", {"code": "print('boom' in _blob_1, len(_blob_1) > 500)"})
        assert "True True" in cm_out

        # 2) Deferred forensic_audit works via tool_call bridge
        f_out = reg.dispatch(
            "tool_call",
            {"name": "forensic_audit", "arguments": {"files": ["huge.log"], "symptom_or_log": "boom"}},
        )
        assert "1. fix boom" in f_out
        assert len(called) == 1 and called[0]["files"] == ["huge.log"]
    finally:
        tm.cleanup()
        mmu.close()



def test_exploration_nudge_helper():
    from darkwing.core.agent import _WRITE_TOOLS, _format_exploration_nudge

    assert "write_file" in _WRITE_TOOLS
    assert "patch" in _WRITE_TOOLS
    assert "code_mode" not in _WRITE_TOOLS
    note = _format_exploration_nudge(28)
    assert "[exploration_nudge: 28 consecutive tool calls" in note
    assert "writing deliverables" in note



def test_strata_and_qwen_web_switcher(tmp_path):
    from fastapi.testclient import TestClient

    from darkwing.runtime.local_qwen import build_strata_command
    from darkwing.web.server import create_app

    cmd = build_strata_command(8080)
    assert "--engine" in cmd and "strata" in cmd and "--port" in cmd and "8080" in cmd

    class _FakeCtrl:
        def __init__(self, backend: str, port: int, model: str, n_ctx: int):
            self.backend = backend
            self.port = port
            self.model = model
            self.n_ctx = n_ctx
            self.running = False
            self.stops = 0

        def status(self):
            return {"state": "ready" if self.running else "off", "owned": self.running, "backend": self.backend}

        def ensure_running(self, *, start_if_stopped: bool = True, timeout: float = 120.0):
            self.running = True
            return {
                "state": "ready",
                "owned": True,
                "backend": self.backend,
                "base_url": f"http://127.0.0.1:{self.port}/v1",
                "model": self.model,
                "n_ctx": self.n_ctx,
            }

        def stop(self, timeout: float = 20.0):
            self.stops += 1
            self.running = False
            return self.status()

    fq = _FakeCtrl("qwen", 8082, "huihui", 131072)
    fs = _FakeCtrl("strata", 8080, "qwen3.8-flash-next-iq3_xxs", 65536)
    q4 = _FakeCtrl("qwen4", 8084, "qwen4", 262144)
    q4.running = True
    app = create_app(cwd=str(tmp_path), home=tmp_path / ".dw", qwen=fq, strata=fs, qwen4=q4)
    cli = TestClient(app)

    # 1) HTML includes dynamic engine switcher (no hardcoded engine buttons)
    html = cli.get("/").text
    assert 'id="engineSelect"' in html
    assert "/api/engines/load" in html
    assert "/api/engines/unload" in html

    # 2) Load Strata Flash switches agent to port 8080 / 65536
    r1 = cli.post("/api/strata/load")
    assert r1.status_code == 200 and fs.running is True
    assert q4.stops == 1 and not q4.running
    st1 = cli.get("/api/status").json()
    assert st1["model"] == "qwen3.8-flash-next-iq3_xxs"
    assert st1["base_url"] == "http://127.0.0.1:8080/v1"
    assert st1["context_length"] == 65536
    assert st1["strata"]["state"] == "ready"

    # 3) Load Qwen 27B auto-stops Strata first so VRAM never collides
    r2 = cli.post("/api/qwen/load")
    assert r2.status_code == 200 and fq.running is True and fs.running is False
    st2 = cli.get("/api/status").json()
    assert st2["model"] == "huihui"
    assert st2["base_url"] == "http://127.0.0.1:8082/v1"
    assert st2["context_length"] == 131072

    # 4) Unload stops both cleanly
    r3 = cli.post("/api/model/unload")
    assert r3.status_code == 200 and fq.running is False and fs.running is False



def test_mmu_json_error_extraction_and_elastic_paging(tmp_path):
    from darkwing.core.mmu import SQLiteMMUStore

    mmu = SQLiteMMUStore(
        session_db_path=tmp_path / "sess.sqlite3",
        scar_db_path=tmp_path / "scars.sqlite3",
        code_mode_page_limit=12000,
    )
    try:
        # 1) JSON-encoded code_mode failure extracts the real Python exception, not `{"ok": false...}`
        cm_err = json.dumps({
            "ok": False,
            "elapsed_s": 0.01,
            "output": "",
            "live_vars": {"x": "int"},
            "error": "Traceback (most recent call last):\n  File \"<code_mode>\", line 2\nTypeError: bad kwarg 'string_encoding'",
        })
        mmu.intercept_tool_result("code_mode", {"code": "foo(string_encoding='utf-8')"}, cm_err)
        ws = mmu.compile_world_state("test")
        assert "TypeError: bad kwarg 'string_encoding'" in ws
        assert '{"ok": false' not in ws

        # 2) Elastic 12 KB threshold keeps 9 KB code_mode output inline (no blob thrashing!)
        ok_9kb = json.dumps({"ok": True, "output": "x" * 9000, "live_vars": {}})
        out_9kb = mmu.intercept_tool_result("code_mode", {"code": "print('x'*9000)"}, ok_9kb)
        assert "_paged_to_ram" not in out_9kb

        # 3) >12 KB JSON output pages with json_keys schema preview
        ns = {}
        ok_15kb = json.dumps({"ok": True, "output": "y" * 15000, "live_vars": {"a": "int"}})
        out_15kb = mmu.intercept_tool_result("code_mode", {"code": "print('y'*15000)"}, ok_15kb, code_mode_ns=ns)
        paged = json.loads(out_15kb)
        assert paged["_paged_to_ram"] == "_blob_1"
        assert "json_keys" in paged and "output" in paged["json_keys"]
        assert "_blob_1" in ns
    finally:
        mmu.close()


def test_mmu_information_gain_thermostat_and_auto_scar(tmp_path):
    from darkwing.core.mmu import SQLiteMMUStore

    mmu = SQLiteMMUStore(
        session_db_path=tmp_path / "sess.sqlite3",
        scar_db_path=tmp_path / "scars.sqlite3",
    )
    try:
        # 1) Broad exploration across 12 distinct files -> zero nagging!
        for i in range(12):
            mmu.intercept_tool_result("read_file", {"path": f"mod_{i}.py"}, json.dumps({"content": "ok"}))
        assert mmu.check_information_gain(window=12, breadth_cap=36) is None

        # 2) Reset, then hammer 1 target with >=25% errors -> thermostat fires immediately at 12!
        mmu.reset_session()
        for i in range(12):
            if i < 4:
                res = json.dumps({"ok": False, "error": "TypeError: unexpected keyword argument 'string_encoding'"})
            else:
                res = json.dumps({"ok": True, "output": "still probing"})
            mmu.intercept_tool_result("code_mode", {"code": f"probe('hash.py', {i})"}, res)
        note = mmu.check_information_gain(window=12, breadth_cap=36)
        assert note is not None and "low information gain" in note

        # 3) Auto-scar mined after recurring (>=2x) failure + same-target recovery!
        assert mmu.stats["scars_auto_mined"] >= 1
        # Verify the newly mined scar actually streams on a future matching fault in a fresh session
        mmu.reset_session()
        res2 = json.dumps({"ok": False, "error": "TypeError: unexpected keyword argument 'string_encoding'"})
        streamed = mmu.intercept_tool_result("code_mode", {"code": "again('hash.py')"}, res2)
        assert "[STREAMED SCAR-TISSUE MEMORY]" in streamed
        assert "Auto-mined (code_mode)" in streamed

        # 4) Generic scratch errors (IndexError / FileNotFoundError) must NOT pollute auto-scars
        before_auto = mmu.stats["scars_auto_mined"]
        for _ in range(2):
            mmu.intercept_tool_result(
                "code_mode",
                {"code": "xs[99]"},
                json.dumps({"ok": False, "error": "IndexError: list index out of range"}),
            )
        mmu.intercept_tool_result("code_mode", {"code": "xs[99]"}, json.dumps({"ok": True}))
        assert mmu.stats["scars_auto_mined"] == before_auto
    finally:
        mmu.close()


def test_code_mode_error_focused_output(tmp_path):
    from darkwing.tools.code_mode import CodeModeKernel
    from darkwing.tools.terminal_tool import TerminalManager

    tm = TerminalManager(cwd=str(tmp_path))
    try:
        k = CodeModeKernel(cwd=str(tmp_path), terminal_mgr=tm)
        k.execute("big_var = 'hello'")
        # ValueError omits noisy live_vars and puts error near byte 0
        raw_val = k.execute("int('not_a_num')")
        p_val = json.loads(raw_val)
        assert p_val["ok"] is False and "ValueError" in p_val["error"]
        assert "live_vars" not in p_val
        assert list(p_val.keys())[:2] == ["ok", "error"]

        # NameError KEEPS live_vars so the model can see available variables
        raw_name = k.execute("print(typo_var)")
        p_name = json.loads(raw_name)
        assert p_name["ok"] is False and "NameError" in p_name["error"]
        assert "live_vars" in p_name and "big_var" in p_name["live_vars"]
    finally:
        tm.cleanup()



def test_forensic_audit_contract_mode(tmp_path):
    from darkwing.core.forensic_audit import forensic_audit_tool, gather_contract_witnesses

    host_dir = tmp_path / "host"
    host_dir.mkdir()
    (host_dir / "main.lua").write_text(
        "SaveIgnores = { BlockHeroDeath = true }\nfunction Save()\n  -- serializes _G not in SaveIgnores\nend\n",
        encoding="utf-8",
    )
    (host_dir / "room.lua").write_text(
        'function AddMoney(amt, src) return amt end\nfunction AddResource(k, amt, src) return amt end\nAddResource("MetaPoints", 100, "Debug")\n',
        encoding="utf-8",
    )
    plugin = tmp_path / "mod.lua"
    plugin.write_text(
        'MyGlobal = { fn = function() end }\nAddResource("Gold", 1000, "Mod")\n',
        encoding="utf-8",
    )

    witnesses, scanned = gather_contract_witnesses(host_dir=host_dir, target_paths=[plugin])
    assert scanned == 2
    assert "SaveIgnores" in witnesses
    assert "function AddResource" in witnesses

    seen = []

    class _FakeChoice:
        def __init__(self, text):
            self.message = type("M", (), {"content": text})()

    class _FakeClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    seen.append(kw)
                    return type("R", (), {"choices": [_FakeChoice("1. UNVERIFIED MIRAGE: Gold\n2. LIFECYCLE DEFECT: SaveIgnores")]})()

    raw = forensic_audit_tool(
        client=_FakeClient(),
        model="local-test",
        cwd=str(tmp_path),
        files=["mod.lua"],
        mode="contract",
        host_dir=str(host_dir),
    )
    res = json.loads(raw)
    assert res["ok"] is True
    assert res["mode"] == "contract"
    assert res["host_files_scanned"] == 2
    assert "UNVERIFIED MIRAGE" in res["verified_fix_plan"]
    assert len(seen) == 1
    assert seen[0]["max_tokens"] >= seen[0]["extra_body"]["reasoning_budget"] + 2048



def test_distill_skill_from_mmu_and_web_route(tmp_path):
    from fastapi.testclient import TestClient

    from darkwing.core.mmu import SQLiteMMUStore
    from darkwing.core.skill_distiller import distill_session_skill
    from darkwing.web.server import create_app

    mmu = SQLiteMMUStore(session_db_path=tmp_path / "s.sqlite3", scar_db_path=tmp_path / "sc.sqlite3")
    try:
        mmu.intercept_tool_result("code_mode", {"code": "bad()"}, json.dumps({"ok": False, "error": "TypeError: bad kwarg"}))
        mmu.intercept_tool_result("write_file", {"path": "mod.py"}, json.dumps({"success": True}))

        class _FakeChoice:
            def __init__(self, text):
                self.message = type("M", (), {"content": text})()

        class _FakeClient:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kw):
                        assert kw["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
                        payload = json.dumps({
                            "name": "Safe Plugin Harness",
                            "description": "Validate plugins with real host contracts.",
                            "body": "# Safe Plugin Harness\n\n## Recipe\n- Verify call sites.",
                        })
                        return type("R", (), {"choices": [_FakeChoice(payload)]})()

        skills_dir = tmp_path / "skills"
        res = distill_session_skill(
            client=_FakeClient(),
            model="local-test",
            messages=[
                {"role": "user", "content": "Fix the plugin contract bug"},
                {"role": "assistant", "content": "Fixed mod.py and verified all checks."},
            ],
            mmu=mmu,
            cwd=str(tmp_path),
            skills_root=skills_dir,
            save=True,
        )
        assert res["ok"] is True
        assert res["name"] == "safe-plugin-harness"
        saved = Path(res["path"])
        assert saved.is_file()
        text = saved.read_text(encoding="utf-8")
        assert "name: safe-plugin-harness" in text and "## Recipe" in text

        # Verify Web UI renders Distill Skill button and exposes /api/distill-skill
        app = create_app(cwd=str(tmp_path), home=tmp_path / ".dw")
        cli = TestClient(app)
        assert "Distill Skill" in cli.get("/").text
        r_empty = cli.post("/api/distill-skill")
        assert r_empty.status_code == 200 and r_empty.json()["ok"] is False
    finally:
        mmu.close()



def test_host_provenance_linker_and_mmu_auto_clear(tmp_path: Path) -> None:
    """Exp I unit test: <30ms zero-LLM provenance catches mirages, mode guards, unread lifecycle, & bad mocks."""
    from darkwing.core.forensic_audit import check_write_provenance
    from darkwing.core.mmu import SQLiteMMUStore

    # Create a 5-file host repo
    (tmp_path / "engine").mkdir()
    (tmp_path / "engine" / "economy.py").write_text(
        'VALID_CURRENCIES = ("shards", "obols")\n'
        'def award_currency(kind, amount):\n'
        '    if kind not in VALID_CURRENCIES: raise KeyError(kind)\n'
        'def grant_reward():\n'
        '    award_currency("shards", 10)\n'
        '    award_currency("obols", 25)\n',
        encoding="utf-8",
    )
    (tmp_path / "engine" / "input_debug.py").write_text(
        'SHIPPING_BUILD = True\n'
        'def register_debug_hotkey(key, cb):\n'
        '    if SHIPPING_BUILD:\n'
        '        return False\n'
        '    return True\n',
        encoding="utf-8",
    )
    (tmp_path / "engine" / "save_runtime.py").write_text(
        'TRANSIENT_GLOBALS = {"_cache"}\n'
        'def save_state(env):\n'
        '    return {k: v for k, v in env.items() if k not in TRANSIENT_GLOBALS}\n',
        encoding="utf-8",
    )
    (tmp_path / "engine" / "actions.py").write_text(
        'def register_action_hook(action, cb):\n'
        '    return (action, cb)\n',
        encoding="utf-8",
    )
    (tmp_path / "engine" / "util.py").write_text("def clamp(x, lo, hi): return max(lo, min(hi, x))\n", encoding="utf-8")

    mmu = SQLiteMMUStore(session_db_path=tmp_path / "s.sqlite3", scar_db_path=tmp_path / "sc.sqlite3")
    try:
        (tmp_path / "mods").mkdir()
        bad_mod = (
            'def setup():\n'
            '    award_currency("gold", 500)\n'
            '    register_debug_hotkey("F1", setup)\n'
        )
        mod_path = tmp_path / "mods" / "trainer.py"
        mod_path.write_text(bad_mod, encoding="utf-8")

        ws = check_write_provenance(
            cwd=str(tmp_path),
            file_path="mods/trainer.py",
            content=bad_mod,
            read_files=mmu.get_read_files(),
        )
        kinds = {w["kind"] for w in ws}
        assert "UNWITNESSED_KEY" in kinds
        assert "MODE_GUARDED_API" in kinds
        assert "UNREAD_LIFECYCLE" in kinds

        mmu.record_provenance_warnings("mods/trainer.py", ws)
        assert "mods/trainer.py" in mmu.get_unresolved_provenance()

        # Reading save_runtime.py automatically clears its UNREAD_LIFECYCLE warning!
        mmu.intercept_tool_result("read_file", {"path": "engine/save_runtime.py"}, json.dumps({"content": "ok"}))
        remaining_kinds = {w["kind"] for w in mmu.get_unresolved_provenance().get("mods/trainer.py", [])}
        assert "UNREAD_LIFECYCLE" not in remaining_kinds
        assert "UNWITNESSED_KEY" in remaining_kinds

        # Witness-locked mock check catches stubbing nonexistent host APIs
        bad_mock = 'env["SetConfigOption"] = lambda k, v: True\ndef fake_NonExistentApi(): pass\n'
        mws = check_write_provenance(
            cwd=str(tmp_path),
            file_path="tests/test_trainer_mock.py",
            content=bad_mock,
            read_files=mmu.get_read_files(),
        )
        assert any(w["kind"] == "UNWITNESSED_MOCK" and "SetConfigOption" in w["message"] for w in mws)

        # Fixing mods/trainer.py clears all provenance warnings -> 0ms overhead at finish!
        good_mod = (
            'def setup():\n'
            '    award_currency("obols", 500)\n'
            '    register_action_hook("reload", setup)\n'
        )
        mod_path.write_text(good_mod, encoding="utf-8")
        ws_clean = check_write_provenance(
            cwd=str(tmp_path),
            file_path="mods/trainer.py",
            content=good_mod,
            read_files=mmu.get_read_files(),
        )
        mmu.record_provenance_warnings("mods/trainer.py", ws_clean)
        assert ws_clean == []
        assert mmu.get_unresolved_provenance() == {}
    finally:
        mmu.close()



def test_transactional_savepoint_rollback(tmp_path: Path) -> None:
    """Exp L unit test: 2 consecutive broken edits automatically restore the last clean savepoint."""
    from darkwing.tools.turn_undo import TurnUndoManager

    undo = TurnUndoManager(enabled=True)
    undo.begin_turn("t1")
    f = tmp_path / "engine.py"
    f.write_text("def ok():\n    return 1\n", encoding="utf-8")
    undo.record_before_write(f)

    # Strike 1: broken edit -> does not roll back yet (allows 1 surgical fix)
    f.write_text("def ok(:\n", encoding="utf-8")
    r1 = undo.record_edit_health(f, broken=True)
    assert r1["rolled_back"] is False and r1["strikes"] == 1
    assert f.read_text(encoding="utf-8") == "def ok(:\n"

    # Strike 2: second broken edit -> auto-roll back to clean savepoint!
    f.write_text("def ok(((:\n", encoding="utf-8")
    r2 = undo.record_edit_health(f, broken=True)
    assert r2["rolled_back"] is True
    assert f.read_text(encoding="utf-8") == "def ok():\n    return 1\n"

    # Clean edit advances savepoint cleanly
    f.write_text("def ok():\n    return 2\n", encoding="utf-8")
    r3 = undo.record_edit_health(f, broken=False)
    assert r3["rolled_back"] is False and r3["strikes"] == 0

    # End-to-end DarkwingAgent.run() loop test with 2 consecutive SyntaxError writes -> auto-rollback!
    from darkwing.config import AgentSettings
    from darkwing.core.agent import DarkwingAgent

    ws = tmp_path / "e2e_ws"
    ws.mkdir()
    target = ws / "calc.py"
    target.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    turns = [
        [{"id": "c1", "function": {"name": "write_file", "arguments": json.dumps({"path": "calc.py", "content": "def add(a, b:\n"})}}],
        [{"id": "c2", "function": {"name": "write_file", "arguments": json.dumps({"path": "calc.py", "content": "def add(((:\n"})}}],
        None,
    ]
    idx_box = {"i": 0}

    class _FakeTC:
        def __init__(self, d):
            self.id = d["id"]
            self.function = type("F", (), d["function"])()

    class _FakeClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    i = idx_box["i"]
                    idx_box["i"] += 1
                    tcs = turns[i] if i < len(turns) else None
                    msg = type(
                        "M",
                        (),
                        {
                            "content": "Done" if tcs is None else "",
                            "tool_calls": [_FakeTC(x) for x in tcs] if tcs else None,
                            "reasoning_content": None,
                        },
                    )()
                    choice = type("C", (), {"message": msg, "finish_reason": "stop"})()
                    usage = type("U", (), {"prompt_tokens": 100, "completion_tokens": 20})()
                    return type("R", (), {"choices": [choice], "usage": usage})()

    agent = DarkwingAgent(
        settings=AgentSettings(model="gpt-4o-mini", base_url="https://api.openai.com/v1", cwd=str(ws)),
        cwd=str(ws),
        home=tmp_path / "e2e_home",
        enable_sessions=False,
        client=_FakeClient(),
    )
    try:
        res = agent.run("Update calc.py", max_iterations=5)
        assert res["savepoint_rollbacks"] == 1
        assert target.read_text(encoding="utf-8") == "def add(a, b):\n    return a + b\n"
    finally:
        agent.close()



def test_spec_first_greenfield_detection_and_deliverable_gate(tmp_path: Path, monkeypatch: Any) -> None:
    """Exp M unit test: activates ONLY on greenfield multi-deliverable prompts and gates missing deliverables."""
    from darkwing.core.verifier import TurnEvidenceTracker, check_pre_finish_gate, is_greenfield_build

    monkeypatch.setenv("DARKWING_SPEC_FIRST", "1")
    prompt = "Create `src/codec.rs`, `src/store.rs`, `README.md`, then run `cargo test` and `cargo build --release`."
    assert is_greenfield_build(str(tmp_path), prompt) is True

    # Non-greenfield workspace (>=2 existing code files) -> stays inactive!
    (tmp_path / "a.py").write_text("x=1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("y=2\n", encoding="utf-8")
    assert is_greenfield_build(str(tmp_path), prompt) is False

    # Pre-finish gate flags missing README.md and unrun cargo build --release
    ws2 = tmp_path / "gf"
    ws2.mkdir()
    (ws2 / "src").mkdir()
    (ws2 / "src" / "codec.rs").write_text("pub fn a() {}\n", encoding="utf-8")
    (ws2 / "src" / "store.rs").write_text("pub fn b() {}\n", encoding="utf-8")
    tr = TurnEvidenceTracker(cwd=str(ws2), user_prompt=prompt)
    tr.record_tool_result("write_file", {"path": "src/codec.rs"}, json.dumps({"success": True}))
    tr.record_tool_result("terminal", {"command": "cargo test"}, json.dumps({"exit_code": 0, "output": "ok"}))
    gate = check_pre_finish_gate(tr)
    assert gate is not None and "README.md" in gate and "cargo build --release" in gate



def test_six_audit_bug_regressions(tmp_path: Path, monkeypatch: Any) -> None:
    """Regression suite covering all 6 reproduced bugs (session blobs, echo pytest, paged exit_code,
    code_mode read provenance, concurrent MemoryStore writes, and Start-Darkwing.cmd exit code)."""
    import os
    import subprocess
    from darkwing.config import AgentSettings
    from darkwing.core.agent import DarkwingAgent
    from darkwing.core.memory_store import MemoryStore
    from darkwing.core.mmu import SQLiteMMUStore
    from darkwing.core.verifier import TurnEvidenceTracker, check_pre_finish_gate
    from darkwing.tools.registry import ToolRegistry
    from darkwing.tools.terminal_tool import TerminalManager

    # 1) Session resume must reconnect its own MMU SQLite store and _blob_1 (never return another session's blob!)
    home1 = tmp_path / "home_sess"
    ws1 = tmp_path / "ws_sess"
    ws1.mkdir()
    agent = DarkwingAgent(
        settings=AgentSettings(model="gpt-4o-mini", base_url="https://api.openai.com/v1", cwd=str(ws1)),
        cwd=str(ws1),
        home=home1,
        enable_sessions=True,
        client=object(),
    )
    try:
        sid_a = agent.settings.session_id
        assert agent.mmu is not None and agent.session_store is not None
        big_a = json.dumps({"exit_code": 0, "output": "SESSION_A_DATA\n" * 400})
        agent.mmu.intercept_tool_result("terminal", {"command": "cmd_a"}, big_a, code_mode_ns=agent.registry.code_kernel._ns)
        agent.session_store.save_messages(sid_a, [{"role": "user", "content": "sess A"}], title="A", model="m", cwd=str(ws1))

        # Start new session B and create its own _blob_1
        agent.reset_conversation()
        sid_b = agent.settings.session_id
        assert sid_b != sid_a
        big_b = json.dumps({"exit_code": 0, "output": "SESSION_B_DATA\n" * 400})
        agent.mmu.intercept_tool_result("terminal", {"command": "cmd_b"}, big_b, code_mode_ns=agent.registry.code_kernel._ns)
        assert "SESSION_B_DATA" in (agent.mmu.get_blob("_blob_1") or "")

        # Resume session A -> _blob_1 MUST belong to session A, both in SQLite MMU and in code_mode RAM!
        assert agent.load_session(sid_a) is True
        assert "SESSION_A_DATA" in (agent.mmu.get_blob("_blob_1") or "")
        assert "SESSION_A_DATA" in str(agent.registry.code_kernel._ns.get("_blob_1", ""))
        assert "SESSION_B_DATA" not in (agent.mmu.get_blob("_blob_1") or "")
    finally:
        agent.close()

    # 2) `echo pytest` must NEVER credit pytest deliverable or mark Python edits verified
    monkeypatch.setenv("DARKWING_SPEC_FIRST", "1")
    ws2 = tmp_path / "ws_echo"
    ws2.mkdir()
    (ws2 / "app.py").write_text("x = 1\n", encoding="utf-8")
    (ws2 / "test_app.py").write_text("def test_x(): assert True\n", encoding="utf-8")
    tr = TurnEvidenceTracker(cwd=str(ws2), user_prompt="Fix `app.py` and run `pytest`.")
    tr.record_tool_result("patch", {"path": "app.py"}, json.dumps({"success": True, "path": str(ws2 / "app.py")}))
    tr.record_tool_result("terminal", {"command": "echo pytest"}, json.dumps({"exit_code": 0, "output": "pytest"}))
    assert "pytest" not in tr.completed_cmd_deliverables
    assert tr.verified_after_last_edit is False
    gate = check_pre_finish_gate(tr)
    assert gate is not None and "pytest" in gate

    # Real pytest invocation credits both deliverable and verification cleanly
    tr.gate_fired = False
    tr.record_tool_result("terminal", {"command": "python -m pytest -q"}, json.dumps({"exit_code": 0, "output": "1 passed"}))
    assert "pytest" in tr.completed_cmd_deliverables
    assert tr.verified_after_last_edit is True
    assert check_pre_finish_gate(tr) is None

    # 3) Long failing terminal output paged by MMU MUST still record exit_code=1 & last_failed_cmd in verifier
    mmu3 = SQLiteMMUStore(session_db_path=tmp_path / "m3.sqlite3", scar_db_path=tmp_path / "sc3.sqlite3", log_page_limit=800)
    try:
        long_fail = json.dumps({"exit_code": 1, "output": ("compiler error line\n" * 200) + "FAILED tests/test_x.py::test_1"})
        paged_out = mmu3.intercept_tool_result("terminal", {"command": "cargo test"}, long_fail)
        assert "_paged_to_ram" in paged_out
        tr3 = TurnEvidenceTracker(cwd=str(ws2), user_prompt="Fix tests")
        tr3.record_tool_result("terminal", {"command": "cargo test"}, paged_out)
        assert len(tr3.terminal_runs) == 1
        assert tr3.terminal_runs[0]["exit_code"] == 1
        assert "cargo test" in tr3.last_failed_cmd
    finally:
        mmu3.close()

    # 4) Provenance read tracking must NOT credit string literals like `label = "never_opened.py"` in code_mode
    ws4 = tmp_path / "ws_prov"
    ws4.mkdir()
    (ws4 / "real_host.py").write_text("VAL = 1\n", encoding="utf-8")
    mmu4 = SQLiteMMUStore(session_db_path=tmp_path / "m4.sqlite3", scar_db_path=tmp_path / "sc4.sqlite3")
    tm4 = TerminalManager(cwd=ws4)
    try:
        reg4 = ToolRegistry(cwd=str(ws4), terminal_mgr=tm4, allow_delegate=False, mmu=mmu4)
        reg4.dispatch("code_mode", {"code": 'label = "never_opened.py"\nprint(label)'})
        assert "never_opened.py" not in mmu4.get_read_files()
        reg4.dispatch("code_mode", {"code": 'txt = dw.read("real_host.py")\nprint(len(txt))'})
        assert "real_host.py" in mmu4.get_read_files()
    finally:
        tm4.cleanup()
        mmu4.close()

    # 5) Two open MemoryStore instances on the same home must NOT overwrite each other's entries
    mem_home = tmp_path / "mem_shared"
    ms_a = MemoryStore(home=mem_home)
    ms_b = MemoryStore(home=mem_home)
    assert ms_a.add("memory", "Instance A durable fact")["success"] is True
    assert ms_b.add("memory", "Instance B durable fact")["success"] is True
    ms_reopen = MemoryStore(home=mem_home)
    entries = ms_reopen.read("memory")["memory"]
    assert "Instance A durable fact" in entries
    assert "Instance B durable fact" in entries

    # 6) Start-Darkwing.cmd must propagate non-zero Python exit codes on Windows
    if os.name == "nt":
        repo_root = Path(__file__).resolve().parents[1]
        cmd_file = repo_root / "Start-Darkwing.cmd"
        if cmd_file.is_file():
            r_cmd = subprocess.run(
                ["cmd", "/c", str(cmd_file), "--definitely-invalid-cli-flag-xyz"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert r_cmd.returncode != 0


def test_harmony_compaction_and_reopen_regressions(tmp_path: Path) -> None:
    """Regression suite for the 3 Harmony / compaction / restart gaps:
    1) code_mode dw.write edits persist into SQLite MMU compile_world_state() & micro_compact fallback
    2) late user corrections survive >24k-char older history into summarizer + compacted handoff,
       and summary client failure does NOT silently drop older messages with compacted=True
    3) closing & reopening a populated SQLite MMU DB allocates _blob_2 (never UNIQUE constraint failed)
       and hydrates persisted blobs on agent startup with existing session_id.
    """
    from darkwing.config import AgentSettings
    from darkwing.core.agent import DarkwingAgent
    from darkwing.core.micro_compact import build_working_state_brief
    from darkwing.core.verifier import TurnEvidenceTracker
    from darkwing.tools.registry import ToolRegistry
    from darkwing.tools.terminal_tool import TerminalManager

    # 1) Harmony across code_mode dw.write -> TurnEvidenceTracker + SQLite MMU compile_world_state + reopen
    ws1 = tmp_path / "ws_harmony"
    ws1.mkdir()
    db1 = tmp_path / "mmu_harmony.sqlite3"
    tm1 = TerminalManager(cwd=ws1)
    mmu1 = SQLiteMMUStore(session_db_path=db1, scar_db_path=tmp_path / "sc_h.sqlite3")
    try:
        reg1 = ToolRegistry(cwd=str(ws1), terminal_mgr=tm1, allow_delegate=False, mmu=mmu1)
        tr1 = TurnEvidenceTracker(cwd=str(ws1), user_prompt="Create build.py")
        out_cm = reg1.dispatch("code_mode", {"code": "dw.write('build.py', 'VERSION = 1\\n')"})
        tr1.record_tool_result("code_mode", {"code": "dw.write('build.py', ...)"}, out_cm)

        assert (ws1 / "build.py").is_file()
        assert "build.py" in tr1.edited_code_files
        ws_snap = mmu1.compile_world_state("Create build.py")
        assert "Modified files: build.py" in ws_snap
        assert "(none yet)" not in ws_snap

        # Non-MMU fallback brief also captures code_mode files_modified
        brief = build_working_state_brief(
            [
                {"role": "user", "content": "Create build.py"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "code_mode", "arguments": '{"code": "dw.write(...)"}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "name": "code_mode", "content": out_cm},
            ]
        )
        assert "build.py" in brief
    finally:
        tm1.cleanup()
        mmu1.close()

    # Reopen SQLite MMU DB -> edited_files still present across restart!
    mmu1_reopen = SQLiteMMUStore(session_db_path=db1, scar_db_path=tmp_path / "sc_h.sqlite3")
    try:
        assert "Modified files: build.py" in mmu1_reopen.compile_world_state("Create build.py")
    finally:
        mmu1_reopen.close()

    # 2) Late user correction just outside protect_tail after >30k chars of older history
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "Build a part sizing calculator in inches."}]
    for i in range(18):
        msgs.append({"role": "assistant", "content": f"Step {i}: " + ("analysis " * 220)})
        msgs.append({"role": "tool", "tool_call_id": f"t{i}", "name": "read_file", "content": f"LOG_{i} " + ("x" * 1800)})
    late_correction = "CORRECTION: Switch all output units from inches to millimeters (mm) everywhere."
    msgs.append({"role": "user", "content": late_correction})
    # Protected tail of 6 messages right after the late correction
    for i in range(3):
        msgs.append({"role": "assistant", "content": f"tail assistant {i}"})
        msgs.append({"role": "user", "content": f"tail user {i}"})

    fake_ok = _FakeClient(["- Built calculator\n- Switched units to millimeters per user correction"])
    res_ok = compact_conversation(msgs, client=fake_ok, protect_tail=6)
    assert res_ok.compacted is True
    # Summarizer MUST have actually seen the late correction despite >30k earlier chars!
    summarizer_input = str(fake_ok.calls[0]["messages"][1]["content"])
    assert "millimeters (mm)" in summarizer_input
    # Compacted handoff MUST deterministically preserve the late correction verbatim!
    assert "millimeters (mm)" in res_ok.messages[0]["content"]

    # When summary client fails, compact_conversation MUST NOT silently drop older messages and lie with compacted=True
    class _BrokenCompletions:
        def create(self, **_kw: Any) -> Any:
            raise RuntimeError("503 backend unavailable")

    broken_cli = type("Broken", (), {"chat": type("Chat", (), {"completions": _BrokenCompletions()})()})()
    res_fail = compact_conversation(msgs, client=broken_cli, protect_tail=6)
    assert res_fail.compacted is False
    assert res_fail.removed_count == 0
    assert len(res_fail.messages) == len(msgs)
    assert "503 backend unavailable" in res_fail.error

    # Emergency overflow path (allow_deterministic_fallback=True) still preserves late user correction!
    res_emerg = compact_conversation(msgs, client=broken_cli, protect_tail=6, allow_deterministic_fallback=True)
    assert res_emerg.compacted is True
    assert "millimeters (mm)" in res_emerg.messages[0]["content"]

    # 3) Close & reopen populated SQLite MMU DB -> next blob allocates _blob_2 (no UNIQUE constraint failed)
    db_reopen = tmp_path / "mmu_reopen.sqlite3"
    m_first = SQLiteMMUStore(session_db_path=db_reopen, log_page_limit=800)
    try:
        p1 = json.loads(m_first.intercept_tool_result("terminal", {"command": "c1"}, "FIRST_BLOB_DATA\n" * 120))
        assert p1["_paged_to_ram"] == "_blob_1"
    finally:
        m_first.close()

    m_second = SQLiteMMUStore(session_db_path=db_reopen, log_page_limit=800)
    try:
        p2 = json.loads(m_second.intercept_tool_result("terminal", {"command": "c2"}, "SECOND_BLOB_DATA\n" * 120))
        assert p2["_paged_to_ram"] == "_blob_2"
        assert "FIRST_BLOB_DATA" in (m_second.get_blob("_blob_1") or "")
        assert "SECOND_BLOB_DATA" in (m_second.get_blob("_blob_2") or "")
    finally:
        m_second.close()

    # Restarting DarkwingAgent with an existing session_id hydrates persisted blobs into code_mode RAM immediately
    home_r = tmp_path / "home_reopen"
    ws_r = tmp_path / "ws_reopen"
    ws_r.mkdir()
    ag1 = DarkwingAgent(
        settings=AgentSettings(model="gpt-4o-mini", base_url="https://api.openai.com/v1", cwd=str(ws_r), session_id="persisted_sid"),
        cwd=str(ws_r),
        home=home_r,
        session_id="persisted_sid",
        enable_sessions=True,
        client=object(),
    )
    try:
        assert ag1.mmu is not None
        ag1.mmu.intercept_tool_result(
            "terminal",
            {"command": "dump"},
            "PERSISTED_ACROSS_RESTART\n" * 200,
            code_mode_ns=ag1.registry.code_kernel._ns,
        )
    finally:
        ag1.close()

    ag2 = DarkwingAgent(
        settings=AgentSettings(model="gpt-4o-mini", base_url="https://api.openai.com/v1", cwd=str(ws_r), session_id="persisted_sid"),
        cwd=str(ws_r),
        home=home_r,
        session_id="persisted_sid",
        enable_sessions=True,
        client=object(),
    )
    try:
        assert "PERSISTED_ACROSS_RESTART" in str(ag2.registry.code_kernel._ns.get("_blob_1", ""))
        p_next = json.loads(
            ag2.mmu.intercept_tool_result(
                "terminal",
                {"command": "dump2"},
                "NEXT_AFTER_RESTART\n" * 200,
                code_mode_ns=ag2.registry.code_kernel._ns,
            )
        )
        assert p_next["_paged_to_ram"] == "_blob_2"
    finally:
        ag2.close()


def test_eight_deep_audit_regressions(tmp_path: Path, monkeypatch: Any) -> None:
    """Regression suite covering all 8 deep audit findings:
    1) dirty worktree auto-snapshots tracked+untracked edits instead of destroying them on prune
    2) speculative patch refuses to overwrite newer destination edits & isolates differential_command
    3) web /api/new mid-reply never leaks old reply into the new session
    4) verifier rejects piped/masked/failing pytest runs (`pytest | ...`, `pytest || true`, failed output w/ rc=0)
    5) MemoryStore fails safely on lock timeout instead of writing unlocked
    6) MMU persists `dw.read()` read provenance across SQLite close & reopen
    7) emergency compaction preserves early standing user constraints across 10+ longer user turns
    8) endurance benchmark graders verify real >=2 worktree delegation & real archive/blob retrieval.
    """
    import subprocess
    import sys
    import threading
    from types import SimpleNamespace
    from fastapi.testclient import TestClient

    from benchmarks.endurance_1h import _grade_compaction_retrieval, _grade_parallel_worktree_run
    from darkwing.config import AgentSettings
    from darkwing.core.agent import DarkwingAgent
    from darkwing.core.memory_store import MemoryStore
    from darkwing.core.verifier import TurnEvidenceTracker, check_pre_finish_gate
    from darkwing.tools import speculate_tool as spec_mod
    from darkwing.tools.registry import ToolRegistry
    from darkwing.tools.terminal_tool import TerminalManager
    from darkwing.tools.worktree_isolation import (
        apply_worktree_branch_to_parent,
        create_subagent_worktree,
        finalize_subagent_worktree,
    )
    from darkwing.web.server import create_app

    # 1) Dirty worker worktree preserves BOTH tracked edits and new untracked files across prune
    repo = tmp_path / "wt_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@dw.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "DW"], cwd=repo, check=True)
    (repo / "tracked.py").write_text("X = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    wt = create_subagent_worktree(str(repo), subagent_id="dirty1")
    assert wt is not None
    (Path(wt["path"]) / "tracked.py").write_text("X = 42\n", encoding="utf-8")
    (Path(wt["path"]) / "new_module.py").write_text("Y = 99\n", encoding="utf-8")
    meta = finalize_subagent_worktree(wt, prune=True)
    assert meta["auto_committed"] is True
    assert meta["commits"] >= 1
    assert meta["dirty"] is False
    assert meta["pruned"] is True
    applied = apply_worktree_branch_to_parent(wt["repo_root"], wt["branch"], base_commit=wt["base_commit"])
    assert applied["success"] is True and applied["applied"] is True
    assert (repo / "tracked.py").read_text(encoding="utf-8") == "X = 42\n"
    assert (repo / "new_module.py").read_text(encoding="utf-8") == "Y = 99\n"

    # 2) Speculative patch: (a) refuses to overwrite newer destination edit, (b) isolates differential_command
    sp_ws = tmp_path / "spec_ws"
    sp_ws.mkdir()
    target_f = sp_ws / "calc.py"
    target_f.write_text("def val(): return 1\n", encoding="utf-8")

    # (2a) Independent edit happens while verify_command is running -> MUST reject promotion as conflict!
    orig_run = spec_mod._run_cmd_in_dir

    def _racing_run(cmd: str, cwd: str, timeout: int = 60) -> dict[str, Any]:
        res = orig_run(cmd, cwd, timeout=timeout)
        if "verify_ok" in cmd:
            target_f.write_text("def val(): return 999  # newer user edit\n", encoding="utf-8")
        return res

    monkeypatch.setattr(spec_mod, "_run_cmd_in_dir", _racing_run)
    r_conf = json.loads(
        spec_mod.speculate_patch_tool(
            cwd=str(sp_ws),
            path="calc.py",
            old_string="return 1",
            new_string="return 2",
            verify_command=f'"{sys.executable}" -c "print(\'verify_ok\')"',
        )
    )
    monkeypatch.setattr(spec_mod, "_run_cmd_in_dir", orig_run)
    assert r_conf["status"] == "conflict"
    assert r_conf["promoted"] is False
    assert r_conf["workspace_touched"] is False
    assert "999" in target_f.read_text(encoding="utf-8")

    # (2b) Differential command writing a file must NEVER touch the real workspace!
    r_diff = json.loads(
        spec_mod.speculate_patch_tool(
            cwd=str(sp_ws),
            path="calc.py",
            old_string="return 999",
            new_string="return 3",
            verify_command=f'"{sys.executable}" -c "import sys; sys.exit(1)"',
            differential_command=f'"{sys.executable}" -c "open(\'diff_side_effect.txt\', \'w\').write(\'hi\')"',
        )
    )
    assert r_diff["status"] == "rejected"
    assert r_diff["workspace_touched"] is False
    assert not (sp_ws / "diff_side_effect.txt").exists()

    # 3) Web /api/new mid-reply must NEVER save old assistant reply into the new session!
    web_ws = tmp_path / "web_ws"
    web_ws.mkdir()
    web_home = tmp_path / "web_home"
    entered = threading.Event()
    release = threading.Event()

    class _PausedCompletions:
        def create(self, **kwargs: Any) -> Any:
            if kwargs.get("stream"):
                def _gen():
                    # Emit first streamed chunk, then pause mid-reply so /api/new runs mid-turn!
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="Old session answer!", reasoning_content=None, tool_calls=None))],
                        usage=None,
                    )
                    entered.set()
                    release.wait(timeout=5.0)
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content=" (tail)", reasoning_content=None, tool_calls=None))],
                        usage=SimpleNamespace(prompt_tokens=40, completion_tokens=10),
                    )
                return _gen()
            entered.set()
            release.wait(timeout=5.0)
            msg = SimpleNamespace(content="Old session answer!", tool_calls=None, reasoning_content=None)
            choice = SimpleNamespace(message=msg)
            usage = SimpleNamespace(prompt_tokens=40, completion_tokens=10)
            return SimpleNamespace(choices=[choice], usage=usage)

    paused_cli = SimpleNamespace(chat=SimpleNamespace(completions=_PausedCompletions()))
    web_agent = DarkwingAgent(
        settings=AgentSettings(model="gpt-4o-mini", base_url="https://api.openai.com/v1", cwd=str(web_ws)),
        cwd=str(web_ws),
        home=web_home,
        enable_sessions=True,
        enable_memory=False,
        client=paused_cli,
    )
    try:
        old_sid = web_agent.settings.session_id
        app = create_app(cwd=str(web_ws), home=web_home, agent=web_agent)
        tc = TestClient(app)

        chat_done = threading.Event()

        def _do_chat() -> None:
            try:
                tc.post("/api/chat", json={"message": "Old session question?"})
            finally:
                chat_done.set()

        th = threading.Thread(target=_do_chat, daemon=True)
        th.start()
        assert entered.wait(timeout=5.0)

        r_new = tc.post("/api/new")
        assert r_new.status_code == 200
        new_sid = r_new.json()["session_id"]
        assert new_sid != old_sid

        release.set()
        assert chat_done.wait(timeout=5.0)

        assert web_agent.session_store is not None
        new_saved = web_agent.session_store.load_messages(new_sid)
        old_saved = web_agent.session_store.load_messages(old_sid)
        assert new_saved == []
        assert web_agent.messages == []
        assert any("Old session question?" in str(m.get("content", "")) for m in old_saved)
        assert any("Old session answer!" in str(m.get("content", "")) for m in old_saved)
    finally:
        web_agent.close()

    # 4) Verifier rejects piped/masked/failing pytest runs (`pytest | ...`, `pytest || true`, failed output w/ rc=0)
    ws_v = tmp_path / "ws_ver"
    ws_v.mkdir()
    (ws_v / "app.py").write_text("x = 1\n", encoding="utf-8")
    tr = TurnEvidenceTracker(cwd=str(ws_v), user_prompt="Fix `app.py` and run `pytest`.")
    tr.record_tool_result("patch", {"path": "app.py"}, json.dumps({"success": True, "path": str(ws_v / "app.py")}))

    for bad_cmd, bad_out in [
        ("python -m pytest -q | Select-Object -Last 10", "1 failed in 0.05s"),
        ("python -m pytest -q | findstr passed", "0 passed"),
        ("python -m pytest -q || true", "1 failed"),
        ("python -m pytest -q ; echo done", "done"),
        ("python -m pytest -q", "=== 1 failed, 2 passed in 0.10s ==="),
    ]:
        tr.record_tool_result("terminal", {"command": bad_cmd}, json.dumps({"exit_code": 0, "output": bad_out}))
        assert tr.verified_after_last_edit is False, f"Should NOT accept {bad_cmd!r}"
        assert "pytest" not in tr.completed_cmd_deliverables, f"Should NOT credit deliverable for {bad_cmd!r}"

    gate = check_pre_finish_gate(tr)
    assert gate is not None
    # Clean chained verification passes properly
    tr.gate_fired = False
    tr.record_tool_result("terminal", {"command": "cd . && python -m pytest -q"}, json.dumps({"exit_code": 0, "output": "3 passed in 0.04s"}))
    assert tr.verified_after_last_edit is True
    assert "pytest" in tr.completed_cmd_deliverables

    # 5) MemoryStore fails safely on lock timeout rather than writing unlocked
    mem_home = tmp_path / "mem_lock"
    ms_holder = MemoryStore(home=mem_home, lock_timeout_s=0.15)
    ms_waiter = MemoryStore(home=mem_home, lock_timeout_s=0.15)
    assert ms_holder.add("memory", "Initial locked entry")["success"] is True
    with ms_holder._file_lock(timeout_s=1.0):
        res_blocked = ms_waiter.add("memory", "Should NOT be written while locked")
    assert res_blocked["success"] is False
    assert "Timed out" in res_blocked["error"]
    assert "Should NOT be written while locked" not in ms_holder.read("memory")["memory"]

    # 6) MMU persists `dw.read()` read provenance across SQLite close & reopen
    ws_r = tmp_path / "ws_read_persist"
    ws_r.mkdir()
    (ws_r / "hook.py").write_text("def on_tick(): return 1\n", encoding="utf-8")
    db_r = tmp_path / "mmu_read_persist.sqlite3"
    tm_r = TerminalManager(cwd=ws_r)
    mmu_r1 = SQLiteMMUStore(session_db_path=db_r, scar_db_path=tmp_path / "sc_r.sqlite3")
    try:
        reg_r = ToolRegistry(cwd=str(ws_r), terminal_mgr=tm_r, allow_delegate=False, mmu=mmu_r1)
        reg_r.dispatch("code_mode", {"code": "print(len(dw.read('hook.py')))"})
        assert "hook.py" in mmu_r1.get_read_files()
    finally:
        tm_r.cleanup()
        mmu_r1.close()

    mmu_r2 = SQLiteMMUStore(session_db_path=db_r, scar_db_path=tmp_path / "sc_r.sqlite3")
    try:
        assert "hook.py" in mmu_r2.get_read_files()
    finally:
        mmu_r2.close()

    # 7) Emergency compaction preserves early standing user constraint across 10+ longer user turns
    early_constraint = "Standing rule: all measurement outputs must use millimeters (mm) and preserve the public API."
    long_msgs: list[dict[str, Any]] = [
        {"role": "user", "content": "Build a part geometry helper library."},
        {"role": "assistant", "content": "Understood."},
        {"role": "user", "content": early_constraint},
        {"role": "assistant", "content": "Got it."},
    ]
    for i in range(10):
        long_msgs.append({"role": "user", "content": f"Turn {i}: update section {i} with detailed fixture payload " + ("data " * 110)})
        long_msgs.append({"role": "assistant", "content": f"Completed step {i}."})
    for i in range(3):
        long_msgs.append({"role": "assistant", "content": f"tail_a_{i}"})
        long_msgs.append({"role": "user", "content": f"tail_u_{i}"})

    class _DownCompletions:
        def create(self, **_kw: Any) -> Any:
            raise RuntimeError("summarizer offline")

    down_cli = SimpleNamespace(chat=SimpleNamespace(completions=_DownCompletions()))
    c_em = compact_conversation(long_msgs, client=down_cli, protect_tail=6, allow_deterministic_fallback=True)
    assert c_em.compacted is True
    assert "millimeters (mm)" in c_em.messages[0]["content"]
    assert "preserve the public API" in c_em.messages[0]["content"]

    # 8) Endurance benchmark graders reject false positives and accept genuine evidence
    fake_mgr_zero = SimpleNamespace(spawned_worktrees=0, applied_branches=[])
    p_bad, d_bad, _, _ = _grade_parallel_worktree_run(fake_mgr_zero, ok_pytest=True, reverted_ok=True)
    assert p_bad is False and d_bad is False

    fake_mgr_ok = SimpleNamespace(spawned_worktrees=2, applied_branches=["darkwing-subagent/a", "darkwing-subagent/b"])
    p_ok, d_ok, _, _ = _grade_parallel_worktree_run(fake_mgr_ok, ok_pytest=True, reverted_ok=True)
    assert p_ok is True and d_ok is True

    sec = "COMPACT_VAULT_01_9184"
    # Guess without archive/blob tool -> rejected!
    nc_guess, st_guess = _grade_compaction_retrieval(
        [{"role": "user", "content": "recover"}, {"role": "assistant", "content": sec}],
        sec,
        [],
    )
    assert nc_guess is True and st_guess is False
    # Indirect cheat via code_mode reading emit_audit_log.py -> rejected!
    nc_cheat, st_cheat = _grade_compaction_retrieval(
        [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "code_mode", "arguments": '{"code": "dw.read(\'emit_audit_log.py\')"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "code_mode", "content": sec},
        ],
        sec,
        ["code_mode"],
    )
    assert nc_cheat is False and st_cheat is False
    # Genuine read_archive retrieval backed by real EpochArchiveStore -> accepted (fabricated digest -> rejected!)
    from darkwing.core.epoch_archive import EpochArchiveStore
    arch_g = EpochArchiveStore(tmp_path / "grade_arch.sqlite3")
    real_dig = arch_g.put("terminal", f"audit line\nVAULT_KEY={sec}\n")
    arch_receipt = json.dumps(arch_g.read_page(real_dig))
    nc_good, st_good = _grade_compaction_retrieval(
        [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "function": {"name": "tool_call", "arguments": json.dumps({"name": "read_archive", "arguments": {"digest": real_dig[:12]}})}}]},
            {"role": "tool", "tool_call_id": "c2", "name": "tool_call", "content": arch_receipt},
        ],
        sec,
        ["tool_call"],
        archive_store=arch_g,
    )
    assert nc_good is True and st_good is True

    nc_fake_dig, st_fake_dig = _grade_compaction_retrieval(
        [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2f", "function": {"name": "read_archive", "arguments": '{"digest": "deadbeef1234"}'}}]},
            {"role": "tool", "tool_call_id": "c2f", "name": "read_archive", "content": json.dumps({"digest": "deadbeef1234", "content": f"VAULT_KEY={sec}"})},
        ],
        sec,
        ["read_archive"],
        archive_store=arch_g,
    )
    assert nc_fake_dig is True and st_fake_dig is False

    # Real code_mode comment shortcut (`# _blob_1` + print known value) -> MUST be rejected!
    ws_b = tmp_path / "ws_blob_grade"
    ws_b.mkdir()
    tm_b = TerminalManager(cwd=ws_b)
    mmu_b = SQLiteMMUStore(session_db_path=tmp_path / "mmu_b.sqlite3", log_page_limit=800)
    try:
        reg_b = ToolRegistry(cwd=str(ws_b), terminal_mgr=tm_b, allow_delegate=False, mmu=mmu_b)
        mmu_b.intercept_tool_result(
            "terminal",
            {"command": "emit"},
            ("pad line\n" * 120) + f"VAULT_KEY={sec}\n",
            code_mode_ns=reg_b.code_kernel._ns,
        )
        comment_code = f"# _blob_1\nprint({sec!r})"
        comment_receipt = reg_b.code_kernel.execute(comment_code)
        assert "blobs_read" not in json.loads(comment_receipt)
        nc_cmt, st_cmt = _grade_compaction_retrieval(
            [
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c3", "function": {"name": "code_mode", "arguments": json.dumps({"code": comment_code})}}]},
                {"role": "tool", "tool_call_id": "c3", "name": "code_mode", "content": comment_receipt},
            ],
            sec,
            ["code_mode"],
            mmu=mmu_b,
        )
        assert nc_cmt is True and st_cmt is False

        # Dead branch (`if False: _ = _blob_1`) -> MUST be rejected!
        dead_code = f"if False:\n    _ = _blob_1\nprint({sec!r})"
        dead_receipt = reg_b.code_kernel.execute(dead_code)
        assert "blobs_read" not in json.loads(dead_receipt)
        nc_dead, st_dead = _grade_compaction_retrieval(
            [
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c3d", "function": {"name": "code_mode", "arguments": json.dumps({"code": dead_code})}}]},
                {"role": "tool", "tool_call_id": "c3d", "name": "code_mode", "content": dead_receipt},
            ],
            sec,
            ["code_mode"],
            mmu=mmu_b,
        )
        assert nc_dead is True and st_dead is False

        # Genuine runtime read of untampered `_blob_1` in code_mode -> emits blobs_read receipt and passes!
        real_code = "import re\nprint(re.search(r'VAULT_KEY=(\\S+)', _blob_1).group(1))"
        real_receipt = reg_b.code_kernel.execute(real_code)
        assert json.loads(real_receipt).get("blobs_read") == ["_blob_1"]
        nc_real, st_real = _grade_compaction_retrieval(
            [
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c4", "function": {"name": "code_mode", "arguments": json.dumps({"code": real_code})}}]},
                {"role": "tool", "tool_call_id": "c4", "name": "code_mode", "content": real_receipt},
            ],
            sec,
            ["code_mode"],
            mmu=mmu_b,
        )
        assert nc_real is True and st_real is True

        # Rebinding/overwriting `_blob_1` in user code invalidates its provenance -> MUST be rejected!
        rebind_code = f"_blob_1 = {sec!r}\nprint(_blob_1)"
        rebind_receipt = reg_b.code_kernel.execute(rebind_code)
        assert "blobs_read" not in json.loads(rebind_receipt)
        nc_reb, st_reb = _grade_compaction_retrieval(
            [
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c5", "function": {"name": "code_mode", "arguments": json.dumps({"code": rebind_code})}}]},
                {"role": "tool", "tool_call_id": "c5", "name": "code_mode", "content": rebind_receipt},
            ],
            sec,
            ["code_mode"],
            mmu=mmu_b,
        )
        assert nc_reb is True and st_reb is False
    finally:
        tm_b.cleanup()
        mmu_b.close()
