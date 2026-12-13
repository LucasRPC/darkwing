"""Regression tests for audited stability, honesty, and edge-case fixes."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

from darkwing.core.agent import DarkwingAgent
from darkwing.core.epoch_archive import EpochArchiveStore
from darkwing.core.mmu import SQLiteMMUStore
from darkwing.core.verifier import TurnEvidenceTracker, classify_command
from darkwing.providers.adapters import HarmonizedAnthropicClient, HarmonizedOpenAIClient, _AnthropicSSEStream
from darkwing.tools.file_ops import read_file_tool
from darkwing.web.server import _EventStream


def test_previous_cancelled_does_not_poison_unrelated_qa():
    t = TurnEvidenceTracker(".", "What is the capital of France?")
    t.previous_cancelled = True
    assert t.verification_gap() == ""
    reply = "Paris — that is done and working as expected."
    assert t.checked_reply(reply) == reply


def test_answer_constraint_never_forges_wrong_math():
    t = TurnEvidenceTracker(".", "What is 217 * 14?")
    assert t.checked_reply("3028") == "3028"
    assert t.reply_status == "mismatch"


def test_web_event_stream_handles_closed_loop_safely():
    stream = _EventStream()
    loop = asyncio.new_event_loop()
    ev = asyncio.Event()
    stream._waiting = (loop, ev)
    loop.close()
    stream.put({"type": "token", "turn_id": 1, "text": "hello"})
    assert stream._closed is True


def test_epoch_archive_handles_unpaired_surrogates(tmp_path: Path):
    store = EpochArchiveStore(tmp_path / "ep.sqlite3")
    key = store.put("terminal", "bad path \udce2\udc80\udc94 output")
    page = store.read_page(key, offset=0, limit=200)
    assert "bad path" in page["content"]


def test_shell_classifier_handles_quoted_env_and_flags():
    info = classify_command('FOO="a b" pytest -k="test_a or test_b"')
    assert info["verification"] is True


def test_retrying_check_normalizes_command_key():
    t = TurnEvidenceTracker(".", "Fix tests")
    t.record_tool_result("terminal", {"command": "python3 -m pytest -q"}, json.dumps({"exit_code": 1, "output": "1 failed"}))
    assert t.retrying_check("python3 -m pytest -q") is True


def test_mmu_preserves_dotfile_reads_and_4k_page_size(tmp_path: Path):
    dbp = tmp_path / "mmu.sqlite3"
    store = SQLiteMMUStore(session_db_path=dbp)
    store.intercept_tool_result("read_file", {"path": ".github/workflows/ci.yml"}, json.dumps({"content": "name: CI"}))
    reads = store.get_read_files()
    store.close()
    assert ".github/workflows/ci.yml" in reads
    conn = sqlite3.connect(dbp)
    try:
        assert conn.execute("PRAGMA page_size").fetchone()[0] >= 4096
    finally:
        conn.close()


def test_browser_verification_after_backend_tests_does_not_deadlock():
    t = TurnEvidenceTracker(".", "Fix app.py and index.html")
    t.record_tool_result("patch", {"path": "app.py"}, json.dumps({"success": True, "path": "app.py"}))
    t.record_tool_result("terminal", {"command": "pytest"}, json.dumps({"exit_code": 0, "output": "2 passed"}))
    assert t.verified_after_last_edit is True
    t.record_tool_result("patch", {"path": "index.html"}, json.dumps({"success": True, "path": "index.html"}))
    t.record_tool_result("web_inspect", {"target": "index.html"}, json.dumps({"ok": True, "target": "index.html", "issue_count": 0}))
    assert t.verification_gap() == ""
    assert t.verified_after_last_edit is True


def test_cancelled_held_reply_flushes_partial_tokens_to_cli(tmp_path: Path):
    shown: list[str] = []
    agent = DarkwingAgent(
        home=tmp_path / "home",
        cwd=str(tmp_path),
        client=SimpleNamespace(),
        on_token=shown.append,
        base_url="https://fake.local/v1",
        enable_sessions=False,
        enable_memory=False,
        model="fake",
    )
    try:
        def fake_create(**_kw):
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Halfway answer "))])
            agent.cancel()
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="more"))])

        agent._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        res = agent.run("Return only JSON.", max_iterations=1)
        assert res["cancelled"] is True
        assert "".join(shown).strip() == "Halfway answer"
    finally:
        agent.close()


def test_provider_clients_expose_close_and_anthropic_error_closes_cleanly():
    closed = []

    class FakeSDK:
        def __init__(self, **_kw):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_k: None))

        def close(self):
            closed.append("openai")

    from darkwing.providers import get_provider_spec

    oc = HarmonizedOpenAIClient(
        spec=get_provider_spec("openai"),
        base_url="https://api.openai.com/v1",
        api_key="test",
        openai_cls=FakeSDK,
    )
    oc.close()
    assert closed == ["openai"]

    ac = HarmonizedAnthropicClient(spec=get_provider_spec("anthropic"), base_url="https://api.anthropic.com", api_key="test")
    ac.close()

    cm_exited = []

    class FakeResp:
        status_code = 429

        def read(self):
            return b'{"error":"rate_limit"}'

    class FakeCM:
        def __enter__(self):
            return FakeResp()

        def __exit__(self, *args):
            cm_exited.append(True)

    class FakeHTTP:
        def stream(self, *args, **kwargs):
            return FakeCM()

    try:
        _AnthropicSSEStream(FakeHTTP(), "https://api.anthropic.com/v1/messages", {}, {})
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert "429" in str(exc)
    assert cm_exited == [True]


def test_read_file_single_handle_normalizes_crlf_and_bounds_size(tmp_path: Path):
    f = tmp_path / "sample.txt"
    f.write_bytes(b"line1\r\nline2\r\nline3\r\n")
    out = json.loads(read_file_tool("sample.txt", cwd=str(tmp_path)))
    assert out["total_lines"] == 3
    assert "\r" not in out["content"]
