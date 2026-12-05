import json
from pathlib import Path

import pytest

from darkwing.core.agent import DarkwingAgent
from darkwing.core.mmu import decode_tool_receipt
from darkwing.tools import file_ops, post_edit_diagnostics
from darkwing.tools.turn_undo import TurnUndoManager


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("method", ["write", "patch"])
def test_compound_savepoints_take_effect_before_next_sdk_call(tmp_path, monkeypatch, enabled, method):
    ws = tmp_path / "project"
    ws.mkdir()
    target = ws / "parse.py"
    original = b"# baseline\r\nnumber = 1\n"
    target.write_bytes(original)
    monkeypatch.setenv("DARKWING_SAVEPOINT_ROLLBACK", str(int(enabled)))
    agent = DarkwingAgent(cwd=str(ws), home=tmp_path / "home", enable_memory=False)
    def edit(old, new):
        if method == "write":
            return f"dw.write('parse.py', {new!r})"
        return f"dw.patch('parse.py', {old!r}, {new!r})"

    code = "\n".join([
        edit("number = 1", "def invalid(:"),
        "dw.write('notes.txt', 'kept')",
        "second = " + edit("def invalid(:", "def again((:"),
        "dw.emit(second.success)",
        "dw.emit(dw.read('parse.py'))",
    ])
    call = {"id": "compound", "type": "function", "function": {"name": "code_mode", "arguments": json.dumps({"code": code})}}
    monkeypatch.setattr(agent, "_call_model", lambda **_: (
        {"role": "assistant", "content": "", "tool_calls": [call]}, {"prompt_tokens": 1, "completion_tokens": 1, "cached_tokens": 0}))
    try:
        res = agent.run("Update the parser", max_iterations=1)
        msg = next(m for m in agent.messages if m["role"] == "tool")
        receipt = decode_tool_receipt(msg["content"].split("\n[", 1)[0].rstrip())
        assert res["savepoint_rollbacks"] == int(enabled)
        assert (ws / "notes.txt").read_text() == "kept"
        assert {"notes.txt", "parse.py"} == set(receipt["files_modified"])
        if enabled:
            assert receipt["savepoint_rollbacks"] == [str(target)]
            assert target.read_bytes() == original
            assert "False\n# baseline" in receipt["output"] and "diagnostics" not in receipt
        else:
            assert "savepoint_rollbacks" not in receipt and "def again((:" in target.read_text()
    finally:
        agent.close()


def test_auto_restore_preserves_concurrent_edit_during_diagnostics(tmp_path, monkeypatch):
    mgr = TurnUndoManager()
    path = tmp_path / "parse.py"
    path.write_text("number = 1")
    first = json.loads(file_ops.write_file_tool(path.name, "def first(:", cwd=str(tmp_path), undo_mgr=mgr))
    assert first["diagnostics"]
    original_diag = post_edit_diagnostics.collect_diagnostics
    def interleave(p, text=None):
        if text == "def second(:":
            Path(p).write_bytes(b"number = 42")
        return original_diag(p, text=text)
    monkeypatch.setattr(post_edit_diagnostics, "collect_diagnostics", interleave)
    second = json.loads(file_ops.write_file_tool(path.name, "def second(:", cwd=str(tmp_path), undo_mgr=mgr))
    assert "changed" in second["savepoint_errors"][str(path)] and not second.get("savepoint_rollbacks")
    assert path.read_bytes() == b"number = 42"


def test_independent_work_between_strikes_becomes_the_new_baseline(tmp_path):
    mgr = TurnUndoManager()
    path = tmp_path / "parse.py"
    path.write_bytes(b"number = 1")
    def write(text):
        return json.loads(file_ops.write_file_tool(path.name, text, cwd=str(tmp_path), undo_mgr=mgr))
    write("def first(:")
    path.write_bytes(b"number = 78\r\n")
    assert "savepoint_rollbacks" not in write("def second(:")
    assert write("def third(:")["savepoint_rollbacks"] == [str(path)]
    assert path.read_bytes() == b"number = 78\r\n"
