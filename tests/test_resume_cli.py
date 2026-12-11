import os
import subprocess
import sys

import pytest

from darkwing.core.sessions import SessionStore


@pytest.mark.parametrize("selection,expected", [
    ("last", "Saved result 2"),
    ("1", "Saved result 2"),
    ("89abc0", "Saved result 0"),
    ("billing", "Saved result 1"),
    ("dw_89abc0", "Saved result 0"),
    ("dw_89", "matches"),
    ("missing", "unavailable"),
    ("unknown", "No matching"),
])
def test_resume_from_real_cli(tmp_path, selection, expected):
    home = tmp_path / "state"
    store = SessionStore(home / "sessions.sqlite3")
    other = tmp_path / "other"
    other.mkdir()
    for i, title in enumerate(["Audit parser", "Billing [bug]", "Latest task", "Missing folder"]):
        folder = [other, tmp_path, tmp_path, tmp_path / "gone"][i]
        store.save_messages(f"dw_89abc{i}", [{"role": "user", "content": title},
                            {"role": "assistant", "content": f"Saved result {i}"}],
                            title=title, cwd=str(folder), model="saved")
    env = dict(os.environ, DARKWING_HOME=str(home), DARKWING_LOCAL_ONLY="1", PYTHONUTF8="1")
    proc = subprocess.run([sys.executable, "-m", "darkwing.cli.main", "--model", "offline",
                           "--cwd", str(tmp_path)], env=env, text=True, encoding="utf-8",
                          input=f"/resume {selection}\n/exit\n", capture_output=True, timeout=20)
    assert proc.returncode == 0, proc.stderr
    assert expected in proc.stdout
    if expected.startswith("Saved"):
        assert "Resumed" in proc.stdout
    else:
        assert "Resumed" not in proc.stdout


def test_picker_search_keyboard_and_cancel(tmp_path):
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output.defaults import DummyOutput
    from darkwing.cli.ui import DarkwingUI

    ui = DarkwingUI(history_path=tmp_path / "history")
    rows = [{"session_id": f"dw_{i}", "title": t, "cwd": str(tmp_path), "updated_at": 0, "model": "demo"}
            for i, t in enumerate(["billing first", "other", "billing last"])]
    for keys, expected in [("billing\x1b[B\r", "dw_2"), ("\x03", None), ("\x1b", None), ("other\r", "dw_1")]:
        with create_pipe_input() as pipe:
            pipe.send_text(keys)
            assert ui.pick_session(rows, input=pipe, output=DummyOutput()) == expected
