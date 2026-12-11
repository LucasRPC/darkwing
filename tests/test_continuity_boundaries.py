import io
import json

from rich.console import Console

from darkwing.cli.ui import DarkwingUI
from darkwing.core.compactor import compact_conversation
from darkwing.core.micro_compact import relevant_read
from darkwing.core.sessions import SessionStore, latest_exchange


def test_picker_sees_older_projects_and_skips_empty_sessions(tmp_path):
    current = str(tmp_path)
    store = SessionStore(tmp_path / "sessions.db")
    msgs = [{"role": "user", "content": "Restore me"}]
    store.save_messages("old", msgs, cwd=current)
    store.create_session(session_id="empty", cwd=current)
    for i in range(14):
        store.save_messages(f"other{i}", msgs, cwd=str(tmp_path / "other"))
    rows = store.resume_index(current, "other12")
    assert len(rows) == 14 and rows[0]["session_id"] == "old"
    assert all(row["session_id"] not in ("empty", "other12") for row in rows)


def test_preview_omits_internal_prompts_and_stale_reply():
    msgs = [{"role": "user", "content": "First"}, {"role": "assistant", "content": "Old reply"},
            {"role": "user", "content": "New task\n<workspace_files>map</workspace_files>"},
            {"role": "user", "content": "[Pre-Finish Verification Gate]"}]
    assert latest_exchange(msgs) == ("New task", "")


def test_compaction_retains_one_relevant_line_and_rejects_ambiguity():
    def read(path, number):
        fn = {"name": "read_file", "arguments": {"path": path}}
        return [{"role": "assistant", "tool_calls": [{"id": "reuse", "function": fn}]},
                {"role": "tool", "tool_call_id": "reuse",
                 "content": json.dumps({"content": "ordinary text\nquota = " + number})}]
    goal = "Check quota in parser.py"
    first = read("src/parser.py", "8291")
    msgs = [{"role": "user", "content": "Read the config"}, *first,
            {"role": "assistant", "content": "OK"}, {"role": "user", "content": goal}]
    compact = compact_conversation(msgs, protect_tail=2)
    assert "quota = 8291" in compact.messages[0]["content"]
    assert "ordinary text" not in compact.messages[0]["content"]
    assert relevant_read([*first, *read("lib/parser.py", "77")], goal, before=4) is None


def test_turn_output_differentiates_failed_verification(tmp_path):
    ui = DarkwingUI(history_path=tmp_path / "history", verbose_tools=True)
    buffer = io.StringIO()
    ui.console = Console(file=buffer, width=75)
    ui.start_turn_display()
    ui.show_tool_call("patch", {"path": "data.py"})
    ui.show_tool_result("patch", '{"success":true,"verification":{"exit_code":1}}')
    ui.finish_turn({}, ctx_limit=8192)
    assert "saved, check failed" in buffer.getvalue()
    assert ui.last_tool_steps[-1]["status"] == "err"
