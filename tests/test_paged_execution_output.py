import json

import pytest

from darkwing.core.epoch_archive import EpochArchiveStore
from darkwing.core.mmu import SQLiteMMUStore
from darkwing.tools.code_mode import CodeModeKernel
from darkwing.tools.terminal_tool import TerminalManager


@pytest.mark.parametrize("tool", ["terminal", "code_mode"])
def test_paging_execution_receipts_preserves_visible_lines_and_full_archive(tmp_path, tool):
    archive = EpochArchiveStore(tmp_path / "archive.sqlite3")
    manager = TerminalManager(tmp_path, archive_store=archive)
    kernel = CodeModeKernel(cwd=str(tmp_path), terminal_mgr=manager, archive_store=archive)
    source = "for i in range(700): print(f'row={i:03} ' + 'x'*95)"
    if tool == "terminal":
        (tmp_path / "job.py").write_text(source)
        raw = manager.run_command("python job.py")
    else:
        raw = kernel.execute(source)
    display = json.loads(raw)
    lines = display["output"].splitlines()
    assert "row=450" not in display["output"]
    mmu = SQLiteMMUStore(session_db_path=tmp_path / "state.sqlite3", scar_db_path=tmp_path / "scars.sqlite3",
                         code_mode_page_limit=2000, log_page_limit=800)
    try:
        page = json.loads(mmu.intercept_tool_result(tool, {}, raw))
        assert page["total_lines"] == len(lines)
        assert page["head"].startswith(lines[0][:60]) and lines[-1][-60:] in page["tail"]
        assert page["archive_digest"] == display["archive_digest"]
        assert archive.search(page["archive_digest"], "row=450")["matches"]
        assert mmu.get_blob(page["_paged_to_ram"]) == raw
        assert (page["ok"] is True) if tool == "code_mode" else (page["exit_code"] == 0)
    finally:
        mmu.close()

