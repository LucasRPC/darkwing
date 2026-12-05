import json

from darkwing.core.mmu import SQLiteMMUStore
from darkwing.tools.file_ops import read_file_tool


def test_paged_native_file_uses_source_coordinates_and_keeps_exact_blob(tmp_path):
    target = tmp_path / "handlers.py"
    target.write_text("".join(f"field_{n} = 'raise TypeError: source only'\n" for n in range(1, 501)), encoding="utf-8")
    mmu = SQLiteMMUStore(session_db_path=tmp_path / "state.sqlite", scar_db_path=tmp_path / "scar.sqlite", code_page_limit=1000)
    try:
        raw = read_file_tool(target.name, cwd=str(tmp_path), offset=101, limit=250)
        ns = {}
        result = json.loads(mmu.intercept_tool_result("read_file", {"path": target.name}, raw, code_mode_ns=ns))
        assert result["total_lines"] == 500
        assert (result["start_line"], result["end_line"], result["truncated"]) == (101, 350, True)
        assert "101|field_101" in result["head"] and "350|field_350" in result["tail"]
        assert not result.get("key_error_or_warn_lines") and not result.get("error")
        assert ns[result["_paged_to_ram"]] == raw and mmu.get_blob(result["_paged_to_ram"]) == raw
    finally:
        mmu.close()


def test_oversized_line_returns_visible_prefix_and_a_resumable_range(tmp_path):
    target = tmp_path / "large.txt"
    target.write_text("header\n" + "x" * 65000 + "\nfooter\n", encoding="utf8")
    def read(n):
        return json.loads(read_file_tool(target.name, cwd=str(tmp_path), offset=n))
    first = read(1)
    assert first["end_line"] == 1
    long = read(first["end_line"] + 1)
    assert long["start_line"] == long["end_line"] == long["partial_line"] == 2
    assert long["truncated"] and long["content"].endswith("x" * 100)
    assert "footer" in read(long["end_line"] + 1)["content"]

