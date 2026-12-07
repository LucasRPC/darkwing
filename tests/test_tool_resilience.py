"""Tests for read_file/patch closest-path hints and small-model parameter alias tolerance."""

from __future__ import annotations

import json

from darkwing.tools.file_ops import patch_tool, read_file_tool
from darkwing.tools.registry import ToolRegistry
from darkwing.tools.terminal_tool import TerminalManager


def test_read_file_not_found_includes_difflib_suggestions_and_parent_entries(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "deliveries.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (src / "matches.csv").write_text("x,y\n3,4\n", encoding="utf-8")

    # Wrong directory / typo should surface exact basename match + sibling list
    out1 = json.loads(read_file_tool("deliveries.csv", cwd=str(tmp_path)))
    assert "File not found" in out1["error"]
    assert "src/deliveries.csv" in out1.get("did_you_mean", [])

    out2 = json.loads(read_file_tool("src/deliverys.csv", cwd=str(tmp_path)))
    assert "src/deliveries.csv" in out2.get("did_you_mean", [])
    assert "deliveries.csv" in out2.get("parent_entries", [])


def test_patch_not_found_includes_suggestions(tmp_path):
    (tmp_path / "app_config.py").write_text("DEBUG = False\n", encoding="utf-8")
    out = json.loads(
        patch_tool(cwd=str(tmp_path), path="app_confg.py", old_string="False", new_string="True")
    )
    assert "File not found" in out["error"]
    assert "app_config.py" in out.get("did_you_mean", [])


def test_registry_tolerates_file_path_and_old_new_text_aliases(tmp_path):
    target = tmp_path / "demo.py"
    target.write_text("x = 1\ny = 2\n", encoding="utf-8")
    reg = ToolRegistry(cwd=str(tmp_path), terminal_mgr=TerminalManager(cwd=str(tmp_path)))

    # read_file via file_path alias
    r_out = json.loads(reg.dispatch("read_file", {"file_path": "demo.py"}))
    assert "x = 1" in r_out["content"]

    # patch via file_path + old_text/new_text aliases
    p_out = json.loads(
        reg.dispatch("patch", {"file_path": "demo.py", "old_text": "x = 1", "new_text": "x = 42"})
    )
    assert p_out["success"] is True
    assert "x = 42" in target.read_text(encoding="utf-8")

    # edits[] item via old_text/new_text aliases
    p2_out = json.loads(
        reg.dispatch("patch", {"path": "demo.py", "edits": [{"old_text": "y = 2", "new_text": "y = 99"}]})
    )
    assert p2_out["success"] is True
    assert "y = 99" in target.read_text(encoding="utf-8")
