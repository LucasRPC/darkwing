from __future__ import annotations

from pathlib import Path
import subprocess

from darkwing.core.pr_reviewer import _LENS_SCHEMA_INSTRUCTION, _VERIFIER_SYSTEM
from darkwing.core.verifier import _is_test_path as verifier_is_test_path, collect_workspace_diff
from darkwing.tools.impact_tool import analyze_symbol_impact
from darkwing.tools.symbol_nav import extract_symbols_from_text, search_symbols


def test_symbol_nav_go_receiver_qualified_name_and_dotted_prefilter(tmp_path: Path) -> None:
    go_file = tmp_path / "server.go"
    go_file.write_text(
        "package app\n\n"
        "type Server struct{}\n\n"
        "func (s *Server) Start(port int) error {\n"
        "    return nil\n"
        "}\n",
        encoding="utf-8",
    )
    syms = extract_symbols_from_text("server.go", go_file.read_text(encoding="utf-8"))
    by_qname = {s.qualified_name: s for s in syms}
    assert "Server" in by_qname
    assert "Server.Start" in by_qname
    assert by_qname["Server.Start"].kind == "method"
    assert by_qname["Server.Start"].name == "Start"

    # Qualified-name search with dot still finds Go receiver method via leaf prefilter
    res = search_symbols(str(tmp_path), target="symbols", pattern="Server.Start")
    assert res["total_count"] == 1
    assert "Server.Start" in res["symbols_text"]


def test_impact_tool_colocated_tests_plain_import_and_truncation_counts(tmp_path: Path) -> None:
    (tmp_path / "helper.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    (tmp_path / "app.py").write_text(
        "import helper\n"
        "x = helper.helper()\n"
        "y = helper.helper()\n",
        encoding="utf-8",
    )
    (tmp_path / "widget.test.tsx").write_text("expect(helper()).toBe(1);\n", encoding="utf-8")
    (tmp_path / "service_test.go").write_text("func TestA() { helper() }\n", encoding="utf-8")

    res = analyze_symbol_impact(str(tmp_path), "helper", limit=1)
    assert res["total_production_callers"] >= 2
    assert res["total_test_callers"] >= 2
    assert len(res["production_callers"]) == 1
    assert len(res["test_callers"]) == 1
    assert res.get("truncated") is True
    assert "widget.test.tsx" in res["affected_test_files"]
    assert "service_test.go" in res["affected_test_files"]
    assert verifier_is_test_path("src/widget.test.tsx") is True
    assert verifier_is_test_path("pkg/service_test.go") is True
    assert verifier_is_test_path("src/app.spec.jsx") is True

    # Verify plain `import helper` is captured as an import reference
    full = analyze_symbol_impact(str(tmp_path), "helper", limit=20)
    assert any(c["kind"] == "import" and c["file"] == "app.py" for c in full["production_callers"])


def test_verifier_collect_diff_includes_untracked_files(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)

    (repo / "existing.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "existing.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    # Modify tracked file AND create a brand-new untracked file
    (repo / "existing.py").write_text("x = 2\n", encoding="utf-8")
    (repo / "brand_new.py").write_text("def added():\n    return 42\n", encoding="utf-8")

    diff = collect_workspace_diff(str(repo))
    assert "existing.py" in diff
    assert "b/brand_new.py" in diff
    assert "+def added():" in diff


def test_pr_reviewer_has_diff_only_and_grouping_rules() -> None:
    assert "pre-existing untouched code" in _LENS_SCHEMA_INSTRUCTION
    assert "Group repeated instances" in _LENS_SCHEMA_INSTRUCTION
    assert "pre-existing untouched code" in _VERIFIER_SYSTEM
