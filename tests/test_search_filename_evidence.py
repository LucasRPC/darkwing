import json

from darkwing.tools import search_tool


def test_empty_content_search_returns_workspace_paths_from_one_scan(tmp_path, monkeypatch):
    for folder in ("current", "archive"):
        directory = tmp_path / "docs" / folder
        directory.mkdir(parents=True)
        (directory / "handoff.ref").write_text(folder)
    scans = []
    original = search_tool._iter_files

    def counted(*args):
        scans.append(args)
        return original(*args)

    monkeypatch.setattr(search_tool, "_iter_files", counted)
    result = json.loads(search_tool.search_files_tool("HANDOFF.REF", path="docs", cwd=str(tmp_path)))
    assert len(scans) == 1
    assert result["matches"] == [] and result["total_count"] == 0
    assert sorted(result["filename_matches"]) == ["docs/archive/handoff.ref", "docs/current/handoff.ref"]
    assert sorted((tmp_path / f).read_text() for f in result["filename_matches"]) == ["archive", "current"]
    capped = json.loads(search_tool.search_files_tool("handoff.ref", path="docs", cwd=str(tmp_path), limit=1))
    assert len(capped["filename_matches"]) == 1
    assert capped["filename_matches_truncated"] is True
    assert "filename_matches_truncated" not in result


def test_filename_evidence_preserves_search_scope_and_content_semantics(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "release.ref").write_text("tag")
    (tmp_path / "private.ref").write_text("elsewhere")
    (docs / "id_rsa").write_text("dummy fixture")
    for pattern, options in [
        ("private.ref", {}), ("id_rsa", {}), ("RELEASE.REF", {"case_sensitive": True}),
        (r"release\.ref", {}), ("release.ref", {"file_glob": "*.md"}), ("release.ref", {"offset": 1}),
    ]:
        result = json.loads(search_tool.search_files_tool(pattern, cwd=str(tmp_path), path="docs", **options))
        assert result == {"target": "content", "total_count": 0, "matches": []}
    filtered = json.loads(search_tool.search_files_tool("release.ref", cwd=str(tmp_path), path="docs/release.ref", file_glob="*.md"))
    assert "filename_matches" not in filtered
    (docs / "guide.md").write_text("Refer to release.ref")
    content = json.loads(search_tool.search_files_tool("release.ref", cwd=str(tmp_path), path="docs"))
    assert content["matches"] == [{"file": "docs/guide.md", "line": 1, "text": "Refer to release.ref"}]
    assert "filename_matches" not in content


def test_scoped_search_results_round_trip_to_the_matching_file(tmp_path):
    from darkwing.tools.file_ops import read_file_tool

    workspace = tmp_path / "work"
    nested = workspace / "service" / "releases"
    nested.mkdir(parents=True)
    (workspace / "notes.txt").write_text("obsolete")
    (nested / "notes.txt").write_text("canonical")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "notes.txt").write_text("canonical external")
    for scope, pattern, expected in [
        ("service", "releases/*.txt", nested / "notes.txt"),
        ("service/releases/notes.txt", "*.txt", nested / "notes.txt"),
        (str(outside), "*.txt", outside / "notes.txt"),
    ]:
        for target in ("content", "files", "files_only"):
            result = json.loads(search_tool.search_files_tool(
                pattern if target == "files" else "canonical", cwd=str(workspace), path=scope, target=target,
            ))
            hit = result["matches"][0]["file"] if target == "content" else result["files"][0]
            read = json.loads(read_file_tool(hit, cwd=str(workspace)))
            assert read["path"] == str(expected)
            assert "canonical" in read["content"]

    from darkwing.tools.code_mode import CodeModeKernel
    from darkwing.tools.terminal_tool import TerminalManager

    kernel = CodeModeKernel(cwd=str(workspace), terminal_mgr=TerminalManager(workspace))
    receipt = json.loads(kernel.execute(
        "hit = dw.search('canonical', path='service').matches[0]\nprint(dw.read(hit.file))"
    ))
    assert receipt["ok"] and receipt["output"].strip() == "canonical"
    assert receipt["files_read"] == ["service/releases/notes.txt"]

