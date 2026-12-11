"""Tests for Darkwing frontend design skills, DESIGN.md context, UI prompt sharpening, and web_inspect."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import pytest

from darkwing.core.agent import _is_vision_unsupported_error, _strip_image_parts
from darkwing.core.project_context import ensure_project_darkwing_md, format_project_context_block
from darkwing.core.prompt_sharpen import sharpen_prompt
from darkwing.core.skills import discover_skills
from darkwing.core.verifier import TurnEvidenceTracker
from darkwing.tools.registry import ALL_TOOL_SCHEMAS, DEFAULT_DEFERRED, ToolRegistry
from darkwing.tools.terminal_tool import TerminalManager
from darkwing.tools.web_inspect import _resolve_target, find_chromium_binary, web_inspect_tool


def test_local_file_url_matches_path_and_rejects_remote_hosts(tmp_path):
    page = tmp_path / "my page #1.html"
    page.write_text("hello")
    expected = _resolve_target(str(page), cwd=str(tmp_path))
    assert expected[2] is None
    assert _resolve_target(page.as_uri() + "?v=2#top", cwd=str(tmp_path)) == expected
    assert _resolve_target("file://server/share/index.html", cwd=str(tmp_path))[2]
    assert _resolve_target("file:////server/share/index.html", cwd=str(tmp_path))[2]


def test_bundled_design_skills_discovered() -> None:
    names = {s.name for s in discover_skills()}
    assert "frontend-design" in names
    assert "extract-design-md" in names


def test_project_context_loads_design_md_only_when_present(tmp_path: Path) -> None:
    (tmp_path / "DARKWING.md").write_text("# DARKWING.md\nUse pytest.\n", encoding="utf-8")
    res_no_design = ensure_project_darkwing_md(tmp_path)
    assert res_no_design.design_content == ""
    blk_no = format_project_context_block(res_no_design)
    assert "Project Design System" not in blk_no

    (tmp_path / "DESIGN.md").write_text("---\nname: Brand\ncolors:\n  primary: '#112233'\n---\n## Overview\nCrisp.\n", encoding="utf-8")
    res_with = ensure_project_darkwing_md(tmp_path)
    assert res_with.design_path is not None
    blk_yes = format_project_context_block(res_with)
    assert "Project Design System" in blk_yes
    assert "#112233" in blk_yes


def test_prompt_sharpen_routes_ui_vs_backend_cleanly(tmp_path: Path) -> None:
    ui_out = sharpen_prompt("Redesign our landing page HTML and CSS", cwd=str(tmp_path))
    assert "web_inspect" in ui_out
    assert "frontend-design" in ui_out
    assert "do NOT spawn redundant live HTTP" not in ui_out

    py_out = sharpen_prompt("Fix parser bug in utils.py", cwd=str(tmp_path))
    assert "pytest" in py_out
    assert "web_inspect" not in py_out


def test_web_inspect_is_deferred_and_ssrf_safe(tmp_path: Path) -> None:
    assert "web_inspect" in ALL_TOOL_SCHEMAS
    assert "web_inspect" in DEFAULT_DEFERRED

    reg = ToolRegistry(cwd=str(tmp_path), terminal_mgr=TerminalManager(cwd=str(tmp_path)))
    hot_names = {s["function"]["name"] for s in reg.active_schemas()}
    assert "web_inspect" not in hot_names

    search_res = json.loads(reg.dispatch("tool_search", {"query": "screenshot web inspect"}))
    found_names = {t["name"] for t in search_res["deferred_tools"]}
    assert "web_inspect" in found_names

    blocked = json.loads(web_inspect_tool("https://example.com", cwd=str(tmp_path)))
    assert blocked["ok"] is False
    assert "blocked host" in blocked["error"]


def test_verifier_tracks_clean_web_inspect(tmp_path: Path) -> None:
    tr = TurnEvidenceTracker(cwd=str(tmp_path), user_prompt="Update index.html and styles.css")
    tr.record_tool_result("write_file", {"path": "app.js"}, json.dumps({"success": True, "path": "app.js"}))
    assert tr.verified_after_last_edit is False
    tr.record_tool_result(
        "web_inspect",
        {"target": "index.html"},
        json.dumps({"ok": True, "console_errors": [], "failed_requests": [], "issue_count": 0}),
    )
    assert tr.verified_after_last_edit is True


def test_vision_400_fallback_strips_image_parts() -> None:
    assert _is_vision_unsupported_error(RuntimeError("Error code: 400 - this engine was started without --vision"))
    assert _is_vision_unsupported_error(RuntimeError("Model does not support image inputs"))
    assert not _is_vision_unsupported_error(RuntimeError("Connection reset by peer"))

    msgs = [
        {"role": "user", "content": "Redesign index.html"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}},
                {"type": "text", "text": "[web_inspect screenshots attached]"},
            ],
        },
    ]
    assert _strip_image_parts(msgs) is True
    assert isinstance(msgs[1]["content"], str)
    assert "image attachments omitted" in msgs[1]["content"]
    assert _strip_image_parts(msgs) is False


@pytest.mark.skipif(find_chromium_binary() is None, reason="No local Chromium/Chrome/Edge installed")
def test_web_inspect_real_headless_audit_and_screenshots(tmp_path: Path) -> None:
    html = tmp_path / "index.html"
    html.write_text(
        """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Clean Fixture</title>
  <style>
    :root { --bg: #0f172a; --ink: #f8fafc; --accent: #38bdf8; }
    body { margin: 0; font-family: system-ui, sans-serif; background: radial-gradient(circle at 20% 0%, #1e293b 0%, var(--bg) 60%); color: var(--ink); font-size: 16px; }
    main { max-width: 720px; margin: 0 auto; padding: 32px 20px; }
    h1 { font-size: 48px; margin: 0 0 16px; }
    a.cta { display: inline-flex; align-items: center; min-height: 48px; padding: 0 20px; background: var(--accent); color: #082f49; border-radius: 8px; text-decoration: none; font-weight: 600; transition: transform 180ms ease-out; }
    @media (prefers-reduced-motion: reduce) { a.cta { transition: none; } }
  </style>
</head>
<body>
  <main>
    <h1>Built for clarity</h1>
    <p>Direct local tooling without decorative clutter.</p>
    <a class="cta" href="#start">Get started</a>
  </main>
</body>
</html>""",
        encoding="utf-8",
    )
    shot_dir = Path(tempfile.mkdtemp(prefix="dw_inspect_test_"))
    res = json.loads(web_inspect_tool("index.html", cwd=str(tmp_path), screenshot_dir=str(shot_dir)))
    assert res["ok"] is True
    assert res["console_errors"] == []
    assert res["desktop"]["horizontal_overflow"] is False
    assert res["mobile"]["horizontal_overflow"] is False
    assert res["desktop"]["contrast_failures"] == []
    assert res["desktop"]["has_reduced_motion_css"] is True
    assert res["desktop"]["decorative_pills_count"] == 0
    assert res["issue_count"] == 0
    assert len(res["screenshots"]) >= 2
    for s in res["screenshots"]:
        assert Path(s["path"]).is_file()
        assert Path(s["path"]).stat().st_size > 1000
