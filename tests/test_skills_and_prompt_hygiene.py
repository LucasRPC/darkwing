"""Regression tests for skill frontmatter parsing, /skill expansion, prompt customization, and tool schema exposure."""
from darkwing.cli.main import expand_at_mentions
from darkwing.core.prompt_builder import (
    build_system_prompt,
    luna_handoff_prompt,
    qwen_handoff_prompt,
)
from darkwing.core.skills import (
    ROOT_DIR,
    apply_skill_command,
    discover_skills,
    format_skills_index,
)
from darkwing.tools.registry import ToolRegistry
from darkwing.tools.terminal_tool import TerminalManager


def test_skills_parse_multiline_yaml_comments_and_respect_disable_model_invocation(tmp_path):
    skills_dir = tmp_path / "skills"
    auto_dir = skills_dir / "auto-skill-test"
    auto_dir.mkdir(parents=True)
    (auto_dir / "SKILL.md").write_text(
        "---\n"
        "name: auto-skill-test\n"
        "description: >-\n"
        "  First line of folded\n"
        "  YAML description.\n"
        "---\n"
        "Body auto\n",
        encoding="utf-8",
    )
    manual_dir = skills_dir / "manual-only-test"
    manual_dir.mkdir(parents=True)
    (manual_dir / "SKILL.md").write_text(
        "---\n"
        "name: manual-only-test\n"
        "description: Only run when user invokes explicitly.\n"
        "disable-model-invocation: true # manual\n"
        "---\n"
        "See @secret.txt in body\n",
        encoding="utf-8",
    )
    # Case-insensitive dedup check: Audit and audit should collapse to one entry
    (skills_dir / "Audit").mkdir()
    (skills_dir / "Audit" / "SKILL.md").write_text("---\nname: Audit\ndescription: Upper\n---\nA\n", encoding="utf-8")
    (skills_dir / "audit_lower").mkdir()
    (skills_dir / "audit_lower" / "SKILL.md").write_text("---\nname: audit\ndescription: Lower\n---\nB\n", encoding="utf-8")

    discovered = discover_skills(home=tmp_path)
    skills = {s.name.lower(): s for s in discovered}
    assert sum(1 for s in discovered if s.name.lower() == "audit") == 1
    assert "auto-skill-test" in skills
    assert skills["auto-skill-test"].description == "First line of folded YAML description."
    assert skills["auto-skill-test"].disable_model_invocation is False
    assert "manual-only-test" in skills
    assert skills["manual-only-test"].disable_model_invocation is True

    index = format_skills_index(discovered)
    assert "auto-skill-test" in index
    assert "First line of folded YAML description." in index
    assert "manual-only-test" not in index

    # /skill <name> <task> keeps skill body separate from user task so @mentions in skill body never auto-attach
    (tmp_path / "secret.txt").write_text("TOP_SECRET_VALUE", encoding="utf-8")
    name, sk_prefix, user_task, err = apply_skill_command("/skill manual-only-test audit diff", discovered)
    assert err is None and name == "manual-only-test"
    assert "See @secret.txt in body" in (sk_prefix or "")
    assert user_task == "audit diff"
    expanded_user, mentioned = expand_at_mentions(user_task, str(tmp_path))
    assert mentioned == []
    final_prompt = (sk_prefix or "") + expanded_user
    assert "TOP_SECRET_VALUE" not in final_prompt and "audit diff" in final_prompt

    _, _, _, err_missing = apply_skill_command("/skill does-not-exist hi", discovered)
    assert err_missing and "Unknown skill" in err_missing

    _, _, _, err_notask = apply_skill_command("/skill manual-only-test", discovered)
    assert err_notask and "Provide a task" in err_notask


def test_bundled_system_harmonization_in_sync_and_parsed_cleanly(tmp_path, monkeypatch):
    top_copy = ROOT_DIR / "skills" / "system-harmonization" / "SKILL.md"
    bundled_copy = ROOT_DIR / "darkwing" / "bundled_skills" / "system-harmonization" / "SKILL.md"
    assert top_copy.read_bytes() == bundled_copy.read_bytes()

    # Isolate from developer-local ~/.agents/skills so bundled SKILL.md is always verified directly
    from pathlib import Path as _Path

    monkeypatch.setattr(_Path, "home", classmethod(lambda cls: tmp_path))
    skills = {s.name: s for s in discover_skills(home=tmp_path)}
    assert "system-harmonization" in skills
    desc = skills["system-harmonization"].description
    assert desc and desc != ">-" and "software system" in desc.lower()


def test_handoff_prompts_apply_model_guidance_with_or_without_tools(tmp_path):
    base_no_tools = build_system_prompt(cwd=str(tmp_path), include_tools=False)
    qwen_no_tools = qwen_handoff_prompt(base_no_tools)
    assert "Copy exact values from evidence" in qwen_no_tools
    assert qwen_handoff_prompt(qwen_no_tools) == qwen_no_tools  # idempotent

    base_with_tools = build_system_prompt(cwd=str(tmp_path), include_tools=True)
    luna_with_tools = luna_handoff_prompt(base_with_tools)
    assert "Use `todo` for work that needs a handoff" in luna_with_tools


def test_registry_active_schemas_includes_view_image(tmp_path):
    reg = ToolRegistry(cwd=str(tmp_path), terminal_mgr=TerminalManager(tmp_path), deferred_names=set())
    names = [s["function"]["name"] for s in reg.active_schemas()]
    assert "view_image" in names


def test_save_skill_strips_duplicate_leading_frontmatter(tmp_path) -> None:
    import json
    from pathlib import Path
    from darkwing.tools.skill_tool import save_skill_tool

    raw = save_skill_tool(
        name="demo-skill",
        description="Reusable demo checklist.",
        content="---\nname: demo-skill\ndescription: dup\n---\n\n# Real Heading\n- Step 1",
        scope="darkwing",
        home=tmp_path,
    )
    res = json.loads(raw)
    assert res["saved"] is True
    written = Path(res["path"]).read_text(encoding="utf-8")
    assert written.count("---") == 2
    assert "# Real Heading" in written

