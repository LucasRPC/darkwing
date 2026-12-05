import json

import pytest

from darkwing.core.agent import DarkwingAgent


@pytest.mark.parametrize("lesson", [False, True])
@pytest.mark.parametrize("route", ["write_file", "patch", "dw.write", "dw.patch"])
def test_real_writes_share_host_contract_evidence(tmp_path, monkeypatch, route, lesson):
    project = tmp_path / "project"
    project.mkdir()
    (project / "channels.py").write_text(
        'def publish_report(channel): pass\npublish_report("team")\npublish_report("finance")\n'
    )
    for name in ("billing", "schedule", "render"):
        (project / f"{name}.py").write_text(f"def {name}(): pass\n")
    edited = project / "update.py"
    edited.write_text("# pending\n")
    bad = 'publish_report("imaginary")'
    good = 'publish_report("finance")'
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(project), enable_memory=False)
    monkeypatch.setenv("DARKWING_HOST_PROVENANCE", "1")
    if lesson:
        agent.mmu.add_scar("test-channel", r"update\.py", "Check the channel name.")
    try:
        for old, new, expected in (("# pending", bad, True), (bad, good, False)):
            if route == "patch":
                args = {"path": edited.name, "old_string": old, "new_string": new}
            elif route == "write_file":
                args = {"path": edited.name, "content": new + "\n"}
            elif route == "dw.patch":
                args = {"code": f"dw.patch({edited.name!r}, {old!r}, {new!r})"}
            else:
                args = {"code": f"dw.write({edited.name!r}, {new + chr(10)!r})"}
            name = "code_mode" if route.startswith("dw.") else route
            call = {"id": "edit", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            monkeypatch.setattr(agent, "_call_model", lambda **_: (
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"prompt_tokens": 1, "completion_tokens": 1, "cached_tokens": 0},
            ))
            res = agent.run("Update the reporting channel", max_iterations=1)
            assert edited.read_text().strip() == new
            if lesson and expected:
                assert any("[STREAMED SCAR-TISSUE MEMORY]" in msg.get("content", "")
                           for msg in agent.messages if msg["role"] == "tool")
            warnings = agent.mmu.get_unresolved_provenance().get(edited.name, [])
            assert [w["kind"] for w in warnings] == (["UNWITNESSED_KEY"] if expected else [])
            assert res["provenance_warnings_emitted"] == int(expected)
    finally:
        agent.close()
