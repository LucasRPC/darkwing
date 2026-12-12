"""A clean observation only discharges the check it actually covers."""
import json
from types import SimpleNamespace

import pytest

from darkwing.core.agent import DarkwingAgent
from darkwing.core.answer import ReplyConstraint
from darkwing.core.micro_compact import build_working_state_brief
from darkwing.core.sessions import SessionStore, extract_session_digest
from darkwing.core.verifier import TurnEvidenceTracker, check_pre_finish_gate
from darkwing.tools.web_inspect import find_chromium_binary


def page(path, issues=0):
    return "web_inspect", {"target": path}, {"ok": True, "target": path, "issue_count": issues,
                                          "issues": ["mobile_edge_cramp"] if issues else []}


def edit(path):
    return "patch", {"path": path}, {"success": True, "path": path}


def record(t, *events):
    for name, args, result in events:
        t.record_tool_result(name, args, json.dumps(result))


def messages(*events):
    return [{"role": "tool", "name": name, "content": json.dumps(result)} for name, _, result in events]


def test_findings_survive_unrelated_success_without_forcing_repairs(tmp_path):
    t = TurnEvidenceTracker(str(tmp_path), "Open index.html")
    record(t, edit("index.html"), page("index.html", 1), page("other.html"))
    assert not t.browser_verified_after_last_edit
    assert not t.verification_gap() and check_pre_finish_gate(t) is None
    assert t.checked_reply("The browser loaded the file.") == "The browser loaded the file."
    assert "No clipping" not in t.checked_reply("No clipping on index.html.")
    assert "Everything works" not in t.checked_reply("Everything works.")
    assert t.checked_reply("No clipping on other.html.") == "No clipping on other.html."
    record(t, page((tmp_path / "index.html").as_uri()))
    assert t.browser_verified_after_last_edit
    assert t.checked_reply("No clipping.") == "No clipping."


@pytest.mark.parametrize("separator", [". ", ".\n", ". But ", ", but "])
def test_honest_caveat_does_not_license_a_separate_claim(tmp_path, separator):
    t = TurnEvidenceTracker(str(tmp_path), "Fix index.html")
    record(t, edit("index.html"))
    caveat = "I couldn't run the tests."
    text = t.checked_reply("Everything works" + separator + caveat)
    assert "Everything works" not in text and caveat in text
    honest = "I couldn't verify that everything works.\n~~~\nEverything works.\n~~~"
    assert t.checked_reply(honest) == honest


@pytest.mark.parametrize("events", [
    [edit("index.html"), page("other.html")],
    [edit("index.html"), page("index.html", 1), page("other.html")],
    [page("index.html"), edit("index.html"), page("other.html")],
])
def test_session_summaries_retain_unresolved_page(events):
    history = messages(*events)
    for text in (build_working_state_brief(history), extract_session_digest(history)[0]):
        assert "Passed browser other.html" not in text
        assert "index.html" in text
    history.extend(messages(page("index.html")))
    assert "Passed browser index.html" in extract_session_digest(history)[0]


def test_identifier_contract_is_explicit_and_unambiguous():
    c = ReplyConstraint.parse("Which name? Answer just the identifier.")
    assert c is not None
    assert c.check("\x60orbitBlue\x60") == ("orbitBlue", "normalized")
    assert c.check("orbitBlue") == ("orbitBlue", "valid")
    for value in ("\x60x\x60 or \x60y\x60", "Maybe x", "\x60x+1\x60", "a.b", "\x60x", "4"):
        assert c.check(value) == (value, "invalid")
    assert ReplyConstraint.parse("Explain the identifier.") is None
    assert ReplyConstraint.parse("Only change the identifier.") is None


def test_unrelated_browser_success_cannot_verify_python(tmp_path):
    t = TurnEvidenceTracker(str(tmp_path), "Fix calc.py")
    record(t, edit("calc.py"), page("index.html"))
    assert t.verification_gap()
    assert "Everything works" not in t.checked_reply("Everything works.")
    record(t, ("terminal", {"command": "pytest"}, {"exit_code": 0, "output": "1 passed"}))
    assert not t.verification_gap()


@pytest.mark.parametrize("count", ["unknown", None, -1, True])
def test_bad_measurement_cannot_clear_a_page(tmp_path, count):
    t = TurnEvidenceTracker(str(tmp_path), "Check the page")
    record(t, edit("a.html"), page("a.html", count))
    assert "incomplete" in t.verification_gap()


def test_followup_stream_resume_compaction_and_reset(tmp_path, monkeypatch):
    monkeypatch.setenv("DARKWING_AUTO_VERIFY", "0")
    tokens = []
    replies = iter(["Everything works.", "Everything works.", "Everything works.", "Everything works.",
                    "Everything works.", "\x60orbitBlue\x60"])

    def create(**kwargs):
        reply = next(replies)
        for part in [reply[:4], reply[4:]]:
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=part))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), client=client, on_token=tokens.append,
                          base_url="https://fake.local.test/v1", enable_sessions=True, enable_memory=False, model="fake")

    def run(prompt):
        tokens.clear()
        result = agent.run(prompt, max_iterations=1)
        assert not result.get("session_save_error") and not result.get("error")
        assert result["api_calls"] == 1 and not result["tools_used"]
        assert "".join(tokens) == result["final_response"] == agent.messages[-1]["content"]
        return result["final_response"]

    try:
        sid = agent.settings.session_id
        history = [{"role": "user", "content": "Fix index.html"}]
        history.extend(messages(edit("index.html"), page("index.html", 1), page("other.html")))
        history.append({"role": "assistant", "content": "[Cancelled by user]"})
        agent.session_store.save_messages(sid, history, cwd=str(tmp_path))
        assert agent.load_session(sid)
        assert "cancelled" in run("Thanks")
        assert "index.html" in run("Is it fixed?")
        # Drop even the original receipts, as full compaction can do.
        agent.messages[:] = [{"role": "user", "content": "[Compacted session context]\nEarlier work."}]
        assert run("Repeat the phrase Everything works.") == "Everything works."
        agent.reset_conversation()
        assert agent.load_session(sid)
        assert "index.html" in run("Did you verify index.html?")
        agent.reset_conversation()
        assert run("Is it fixed?") == "Everything works."
        assert run("Which name? Answer just the identifier.") == "orbitBlue"
    finally:
        agent.close()


def test_new_check_releases_only_the_matching_inherited_page(tmp_path):
    t = TurnEvidenceTracker(str(tmp_path), "Did you verify index.html?")
    t.pages.prior.update(["index.html", "other.html"])
    record(t, page("index.html"))
    assert t.checked_reply("Everything works.") == "Everything works."
    assert t.pages.open_keys() == {"other.html"}
    assert not check_pre_finish_gate(t)


def test_stale_session_save_cannot_certify_unseen_edits(tmp_path):
    store = SessionStore(tmp_path / "sessions.sqlite")
    base = [{"role": "user", "content": "Fix the page"}]
    _, rev = store.save_messages_with_revision("s", base, open_pages=set())
    store.save_messages_with_revision("s", base + messages(edit("index.html")), expected_revision=rev,
                                      open_pages={"index.html"})
    store.save_messages_with_revision("s", base + messages(page("index.html")), expected_revision=rev,
                                      open_pages=set())
    keys = set()
    store.load_messages_with_revision("s", open_pages=keys)
    assert keys == {"index.html"}


def test_snapshot_does_not_echo_signed_query_or_clear_on_another_url(tmp_path):
    t = TurnEvidenceTracker(str(tmp_path), "Check the layout")
    record(t, page("https://example.test/view?token=private", 1), page("https://example.test/view?token=other"))
    text = t.checked_reply("No clipping.")
    assert "No clipping" not in text and "private" not in text


def test_rollback_invalidates_both_live_and_saved_checks(tmp_path):
    t = TurnEvidenceTracker(str(tmp_path), "Check index.html")
    events = [page("index.html"), ("code_mode", {}, {"savepoint_rollbacks": ["index.html"]}), page("other.html")]
    record(t, *events)
    assert "index.html" in t.verification_gap()
    assert "index.html" in extract_session_digest(messages(*events))[0]


@pytest.mark.skipif(not find_chromium_binary(), reason="requires installed Chromium")
def test_browser_edit_cancel_resume_and_recheck(tmp_path, monkeypatch):
    """Real tool dispatch, Chromium and session storage. Only model decisions are scripted."""
    monkeypatch.setenv("DARKWING_AUTO_VERIFY", "0")
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), enable_sessions=True,
                          base_url="https://fake.local.test/v1", api_key="fake", enable_memory=False, model="fake")
    html = ('<!doctype html><html lang="en"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Example</title><style>body{margin:24px}@media(prefers-reduced-motion: reduce){*{animation:none}}</style>'
            '<h1>Example</h1></html>')
    (tmp_path / "index.html").write_text(html)
    (tmp_path / "other.html").write_text(html)

    def check(path):
        return "web_inspect", {"target": path, "capture_screenshots": False}

    success = "Everything works."
    steps = iter([check("index.html"), success,
                  ("write_file", {"path": "index.html", "content": html.replace("Example", "Updated")}),
                  "I stopped.", check("other.html"), success, check("index.html"), success])

    def model(**kwargs):
        item = next(steps)
        msg = {"role": "assistant", "content": item if isinstance(item, str) else ""}
        if isinstance(item, tuple):
            name, args = item
            msg["tool_calls"] = [{"id": name, "type": "function",
                                  "function": {"name": name, "arguments": json.dumps(args)}}]
        return msg, {"prompt_tokens": 1, "completion_tokens": 1, "cached_tokens": 0}

    monkeypatch.setattr(agent, "_call_model", model)
    try:
        sid = agent.settings.session_id
        assert agent.run("Check index.html", max_iterations=2)["final_response"] == success
        agent.on_tool_result = lambda *_: agent.cancel()
        assert agent.run("Update index.html", max_iterations=2)["cancelled"]
        assert "Updated" in (tmp_path / "index.html").read_text()
        agent.on_tool_result = None
        assert agent.load_session(sid)
        assert agent.run("Thanks", max_iterations=1)["final_response"] == "I stopped."
        reply = agent.run("Is index.html fixed?", max_iterations=2)["final_response"]
        assert success not in reply and "index.html" in reply
        assert agent.run("Recheck index.html", max_iterations=2)["final_response"] == success
    finally:
        agent.close()
