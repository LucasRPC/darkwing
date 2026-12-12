"""Offline answer checks at the user, provider, evidence and persistence boundaries."""
from types import SimpleNamespace as NS

import pytest

from darkwing.core import agent as core
from darkwing.core.answer import ReplyConstraint, arithmetic, stalled_calculation
from darkwing.core.compactor import _extract_user_instructions
from darkwing.core.verifier import TurnEvidenceTracker
from darkwing.runtime.stream_resilience import detect_reasoning_loop


@pytest.mark.parametrize("request_text,output,want,status", [
    ("Return only a JSON object.", 'Here it is.\n```json\n{"x":1}\n```', '{"x":1}', "normalized"),
    ("Output JSON only.", '{"a":null}', '{"a":null}', "valid"),
    ("Return only a JSON array of integers.", "[1,true]", "[1,true]", "invalid"),
    ("Return only a JSON object.", "[]", "[]", "invalid"),
    ("Return only JSON.", "[NaN]", "[NaN]", "invalid"),
    ("Return only JSON.", '{"a":1,"a":2}', '{"a":1,"a":2}', "invalid"),
    ("Return only JSON.", "Maybe [1]\n```json\n[2]\n```", "Maybe [1]\n```json\n[2]\n```", "invalid"),
    ("Return only JSON.", "Here is the result.\n[1]", "[1]", "normalized"),
    ("Return just an integer.", "Failed\n1", "Failed\n1", "ambiguous"),
    ("Return just an integer.", "7\n8", "7\n8", "ambiguous"),
    ("Return just an integer.", "Total\n**13**", "13", "normalized"),
    ("Return only the reduced fraction a/b.", "Answer\n6/8", "3/4", "normalized"),
    ("What is 217 * 14?", "3028", "3038", "corrected"),
    ("What is 3 / 4?", "0.75", "0.75", "unchecked"),
    ("Calculate 2/4.", "1/2", "1/2", "verified"),
    ("Calculate (105 + 7) * 8. Return just an integer.", "895", "896", "corrected"),
    ("What is 3 / (4 + 2)? Return only a fraction.", "1/2", "1/2", "verified"),
    ("What is 1 / 0? Return only an integer.", "undefined", "undefined", "invalid"),
    ("Return only an integer. Read issue 34 and add 5.", "22", "22", "valid"),
])
def test_values(request_text, output, want, status):
    t = TurnEvidenceTracker(".", request_text)
    assert t.checked_reply(output) == want
    assert t.reply_status == status


@pytest.mark.parametrize("expr", ["1.5+2", "2**10000000", "2//3", "x+1", "__import__('os')", "0/0", "1+" * 300])
def test_unsupported_arithmetic(expr):
    assert arithmetic(expr) is None


def test_scope_and_steering():
    for p in ["Explain why JSON only APIs fail.", "Do not return only JSON.", "```\nReturn just an integer.\n```",
              "Return just an integer. Output only JSON."]:
        assert ReplyConstraint.parse(p) is None
    t = TurnEvidenceTracker(".", "Calculate 2+2. Return just an integer.")
    t.steer("Actually, calculate 4+4.")
    assert t.checked_reply("**8**") == "8"
    t.steer("Return only JSON.")
    assert t.checked_reply("```json\n[4]\n```") == "[4]"
    t.steer("Explain your reasoning instead.")
    assert t.checked_reply("Details\n**4**") == "Details\n**4**"


def test_no_normalization_on_incomplete_or_unverified_work():
    t = TurnEvidenceTracker(".", "Return just an integer.")
    assert t.checked_reply("Partial\n42", complete=False) == "Partial\n42"
    t.previous_cancelled = True
    assert "Verification pending" in t.checked_reply("All tests passed\n42")
    assert not t.reply_status


def test_unchanged_wrong_equations_and_progress():
    repeated = "12 * 13 = 155\n12*13=154\n12 * 13 = 152\n"
    assert stalled_calculation(repeated)
    assert not stalled_calculation(repeated + "12 * 13 = 156\n")
    assert not stalled_calculation("12 * 13 = 156\n" * 8)
    assert not stalled_calculation("12 / 0 = 1\n" * 8)
    assert not stalled_calculation("1+1=3\n4+5=8\n8+9=19\n")
    assert detect_reasoning_loop(" ".join(str(x) for x in range(150)) + "\n" + repeated)


def test_compactor_keeps_user_constraints_without_recovery_instructions():
    text = "Keep the API. " + "a " * 500 + "Never modify credentials. " + "b " * 500 + "Return only JSON."
    messages = [{"role": "user", "content": text}, {"role": "user", "content": "[system_nudge: more]"}]
    items = _extract_user_instructions(messages)
    assert len(items) == 1 and len(items[0]) <= 900
    assert all(x in items[0] for x in ("Keep the API.", "Never modify credentials.", "Return only JSON."))
    older = "[Compacted session context]\n[User instructions & corrections]\n- " + items[0]
    assert _extract_user_instructions([{"role": "user", "content": older}]) == items


@pytest.fixture
def local(tmp_path, monkeypatch):
    model = "qwen4-local"
    monkeypatch.setattr(core, "QWEN4_PREFIX_TARGET", (model, 8084))
    monkeypatch.setattr(core, "is_loopback_listening", lambda *a, **kw: True)
    monkeypatch.setattr(core, "wait_for_slot_idle", lambda *a, **kw: True)
    monkeypatch.setenv("DARKWING_EXACT_LOCAL_ADMISSION", "0")
    monkeypatch.setattr(core, "detect_local_context_length", lambda *a, **kw: 262144)
    agent = core.DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), model=model, enable_memory=False,
                               base_url="http://127.0.0.1:8084/v1", force_local_only=True)
    agent.settings.thinking_effort = "high"
    agent.settings.max_output_tokens = 8192
    try:
        yield agent
    finally:
        agent.close()


def chunk(text="", thought="", finish=None):
    return NS(choices=[NS(delta=NS(content=text, reasoning_content=thought), finish_reason=finish)])


def test_stream_validation_matches_saved_message(local, monkeypatch):
    shown, sent = [], []
    local.on_token = shown.append

    def create(**kw):
        sent.append(kw)
        return iter([chunk("Here it is.\n```json\n"), chunk('{"value":7}\n```', finish="stop")])

    monkeypatch.setattr(local._client.chat.completions, "create", create)
    result = local.run("Return only a JSON object.")
    assert shown == ['{"value":7}']
    assert result["messages"][-1]["content"] == result["final_response"] == shown[0]
    assert result["reply_check"] == "normalized" and len(sent) == 1
    assert "reasoning_budget_tokens" not in sent[0]["extra_body"]
    assert sent[0]["messages"][-1]["content"] == "Return only a JSON object."


def test_recovery_reserves_answer_room_and_preserves_original_limit(local, monkeypatch):
    sent = []

    def create(**kw):
        sent.append(kw)
        msg = NS(content="9" if len(sent) > 1 else "", reasoning_content="thinking")
        return NS(choices=[NS(message=msg, finish_reason="stop" if msg.content else "length")])

    monkeypatch.setattr(local._client.chat.completions, "create", create)
    result = local.run("Calculate 2*5. Return only an integer.")
    assert result["final_response"] == "10" and result["reply_check"] == "corrected"
    assert len(sent) == 2 and sent[1]["extra_body"]["reasoning_budget_tokens"] == 4096
    assert local.settings.max_output_tokens == sent[1]["max_tokens"] == 8192
    local.settings.max_output_tokens = 512
    local.run("Solve a problem")
    assert sent[-1]["extra_body"]["reasoning_budget_tokens"] == 256
    local.settings.thinking_effort = "off"
    local.run("Another problem")
    assert "reasoning_budget_tokens" not in sent[-1]["extra_body"]


def test_loop_recovery_is_bounded_and_counted(local, monkeypatch):
    sent = []
    local.on_token = lambda token: None

    def create(**kw):
        sent.append(kw)
        if len(sent) == 1:
            return iter([chunk(thought=" ".join(str(x) for x in range(145)) + "\n" + "12*13=155\n"*4)])
        return iter([chunk("156", finish="stop")])

    monkeypatch.setattr(local._client.chat.completions, "create", create)
    result = local.run("Calculate 12*13. Return only an integer.", max_iterations=2)
    assert result["final_response"] == "156"
    assert result["reasoning_loop_aborts"] == 1 and result["api_calls"] == len(sent) == 2
    assert sent[1]["extra_body"]["reasoning_budget_tokens"] == 2048


def test_second_loop_is_stopped_without_a_third_attempt(local, monkeypatch):
    calls = []
    local.on_token = lambda token: None

    def create(**kw):
        calls.append(kw)
        return iter([chunk(thought="Repeated reasoning without progress. " * 60)])

    monkeypatch.setattr(local._client.chat.completions, "create", create)
    result = local.run("Investigate a problem.", max_iterations=3)
    assert result["api_calls"] == result["reasoning_loop_aborts"] == len(calls) == 2
    assert "repetition" in result["error"]


def test_queued_constraint_is_shared_with_model_and_verifier(local, monkeypatch):
    requests = []
    steering = iter([("Use a different source instead.", []), None])

    def model(**kw):
        requests.append(kw["user_text"])
        msg = {"role": "assistant", "content": "Total\n**21**"}
        if len(requests) == 1:
            msg["tool_calls"] = [{"id": "item", "type": "function",
                                  "function": {"name": "read_file", "arguments": '{"path":"example.txt"}'}}]
        return msg, dict(prompt_tokens=2, completion_tokens=3, cached_tokens=0, finish_reason="stop")

    monkeypatch.setattr(local, "_call_model", model)
    monkeypatch.setattr(local.registry, "dispatch", lambda *args: '{"content":"data"}')
    result = local.run("Return only an integer.", pop_queued_message=lambda: next(steering), max_iterations=2)
    assert result["final_response"] == "21"
    assert requests[-1] == local._last_user_prompt == "Return only an integer.\nUse a different source instead."
