"""Offline checks for the development panel. Never start or contact a model."""
from types import SimpleNamespace

from benchmarks.reasoning_ab import CASES, matches, trial


def test_strict_answers_reject_ambiguous_values():
    assert matches('{"east":9, "west":12}', CASES["extract"][1])
    assert not matches('{"east":8, "east":9, "west":12}', CASES["extract"][1])
    assert not matches("[true, 2]", [1, 2])
    assert not matches("[1.0, 2]", [1, 2])
    assert not matches("Answer: 16", "16")
    assert not matches("~~~json\n[1]\n~~~", [1])
    assert matches(" 16\n", "16")


def test_direct_control_sends_only_user_and_counts_incomplete_answers(tmp_path):
    def create(**request):
        assert request["messages"] == [{"role": "user", "content": "question"}]
        assert "tools" not in request
        assert request["extra_body"]["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
        choice = SimpleNamespace(message=SimpleNamespace(content="16", tool_calls=[]), finish_reason="length")
        return SimpleNamespace(choices=[choice], usage=SimpleNamespace(prompt_tokens=12, completion_tokens=7))

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    row = trial(client, "qwen4", tmp_path, "direct", "question", "16")
    assert not row["passed"]
    assert (row["input"], row["output"], row["error"]) == (12, 7, "length")
