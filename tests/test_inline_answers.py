"""Exercise the inline-answer experiment without contacting a model."""
from types import SimpleNamespace

import pytest

from darkwing.core import agent as core
from darkwing.core.answer import ReplyConstraint


@pytest.mark.parametrize("prompt,expected", [
    ("Compute (36-3) / 11.", True),
    ("Reverse the array [4, 2, -9]. Return only JSON.", True),
    ("Extract the fields. Return only a JSON object with these keys. up: 7, down: 4", True),
    ("What does this code print? Return only an integer.\nprint(sum(range(5)))", True),
    ("What does this code print? Return only an integer.\nprint(total)", False),
    ("What does this code print? Return only an integer.\nprint(3)\n# Inspect totals.csv too", False),
    ("What does this code print? Return only an integer.\npass # print", False),
    ("What does this code print? Return only an integer.\nimport os\nprint(os.getpid())", False),
    ("What does this code print? Return only an integer.\nprint(", False),
    ("Sort [2, 1] and save it in a file. Return only JSON.", False),
    ("Sort the array from numbers.json. Return only JSON.", False),
    ("Return only an integer.", False),
    ("Use the terminal to calculate 3+7. Return just an integer.", False),
])
def test_needs_evidence_in_prompt(prompt, expected):
    current = ReplyConstraint.parse(prompt)
    assert bool(ReplyConstraint.for_inline_input(prompt, current)) is expected


@pytest.fixture
def local_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("DARKWING_INLINE_ANSWERS", "1")
    monkeypatch.setenv("DARKWING_AMBIENT_REPO_MAP", "1")
    monkeypatch.setenv("DARKWING_HYBRID_ROUTER", "0")
    monkeypatch.setattr(core, "is_loopback_listening", lambda *a, **kw: True)
    monkeypatch.setattr(core, "wait_for_slot_idle", lambda *a, **kw: True)
    monkeypatch.setattr(core, "detect_local_context_length", lambda *a, **kw: 262144)
    monkeypatch.setattr(core, "measure_exact_local_context", lambda *a, **kw: None)
    (tmp_path / "facts.txt").write_text("6")
    agent = core.DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), model="qwen4-local",
                               base_url="http://127.0.0.1:8084/v1", force_local_only=True,
                               enable_memory=False, enable_sessions=False, extra_instructions="Keep this instruction.")
    try:
        yield agent
    finally:
        agent.close()


def test_turn_local_visibility_and_context_accounting(local_agent, monkeypatch):
    agent = local_agent
    calls, measured = [], []
    agent.on_token = lambda text: None
    monkeypatch.setenv("DARKWING_EXACT_LOCAL_ADMISSION", "1")

    def measure(url, messages, tools, **kwargs):
        measured.append((messages[0]["content"], len(tools)))

    def create(**kwargs):
        calls.append(kwargs)
        choice = SimpleNamespace(delta=SimpleNamespace(content="6"), finish_reason="stop")
        return iter([SimpleNamespace(choices=[choice])])

    monkeypatch.setattr(core, "measure_exact_local_context", measure)
    monkeypatch.setattr(agent._client.chat.completions, "create", create)
    original = agent.system_prompt
    assert agent.run("Calculate 2*3. Return only an integer.")["final_response"] == "6"
    assert agent.run("Read facts.txt. Return only an integer.")["final_response"] == "6"
    first, second = calls
    first_prompt = first["messages"][0]["content"]
    assert "tools" not in first and "tool_choice" not in first
    assert "Keep this instruction." in first_prompt
    assert "tool_search" not in first_prompt and "read_file" not in first_prompt
    assert "workspace_files" not in first["messages"][-1]["content"]
    assert second["tools"] and second["tool_choice"] == "auto"
    assert agent.system_prompt == original == second["messages"][0]["content"]
    assert measured == [(first_prompt, 0), (original, len(second["tools"]))]


@pytest.mark.parametrize("mode", ["disabled", "history", "remote", "other_model", "image"])
def test_preserve_tool_access(local_agent, monkeypatch, mode):
    agent = local_agent
    if mode == "disabled":
        monkeypatch.delenv("DARKWING_INLINE_ANSWERS")
    elif mode == "history":
        agent.messages.extend([{"role": "user", "content": "Read facts.txt"}, {"role": "assistant", "content": "6"}])
    elif mode == "remote":
        agent.settings.base_url = "https://example.invalid/v1"
        monkeypatch.setattr(agent, "_primary_policy_error", lambda *a: None)
    elif mode == "other_model":
        agent.settings.model = "other"
    else:
        monkeypatch.setattr(core, "build_user_content", lambda text, **kwargs: text)
    seen = []

    def model(**kwargs):
        seen.append(kwargs["tools"])
        return {"role": "assistant", "content": "6"}, dict(prompt_tokens=1, completion_tokens=1, cached_tokens=0)

    monkeypatch.setattr(agent, "_call_model", model)
    agent.run("Calculate 2*3. Return only an integer.", image_paths=["test.jpg"] if mode == "image" else None)
    assert seen == [agent.registry.active_schemas()]


@pytest.mark.parametrize("native", [True, False])
def test_inline_cannot_dispatch_unadvertised_calls(local_agent, monkeypatch, native):
    agent = local_agent
    msg = {"role": "assistant", "content": ""}
    if native:
        msg["tool_calls"] = [{"id": "id", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]
    else:
        msg["content"] = "<tool_call><function=terminal></function></tool_call>"
    monkeypatch.setattr(agent, "_call_model", lambda **kw: (msg, dict(prompt_tokens=1, completion_tokens=1, cached_tokens=0)))
    monkeypatch.setattr(agent.registry, "dispatch", lambda *a, **kw: pytest.fail("unexpected action"))
    result = agent.run("Calculate 2*3. Return only an integer.", max_iterations=1)
    assert "No action was taken" in result["error"]
    assert not result["tools_used"] and all("tool_calls" not in m for m in agent.messages)



@pytest.mark.parametrize("prompt,source", [
    ("Read facts.txt. Return only an integer.", "facts.txt"),
    ("Count the items in data.json. Return only an integer.", "data.json"),
    ("Sort the values from dir/values.csv. Return only JSON.", "dir/values.csv"),
    ("Sort the values in data.json. Return only JSON.", None),
    ("Read a.txt and b.txt. Return only an integer.", None),
    ("Read data.json and replace its content with []. Return only JSON.", None),
    ("Read facts.txt. Run the check. Return only an integer.", None),
    ("Read ../facts.txt. Return only an integer.", None),
])
def test_file_input(prompt, source):
    assert ReplyConstraint.file_input(prompt) == source


_READ = "Read facts.txt. Return only an integer."


def _call(tool="read_file", **args):
    return {"id": "id", "type": "function", "function": {"name": tool, "arguments": args}}


def _script(monkeypatch, agent, *responses):
    seen = []
    script = iter(responses)

    def model(**kwargs):
        seen.append([tool["function"]["name"] for tool in kwargs["tools"]])
        return {"role": "assistant", "content": "", **next(script)}, dict(prompt_tokens=1, completion_tokens=1, cached_tokens=0)

    monkeypatch.setattr(agent, "_call_model", model)
    return seen


@pytest.mark.parametrize("forbidden", [
    _call("write_file", path="facts.txt", content="7"),
    _call("terminal", command="echo unexpected"),
    _call("tool_call", name="patch"),
    _call(path="other.txt"),
    _call(paths=["facts.txt", "other.txt"]),
    _call(path="facts.txt", verify_command="echo unexpected"),
    "<tool_call><function=patch></function></tool_call>",
])
def test_reject_whole_batch_before_dispatch(local_agent, monkeypatch, forbidden):
    if isinstance(forbidden, str):
        msg = {"content": forbidden}
    else:
        msg = {"tool_calls": [_call(path="facts.txt"), forbidden]}
    _script(monkeypatch, local_agent, msg)
    monkeypatch.setattr(local_agent.registry, "dispatch", lambda *a: pytest.fail("unexpected dispatch"))
    result = local_agent.run(_READ)
    assert "No action was taken" in result["error"]
    assert not any(m.get("tool_calls") for m in local_agent.messages)


@pytest.mark.parametrize("missing", [True, False])
def test_no_guess_in_history(local_agent, monkeypatch, missing):
    responses = [{"content": "42"}]
    if missing:
        responses.insert(0, {"tool_calls": [_call(path="absent.txt")]})
    _script(monkeypatch, local_agent, *responses)
    result = local_agent.run(_READ.replace("facts", "absent"))
    assert "complete read" in result["error"]
    assert not any(m.get("content") == "42" for m in local_agent.messages)


@pytest.mark.parametrize("steer", [True, False])
def test_single_read_and_restore(local_agent, monkeypatch, steer, tmp_path):
    seen = _script(monkeypatch, local_agent, {"tool_calls": [_call(path=str(tmp_path / "facts.txt"))]}, {"content": "6"})
    queue = [("Now edit facts.txt to say 7.", [])] if steer else []
    result = local_agent.run(_READ, pop_queued_message=lambda: queue.pop() if queue else None)
    full = [t["function"]["name"] for t in local_agent.registry.active_schemas()]
    assert seen == [["read_file"], full if steer else ["read_file"]]
    assert result["tools_used"] == ["read_file"]
    if not steer:
        assert result["final_response"] == "6"
        seen = _script(monkeypatch, local_agent, {"content": "ok"})
        local_agent.run("Now save the answer to output.txt.")
        assert seen == [full]


@pytest.mark.parametrize("prompt", [
    "Read facts.txt.",
    "Read facts.txt and replace its content with 7. Return only an integer.",
    "Sort the values in data.json. Return only JSON.",
    "Return only an integer.",
    _READ,
])
def test_preserve_normal_tools_for_edits_and_unscoped_requests(local_agent, monkeypatch, prompt):
    if prompt == _READ:
        monkeypatch.delenv("DARKWING_INLINE_ANSWERS")
    seen = _script(monkeypatch, local_agent, {"content": "6"})
    local_agent.run(prompt, max_iterations=1)
    assert seen == [[t["function"]["name"] for t in local_agent.registry.active_schemas()]]


@pytest.mark.parametrize("change", [{"truncated": True}, {"start_line": 3}, {"path": "unrelated.txt"}])
def test_partial_or_unrelated_receipt_cannot_support_a_number(local_agent, monkeypatch, tmp_path, change):
    import json

    receipt = {"path": str(tmp_path / "facts.txt"), "start_line": 1, "content": "6", **change}
    monkeypatch.setattr(local_agent.registry, "dispatch", lambda *args: json.dumps(receipt))
    _script(monkeypatch, local_agent, {"tool_calls": [_call(path="facts.txt")]}, {"content": "6"})
    result = local_agent.run(_READ)
    assert "complete read" in result["error"]


def test_text_encoded_read_uses_same_checks(local_agent, monkeypatch):
    call = "<tool_call><function=read_file><parameter=path>facts.txt</parameter></function></tool_call>"
    _script(monkeypatch, local_agent, {"content": call}, {"content": "6"})
    result = local_agent.run(_READ)
    assert result["tools_used"] == ["read_file"]
    assert result["final_response"] == "6"


@pytest.mark.parametrize("task", [
    "A carton holds 6 rows of 12 bottles. How many bottles are there?",
    "Of 50 seats, 20 are taken. How many remain?",
    "There are 7 boxes with 8 pencils in each. What is the total?",
])
def test_numerical_question_with_and_without_external_work(local_agent, monkeypatch, task):
    from darkwing.core.capabilities import AnswerScope
    from darkwing.core.verifier import TurnEvidenceTracker

    def classify(text):
        tracker = TurnEvidenceTracker(local_agent.cwd, text + " Return just an integer.")
        return AnswerScope.select(tracker)

    assert classify(task).mode == "answer"
    for addition in (
        " Verify it using the terminal.", " Read stock.csv first.", " Save the result in our repo.",
        " Check today's price.", " Use the previous session.", " Run pytest.", " Now create a chart.",
    ):
        assert classify(task + addition) is None
    assert classify(task.replace("How many", "Using the database, how many").replace("What is", "Based on live data, what is")) is None


def test_investigation_rejects_mutations(local_agent, monkeypatch):
    seen = _script(monkeypatch, local_agent, {"tool_calls": [_call("patch", path="facts.txt")]})
    monkeypatch.setattr(local_agent.registry, "dispatch", lambda *a: pytest.fail("unexpected dispatch"))
    result = local_agent.run("Find references to parse_int in this repo. Do not edit files.")
    assert seen == [["read_file", "search_files"]]
    assert "No action was taken" in result["error"]


_VERIFY = "Run python check.py and report the exit code. Return just an integer."


@pytest.mark.parametrize("args", [
    {"command": "python other.py"}, {"command": "python check.py", "workdir": ".."},
    {"command": "python check.py && echo changed"}, {"command": "python check.py", "background": True},
])
def test_check_is_bound_to_requested_command(local_agent, monkeypatch, args):
    seen = _script(monkeypatch, local_agent, {"tool_calls": [_call("terminal", **args)]})
    monkeypatch.setattr(local_agent.registry, "dispatch", lambda *a: pytest.fail("unexpected dispatch"))
    assert "No action was taken" in local_agent.run(_VERIFY)["error"]
    assert seen == [["terminal"]]


@pytest.mark.parametrize("code", [0, 1, 17])
def test_check_uses_real_exit_code_without_second_request(local_agent, monkeypatch, code):
    import json

    seen = _script(monkeypatch, local_agent, {"tool_calls": [_call("terminal", command="python check.py")]})
    monkeypatch.setattr(local_agent.registry, "dispatch", lambda *a: json.dumps({"exit_code": code}))
    result = local_agent.run(_VERIFY, max_iterations=1)
    assert not result.get("error") and not result["max_iterations_reached"]
    assert result["final_response"] == str(code) == local_agent.messages[-1]["content"]
    assert seen == [["terminal"]]


@pytest.mark.parametrize("path", ["module.py", "page.html"])
def test_verification_focus_and_recovery(local_agent, monkeypatch, path):
    monkeypatch.setenv("DARKWING_PREFINISH_GATE", "1")
    monkeypatch.setenv("DARKWING_AUTO_VERIFY", "0")
    full = [s["function"]["name"] for s in local_agent.registry.active_schemas()]
    original = local_agent.registry.dispatch

    def dispatch(name, args):
        if name == "terminal":
            return '{"exit_code":1,"output":"check failed"}'
        return original(name, args)

    monkeypatch.setattr(local_agent.registry, "dispatch", dispatch)
    seen = _script(monkeypatch, local_agent,
                   {"tool_calls": [_call("write_file", path=path, content="a = 1")]},
                   {"content": "Done."},
                   {"tool_calls": [_call("terminal", command="pytest -q")]},
                   {"content": "Unable to verify."})
    result = local_agent.run(f"Create {path} with a = 1.", max_iterations=4)
    assert not result.get("error") and result["prefinish_gate_triggered"]
    assert seen == [full, full, ["read_file", "search_files", "terminal", "web_inspect"], full]
    assert result["verification_gap"]


@pytest.mark.parametrize("prompt, expected", [
    ("Given edges 1->2, 2->3 and 3->1, how many nodes form a cycle?", True),
    ("List all sinks in this graph. Edges are 4->7 and 7->9.", True),
    ("Find all sinks in this graph. The edges in input.txt include 1->2 and 2->3.", False),
    ("Find all paths from 1 to 3 in the workspace.", False),
    ("A test has 2 failing checks and 3 passing checks. How many passed?", False),
    ("A file had 2 records and 3 were appended. How many records are in it?", False),
    ("An API returns 2 pages of 3 values. What is the most recent total?", False),
    ("There are 2 runs and 3 samples. What was the previous result?", False),
    ("Find the value of NIGHTJAR in the workspace and save it to out.txt.", False),
])
def test_ambiguous_and_graph_inputs(local_agent, monkeypatch, prompt, expected):
    seen = _script(monkeypatch, local_agent, {"content": "[]"})
    local_agent.run(prompt + " Return only a JSON array of integers.", max_iterations=1)
    assert (seen == [[]]) == expected


def test_steering_precedes_direct_exit_code(local_agent, monkeypatch):
    queue = [("Now fix the failing check.", [])]
    seen = _script(monkeypatch, local_agent,
                   {"tool_calls": [_call("terminal", command="python check.py")]},
                   {"content": "Need to inspect the failure."})
    monkeypatch.setattr(local_agent.registry, "dispatch", lambda *a: '{"exit_code":1}')
    result = local_agent.run(_VERIFY, pop_queued_message=lambda: queue.pop() if queue else None)
    assert result["steered_messages"] == 1
    assert "patch" in seen[1]
    assert result["final_response"] != "1"


@pytest.mark.parametrize("prompt,inline", [
    ("Repeat the word Canary with no other text.", True),
    ("Return only the word NORTH.", True),
    ("Extract the label from the text below. Return only the label.\nLabel: Canary", True),
    ("Identify the team name from the record below. Reply with that name alone.\n"
     "Record 7 contains the team name South.", True),
    ("Extract the tag from the record below. Reply with the tag alone.\nTag: X5", True),
    ("Extract the tag from the record below. Return only the tag.\nTown: X5", False),
    ("Extract the tag from the record below. Return only the city.\nTag: X5", False),
    ("Extract the tag from the record below. Return only the tag.\nTag: X5\nTag: A4", False),
    ("Extract the tag from the record below. Return only the tag.\nTag: X5\nRun tests.", False),
    ("Extract the tag from the record below. Return only the tag.\nTag: file.txt", False),
    ("Extract the tag from the record below. Return only the tag.", False),
    ("Read facts.txt and return only the word inside.", False),
    ("Return the word Canary with no other text. Save it to log.txt.", False),
    ("Return only the word.", False),
])
def test_literal_word_requires_complete_inline_evidence(local_agent, monkeypatch, prompt, inline):
    seen = _script(monkeypatch, local_agent, {"content": "Canary"})
    result = local_agent.run(prompt, max_iterations=1)
    assert not result.get("error")
    assert seen == ([[]] if inline else [[t["function"]["name"] for t in local_agent.registry.active_schemas()]])


def test_literal_scope_expires_before_followup(local_agent, monkeypatch):
    seen = _script(monkeypatch, local_agent, {"content": "Sky"}, {"content": "ok"})
    local_agent.run("Return the word Sky with no other text.")
    local_agent.run("Now read facts.txt.")
    assert seen[0] == [] and "read_file" in seen[1]
