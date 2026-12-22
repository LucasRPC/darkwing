from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from darkwing.core.agent import DarkwingAgent
from darkwing.runtime.stream_resilience import (
    canonicalize_messages_for_kv,
    canonicalize_tools,
    detect_reasoning_loop,
    extract_available_reply_tokens,
    is_context_overflow_error,
    rescue_leaked_xml_tool_calls,
    tail_from_parts,
)


def test_document_boundary_expires_after_first_followup(tmp_path, monkeypatch):
    from darkwing.core import agent as core

    model = "qwen4-local"
    monkeypatch.setattr(core, "QWEN4_PREFIX_TARGET", (model, 8084))
    monkeypatch.setattr(core, "is_loopback_listening", lambda *a, **kw: True)
    monkeypatch.setattr(core, "wait_for_slot_idle", lambda *a, **kw: True)
    monkeypatch.setenv("DARKWING_STRATA_PREFIX", "1")
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), base_url="http://127.0.0.1:8084/v1",
                          model=model, enable_memory=False, enable_sessions=False, force_local_only=True)
    sent = []

    def capture(**kwargs):
        sent.append(kwargs)
        msg = SimpleNamespace(content="ok")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=None)

    monkeypatch.setattr(agent._client.chat.completions, "create", capture)
    doc = {"role": "user", "content": "Long reference document\n" * 1000}
    question = {"role": "user", "content": "Which item?"}
    ack = {"role": "assistant", "content": "Ready."}

    def send(*history):
        messages = [{"role": "system", "content": "System"}, *history, question]
        agent._call_model(full_messages=messages, tools=[], iteration=1, user_text=question["content"])
        assert sent[-1]["messages"] == messages
        return sent[-1]["extra_body"].get("strata_prefix")

    try:
        assert send(doc, ack) == {"messages": 1}
        monkeypatch.delenv("DARKWING_STRATA_PREFIX")
        assert send(doc, ack) == {"messages": 1}
        monkeypatch.setenv("DARKWING_STRATA_PREFIX", "document")
        assert send(question, ack) == {"messages": 1}
        assert send(doc, ack) == {"messages": 2}
        assert send(doc, ack, question, ack) == {"messages": 1}
        assert send(doc, ack, doc, ack) == {"messages": 4}
        assert send(doc, dict(ack, content="[Cancelled by user]")) == {"messages": 1}
        assert send(doc, dict(ack, tool_calls=[{"id": "x"}])) == {"messages": 1}
        assert send(dict(doc, content=[{"type": "text", "text": doc["content"]}]), ack) == {"messages": 1}
        assert send(question, ack, doc, ack) == {"messages": 4}
        monkeypatch.setenv("DARKWING_STRATA_PREFIX", "0")
        assert send(doc, ack) is None
        agent.settings.extra_body = {"strata_prefix": {"tokens": 123}}
        monkeypatch.setenv("DARKWING_STRATA_PREFIX", "document")
        assert send(doc, ack) == {"tokens": 123}
    finally:
        agent.close()


def test_strata_prefix_is_local_and_preserves_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from darkwing.core import agent as core

    model = "qwen4-35b-a3b-abliterated-ud-q4_k_xl"
    monkeypatch.setattr(core, "QWEN4_PREFIX_TARGET", (model, 8084))
    monkeypatch.setattr(core, "is_loopback_listening", lambda *a, **kw: True)
    monkeypatch.setattr(core, "wait_for_slot_idle", lambda *a, **kw: True)
    monkeypatch.delenv("DARKWING_STRATA_PREFIX", raising=False)
    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path), base_url="http://127.0.0.1:8084/v1",
                          model=model, enable_memory=False, enable_sessions=False, force_local_only=True)
    sent = []

    def capture(**kwargs):
        sent.append(kwargs)
        msg = SimpleNamespace(content="ok")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=None)

    monkeypatch.setattr(agent._client.chat.completions, "create", capture)
    messages = [{"role": "system", "content": "Stable"}, {"role": "user", "content": "Hello"}]

    def send():
        agent._call_model(full_messages=messages, tools=[], iteration=1, user_text="Hello")
        assert sent[-1]["messages"] == messages
        return sent[-1].get("extra_body", {}).get("strata_prefix")

    try:
        agent.settings.extra_body = {"seed": 17}
        assert send() == {"messages": 1}
        assert agent.settings.extra_body == {"seed": 17}
        agent.settings.extra_body = {"strata_prefix": {"tokens": 7}}
        assert send() == {"tokens": 7}
        agent.settings.extra_body = {}
        monkeypatch.setenv("DARKWING_STRATA_PREFIX", "0")
        assert send() is None
        monkeypatch.delenv("DARKWING_STRATA_PREFIX")
        agent.settings.base_url = "http://localhost:8085/v1"
        assert send() is None
        agent.settings.base_url = "https://api.example.test/v1"
        assert send() is None
        agent.settings.base_url = "http://localhost:8084/v1"
        agent.settings.model = "qwen4-other"
        assert send() is None
    finally:
        agent.close()


def test_detect_reasoning_loop_catches_rumination_without_false_positives() -> None:
    # 1. Extreme short-period repetition (zlib ratio < 0.14)
    assert detect_reasoning_loop("Wait let me recheck that step. " * 90) is True

    # 2. Longer sentence/paragraph rumination (>=6 repeats of a 64-char chunk in 3K window)
    long_sentence = (
        "Let me carefully verify the exact line numbers in the parser before calling patch_tool so nothing breaks. "
    )
    assert detect_reasoning_loop(long_sentence * 8) is True

    # 3. Diverse real technical reasoning must NOT false-positive
    diverse = "\n".join(
        f"Step {i}: inspect module_{i}.py function handle_case_{i} for boundary condition value={i * 17 + 3}."
        for i in range(40)
    )
    assert len(diverse) > 2000
    assert detect_reasoning_loop(diverse) is False

    # 4. Short text below threshold never triggers
    assert detect_reasoning_loop("abc " * 20) is False


def test_tail_from_parts_collects_exact_suffix() -> None:
    parts = [f"chunk-{i:03d}-" + ("x" * 100) for i in range(60)]
    full = "".join(parts)
    assert tail_from_parts(parts, max_chars=500) == full[-500:]
    assert tail_from_parts([], max_chars=500) == ""


def test_context_overflow_parsing_across_servers() -> None:
    # TensorFold / Strata explicit reply-token cap
    tf_err = "BadRequestError: prompt too long; please request at most 6400 reply tokens."
    assert is_context_overflow_error(tf_err) is True
    assert extract_available_reply_tokens(tf_err) == 6400

    # OpenAI / vLLM / SGLang message + completion overflow
    vllm_err = (
        "This model's maximum context length is 32768 tokens. "
        "However, you requested 36288 tokens (24000 in the messages, 12288 in the completion)."
    )
    assert is_context_overflow_error(vllm_err) is True
    assert extract_available_reply_tokens(vllm_err) == 32768 - 24000 - 64

    # llama.cpp pure prompt overflow -> 0 reply room -> must compact
    llama_err = "request (34000 tokens) exceeds the available context size (32768 tokens)"
    assert is_context_overflow_error(llama_err) is True
    assert extract_available_reply_tokens(llama_err) == 0

    # Non-context error
    assert is_context_overflow_error("HTTP 500 internal server error") is False
    assert extract_available_reply_tokens("HTTP 500 internal server error") is None


def test_request_canonicalization_preserves_order_and_stabilizes_json() -> None:
    tools = [
        {"type": "function", "function": {"parameters": {"type": "object", "properties": {"z": {}, "a": {}}}, "name": "read_file"}},
        {"type": "function", "function": {"name": "write_file", "parameters": {"required": ["path"], "type": "object"}}},
    ]
    canon_t = canonicalize_tools(tools)
    assert [t["function"]["name"] for t in canon_t] == ["read_file", "write_file"]
    assert list(canon_t[0]["function"].keys()) == ["name", "parameters"]
    assert list(canon_t[0]["function"]["parameters"]["properties"].keys()) == ["a", "z"]

    msgs = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "patch", "arguments": '{ "z": 1,  "a": 2 }'},
                }
            ],
        },
    ]
    canon_m = canonicalize_messages_for_kv(msgs)
    assert canon_m is not msgs
    assert canon_m[1]["tool_calls"][0]["function"]["arguments"] == '{"a":2,"z":1}'
    # Input message list is NOT mutated in-place
    assert msgs[1]["tool_calls"][0]["function"]["arguments"] == '{ "z": 1,  "a": 2 }'


def test_agent_streaming_reasoning_loop_guard_aborts_and_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DARKWING_HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    ws.mkdir()

    seen_calls: list[dict] = []
    closed_streams: list[bool] = []

    class _LoopingStream:
        def __init__(self) -> None:
            self._idx = 0

        def __iter__(self):
            return self

        def __next__(self):
            if self._idx >= 250:
                raise StopIteration
            self._idx += 1
            return SimpleNamespace(
                usage=None,
                choices=[
                    SimpleNamespace(
                        finish_reason=None,
                        delta=SimpleNamespace(
                            reasoning_content="Wait let me double check that line again. ",
                            content=None,
                            tool_calls=None,
                        ),
                    )
                ],
            )

        def close(self) -> None:
            closed_streams.append(True)

    class _CleanStream:
        def __init__(self) -> None:
            self._done = False

        def __iter__(self):
            return self

        def __next__(self):
            if self._done:
                raise StopIteration
            self._done = True
            return SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=12),
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        delta=SimpleNamespace(
                            reasoning_content="Done checking.",
                            content="Recovered cleanly after loop abort.",
                            tool_calls=None,
                        ),
                    )
                ],
            )

    def fake_create(**kwargs):
        seen_calls.append(dict(kwargs))
        if len(seen_calls) == 1:
            return _LoopingStream()
        return _CleanStream()

    tokens: list[str] = []
    agent = DarkwingAgent(
        cwd=str(ws),
        base_url="https://api.example.test/v1",
        api_key="sk-test",
        model="qwen-test",
        on_token=tokens.append,
    )
    agent.settings.max_output_tokens = 12288
    monkeypatch.setattr(agent._client.chat.completions, "create", fake_create)
    try:
        res = agent.run("Explain 2+2.")
    finally:
        agent.close()

    assert res["final_response"] == "Recovered cleanly after loop abort."
    assert res["reasoning_loop_aborts"] == 1
    assert closed_streams == [True]
    assert len(seen_calls) == 2
    # Retry clamps max_tokens down cleanly and appends a recovery nudge
    assert seen_calls[1]["max_tokens"] == 4096
    assert any("repetition loop" in str(m.get("content", "")) for m in seen_calls[1]["messages"])


def test_agent_transparent_context_clamp_avoids_unnecessary_compaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DARKWING_HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    ws.mkdir()

    seen_max_tokens: list[int] = []

    def fake_create(**kwargs):
        seen_max_tokens.append(int(kwargs.get("max_tokens") or 0))
        if len(seen_max_tokens) == 1:
            raise RuntimeError(
                "Error code: 400 - This model's maximum context length is 32768 tokens. "
                "However, you requested 36288 tokens (24000 in the messages, 12288 in the completion)."
            )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="Clamped and succeeded.", reasoning_content=None, tool_calls=None),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=24000, completion_tokens=8),
        )

    agent = DarkwingAgent(
        cwd=str(ws),
        base_url="https://api.example.test/v1",
        api_key="sk-test",
        model="qwen-test",
    )
    agent.settings.max_output_tokens = 12288
    monkeypatch.setattr(agent._client.chat.completions, "create", fake_create)
    try:
        res = agent.run("Say hello.")
    finally:
        agent.close()

    assert res["final_response"] == "Clamped and succeeded."
    assert res["context_clamps"] == 1
    assert res["compactions"] == 0
    assert seen_max_tokens == [12288, 32768 - 24000 - 64]


def test_rescue_leaked_xml_tool_calls_parses_qwen_xml_and_ignores_code_fences() -> None:
    leaked = (
        "Let me check the archived log.\n"
        "<tool_call>\n"
        "<function=read_archive>\n"
        "<parameter=digest>\n"
        "d7c7c9cf1c6a\n"
        "</parameter>\n"
        "<parameter=mode>\n"
        "read\n"
        "</parameter>\n"
        "<parameter=limit>\n"
        "25\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    cleaned, calls = rescue_leaked_xml_tool_calls(leaked, allowed_names={"read_archive", "read_file"})
    assert cleaned == "Let me check the archived log."
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "read_archive"
    assert calls[0]["function"]["arguments"] == '{"digest":"d7c7c9cf1c6a","limit":25,"mode":"read"}'

    # Unknown tool name is NOT rescued
    _, blocked = rescue_leaked_xml_tool_calls(leaked, allowed_names={"read_file"})
    assert blocked == []

    # Fenced markdown documentation example is NOT rescued
    fenced = "Example:\n```xml\n<tool_call>\n<function=read_file>\n<parameter=path>a.py</parameter>\n</function>\n</tool_call>\n```"
    cleaned_f, calls_f = rescue_leaked_xml_tool_calls(fenced, allowed_names={"read_file"})
    assert calls_f == []
    assert cleaned_f == fenced


def test_agent_rescues_leaked_xml_tool_call_in_streaming_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DARKWING_HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "note.txt").write_text("SECRET_TOKEN_42\n", encoding="utf-8")

    turn_n = 0

    def fake_create(**kwargs):
        nonlocal turn_n
        turn_n += 1
        if turn_n == 1:
            leaked_xml = (
                "<tool_call>\n"
                "<function=read_file>\n"
                "<parameter=path>\n"
                "note.txt\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>"
            )
            return iter([
                SimpleNamespace(
                    usage=SimpleNamespace(prompt_tokens=50, completion_tokens=20),
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            delta=SimpleNamespace(reasoning_content=None, content=leaked_xml, tool_calls=None),
                        )
                    ],
                )
            ])
        # Second turn sees the actual file contents from the rescued read_file call!
        all_text = " ".join(str(m.get("content") or "") for m in kwargs["messages"])
        assert "SECRET_TOKEN_42" in all_text
        return iter([
            SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=90, completion_tokens=10),
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        delta=SimpleNamespace(reasoning_content=None, content="Found SECRET_TOKEN_42.", tool_calls=None),
                    )
                ],
            )
        ])

    tokens: list[str] = []
    agent = DarkwingAgent(
        cwd=str(ws),
        base_url="https://api.example.test/v1",
        api_key="sk-test",
        model="qwen4-test",
        on_token=tokens.append,
    )
    monkeypatch.setattr(agent._client.chat.completions, "create", fake_create)
    try:
        res = agent.run("Read note.txt and tell me the token.")
    finally:
        agent.close()

    assert res["final_response"] == "Found SECRET_TOKEN_42."
    assert "read_file" in res["tools_used"]
    assert turn_n == 2


def test_detect_reasoning_loop_catches_paragraph_level_rumination_without_false_positives() -> None:
    # A ~650-char repeating reasoning paragraph (missed by old 3K window / 6x rule) must be caught cleanly.
    paragraph = (
        "Let me reconsider what the service is actually checking during startup.\n"
        "1. First it validates the configuration manifest and verifies the active IPC socket.\n"
        "2. Second it inspects the runtime flags, environment variables, and loaded shared modules.\n"
        "3. Third it queries the registry keys and checks the process parent chain against expected values.\n"
        "The issue is that launching the binary directly skips the parent handshake, so we need to inspect "
        "the initialization routine carefully and trace every branch from the entry point before patching.\n\n"
    )
    assert len(paragraph) > 500
    assert detect_reasoning_loop(paragraph * 5) is True

    # Genuine deep 15K-char reasoning exploring distinct steps must NEVER false-positive.
    deep_healthy = "\n".join(
        f"Step {i:03d}: Inspecting module_{i}.py function handle_request_{i}() with edge case "
        f"timeout={i * 17}ms and buffer_cap={1024 + i * 31} bytes; verifying invariant #{i * 3 + 7}."
        for i in range(110)
    )
    assert len(deep_healthy) > 12000
    assert detect_reasoning_loop(deep_healthy) is False

    # Four distinct analyses sharing a ~192-char boilerplate header must NOT false-positive.
    header = (
        "Invariant checklist for subsystem audit (checking lock ordering, buffer bounds, "
        "error propagation, resource cleanup, and deterministic replay across platforms): "
    )
    assert 150 <= len(header) <= 210
    distinct_blocks = "\n\n".join(
        header + f"Component #{i} (`svc_{i}.py`) passes with distinct finding alpha_{i * 13} and verified metric {i * 97}ms."
        for i in range(4)
    )
    assert detect_reasoning_loop(distinct_blocks) is False


def test_qwen4_anti_rut_sampling_bumps_temperature_and_presence_penalty_on_loop_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from darkwing.core import agent as core

    monkeypatch.setenv("DARKWING_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DARKWING_EXACT_LOCAL_ADMISSION", "0")
    monkeypatch.setattr(core, "is_loopback_listening", lambda *a, **kw: True)
    monkeypatch.setattr(core, "wait_for_slot_idle", lambda *a, **kw: True)
    ws = tmp_path / "ws"
    ws.mkdir()

    seen_calls: list[dict] = []
    paragraph = (
        "Let me reconsider what the service is actually checking during startup.\n"
        "1. First it validates the configuration manifest and verifies the active IPC socket.\n"
        "2. Second it inspects the runtime flags, environment variables, and loaded shared modules.\n"
        "3. Third it queries the registry keys and checks the process parent chain against expected values.\n"
        "The issue is that launching the binary directly skips the parent handshake, so we need to inspect "
        "the initialization routine carefully and trace every branch from the entry point before patching.\n\n"
    )

    def fake_create(**kwargs):
        seen_calls.append(dict(kwargs))
        if len(seen_calls) == 1:
            chunks = [paragraph[i : i + 80] for i in range(0, len(paragraph), 80)] * 8
            return iter([
                SimpleNamespace(
                    usage=None,
                    choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(reasoning_content=c, content=None, tool_calls=None))],
                )
                for c in chunks
            ])
        return iter([
            SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=80, completion_tokens=10),
                choices=[SimpleNamespace(finish_reason="stop", delta=SimpleNamespace(reasoning_content="Fresh angle.", content="Solved cleanly.", tool_calls=None))],
            )
        ])

    agent = DarkwingAgent(
        cwd=str(ws),
        base_url="http://127.0.0.1:8084/v1",
        api_key="local-only",
        model="swift-qwen4-35b-a3b-miniplus-abliterated",
        on_token=lambda _t: None,
    )
    agent.settings.thinking_effort = "xhigh"
    agent.settings.enable_thinking = True
    monkeypatch.setattr(agent._client.chat.completions, "create", fake_create)
    try:
        res = agent.run("Analyze the root cause deeply.")
    finally:
        agent.close()

    assert res["final_response"] == "Solved cleanly."
    assert res["reasoning_loop_aborts"] == 1
    assert len(seen_calls) == 2
    # Clean first call keeps proven temp=0.3 and no presence_penalty
    assert seen_calls[0]["temperature"] == 0.3
    assert "presence_penalty" not in seen_calls[0]
    # Loop-recovery retry switches to anti-rut sampling so it breaks out of deterministic loops
    assert seen_calls[1]["temperature"] == 0.6
    assert seen_calls[1]["top_p"] == 0.95
    assert seen_calls[1]["presence_penalty"] == 0.6
    # Loop-recovery nudge must stay ephemeral and never pollute persisted session messages
    assert not any("repetition loop" in str(m.get("content", "")) for m in res["messages"])


def test_qwen4_high_context_applies_presence_penalty_and_preserves_kv_effort_on_loop_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from darkwing.core import agent as core

    monkeypatch.setenv("DARKWING_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DARKWING_EXACT_LOCAL_ADMISSION", "0")
    monkeypatch.setattr(core, "is_loopback_listening", lambda *a, **kw: True)
    monkeypatch.setattr(core, "wait_for_slot_idle", lambda *a, **kw: True)
    ws = tmp_path / "ws"
    ws.mkdir()

    seen_calls: list[dict] = []
    paragraph = (
        "Actually, let me reconsider the startup flow and check whether the launcher validates every flag.\n"
        "First it checks the service state and local IPC handle, then it inspects the config manifest.\n"
        "Let me check the process list and verify the exact return status before deciding on a patch.\n\n"
    )

    def fake_create(**kwargs):
        seen_calls.append(dict(kwargs))
        if len(seen_calls) == 1:
            chunks = [paragraph[i : i + 64] for i in range(0, len(paragraph), 64)] * 10
            return iter([
                SimpleNamespace(
                    usage=None,
                    choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(reasoning_content=c, content=None, tool_calls=None))],
                )
                for c in chunks
            ])
        return iter([
            SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=42000, completion_tokens=12),
                choices=[SimpleNamespace(finish_reason="stop", delta=SimpleNamespace(reasoning_content="Direct fix.", content="Done.", tool_calls=None))],
            )
        ])

    agent = DarkwingAgent(
        cwd=str(ws),
        base_url="http://127.0.0.1:8084/v1",
        api_key="local-only",
        model="swift-qwen4-35b-a3b-miniplus-abliterated",
        on_token=lambda _t: None,
    )
    agent.settings.thinking_effort = "auto"
    agent.settings.enable_thinking = False
    # Cold-start large prompt (~45K tokens via actual message text, NO manual _last_actual_prompt_tokens seed!)
    big_prompt = (
        "Prove mathematically why this deadlock occurs and audit the concurrency invariant.\n"
        + ("context_block_data " * 9500)
    )
    monkeypatch.setattr(agent._client.chat.completions, "create", fake_create)
    try:
        res = agent.run(big_prompt)
    finally:
        agent.close()

    assert res["final_response"] == "Done."
    assert len(seen_calls) == 2
    # Cold-start >32K prompt omits presence_penalty on clean turns (preserves Seppia wide_suffix/tree_verify/mega_graph)
    assert "presence_penalty" not in seen_calls[0]
    assert seen_calls[0]["extra_body"]["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
    # Even in auto mode on iteration 1, high-context retry pins the aborted call's actual effort ('xhigh')
    # instead of re-classifying the synthetic nudge as 'high' and busting Strata's KV prefix cache!
    assert seen_calls[1]["extra_body"]["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
    assert seen_calls[1]["presence_penalty"] == 0.6
    assert seen_calls[1]["temperature"] == 0.6
    # High-context Qwen4 retry MUST preserve exact messages (no trailing role=user ephemeral_nudge)
    # so Seppia/Strata reuse the parked GDN/KV checkpoint (~0.05s) instead of re-prefilling 140K+ tokens!
    assert seen_calls[1]["messages"] == seen_calls[0]["messages"]
    assert not any("repetition loop" in str(m.get("content", "")) for m in res["messages"])


def test_mid_reasoning_user_steer_interrupts_cleanly_without_cutting_final_answers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from darkwing.core import agent as core

    monkeypatch.setenv("DARKWING_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DARKWING_EXACT_LOCAL_ADMISSION", "0")
    monkeypatch.setattr(core, "is_loopback_listening", lambda *a, **kw: True)
    monkeypatch.setattr(core, "wait_for_slot_idle", lambda *a, **kw: True)
    ws = tmp_path / "ws"
    ws.mkdir()

    queued: list[tuple[str, list[str]]] = []
    steered_events: list[tuple[str, int]] = []
    seen_calls: list[dict] = []

    def fake_create(**kwargs):
        seen_calls.append(dict(kwargs))
        call_n = len(seen_calls)

        def _gen():
            if call_n == 1:
                # Pure reasoning chunks: user submits a live redirect after chunk 1
                yield SimpleNamespace(
                    usage=None,
                    choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(reasoning_content="Going down path A...", content=None, tool_calls=None))],
                )
                queued.append(("Pivot to path B immediately", []))
                yield SimpleNamespace(
                    usage=None,
                    choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(reasoning_content="still path A...", content=None, tool_calls=None))],
                )
                # Must NEVER reach this content chunk because cooperative steer interrupted during reasoning!
                yield SimpleNamespace(
                    usage=None,
                    choices=[SimpleNamespace(finish_reason="stop", delta=SimpleNamespace(reasoning_content=None, content="WRONG_PATH_A", tool_calls=None))],
                )
            else:
                # Second call starts writing real answer content — a queued message during content must NOT cut it off!
                yield SimpleNamespace(
                    usage=None,
                    choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(reasoning_content="Pivoting to B.", content=None, tool_calls=None))],
                )
                yield SimpleNamespace(
                    usage=None,
                    choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(reasoning_content=None, content="Path B ", tool_calls=None))],
                )
                queued.append(("Follow-up after B", []))
                yield SimpleNamespace(
                    usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
                    choices=[SimpleNamespace(finish_reason="stop", delta=SimpleNamespace(reasoning_content=None, content="complete.", tool_calls=None))],
                )

        return _gen()

    agent = DarkwingAgent(
        cwd=str(ws),
        base_url="http://127.0.0.1:8084/v1",
        api_key="local-only",
        model="swift-qwen4-35b-a3b-heretic-ud-iq4_xs",
        on_token=lambda _t: None,
    )
    monkeypatch.setattr(agent._client.chat.completions, "create", fake_create)
    try:
        res = agent.run(
            "Investigate path A",
            pop_queued_message=lambda: queued.pop(0) if queued else None,
            has_queued_message=lambda: bool(queued),
            on_steer_injected=lambda txt, n_img: steered_events.append((txt, n_img)),
        )
    finally:
        agent.close()

    assert res["final_response"] == "Path B complete."
    assert len(seen_calls) == 2
    assert steered_events == [("Pivot to path B immediately", 0)]
    assert res["steered_messages"] == 1
    assert not res.get("cancelled")
    assert isinstance(res.get("llm_decode_s"), float) and res["llm_decode_s"] >= 0.0
    # Discarded reasoning from call 1 must NEVER be persisted as an assistant turn
    assert not any("WRONG_PATH_A" in str(m.get("content", "")) for m in res["messages"])
    assert not any("Going down path A" in str(m.get("reasoning_content", "")) for m in res["messages"])
    # Second queued message (arrived during final answer content) stayed safely queued for next turn
    assert queued == [("Follow-up after B", [])]


def test_qwen4_high_context_escalates_to_strike2_escape_hatch_with_identical_kv_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from darkwing.core import agent as core

    monkeypatch.setenv("DARKWING_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DARKWING_EXACT_LOCAL_ADMISSION", "0")
    monkeypatch.setattr(core, "is_loopback_listening", lambda *a, **kw: True)
    monkeypatch.setattr(core, "wait_for_slot_idle", lambda *a, **kw: True)
    ws = tmp_path / "ws"
    ws.mkdir()

    seen_calls: list[dict] = []
    paragraph = (
        "Actually, let me double check the exact return path and inspect the disassembly table once more.\n"
        "Wait, the register state at entry might differ if the caller skips the setup branch completely.\n"
        "Let me reconsider the full chain before deciding which instruction should be updated.\n\n"
    )

    def fake_create(**kwargs):
        seen_calls.append(dict(kwargs))
        if len(seen_calls) <= 2:
            chunks = [paragraph[i : i + 64] for i in range(0, len(paragraph), 64)] * 10
            return iter([
                SimpleNamespace(
                    usage=None,
                    choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(reasoning_content=c, content=None, tool_calls=None))],
                )
                for c in chunks
            ])
        return iter([
            SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=186000, completion_tokens=20),
                choices=[SimpleNamespace(finish_reason="stop", delta=SimpleNamespace(reasoning_content="Broke out cleanly.", content="Recovered on strike 2.", tool_calls=None))],
            )
        ])

    agent = DarkwingAgent(
        cwd=str(ws),
        base_url="http://127.0.0.1:8084/v1",
        api_key="local-only",
        model="swift-qwen4-35b-a3b-heretic-ud-iq4_xs",
        on_token=lambda _t: None,
    )
    agent.settings.thinking_effort = "xhigh"
    agent.settings.enable_thinking = True
    big_prompt = "Audit this massive 45K context.\n" + ("context_block_data " * 9500)
    monkeypatch.setattr(agent._client.chat.completions, "create", fake_create)
    try:
        res = agent.run(big_prompt)
    finally:
        agent.close()

    assert res["final_response"] == "Recovered on strike 2."
    assert res["reasoning_loop_aborts"] == 2
    assert len(seen_calls) == 3
    # All 3 calls keep min_p=0.0 and byte-identical messages for 0.001s KV checkpoint reuse!
    assert all(c["extra_body"]["min_p"] == 0.0 for c in seen_calls)
    assert seen_calls[1]["messages"] == seen_calls[0]["messages"]
    assert seen_calls[2]["messages"] == seen_calls[0]["messages"]
    # Escalating anti-rut ladder: 0.3 -> 0.6/0.6 -> 1.0/1.0 with top_p=0.95 & clamped max_tokens
    assert seen_calls[0]["temperature"] == 0.3
    assert seen_calls[1]["temperature"] == 0.6 and seen_calls[1]["presence_penalty"] == 0.6
    assert seen_calls[2]["temperature"] == 1.0 and seen_calls[2]["presence_penalty"] == 1.0
    assert seen_calls[2]["top_p"] == 0.95 and seen_calls[2]["max_tokens"] <= 4096

    # Above 100K actual prompt tokens, Qwen4 Thinking starts straight at KindlingAI anti-loop temp=1.0/top_p=0.95/pp=0.6
    seen_100k: list[dict] = []

    def fake_create_100k(**kwargs):
        seen_100k.append(dict(kwargs))
        return iter([
            SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=156000, completion_tokens=15),
                choices=[SimpleNamespace(finish_reason="stop", delta=SimpleNamespace(reasoning_content="Clean.", content="OK.", tool_calls=None))],
            )
        ])

    agent2 = DarkwingAgent(
        cwd=str(ws),
        base_url="http://127.0.0.1:8084/v1",
        api_key="local-only",
        model="swift-qwen4-35b-a3b-heretic-ud-iq4_xs",
        on_token=lambda _t: None,
    )
    agent2.settings.thinking_effort = "xhigh"
    agent2.settings.enable_thinking = True
    agent2._last_actual_prompt_tokens = 153000
    monkeypatch.setattr(agent2._client.chat.completions, "create", fake_create_100k)
    try:
        r2 = agent2.run("Continue the 153K audit.")
    finally:
        agent2.close()
    assert r2["final_response"] == "OK."
    # Above 100K actual prompt tokens, Qwen4 Thinking starts at official temp=1.0/top_p=0.95/min_p=0.0
    # with NO presence_penalty so Seppia keeps tree_verify, wide_suffix, and mega_graph active!
    assert seen_100k[0]["temperature"] == 1.0
    assert seen_100k[0]["top_p"] == 0.95
    assert "presence_penalty" not in seen_100k[0]
    assert seen_100k[0]["extra_body"]["min_p"] == 0.0


def test_detect_reasoning_loop_catches_short_mantra_stutter_and_strike3_bypasses_think(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from darkwing.core import agent as core

    mantra = (
        "Let me do it.\nOK.\nLet me read the strings.\nI'll do it.\nLet me run it.\n"
        "Let me do it.\nOK.\nLet me read the strings.\nI'll do it.\nLet me run it.\n"
        "Let me do it.\nOK.\nLet me read the strings.\nI'll do it.\n"
    )
    assert detect_reasoning_loop(mantra) is True

    monkeypatch.setenv("DARKWING_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DARKWING_EXACT_LOCAL_ADMISSION", "0")
    monkeypatch.setattr(core, "is_loopback_listening", lambda *a, **kw: True)
    monkeypatch.setattr(core, "wait_for_slot_idle", lambda *a, **kw: True)
    ws = tmp_path / "ws"
    ws.mkdir()

    seen_calls: list[dict] = []

    def fake_create(**kwargs):
        seen_calls.append(dict(kwargs))
        if len(seen_calls) <= 3:
            # First 3 thinking calls all hit </think>-collapse mantra stutter
            chunks = [mantra[i : i + 40] for i in range(0, len(mantra), 40)] * 2
            return iter([
                SimpleNamespace(
                    usage=None,
                    choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(reasoning_content=c, content=None, tool_calls=None))],
                )
                for c in chunks
            ])
        # Strike 3 forces enable_thinking=False -> skips <think> and succeeds immediately
        return iter([
            SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=156000, completion_tokens=18),
                choices=[SimpleNamespace(finish_reason="stop", delta=SimpleNamespace(reasoning_content=None, content="Executed cleanly via no-think escape.", tool_calls=None))],
            )
        ])

    agent = DarkwingAgent(
        cwd=str(ws),
        base_url="http://127.0.0.1:8084/v1",
        api_key="local-only",
        model="swift-qwen4-35b-a3b-heretic-ud-iq4_xs",
        on_token=lambda _t: None,
    )
    agent.settings.thinking_effort = "xhigh"
    agent.settings.enable_thinking = True
    agent._last_actual_prompt_tokens = 156000
    monkeypatch.setattr(agent._client.chat.completions, "create", fake_create)
    try:
        res = agent.run("Run the string read now.")
    finally:
        agent.close()

    assert res["final_response"] == "Executed cleanly via no-think escape."
    assert res["reasoning_loop_aborts"] == 3
    assert len(seen_calls) == 4
    # Strike 3 forces reasoning_effort="off" (no-think) while keeping full_messages byte-identical for 3-token KV extend
    ctk3 = seen_calls[3]["extra_body"]["chat_template_kwargs"]
    assert ctk3.get("enable_thinking") is False or ctk3.get("reasoning_effort") in ("off", "none")
    assert seen_calls[3]["messages"] == seen_calls[0]["messages"]


def test_canonicalize_messages_strips_lone_utf16_surrogates_without_copying_clean_msgs() -> None:
    import json
    from darkwing.runtime.stream_resilience import canonicalize_messages_for_kv, sanitize_utf8_text

    # Clean messages keep exact object identity (zero KV churn / zero copy)
    clean_msgs = [
        {"role": "system", "content": "Hello 🚀"},
        {"role": "user", "content": "Inspect UTF-8"},
    ]
    assert canonicalize_messages_for_kv(clean_msgs) is clean_msgs
    assert sanitize_utf8_text("valid emoji 🚀") == "valid emoji 🚀"

    # Poisoned tool output / assistant message with lone UTF-16 surrogate (\ud83d) encodes cleanly to UTF-8
    poisoned = [
        {"role": "user", "content": "scan binary"},
        {"role": "tool", "tool_call_id": "tc_1", "name": "terminal", "content": "bad\ud83dsurrogate\udc00end"},
    ]
    fixed = canonicalize_messages_for_kv(poisoned)
    encoded = json.dumps(fixed, ensure_ascii=False).encode("utf-8")
    assert b"bad" in encoded and b"surrogate" in encoded and b"end" in encoded






