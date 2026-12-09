"""Comprehensive tests for Darkwing-Open's Provider Harmonization Layer."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
import pytest

from darkwing.cli import main as cli_main
from darkwing.cli.setup_wizard import quick_connect, run_setup_wizard
from darkwing.config import load_config
from darkwing.core.agent import DarkwingAgent
from darkwing.providers import (
    CodexAppServerError,
    HarmonizedAnthropicClient,
    HarmonizedCodexAppServerClient,
    HarmonizedOpenAIClient,
    ModelProfile,
    build_harmonized_client,
    delete_profile,
    discover_local_ggufs,
    discover_local_servers,
    get_provider_spec,
    harmonize_openai_kwargs,
    infer_provider,
    list_profiles,
    openai_to_anthropic_payload,
    resolve_api_key,
    save_credential,
    save_profile,
    test_provider_connection as check_provider_connection,
)
from darkwing.providers.adapters import _ThinkTagStreamNormalizer
from darkwing.providers.codex_app_server import _format_prior_history_seed
from darkwing.web.server import create_app


def _start_http_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[HTTPServer, int]:
    srv = HTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


def test_catalog_inference_and_openai_kwargs_harmonization() -> None:
    assert infer_provider(provider="claude") == "anthropic"
    assert infer_provider(provider="gpt") == "openai"
    assert infer_provider(base_url="http://127.0.0.1:11434/v1") == "ollama"
    assert infer_provider(base_url="http://127.0.0.1:1234/v1") == "lmstudio"
    assert infer_provider(base_url="http://127.0.0.1:8084/v1") == "strata"
    assert infer_provider(base_url="https://openrouter.ai/api/v1", model="anthropic/claude-sonnet-4.6") == "openrouter"

    raw_kwargs = {
        "model": "gpt-5.4",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4096,
        "temperature": 0.7,
        "top_p": 0.9,
        "presence_penalty": 0.2,
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": True},
            "top_k": 20,
            "dry_multiplier": 0.2,
        },
        "_thinking_effort": "xhigh",
    }
    oai = harmonize_openai_kwargs(raw_kwargs, get_provider_spec("openai"))
    assert "max_tokens" not in oai
    assert oai["max_completion_tokens"] == 4096
    assert oai["reasoning_effort"] == "high"
    assert "temperature" not in oai
    assert "top_p" not in oai
    assert "extra_body" not in oai

    # Local llama.cpp preserves llama-specific fields
    llama_kw = harmonize_openai_kwargs(raw_kwargs, get_provider_spec("llamacpp"))
    assert llama_kw["extra_body"]["top_k"] == 20
    assert llama_kw["extra_body"]["dry_multiplier"] == 0.2
    assert llama_kw["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True

    # Gemini strips presence_penalty & llama extra_body, keeps reasoning_effort
    gem_kw = harmonize_openai_kwargs(
        {**raw_kwargs, "model": "gemini-2.5-pro"},
        get_provider_spec("gemini"),
    )
    assert "presence_penalty" not in gem_kw
    assert "extra_body" not in gem_kw
    assert gem_kw["reasoning_effort"] == "high"


def test_inline_think_tag_stream_normalizer() -> None:
    raw_chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="<thi", reasoning_content=None, tool_calls=None), finish_reason=None)], usage=None, timings=None),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="nk>plan ", reasoning_content=None, tool_calls=None), finish_reason=None)], usage=None, timings=None),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="step 1</th", reasoning_content=None, tool_calls=None), finish_reason=None)], usage=None, timings=None),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="ink>Final answer!", reasoning_content=None, tool_calls=None), finish_reason=None)], usage=None, timings=None),
    ]
    norm = _ThinkTagStreamNormalizer(iter(raw_chunks))
    text_out: list[str] = []
    reason_out: list[str] = []
    for ch in norm:
        d = ch.choices[0].delta
        if d.content:
            text_out.append(d.content)
        if d.reasoning_content:
            reason_out.append(d.reasoning_content)
    assert "".join(reason_out) == "plan step 1"
    assert "".join(text_out) == "Final answer!"


def test_anthropic_payload_and_live_sse_streaming_with_agent(tmp_path: Path) -> None:
    captured_requests: list[dict[str, Any]] = []
    call_count = {"n": 0}

    class _MockAnthropicHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_requests.append({
                "path": self.path,
                "api_key": self.headers.get("x-api-key"),
                "version": self.headers.get("anthropic-version"),
                "body": body,
            })
            call_count["n"] += 1
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    {"type": "message_start", "message": {"usage": {"input_tokens": 120, "cache_read_input_tokens": 80}}},
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Checking request..."}},
                    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hello from Claude!"}},
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 25}},
                ]
                for ev in events:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.flush()
            else:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                resp = {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "stop_reason": "end_turn",
                    "content": [
                        {"type": "thinking", "thinking": "Quick thought"},
                        {"type": "text", "text": "Non-stream reply"},
                    ],
                    "usage": {"input_tokens": 50, "cache_read_input_tokens": 20, "output_tokens": 10},
                }
                self.wfile.write(json.dumps(resp).encode("utf-8"))

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": "claude-sonnet-4-6"}]}).encode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv, port = _start_http_server(_MockAnthropicHandler)
    try:
        base_url = f"http://127.0.0.1:{port}"
        # Payload translation checks (tools + tool_result + extended thinking + prompt cache)
        payload = openai_to_anthropic_payload({
            "model": "claude-sonnet-4-6",
            "max_tokens": 8192,
            "messages": [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "Read file"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "tc_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}]},
                {"role": "tool", "tool_call_id": "tc_1", "content": "print(1)"},
            ],
            "tools": [{"type": "function", "function": {"name": "read_file", "description": "Read", "parameters": {"type": "object"}}}],
            "_thinking_effort": "high",
        })
        assert payload["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert payload["tools"][0]["input_schema"] == {"type": "object"}
        assert payload["tools"][0]["cache_control"] == {"type": "ephemeral"}
        assert payload["thinking"]["type"] == "enabled"
        assert "temperature" not in payload
        assert payload["messages"][-1]["role"] == "user"
        assert payload["messages"][-1]["content"][0]["type"] == "tool_result"

        # Live streaming through DarkwingAgent with HarmonizedAnthropicClient
        streamed_text: list[str] = []
        streamed_reason: list[str] = []
        agent = DarkwingAgent(
            home=tmp_path / "home",
            cwd=str(tmp_path),
            provider="anthropic",
            protocol="anthropic",
            model="claude-sonnet-4-6",
            base_url=base_url,
            api_key="sk-ant-test-123456",
            enable_sessions=False,
            enable_memory=False,
            on_token=streamed_text.append,
            on_reasoning=streamed_reason.append,
        )
        try:
            assert isinstance(agent._client, HarmonizedAnthropicClient)
            res = agent.run("Say hi")
            assert res["final_response"] == "Hello from Claude!"
            assert "".join(streamed_text) == "Hello from Claude!"
            assert "".join(streamed_reason) == "Checking request..."
            assert res["cached_tokens"] == 80
            assert res["prompt_tokens"] == 200  # 120 input + 80 cache_read
            assert captured_requests[0]["api_key"] == "sk-ant-test-123456"
            assert captured_requests[0]["version"] == "2023-06-01"
            assert captured_requests[0]["path"] == "/v1/messages"
        finally:
            agent.close()

        # Non-streaming test via test_provider_connection
        conn = check_provider_connection(
            provider="anthropic",
            base_url=base_url,
            api_key="sk-ant-test-123456",
            model="claude-sonnet-4-6",
        )
        assert conn["ok"] is True
        assert conn["model_found"] is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_local_discovery_ollama_lmstudio_llamacpp_and_gguf(tmp_path: Path) -> None:
    class _OllamaHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if self.path == "/api/tags":
                self.wfile.write(json.dumps({"models": [{"name": "qwen3:32b", "size": 20 * 1024**3}]}).encode())
            elif self.path == "/api/ps":
                self.wfile.write(json.dumps({"models": [{"name": "qwen3:32b"}]}).encode())
            else:
                self.wfile.write(b"{}")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "model_info": {"qwen3.context_length": 131072},
                "capabilities": ["completion", "tools", "vision"],
            }).encode())

        def log_message(self, format: str, *args: Any) -> None:
            pass

    class _LMStudioHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "data": [
                    {"id": "lmstudio-qwen-coder", "type": "vlm", "state": "loaded", "loaded_context_length": 65536},
                    {"id": "text-embedding-nomic", "type": "embeddings", "state": "not-loaded"},
                ]
            }).encode())

        def log_message(self, format: str, *args: Any) -> None:
            pass

    class _LlamaCppHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if self.path == "/v1/models":
                self.wfile.write(json.dumps({"data": [{"id": "local-llama-model"}]}).encode())
            elif self.path == "/props":
                self.wfile.write(json.dumps({"default_generation_settings": {"n_ctx": 98304}}).encode())
            else:
                self.wfile.write(b"{}")

        def log_message(self, format: str, *args: Any) -> None:
            pass

    s1, p1 = _start_http_server(_OllamaHandler)
    s2, p2 = _start_http_server(_LMStudioHandler)
    s3, p3 = _start_http_server(_LlamaCppHandler)
    try:
        found = discover_local_servers(
            timeout=1.0,
            probes=(
                ("ollama", "127.0.0.1", p1, False),
                ("lmstudio", "127.0.0.1", p2, False),
                ("llamacpp", "127.0.0.1", p3, True),
            ),
        )
        by_prov = {m.provider: m for m in found}
        assert set(by_prov.keys()) == {"ollama", "lmstudio", "llamacpp"}
        assert by_prov["ollama"].model == "qwen3:32b"
        assert by_prov["ollama"].loaded is True
        assert by_prov["ollama"].context_length == 131072
        assert by_prov["ollama"].supports_vision is True
        assert by_prov["lmstudio"].model == "lmstudio-qwen-coder"
        assert by_prov["lmstudio"].context_length == 65536
        assert by_prov["lmstudio"].supports_vision is True
        assert by_prov["llamacpp"].model == "local-llama-model"
        assert by_prov["llamacpp"].context_length == 98304
    finally:
        for s in (s1, s2, s3):
            s.shutdown()
            s.server_close()

    # Local GGUF discovery skips mmproj & secondary split shards, detects vision
    gguf_dir = tmp_path / "ggufs" / "qwen"
    gguf_dir.mkdir(parents=True)
    (gguf_dir / "MyModel-Q4_K_M-00001-of-00002.gguf").write_bytes(b"GGUF" + b"\x00" * 64)
    (gguf_dir / "MyModel-Q4_K_M-00002-of-00002.gguf").write_bytes(b"GGUF" + b"\x00" * 64)
    (gguf_dir / "mmproj-F16.gguf").write_bytes(b"GGUF" + b"\x00" * 32)
    ggufs = discover_local_ggufs(extra_dirs=[tmp_path / "ggufs"])
    assert len(ggufs) == 1
    assert ggufs[0].model == "MyModel-Q4_K_M-00001-of-00002"
    assert ggufs[0].supports_vision is True


def test_profiles_secret_hygiene_cli_and_web_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "dw_home"
    home.mkdir()
    monkeypatch.setenv("DARKWING_HOME", str(home))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    # Save credential + cloud profile, verify raw secret NEVER lands in config.yaml
    save_credential("profile:claude-work", "sk-ant-super-secret-9999", home=home)
    prof = ModelProfile(
        name="claude-work",
        provider="anthropic",
        protocol="anthropic",
        model="claude-sonnet-4-6",
        base_url="https://api.anthropic.com",
        api_key_env="ANTHROPIC_API_KEY",
        context_length=200000,
        max_output_tokens=16384,
    )
    save_profile(prof, set_active=True, home=home)
    raw_yaml = (home / "config.yaml").read_text(encoding="utf-8")
    assert "sk-ant-super-secret-9999" not in raw_yaml
    secret, src = resolve_api_key(provider="anthropic", profile_name="claude-work", home=home)
    assert secret == "sk-ant-super-secret-9999"
    assert src == "credentials:profile:claude-work"

    # load_config hydrates active profile automatically
    cfg = load_config(home)
    assert cfg["active_profile"] == "claude-work"
    assert cfg["model"]["name"] == "claude-sonnet-4-6"
    assert cfg["model"]["protocol"] == "anthropic"

    # Web API CRUD + live agent backend switch
    app = create_app(cwd=str(tmp_path), home=home)
    client = TestClient(app)
    r_prov = client.get("/api/providers")
    assert r_prov.status_code == 200
    pdata = r_prov.json()
    assert any(p["id"] == "anthropic" for p in pdata["providers"])
    assert any(p["id"] == "openai" for p in pdata["providers"])
    assert any(p["id"] == "ollama" for p in pdata["providers"])
    assert "sk-ant-super-secret-9999" not in r_prov.text

    # Save and activate an OpenAI profile via Web API
    r_save = client.post(
        "/api/profiles",
        json={
            "name": "gpt-daily",
            "provider": "openai",
            "model": "gpt-5.4",
            "api_key": "sk-openai-secret-1234",
            "activate": True,
        },
    )
    assert r_save.status_code == 200
    assert "sk-openai-secret-1234" not in r_save.text
    assert app.state.agent.settings.provider == "openai"
    assert app.state.agent.settings.model == "gpt-5.4"
    assert isinstance(app.state.agent._client, HarmonizedOpenAIClient)

    # Activate Claude profile via Web API and verify live switch to HarmonizedAnthropicClient
    r_act = client.post("/api/profiles/claude-work/activate")
    assert r_act.status_code == 200
    assert app.state.agent.settings.provider == "anthropic"
    assert isinstance(app.state.agent._client, HarmonizedAnthropicClient)

    # Delete profile
    r_del = client.delete("/api/profiles/gpt-daily")
    assert r_del.status_code == 200
    assert "gpt-daily" not in list_profiles(home=home)
    assert delete_profile("nonexistent", home=home) is False

    # CLI --profile flag binds agent cleanly
    seen: dict[str, Any] = {}

    class _FakeAgent:
        def __init__(self, **kw: Any) -> None:
            seen.update(kw)
            self.cwd = str(tmp_path)

        def run(self, prompt: str, image_paths: Any = None) -> dict[str, Any]:
            return {"final_response": "ok"}

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli_main, "DarkwingAgent", _FakeAgent)
    rc = cli_main.main(["--profile", "claude-work", "-q", "hello", "--cwd", str(tmp_path)])
    assert rc == 0
    assert seen["config"]["model"]["name"] == "claude-sonnet-4-6"
    assert seen["profile"] == "claude-work"

    # Setup wizard interactive flow (simulated answers choosing Ollama discovered model)
    fake_disc = [
        SimpleNamespace(
            provider="ollama",
            provider_label="Ollama (Local)",
            model="qwen3:32b",
            base_url="http://127.0.0.1:11434/v1",
            context_length=65536,
            max_output_tokens=8192,
            supports_vision=True,
            loaded=True,
        )
    ]
    answers = iter(["1", "my-ollama"])
    wiz_prof = run_setup_wizard(
        home=home,
        input_fn=lambda _p: next(answers),
        print_fn=lambda _m: None,
        discover_fn=lambda **_kw: fake_disc,
    )
    assert wiz_prof is not None
    assert wiz_prof.name == "my-ollama"
    assert wiz_prof.provider == "ollama"
    assert wiz_prof.model == "qwen3:32b"

    # quick_connect helper works with provider aliases
    qc = quick_connect("openrouter", model="anthropic/claude-sonnet-4.6", save=False, home=home)
    assert qc.provider == "openrouter"
    assert qc.base_url == "https://openrouter.ai/api/v1"
    cli_obj = build_harmonized_client(provider="openrouter", base_url=qc.base_url, model=qc.model)
    assert isinstance(cli_obj, HarmonizedOpenAIClient)


def test_codex_app_server_adapter_streaming_approvals_and_web_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise HarmonizedCodexAppServerClient end-to-end through DarkwingAgent and Web API."""
    rpc_log: list[tuple[str, dict[str, Any]]] = []
    server_replies: list[tuple[Any, dict[str, Any]]] = []

    class _FakeCodexClient:
        def __init__(self, **_kw: Any) -> None:
            self.alive = True
            self.closed = False
            self.notes: list[dict[str, Any]] = []
            self.sreqs: list[dict[str, Any]] = []
            self.thread_counter = 0

        def initialize(self, *, timeout: float = 15.0) -> dict[str, Any]:
            rpc_log.append(("initialize", {}))
            return {"serverInfo": {"name": "codex-app-server", "version": "0.174.0"}}

        def is_alive(self) -> bool:
            return self.alive and not self.closed

        def stderr_tail(self, n: int = 15) -> list[str]:
            return []

        def close(self) -> None:
            self.closed = True
            self.alive = False

        def request(self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
            p = dict(params or {})
            rpc_log.append((method, p))
            if method == "thread/start":
                self.thread_counter += 1
                return {"thread": {"id": f"th_{self.thread_counter}"}}
            if method == "turn/start":
                tid = p["threadId"]
                self.sreqs.extend([
                    {"id": 91, "method": "item/commandExecution/requestApproval", "params": {"command": "pytest"}},
                    {"id": 92, "method": "item/permissions/requestApproval", "params": {"reason": "escalate"}},
                    {"id": 93, "method": "item/fileChange/requestApproval", "params": {"path": "app.py"}},
                ])
                self.notes.extend([
                    {"method": "item/reasoning/summaryTextDelta", "params": {"threadId": tid, "delta": "Planning fix..."}},
                    {"method": "item/agentMessage/delta", "params": {"threadId": tid, "delta": "Done via "}},
                    {"method": "item/agentMessage/delta", "params": {"threadId": tid, "delta": "Codex!"}},
                    {"method": "thread/tokenUsage/updated", "params": {"threadId": tid, "tokenUsage": {"last": {"inputTokens": 300, "cachedInputTokens": 120, "outputTokens": 40}}}},
                    {"method": "turn/completed", "params": {"threadId": tid, "turn": {"id": "turn_1", "status": "completed"}}},
                ])
                return {"turn": {"id": "turn_1"}}
            return {}

        def take_server_request(self, timeout: float = 0.0) -> dict[str, Any] | None:
            return self.sreqs.pop(0) if self.sreqs else None

        def take_notification(self, timeout: float = 0.0) -> dict[str, Any] | None:
            return self.notes.pop(0) if self.notes else None

        def respond(self, rid: Any, result: dict[str, Any]) -> None:
            server_replies.append((rid, result))

        def respond_error(self, rid: Any, code: int, message: str) -> None:
            server_replies.append((rid, {"error": code, "message": message}))

    fake_cli_instances: list[_FakeCodexClient] = []

    def _factory(**kw: Any) -> _FakeCodexClient:
        inst = _FakeCodexClient(**kw)
        fake_cli_instances.append(inst)
        return inst

    codex_client = HarmonizedCodexAppServerClient(
        spec=get_provider_spec("codex"),
        model="gpt-5.4",
        cwd=str(tmp_path),
        client_factory=_factory,
    )
    assert codex_client.auto_approve is False
    streamed_tokens: list[str] = []
    streamed_reason: list[str] = []
    agent = DarkwingAgent(
        home=tmp_path / "codex_home",
        cwd=str(tmp_path),
        provider="codex",
        protocol="codex-app-server",
        model="gpt-5.4",
        base_url="codex://app-server",
        enable_sessions=False,
        enable_memory=False,
        on_token=streamed_tokens.append,
        on_reasoning=streamed_reason.append,
        client=codex_client,
    )
    try:
        agent.settings.thinking_effort = "high"
        res = agent.run("Fix the bug")
        assert res["final_response"] == "Done via Codex!"
        assert "".join(streamed_tokens) == "Done via Codex!"
        assert "".join(streamed_reason) == "Planning fix..."
        assert res["prompt_tokens"] == 300
        assert res["cached_tokens"] == 120
        assert res["completion_tokens"] == 40
        # Default fail-closed: commandExecution/fileChange declined; permissions returns empty grants per Codex schema
        assert (91, {"decision": "decline"}) in server_replies
        assert (92, {"permissions": {}}) in server_replies
        assert (93, {"decision": "decline"}) in server_replies
        turn_calls = [p for m, p in rpc_log if m == "turn/start"]
        assert turn_calls[0]["effort"] == "high"
        assert turn_calls[0]["model"] == "gpt-5.4"

        # With an explicit approval_callback, user approval controls command/fileChange while permissions stay declined
        seen_prompts: list[tuple[str, str]] = []

        def _user_confirm(action: str, reason: str) -> bool:
            seen_prompts.append((action, reason))
            return "pytest" in action

        codex_client.approval_callback = _user_confirm
        server_replies.clear()
        agent.reset_conversation()
        agent.on_token = None
        agent.on_reasoning = None
        res2 = agent.run("Second task")
        assert res2["final_response"] == "Done via Codex!"
        assert (91, {"decision": "accept"}) in server_replies
        assert (92, {"permissions": {}}) in server_replies
        assert (93, {"decision": "decline"}) in server_replies
        assert len(seen_prompts) == 2
        thread_starts = [p for m, p in rpc_log if m == "thread/start"]
        assert len(thread_starts) == 2
    finally:
        agent.close()
    assert fake_cli_instances[0].closed is True

    # Provider factory exposes approval_callback and defaults auto_approve=False
    built_default = build_harmonized_client(provider="codex", model="gpt-5.4", cwd=str(tmp_path))
    assert isinstance(built_default, HarmonizedCodexAppServerClient)
    assert built_default.auto_approve is False
    assert built_default.approval_callback is None

    def _cb(_a: str, _r: str) -> bool:
        return True

    built_cb = build_harmonized_client(
        provider="codex",
        model="gpt-5.4",
        cwd=str(tmp_path),
        approval_callback=_cb,
        codex_auto_approve=True,
    )
    assert built_cb.approval_callback is _cb
    assert built_cb.auto_approve is True

    # Web API can save & activate a Codex profile with zero API key
    home = tmp_path / "web_codex_home"
    home.mkdir()
    monkeypatch.setenv("DARKWING_HOME", str(home))
    app = create_app(cwd=str(tmp_path), home=home)
    wcli = TestClient(app)
    r = wcli.post(
        "/api/profiles",
        json={"name": "my-codex", "provider": "codex", "model": "gpt-5.4", "activate": True},
    )
    assert r.status_code == 200
    assert app.state.agent.settings.provider == "codex"
    assert app.state.agent.settings.protocol == "codex-app-server"
    assert isinstance(app.state.agent._client, HarmonizedCodexAppServerClient)
    assert app.state.agent._client.auto_approve is False
    app.state.agent.close()


def test_codex_resume_session_binds_workspace_and_history_same_process_and_restart(tmp_path: Path) -> None:
    """Release test: open A, resume B, edit a file -> ONLY B changes (same process AND after restart)."""
    home = tmp_path / "dw_home"
    proj_a = tmp_path / "project_a"
    proj_b = tmp_path / "project_b"
    proj_a.mkdir()
    proj_b.mkdir()
    (proj_a / "note.txt").write_text("A_ORIGINAL", encoding="utf-8")
    (proj_b / "note.txt").write_text("B_ORIGINAL", encoding="utf-8")

    thread_starts: list[dict[str, Any]] = []
    turn_starts: list[dict[str, Any]] = []

    class _WorkspaceRecordingCodex:
        def __init__(self, **_kw: Any) -> None:
            self.alive = True
            self.thread_cwds: dict[str, str] = {}
            self.notes: list[dict[str, Any]] = []
            self.seq = 0

        def initialize(self, *, timeout: float = 15.0) -> dict[str, Any]:
            return {"serverInfo": {"name": "mock-codex"}}

        def is_alive(self) -> bool:
            return self.alive

        def stderr_tail(self, n: int = 15) -> list[str]:
            return []

        def close(self) -> None:
            self.alive = False

        def request(self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
            p = dict(params or {})
            if method == "thread/start":
                self.seq += 1
                tid = f"th_{self.seq}"
                self.thread_cwds[tid] = str(p.get("cwd") or "")
                thread_starts.append({"thread_id": tid, **p})
                return {"thread": {"id": tid}}
            if method == "turn/start":
                tid = str(p["threadId"])
                turn_starts.append(p)
                cwd = Path(self.thread_cwds[tid])
                text = " ".join(str(x.get("text") or "") for x in (p.get("input") or []) if isinstance(x, dict))
                if "EDIT_NOTE:" in text:
                    tag = text.split("EDIT_NOTE:", 1)[1].strip().split()[0]
                    (cwd / "note.txt").write_text(f"EDITED:{tag}", encoding="utf-8")
                self.notes.extend([
                    {"method": "item/agentMessage/delta", "params": {"threadId": tid, "delta": f"ok:{cwd.name}"}},
                    {"method": "turn/completed", "params": {"threadId": tid, "turn": {"id": f"t_{self.seq}", "status": "completed"}}},
                ])
                return {"turn": {"id": f"t_{self.seq}"}}
            return {}

        def take_server_request(self, timeout: float = 0.0) -> None:
            return None

        def take_notification(self, timeout: float = 0.0) -> dict[str, Any] | None:
            return self.notes.pop(0) if self.notes else None

    def _make_agent(start_cwd: Path) -> DarkwingAgent:
        cli = HarmonizedCodexAppServerClient(
            spec=get_provider_spec("codex"),
            model="gpt-5.4",
            cwd=str(start_cwd),
            client_factory=_WorkspaceRecordingCodex,
        )
        return DarkwingAgent(
            home=home,
            cwd=str(start_cwd),
            provider="codex",
            protocol="codex-app-server",
            model="gpt-5.4",
            base_url="codex://app-server",
            enable_sessions=True,
            enable_memory=False,
            client=cli,
        )

    # 1) Create & persist a saved session in project B
    ag_b = _make_agent(proj_b)
    try:
        r_b = ag_b.run("Remember secret marker BETA_42 for project B")
        assert r_b["final_response"] == "ok:project_b"
        session_b_id = ag_b.settings.session_id
    finally:
        ag_b.close()

    # 2) Same-process test: open project A, run a turn in A, resume B, ask for file edit -> ONLY B changes!
    thread_starts.clear()
    turn_starts.clear()
    ag_a = _make_agent(proj_a)
    try:
        r_a = ag_a.run("Inspect project A")
        assert r_a["final_response"] == "ok:project_a"
        assert thread_starts[-1]["cwd"] == str(proj_a.resolve())
        tid_a = thread_starts[-1]["thread_id"]

        assert ag_a.load_session(session_b_id) is True
        r_resumed = ag_a.run("Continue and EDIT_NOTE:SAME_PROC")
        assert r_resumed["final_response"] == "ok:project_b"
        assert len(thread_starts) == 2
        assert thread_starts[-1]["thread_id"] != tid_a
        assert thread_starts[-1]["cwd"] == str(proj_b.resolve())
        assert "BETA_42" in str(thread_starts[-1].get("developerInstructions") or "")
        assert (proj_b / "note.txt").read_text(encoding="utf-8") == "EDITED:SAME_PROC"
        assert (proj_a / "note.txt").read_text(encoding="utf-8") == "A_ORIGINAL"
    finally:
        ag_a.close()

    # 3) After-restart test: fresh DarkwingAgent opened in project A, resume B, edit -> ONLY B changes!
    thread_starts.clear()
    turn_starts.clear()
    ag_restarted = _make_agent(proj_a)
    try:
        assert ag_restarted.load_session(session_b_id) is True
        r_after = ag_restarted.run("Continue and EDIT_NOTE:AFTER_RESTART")
        assert r_after["final_response"] == "ok:project_b"
        assert len(thread_starts) == 1
        assert thread_starts[0]["cwd"] == str(proj_b.resolve())
        assert "BETA_42" in str(thread_starts[0].get("developerInstructions") or "")
        assert (proj_b / "note.txt").read_text(encoding="utf-8") == "EDITED:AFTER_RESTART"
        assert (proj_a / "note.txt").read_text(encoding="utf-8") == "A_ORIGINAL"
    finally:
        ag_restarted.close()


def test_codex_unfinished_turns_never_report_stop(tmp_path: Path) -> None:
    """Interrupted turns, failed turns with no error payload, and expired deadlines must never return finish_reason='stop'."""
    interrupt_calls: list[dict[str, Any]] = []

    def _make_client(mode: str, *, timeout: float = 5.0) -> HarmonizedCodexAppServerClient:
        class _OutcomeCodex:
            def __init__(self, **_kw: Any) -> None:
                self.alive = True
                self.notes: list[dict[str, Any]] = []

            def initialize(self, *, timeout: float = 15.0) -> dict[str, Any]:
                return {}

            def is_alive(self) -> bool:
                return self.alive

            def stderr_tail(self, n: int = 15) -> list[str]:
                return []

            def close(self) -> None:
                self.alive = False

            def request(self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
                p = dict(params or {})
                if method == "thread/start":
                    return {"thread": {"id": "th_1"}}
                if method == "turn/interrupt":
                    interrupt_calls.append(p)
                    return {}
                if method == "turn/start":
                    if mode == "interrupted":
                        self.notes.extend([
                            {"method": "item/agentMessage/delta", "params": {"threadId": "th_1", "delta": "partial"}},
                            {"method": "turn/completed", "params": {"threadId": "th_1", "turn": {"id": "turn_1", "status": "interrupted"}}},
                        ])
                    elif mode == "failed_no_error":
                        self.notes.append(
                            {"method": "turn/completed", "params": {"threadId": "th_1", "turn": {"id": "turn_1", "status": "failed"}}}
                        )
                    elif mode == "timeout":
                        pass  # never emits turn/completed
                    return {"turn": {"id": "turn_1"}}
                return {}

            def take_server_request(self, timeout: float = 0.0) -> None:
                return None

            def take_notification(self, timeout: float = 0.0) -> dict[str, Any] | None:
                if self.notes:
                    return self.notes.pop(0)
                if timeout > 0:
                    import time as _t
                    _t.sleep(min(timeout, 0.03))
                return None

        return HarmonizedCodexAppServerClient(
            spec=get_provider_spec("codex"),
            model="gpt-5.4",
            cwd=str(tmp_path),
            timeout=timeout,
            client_factory=_OutcomeCodex,
        )

    # 1) Interrupted turn -> finish_reason == "interrupted" (not "stop"), and DarkwingAgent marks cancelled=True
    c_int = _make_client("interrupted")
    try:
        resp = c_int.chat.completions.create(model="gpt-5.4", messages=[{"role": "user", "content": "hi"}], stream=False)
        assert resp.choices[0].finish_reason == "interrupted"
        assert resp.choices[0].finish_reason != "stop"
    finally:
        c_int.close()

    ag_int = DarkwingAgent(
        home=tmp_path / "int_home",
        cwd=str(tmp_path),
        provider="codex",
        protocol="codex-app-server",
        model="gpt-5.4",
        base_url="codex://app-server",
        enable_sessions=False,
        enable_memory=False,
        client=_make_client("interrupted"),
    )
    try:
        r_int = ag_int.run("hi")
        assert r_int.get("cancelled") is True
    finally:
        ag_int.close()

    # 2) Failed turn with NO error payload -> raises CodexAppServerError (never finish_reason="stop")
    c_fail = _make_client("failed_no_error")
    try:
        with pytest.raises(CodexAppServerError, match="status=failed"):
            c_fail.chat.completions.create(model="gpt-5.4", messages=[{"role": "user", "content": "hi"}], stream=False)
    finally:
        c_fail.close()

    # 3) Expired stream deadline -> issues turn/interrupt and raises TimeoutError (never finish_reason="stop")
    interrupt_calls.clear()
    c_to = _make_client("timeout", timeout=0.08)
    try:
        with pytest.raises(TimeoutError, match="timed out"):
            c_to.chat.completions.create(model="gpt-5.4", messages=[{"role": "user", "content": "hi"}], stream=False)
        assert len(interrupt_calls) == 1
        assert interrupt_calls[0]["turnId"] == "turn_1"
    finally:
        c_to.close()


def test_codex_late_cancelled_turn_event_ignored_and_history_cap_enforced(tmp_path: Path) -> None:
    """Release gate: cancel turn 1 -> start turn 2 -> replay stale turn 1 interrupted event; plus 100k history cap."""
    interrupt_calls: list[dict[str, Any]] = []
    turn_seq = {"n": 0}

    class _StaleTurnCodex:
        def __init__(self, **_kw: Any) -> None:
            self.alive = True
            self.notes: list[dict[str, Any]] = []

        def initialize(self, *, timeout: float = 15.0) -> dict[str, Any]:
            return {}

        def is_alive(self) -> bool:
            return self.alive

        def stderr_tail(self, n: int = 15) -> list[str]:
            return []

        def close(self) -> None:
            self.alive = False

        def request(self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
            p = dict(params or {})
            if method == "thread/start":
                return {"thread": {"id": "th_1"}}
            if method == "turn/interrupt":
                interrupt_calls.append(p)
                return {}
            if method == "turn/start":
                turn_seq["n"] += 1
                tid = f"turn_{turn_seq['n']}"
                if tid == "turn_1":
                    self.notes.append(
                        {"method": "item/agentMessage/delta", "params": {"threadId": "th_1", "turnId": "turn_1", "delta": "part1"}}
                    )
                else:
                    # Late stale delta + interrupted completion from turn_1 arrive while turn_2 is active!
                    self.notes.extend([
                        {"method": "item/agentMessage/delta", "params": {"threadId": "th_1", "turnId": "turn_1", "delta": "STALE_T1"}},
                        {"method": "turn/completed", "params": {"threadId": "th_1", "turn": {"id": "turn_1", "status": "interrupted"}}},
                        {"method": "item/agentMessage/delta", "params": {"threadId": "th_1", "turnId": "turn_2", "delta": "FRESH_T2"}},
                        {"method": "turn/completed", "params": {"threadId": "th_1", "turn": {"id": "turn_2", "status": "completed"}}},
                    ])
                return {"turn": {"id": tid}}
            return {}

        def take_server_request(self, timeout: float = 0.0) -> None:
            return None

        def take_notification(self, timeout: float = 0.0) -> dict[str, Any] | None:
            return self.notes.pop(0) if self.notes else None

    cli = HarmonizedCodexAppServerClient(
        spec=get_provider_spec("codex"),
        model="gpt-5.4",
        cwd=str(tmp_path),
        client_factory=_StaleTurnCodex,
    )
    try:
        # Start turn 1 and cancel it immediately after first chunk
        s1 = cli.chat.completions.create(model="gpt-5.4", messages=[{"role": "user", "content": "first"}], stream=True)
        first_chunk = next(iter(s1))
        assert first_chunk.choices[0].delta.content == "part1"
        s1.close()
        assert len(interrupt_calls) == 1
        assert interrupt_calls[0]["turnId"] == "turn_1"

        # Immediately start turn 2 on the same thread; stale turn_1 interrupted completion must be ignored!
        r2 = cli.chat.completions.create(model="gpt-5.4", messages=[{"role": "user", "content": "second"}], stream=False)
        assert r2.choices[0].finish_reason == "stop"
        assert r2.choices[0].message.content == "FRESH_T2"
        assert "STALE_T1" not in r2.choices[0].message.content
    finally:
        cli.close()

    # Oversized 100,000-character single prior message strictly respects the 48,000-character cap
    huge_seed = _format_prior_history_seed(
        [{"role": "user", "content": "BEGIN_LOG " + ("Z" * 100_000) + " END_LOG"}],
        max_chars=48_000,
    )
    assert len(huge_seed) <= 48_000
    assert "...[truncated]..." in huge_seed
    assert "BEGIN_LOG" in huge_seed
    assert "END_LOG" in huge_seed

    # Tiny budget never overflows either
    tiny_seed = _format_prior_history_seed(
        [{"role": "user", "content": "A" * 500}],
        max_chars=60,
    )
    assert len(tiny_seed) <= 60


def test_codex_bridge_protocol_inheritance_sandbox_and_cumulative_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test for the 3 Codex bridge bugs:
    1) AgentSettings.from_config(provider='codex') never inherits stale protocol='openai'.
    2) thread/start sends writable sandbox ('workspace-write') + explicit approvalPolicy.
    3) Cumulative tokenUsage.total is reported per turn with multi-turn delta subtraction.
    """
    from darkwing.config import AgentSettings

    local_cfg = {
        "model": {
            "name": "qwen4",
            "provider": "strata",
            "protocol": "openai",
            "base_url": "http://127.0.0.1:8084/v1",
        }
    }

    # Bug 1: provider override resolves matching protocol & default_base_url automatically
    codex_settings = AgentSettings.from_config(local_cfg, provider="codex", model="gpt-6-luna")
    assert codex_settings.provider == "codex"
    assert codex_settings.protocol == "codex-app-server"
    assert codex_settings.base_url == "codex://app-server"

    anth_settings = AgentSettings.from_config(local_cfg, provider="anthropic", model="claude-sonnet-4-6")
    assert anth_settings.protocol == "anthropic"
    assert anth_settings.base_url == "https://api.anthropic.com"

    url_only = AgentSettings.from_config(local_cfg, base_url="codex://app-server")
    assert url_only.protocol == "codex-app-server"
    assert url_only.provider == "codex"

    # DarkwingAgent(provider="codex") builds HarmonizedCodexAppServerClient without needing explicit protocol
    agent = DarkwingAgent(
        home=tmp_path / "dw_home",
        cwd=str(tmp_path),
        config=local_cfg,
        provider="codex",
        model="gpt-6-luna",
        enable_sessions=False,
        enable_memory=False,
    )
    try:
        assert agent.settings.protocol == "codex-app-server"
        assert isinstance(agent._client, HarmonizedCodexAppServerClient)
    finally:
        agent.close()

    # Bugs 2 & 3: sandbox + approvalPolicy on thread/start, and cumulative multi-turn delta usage
    thread_starts: list[dict[str, Any]] = []

    class _CumulativeUsageCodex:
        def __init__(self, **_kw: Any) -> None:
            self.alive = True
            self.notes: list[dict[str, Any]] = []
            self.turn_num = 0
            self.thread_num = 0

        def initialize(self, *, timeout: float = 15.0) -> dict[str, Any]:
            return {}

        def is_alive(self) -> bool:
            return self.alive

        def stderr_tail(self, n: int = 15) -> list[str]:
            return []

        def close(self) -> None:
            self.alive = False

        def request(self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
            p = dict(params or {})
            if method == "thread/start":
                self.thread_num += 1
                self.turn_num = 0
                thread_starts.append(p)
                return {"thread": {"id": f"th_{self.thread_num}"}}
            if method == "turn/start":
                self.turn_num += 1
                tid = p["threadId"]
                turn_id = f"turn_{self.turn_num}"
                if self.turn_num == 1:
                    # 2 internal steps: total grows from 10K -> 175K while last is only 22K
                    self.notes.extend([
                        {
                            "method": "thread/tokenUsage/updated",
                            "params": {
                                "threadId": tid,
                                "turnId": turn_id,
                                "tokenUsage": {
                                    "total": {"inputTokens": 10000, "cachedInputTokens": 4000, "outputTokens": 200},
                                    "last": {"inputTokens": 10000, "cachedInputTokens": 4000, "outputTokens": 200},
                                },
                            },
                        },
                        {
                            "method": "thread/tokenUsage/updated",
                            "params": {
                                "threadId": tid,
                                "turnId": turn_id,
                                "tokenUsage": {
                                    "total": {"inputTokens": 175000, "cachedInputTokens": 150000, "outputTokens": 3500},
                                    "last": {"inputTokens": 22000, "cachedInputTokens": 20000, "outputTokens": 300},
                                },
                            },
                        },
                        {"method": "item/agentMessage/delta", "params": {"threadId": tid, "turnId": turn_id, "delta": "T1_OK"}},
                        {"method": "turn/completed", "params": {"threadId": tid, "turn": {"id": turn_id, "status": "completed"}}},
                    ])
                else:
                    # Turn 2 on SAME thread: cumulative thread total reaches 225K -> Turn 2 delta must be 50K!
                    self.notes.extend([
                        {
                            "method": "thread/tokenUsage/updated",
                            "params": {
                                "threadId": tid,
                                "turnId": turn_id,
                                "tokenUsage": {
                                    "total": {"inputTokens": 225000, "cachedInputTokens": 190000, "outputTokens": 4500},
                                    "last": {"inputTokens": 25000, "cachedInputTokens": 20000, "outputTokens": 500},
                                },
                            },
                        },
                        {"method": "item/agentMessage/delta", "params": {"threadId": tid, "turnId": turn_id, "delta": "T2_OK"}},
                        {"method": "turn/completed", "params": {"threadId": tid, "turn": {"id": turn_id, "status": "completed"}}},
                    ])
                return {"turn": {"id": turn_id}}
            return {}

        def take_server_request(self, timeout: float = 0.0) -> dict[str, Any] | None:
            return None

        def take_notification(self, timeout: float = 0.0) -> dict[str, Any] | None:
            return self.notes.pop(0) if self.notes else None

    # Default fail-closed client: workspace-write sandbox + on-request approvalPolicy
    cli_default = HarmonizedCodexAppServerClient(
        spec=get_provider_spec("codex"),
        model="gpt-6-luna",
        cwd=str(tmp_path),
        client_factory=_CumulativeUsageCodex,
    )
    try:
        r1 = cli_default.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": "one"}], stream=False)
        assert r1.usage.prompt_tokens == 175000
        assert r1.usage.prompt_tokens_details.cached_tokens == 150000
        assert r1.usage.completion_tokens == 3500
        assert thread_starts[-1]["sandbox"] == "workspace-write"
        assert thread_starts[-1]["approvalPolicy"] == "on-request"

        # Turn 2 on same thread subtracts Turn 1 baseline cleanly (no double-counting!)
        r2 = cli_default.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": "two"}], stream=False)
        assert r2.usage.prompt_tokens == 50000
        assert r2.usage.prompt_tokens_details.cached_tokens == 40000
        assert r2.usage.completion_tokens == 1000
    finally:
        cli_default.close()

    # Auto-approve client without approval_callback uses approvalPolicy="never"
    monkeypatch.setenv("DARKWING_CODEX_SANDBOX", "workspace-write")
    cli_auto = HarmonizedCodexAppServerClient(
        spec=get_provider_spec("codex"),
        model="gpt-6-luna",
        cwd=str(tmp_path),
        auto_approve=True,
        client_factory=_CumulativeUsageCodex,
    )
    try:
        cli_auto.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": "go"}], stream=False)
        assert thread_starts[-1]["sandbox"] == "workspace-write"
        assert thread_starts[-1]["approvalPolicy"] == "never"
    finally:
        cli_auto.close()


