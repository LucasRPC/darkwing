"""Provider Harmonization Adapters (OpenAI-compatible + Native Anthropic Messages API).

Every adapter exposes the exact ``client.chat.completions.create(**kwargs)`` surface
expected by ``DarkwingAgent``, ``compactor``, ``verifier``, ``forensic_audit``,
and ``skill_distiller`` — normalizing:
- Protocol wire format (OpenAI Chat Completions vs Anthropic Messages API)
- Sampling & reasoning kwargs (thinking effort, ``max_completion_tokens``, stripping unsupported fields)
- Streaming SSE deltas (text, reasoning/thinking, tool calls, usage & prompt-cache hits)
- Inline ``<think>...</think>`` splitting for servers that emit tags in ``content``
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any, Callable, Iterator

import httpx
from openai import BadRequestError, OpenAI

from darkwing.providers.catalog import (
    ProviderSpec,
    get_provider_spec,
    is_openai_reasoning_model,
)
from darkwing.providers.codex_app_server import HarmonizedCodexAppServerClient
from darkwing.providers.credentials import resolve_api_key

_LLAMACPP_ONLY_EXTRA_KEYS = frozenset({
    "chat_template_kwargs",
    "top_k",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "repeat_penalty",
    "min_p",
})

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _strip_inline_think_tags(text: str) -> tuple[str, str]:
    """Split ``<think>...</think>`` blocks out of a non-streaming content string."""
    if "<think>" not in text:
        return text, ""
    thoughts: list[str] = []

    def _collect(m: re.Match[str]) -> str:
        t = m.group(1).strip()
        if t:
            thoughts.append(t)
        return ""

    cleaned = _THINK_BLOCK_RE.sub(_collect, text).lstrip("\n")
    return cleaned, "\n\n".join(thoughts)


class _ThinkTagStreamNormalizer:
    """Wrap an OpenAI-style chunk stream so inline ``<think>...</think>`` tags route to ``delta.reasoning_content``."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._in_think = False
        self._buf = ""

    def close(self) -> None:
        close_fn = getattr(self._inner, "close", None)
        if callable(close_fn):
            close_fn()

    def __iter__(self) -> Iterator[Any]:
        for chunk in self._inner:
            choices = getattr(chunk, "choices", None)
            if not choices:
                yield chunk
                continue
            delta = choices[0].delta
            tok = getattr(delta, "content", None)
            existing_r = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            if not tok or existing_r:
                yield chunk
                continue

            self._buf += tok
            out_text: list[str] = []
            out_reason: list[str] = []

            while self._buf:
                if not self._in_think:
                    idx = self._buf.find("<think>")
                    if idx != -1:
                        if idx > 0:
                            out_text.append(self._buf[:idx])
                        self._buf = self._buf[idx + len("<think>") :]
                        self._in_think = True
                        continue
                    # Hold back potential partial "<think>" prefix at end of buffer
                    hold = 0
                    for k in range(1, min(len("<think>"), len(self._buf) + 1)):
                        if "<think>".startswith(self._buf[-k:]):
                            hold = k
                    if hold:
                        if len(self._buf) > hold:
                            out_text.append(self._buf[:-hold])
                            self._buf = self._buf[-hold:]
                        break
                    out_text.append(self._buf)
                    self._buf = ""
                else:
                    idx = self._buf.find("</think>")
                    if idx != -1:
                        if idx > 0:
                            out_reason.append(self._buf[:idx])
                        self._buf = self._buf[idx + len("</think>") :]
                        self._in_think = False
                        continue
                    hold = 0
                    for k in range(1, min(len("</think>"), len(self._buf) + 1)):
                        if "</think>".startswith(self._buf[-k:]):
                            hold = k
                    if hold:
                        if len(self._buf) > hold:
                            out_reason.append(self._buf[:-hold])
                            self._buf = self._buf[-hold:]
                        break
                    out_reason.append(self._buf)
                    self._buf = ""

            new_delta = SimpleNamespace(
                content="".join(out_text) or None,
                reasoning_content="".join(out_reason) or None,
                tool_calls=getattr(delta, "tool_calls", None),
            )
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=new_delta, finish_reason=getattr(choices[0], "finish_reason", None))],
                usage=getattr(chunk, "usage", None),
                timings=getattr(chunk, "timings", None),
            )

        if self._buf:
            if self._in_think:
                d = SimpleNamespace(content=None, reasoning_content=self._buf, tool_calls=None)
            else:
                d = SimpleNamespace(content=self._buf, reasoning_content=None, tool_calls=None)
            self._buf = ""
            yield SimpleNamespace(choices=[SimpleNamespace(delta=d, finish_reason=None)], usage=None, timings=None)


def harmonize_openai_kwargs(kwargs: dict[str, Any], spec: ProviderSpec) -> dict[str, Any]:
    """Normalize Chat Completions kwargs to match the target provider's exact capabilities."""
    out = dict(kwargs)
    model = str(out.get("model") or "")
    extra = dict(out.get("extra_body") or {}) if isinstance(out.get("extra_body"), dict) else {}

    # Extract thinking intent before stripping llama.cpp-specific extra_body fields
    ctk = extra.get("chat_template_kwargs") if isinstance(extra.get("chat_template_kwargs"), dict) else {}
    thinking_enabled = ctk.get("enable_thinking") if isinstance(ctk, dict) else None
    thinking_effort = str(out.pop("_thinking_effort", "") or "").strip().lower()

    if not spec.supports_chat_template_kwargs:
        extra.pop("chat_template_kwargs", None)
    if not spec.supports_top_k:
        extra.pop("top_k", None)
    if not spec.supports_dry:
        for k in ("dry_multiplier", "dry_base", "dry_allowed_length"):
            extra.pop(k, None)
    if spec.kind == "cloud":
        for k in list(extra.keys()):
            if k in _LLAMACPP_ONLY_EXTRA_KEYS:
                extra.pop(k, None)

    if extra:
        out["extra_body"] = extra
    else:
        out.pop("extra_body", None)

    if not spec.supports_presence_penalty:
        out.pop("presence_penalty", None)
    if not spec.supports_stream_options:
        out.pop("stream_options", None)

    # OpenAI o1/o3/o4/gpt-5 reasoning model harmonization
    if spec.id == "openai" and is_openai_reasoning_model(model):
        if "max_tokens" in out and "max_completion_tokens" not in out:
            out["max_completion_tokens"] = out.pop("max_tokens")
        out.pop("temperature", None)
        out.pop("top_p", None)
        out.pop("presence_penalty", None)
        if spec.supports_reasoning_effort and "reasoning_effort" not in out:
            if thinking_effort in ("low", "medium", "high"):
                out["reasoning_effort"] = thinking_effort
            elif thinking_effort == "xhigh":
                out["reasoning_effort"] = "high"
            elif thinking_effort == "off":
                out["reasoning_effort"] = "low"
            elif thinking_enabled is True:
                out["reasoning_effort"] = "medium"
            elif thinking_enabled is False:
                out["reasoning_effort"] = "low"

    # Gemini & Custom OpenAI-compat (Harbor / vLLM / SGLang / proxy) reasoning_effort support
    if spec.id in ("gemini", "custom-openai") and spec.supports_reasoning_effort and "reasoning_effort" not in out:
        if thinking_effort in ("low", "medium", "high"):
            out["reasoning_effort"] = thinking_effort
        elif thinking_effort == "xhigh":
            out["reasoning_effort"] = "max" if spec.id == "custom-openai" else "high"

    # Remove empty tools list on providers that reject `tools=[]`
    if not out.get("tools"):
        out.pop("tools", None)
        out.pop("tool_choice", None)

    return out


class _HarmonizedOpenAICompletions:
    def __init__(self, sdk_client: OpenAI, spec: ProviderSpec) -> None:
        self._sdk = sdk_client
        self._spec = spec

    def create(self, **kwargs: Any) -> Any:
        clean = harmonize_openai_kwargs(kwargs, self._spec)
        try:
            resp = self._sdk.chat.completions.create(**clean)
        except BadRequestError as exc:
            err_l = str(exc).lower()
            # Graceful retry if a strict OpenAI-compat server rejects `stream_options` or `reasoning_effort`
            if "stream_options" in clean and "stream_options" in err_l:
                clean.pop("stream_options", None)
                resp = self._sdk.chat.completions.create(**clean)
            elif "reasoning_effort" in clean and "reasoning_effort" in err_l:
                clean.pop("reasoning_effort", None)
                resp = self._sdk.chat.completions.create(**clean)
            else:
                raise

        if clean.get("stream"):
            return _ThinkTagStreamNormalizer(resp)

        # Normalize inline <think>...</think> blocks on non-streaming replies
        choices = getattr(resp, "choices", None) or []
        if choices:
            msg = choices[0].message
            existing_r = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
            content = getattr(msg, "content", None) or ""
            if not existing_r and "<think>" in content:
                cleaned_text, thought = _strip_inline_think_tags(content)
                if thought:
                    try:
                        msg.content = cleaned_text
                        setattr(msg, "reasoning_content", thought)
                    except Exception:
                        pass
        return resp


class HarmonizedOpenAIClient:
    """OpenAI-compatible client wrapped with provider capability harmonization."""

    def __init__(
        self,
        *,
        spec: ProviderSpec,
        base_url: str,
        api_key: str,
        timeout: float | tuple[float, ...] | httpx.Timeout = 180.0,
        extra_headers: dict[str, str] | None = None,
        openai_cls: Any = OpenAI,
    ) -> None:
        self.spec = spec
        self.base_url = base_url
        headers = dict(spec.default_headers)
        if extra_headers:
            headers.update(extra_headers)
        sdk_kw: dict[str, Any] = {
            "base_url": base_url,
            "api_key": api_key or "local-only",
            "timeout": timeout,
            "max_retries": 0,
        }
        if headers:
            sdk_kw["default_headers"] = headers
        self._sdk = openai_cls(**sdk_kw)
        self.chat = SimpleNamespace(completions=_HarmonizedOpenAICompletions(self._sdk, spec))

    def close(self) -> None:
        close = getattr(self._sdk, "close", None)
        if callable(close):
            close()


# ---------------------------------------------------------------------------
# Native Anthropic Messages API Adapter (zero extra dependencies; uses httpx)
# ---------------------------------------------------------------------------

def _openai_content_to_anthropic_blocks(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks: list[dict[str, Any]] = []
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text":
                txt = str(part.get("text") or "")
                if txt:
                    blocks.append({"type": "text", "text": txt})
            elif ptype == "image_url":
                img = part.get("image_url") or {}
                url = str(img.get("url") or "") if isinstance(img, dict) else str(img)
                if url.startswith("data:") and ";base64," in url:
                    header, b64 = url.split(";base64,", 1)
                    media_type = header[5:] or "image/png"
                    blocks.append({
                        "type": "image",
                        "source": {"type": "base64", "media_type": media_type, "data": b64},
                    })
                elif url.startswith(("http://", "https://")):
                    blocks.append({
                        "type": "image",
                        "source": {"type": "url", "url": url},
                    })
    return blocks


def openai_to_anthropic_payload(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Translate OpenAI Chat Completions kwargs into a native Anthropic Messages API payload."""
    messages = kwargs.get("messages") or []
    system_parts: list[str] = []
    anth_msgs: list[dict[str, Any]] = []

    def _append_msg(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if anth_msgs and anth_msgs[-1]["role"] == role:
            anth_msgs[-1]["content"].extend(blocks)
        else:
            anth_msgs.append({"role": role, "content": list(blocks)})

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "")
        if role == "system":
            c = msg.get("content")
            if isinstance(c, str) and c.strip():
                system_parts.append(c)
            elif isinstance(c, list):
                for p in c:
                    if isinstance(p, dict) and p.get("text"):
                        system_parts.append(str(p["text"]))
        elif role == "user":
            blocks = _openai_content_to_anthropic_blocks(msg.get("content"))
            if not blocks:
                blocks = [{"type": "text", "text": "(empty)"}]
            _append_msg("user", blocks)
        elif role == "assistant":
            blocks = _openai_content_to_anthropic_blocks(msg.get("content"))
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except ValueError:
                    parsed = {"_raw": str(raw_args)}
                if not isinstance(parsed, dict):
                    parsed = {"value": parsed}
                blocks.append({
                    "type": "tool_use",
                    "id": str(tc.get("id") or f"toolu_{len(blocks)}"),
                    "name": str(fn.get("name") or ""),
                    "input": parsed,
                })
            if blocks:
                _append_msg("assistant", blocks)
        elif role == "tool":
            tool_id = str(msg.get("tool_call_id") or "")
            raw_content = msg.get("content")
            content_str = raw_content if isinstance(raw_content, str) else json.dumps(raw_content, ensure_ascii=False)
            _append_msg(
                "user",
                [{
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": content_str or "(empty)",
                }],
            )

    if not anth_msgs:
        anth_msgs.append({"role": "user", "content": [{"type": "text", "text": "Hello"}]})

    max_tokens = int(kwargs.get("max_tokens") or 8192)
    payload: dict[str, Any] = {
        "model": str(kwargs.get("model") or "claude-sonnet-4-6"),
        "max_tokens": max_tokens,
        "messages": anth_msgs,
    }

    if system_parts:
        payload["system"] = [{
            "type": "text",
            "text": "\n\n".join(system_parts),
            "cache_control": {"type": "ephemeral"},
        }]

    raw_tools = kwargs.get("tools") or []
    anth_tools: list[dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") or t
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        anth_tools.append({
            "name": name,
            "description": str(fn.get("description") or ""),
            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
        })
    if anth_tools:
        anth_tools[-1]["cache_control"] = {"type": "ephemeral"}
        payload["tools"] = anth_tools

    # Extended thinking translation
    extra = kwargs.get("extra_body") if isinstance(kwargs.get("extra_body"), dict) else {}
    ctk = extra.get("chat_template_kwargs") if isinstance(extra.get("chat_template_kwargs"), dict) else {}
    effort = str(kwargs.get("_thinking_effort") or "").strip().lower()
    want_thinking = bool(ctk.get("enable_thinking")) or effort in ("low", "high", "xhigh")
    if want_thinking and max_tokens >= 2048:
        budget_map = {"low": 2048, "high": 6144, "xhigh": 12288}
        budget = budget_map.get(effort, 4096)
        budget = min(budget, max(1024, max_tokens - 1024))
        payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
        # Anthropic requires temperature=1 (or omitted) when extended thinking is enabled
    else:
        if kwargs.get("temperature") is not None:
            payload["temperature"] = float(kwargs["temperature"])

    if kwargs.get("stream"):
        payload["stream"] = True

    return payload


def _anthropic_usage_to_openai(usage: dict[str, Any] | None) -> SimpleNamespace:
    u = usage or {}
    inp = int(u.get("input_tokens") or 0)
    cache_read = int(u.get("cache_read_input_tokens") or 0)
    cache_create = int(u.get("cache_creation_input_tokens") or 0)
    out = int(u.get("output_tokens") or 0)
    total_prompt = inp + cache_read + cache_create
    return SimpleNamespace(
        prompt_tokens=total_prompt,
        completion_tokens=out,
        total_tokens=total_prompt + out,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cache_read),
    )


def _anthropic_response_to_openai(data: dict[str, Any]) -> SimpleNamespace:
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[SimpleNamespace] = []

    for block in data.get("content") or []:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text_parts.append(str(block.get("text") or ""))
        elif btype == "thinking":
            thinking_parts.append(str(block.get("thinking") or ""))
        elif btype == "tool_use":
            tool_calls.append(
                SimpleNamespace(
                    id=str(block.get("id") or f"toolu_{len(tool_calls)}"),
                    type="function",
                    function=SimpleNamespace(
                        name=str(block.get("name") or ""),
                        arguments=json.dumps(block.get("input") or {}, ensure_ascii=False),
                    ),
                )
            )

    msg = SimpleNamespace(
        role="assistant",
        content="".join(text_parts),
        reasoning_content="\n\n".join(thinking_parts) if thinking_parts else None,
        tool_calls=tool_calls or None,
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason=data.get("stop_reason"))],
        usage=_anthropic_usage_to_openai(data.get("usage")),
        timings=None,
    )


class _AnthropicSSEStream:
    """Iterate Anthropic Messages API SSE events as OpenAI-compatible delta chunks."""

    def __init__(self, client: httpx.Client, url: str, headers: dict[str, str], payload: dict[str, Any]) -> None:
        self._client = client
        self._cm = client.stream("POST", url, headers=headers, json=payload)
        self._resp = self._cm.__enter__()
        self._closed = False
        if self._resp.status_code >= 400:
            try:
                body = self._resp.read().decode("utf-8", errors="replace")[:500]
            finally:
                self.close()
            raise RuntimeError(f"Anthropic API error HTTP {self._resp.status_code}: {body}")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._cm.__exit__(None, None, None)
            except Exception:
                pass

    def __iter__(self) -> Iterator[Any]:
        tool_index_by_block: dict[int, int] = {}
        next_tool_idx = 0
        prompt_usage: dict[str, int] = {
            "input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "output_tokens": 0,
        }
        try:
            for line in self._resp.iter_lines():
                if self._closed:
                    break
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    ev = json.loads(raw)
                except ValueError:
                    continue
                etype = ev.get("type")
                if etype == "message_start":
                    u = (ev.get("message") or {}).get("usage") or {}
                    for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens"):
                        if u.get(k) is not None:
                            prompt_usage[k] = int(u[k])
                elif etype == "content_block_start":
                    idx = int(ev.get("index") or 0)
                    cb = ev.get("content_block") or {}
                    if cb.get("type") == "tool_use":
                        tidx = next_tool_idx
                        next_tool_idx += 1
                        tool_index_by_block[idx] = tidx
                        tc_delta = SimpleNamespace(
                            index=tidx,
                            id=str(cb.get("id") or f"toolu_{tidx}"),
                            function=SimpleNamespace(name=str(cb.get("name") or ""), arguments=""),
                        )
                        yield SimpleNamespace(
                            choices=[SimpleNamespace(delta=SimpleNamespace(content=None, reasoning_content=None, tool_calls=[tc_delta]))],
                            usage=None,
                            timings=None,
                        )
                elif etype == "content_block_delta":
                    idx = int(ev.get("index") or 0)
                    delta = ev.get("delta") or {}
                    dtype = delta.get("type")
                    if dtype == "text_delta":
                        txt = str(delta.get("text") or "")
                        if txt:
                            yield SimpleNamespace(
                                choices=[SimpleNamespace(delta=SimpleNamespace(content=txt, reasoning_content=None, tool_calls=None))],
                                usage=None,
                                timings=None,
                            )
                    elif dtype == "thinking_delta":
                        th = str(delta.get("thinking") or "")
                        if th:
                            yield SimpleNamespace(
                                choices=[SimpleNamespace(delta=SimpleNamespace(content=None, reasoning_content=th, tool_calls=None))],
                                usage=None,
                                timings=None,
                            )
                    elif dtype == "input_json_delta":
                        pj = str(delta.get("partial_json") or "")
                        tidx = tool_index_by_block.get(idx, 0)
                        if pj:
                            tc_delta = SimpleNamespace(
                                index=tidx,
                                id=None,
                                function=SimpleNamespace(name="", arguments=pj),
                            )
                            yield SimpleNamespace(
                                choices=[SimpleNamespace(delta=SimpleNamespace(content=None, reasoning_content=None, tool_calls=[tc_delta]))],
                                usage=None,
                                timings=None,
                            )
                elif etype == "message_delta":
                    u = ev.get("usage") or {}
                    if u.get("output_tokens") is not None:
                        prompt_usage["output_tokens"] = int(u["output_tokens"])
                    yield SimpleNamespace(
                        choices=[],
                        usage=_anthropic_usage_to_openai(prompt_usage),
                        timings=None,
                    )
                elif etype == "error":
                    err = ev.get("error") or {}
                    raise RuntimeError(f"Anthropic stream error: {err.get('message') or ev}")
        finally:
            self.close()


class _HarmonizedAnthropicCompletions:
    def __init__(self, http_client: httpx.Client, messages_url: str, headers: dict[str, str]) -> None:
        self._http = http_client
        self._url = messages_url
        self._headers = headers

    def create(self, **kwargs: Any) -> Any:
        payload = openai_to_anthropic_payload(kwargs)
        if payload.get("stream"):
            return _AnthropicSSEStream(self._http, self._url, self._headers, payload)
        resp = self._http.post(self._url, headers=self._headers, json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"Anthropic API error HTTP {resp.status_code}: {resp.text[:500]}")
        return _anthropic_response_to_openai(resp.json())


class HarmonizedAnthropicClient:
    """Native Anthropic Messages API client exposing the OpenAI Chat Completions interface."""

    def __init__(
        self,
        *,
        spec: ProviderSpec,
        base_url: str,
        api_key: str,
        timeout: float | tuple[float, ...] | httpx.Timeout = 180.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.spec = spec
        clean_base = (base_url or spec.default_base_url or "https://api.anthropic.com").rstrip("/")
        if clean_base.endswith("/v1/messages"):
            messages_url = clean_base
        elif clean_base.endswith("/v1"):
            messages_url = f"{clean_base}/messages"
        else:
            messages_url = f"{clean_base}/v1/messages"
        self.base_url = clean_base
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        if extra_headers:
            headers.update(extra_headers)
        self._http = httpx.Client(timeout=timeout)
        self.chat = SimpleNamespace(completions=_HarmonizedAnthropicCompletions(self._http, messages_url, headers))

    def close(self) -> None:
        self._http.close()


def build_harmonized_client(
    *,
    provider: str = "",
    base_url: str = "",
    api_key: str = "",
    api_key_env: str = "",
    profile_name: str = "",
    model: str = "",
    protocol: str = "",
    cwd: str | None = None,
    approval_callback: Callable[[str, str], bool] | None = None,
    codex_auto_approve: bool | None = None,
    timeout: float = 180.0,
    extra_headers: dict[str, str] | None = None,
    openai_cls: Any = OpenAI,
) -> HarmonizedOpenAIClient | HarmonizedAnthropicClient | HarmonizedCodexAppServerClient:
    """Construct the harmonized client for any local, cloud, or subscription CLI provider."""
    spec = get_provider_spec(provider, base_url=base_url, model=model)
    effective_url = (base_url or spec.default_base_url).strip()
    effective_proto = (protocol or spec.protocol or "openai").strip().lower()
    if effective_proto == "codex-app-server":
        if isinstance(timeout, httpx.Timeout):
            numeric_timeout = float(timeout.read or 90.0)
        elif isinstance(timeout, tuple):
            numeric_timeout = float(timeout[1] if len(timeout) > 1 else timeout[0])
        else:
            numeric_timeout = float(timeout)
        return HarmonizedCodexAppServerClient(
            spec=spec,
            model=model or (spec.suggested_models[0] if spec.suggested_models else "gpt-5.4"),
            cwd=cwd,
            auto_approve=codex_auto_approve,
            approval_callback=approval_callback,
            timeout=max(numeric_timeout, 300.0),
        )
    secret, _ = resolve_api_key(
        provider=spec.id,
        api_key=api_key,
        api_key_env=api_key_env,
        profile_name=profile_name,
        base_url=effective_url,
        model=model,
    )
    if effective_proto == "anthropic":
        return HarmonizedAnthropicClient(
            spec=spec,
            base_url=effective_url,
            api_key=secret,
            timeout=timeout,
            extra_headers=extra_headers,
        )
    return HarmonizedOpenAIClient(
        spec=spec,
        base_url=effective_url,
        api_key=secret or "local-only",
        timeout=timeout,
        extra_headers=extra_headers,
        openai_cls=openai_cls,
    )
