"""Declarative catalog of local and cloud LLM providers for Darkwing-Open.

Each ``ProviderSpec`` declares transport protocol, default base URL, env-var
credentials, discovery hints, and capability flags so the harmonization layer
never sends unsupported kwargs to a server.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    label: str
    kind: str  # "local" | "cloud" | "custom"
    protocol: str  # "openai" | "anthropic"
    default_base_url: str = ""
    env_vars: tuple[str, ...] = ()
    default_context_length: int = 131072
    default_max_output_tokens: int = 16384
    supports_vision: bool = True
    supports_chat_template_kwargs: bool = False
    supports_top_k: bool = False
    supports_dry: bool = False
    supports_presence_penalty: bool = True
    supports_stream_options: bool = True
    supports_reasoning_effort: bool = False
    default_headers: dict[str, str] = field(default_factory=dict)
    suggested_models: tuple[str, ...] = ()
    note: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "protocol": self.protocol,
            "default_base_url": self.default_base_url,
            "env_vars": list(self.env_vars),
            "default_context_length": self.default_context_length,
            "default_max_output_tokens": self.default_max_output_tokens,
            "supports_vision": self.supports_vision,
            "suggested_models": list(self.suggested_models),
            "note": self.note,
        }


PROVIDER_CATALOG: dict[str, ProviderSpec] = {
    # --- Local Inference Servers ---
    "ollama": ProviderSpec(
        id="ollama",
        label="Ollama (Local)",
        kind="local",
        protocol="openai",
        default_base_url="http://127.0.0.1:11434/v1",
        default_context_length=65536,
        default_max_output_tokens=8192,
        supports_vision=True,
        supports_presence_penalty=True,
        supports_stream_options=True,
        note="Auto-discovers installed & loaded models on 127.0.0.1:11434.",
    ),
    "lmstudio": ProviderSpec(
        id="lmstudio",
        label="LM Studio (Local)",
        kind="local",
        protocol="openai",
        default_base_url="http://127.0.0.1:1234/v1",
        default_context_length=65536,
        default_max_output_tokens=12288,
        supports_vision=True,
        supports_presence_penalty=True,
        supports_stream_options=True,
        note="Auto-discovers loaded models on 127.0.0.1:1234.",
    ),
    "llamacpp": ProviderSpec(
        id="llamacpp",
        label="llama.cpp / llamAmpere (Local)",
        kind="local",
        protocol="openai",
        default_base_url="http://127.0.0.1:8080/v1",
        default_context_length=131072,
        default_max_output_tokens=16384,
        supports_vision=True,
        supports_chat_template_kwargs=True,
        supports_top_k=True,
        supports_dry=True,
        supports_presence_penalty=True,
        supports_stream_options=True,
        note="Native llama-server with /props context detection and exact /tokenize admission.",
    ),
    "strata": ProviderSpec(
        id="strata",
        label="Strata (Local)",
        kind="local",
        protocol="openai",
        default_base_url="http://127.0.0.1:8084/v1",
        default_context_length=262144,
        default_max_output_tokens=32768,
        supports_vision=True,
        supports_chat_template_kwargs=True,
        supports_top_k=True,
        supports_dry=False,
        supports_presence_penalty=True,
        supports_stream_options=True,
        note="High-speed local Strata runtime (MTP + long int8 KV cache).",
    ),
    "vllm": ProviderSpec(
        id="vllm",
        label="vLLM / SGLang (Local)",
        kind="local",
        protocol="openai",
        default_base_url="http://127.0.0.1:8000/v1",
        default_context_length=131072,
        default_max_output_tokens=16384,
        supports_vision=True,
        supports_chat_template_kwargs=True,
        supports_top_k=True,
        supports_presence_penalty=True,
        supports_stream_options=True,
        note="OpenAI-compatible vLLM or SGLang server on 127.0.0.1:8000.",
    ),
    "koboldcpp": ProviderSpec(
        id="koboldcpp",
        label="KoboldCpp (Local)",
        kind="local",
        protocol="openai",
        default_base_url="http://127.0.0.1:5001/v1",
        default_context_length=32768,
        default_max_output_tokens=4096,
        supports_vision=True,
        supports_presence_penalty=False,
        supports_stream_options=False,
        note="Local KoboldCpp OpenAI-compatible server on 127.0.0.1:5001.",
    ),
    "tabbyapi": ProviderSpec(
        id="tabbyapi",
        label="TabbyAPI / ExLlama (Local)",
        kind="local",
        protocol="openai",
        default_base_url="http://127.0.0.1:5000/v1",
        default_context_length=65536,
        default_max_output_tokens=8192,
        supports_vision=False,
        supports_presence_penalty=True,
        supports_stream_options=True,
        note="Local TabbyAPI server on 127.0.0.1:5000.",
    ),
    "mlx": ProviderSpec(
        id="mlx",
        label="MLX LM Server (Local)",
        kind="local",
        protocol="openai",
        default_base_url="http://127.0.0.1:8081/v1",
        default_context_length=65536,
        default_max_output_tokens=8192,
        supports_vision=False,
        supports_presence_penalty=False,
        supports_stream_options=True,
        note="Local Apple Silicon mlx_lm.server OpenAI-compatible endpoint.",
    ),
    "jan": ProviderSpec(
        id="jan",
        label="Jan (Local)",
        kind="local",
        protocol="openai",
        default_base_url="http://127.0.0.1:1337/v1",
        default_context_length=65536,
        default_max_output_tokens=8192,
        supports_vision=True,
        supports_presence_penalty=True,
        supports_stream_options=True,
        note="Local Jan server on 127.0.0.1:1337.",
    ),
    # --- Subscription Bridges (Official CLI App-Server, No API Key) ---
    "codex": ProviderSpec(
        id="codex",
        label="OpenAI Codex App-Server (ChatGPT Sub)",
        kind="subscription",
        protocol="codex-app-server",
        default_base_url="codex://app-server",
        default_context_length=256000,
        default_max_output_tokens=32768,
        supports_vision=True,
        supports_presence_penalty=False,
        supports_stream_options=False,
        suggested_models=(
            "gpt-5.4",
            "gpt-5.3-codex",
            "gpt-5.4-mini",
            "o3",
        ),
        note="Uses your ChatGPT Plus/Pro subscription via OpenAI's official 'codex app-server' (no API key needed; install @openai/codex and run 'codex login' once).",
    ),
    # --- Cloud Providers (API Key) ---
    "anthropic": ProviderSpec(
        id="anthropic",
        label="Anthropic Claude",
        kind="cloud",
        protocol="anthropic",
        default_base_url="https://api.anthropic.com",
        env_vars=("ANTHROPIC_API_KEY",),
        default_context_length=200000,
        default_max_output_tokens=16384,
        supports_vision=True,
        supports_presence_penalty=False,
        supports_stream_options=False,
        suggested_models=(
            "claude-sonnet-4-6",
            "claude-opus-4-6",
            "claude-haiku-4-5",
        ),
        note="Native Anthropic Messages API with prompt caching, extended thinking, and tool streaming.",
    ),
    "openai": ProviderSpec(
        id="openai",
        label="OpenAI GPT",
        kind="cloud",
        protocol="openai",
        default_base_url="https://api.openai.com/v1",
        env_vars=("OPENAI_API_KEY",),
        default_context_length=200000,
        default_max_output_tokens=16384,
        supports_vision=True,
        supports_presence_penalty=True,
        supports_stream_options=True,
        supports_reasoning_effort=True,
        suggested_models=(
            "gpt-5.4",
            "gpt-5.4-mini",
            "gpt-4.1",
            "o3",
            "o4-mini",
        ),
        note="Official OpenAI API (GPT-4.1 / GPT-5 / o-series reasoning effort auto-harmonized).",
    ),
    "openrouter": ProviderSpec(
        id="openrouter",
        label="OpenRouter (Multi-Model)",
        kind="cloud",
        protocol="openai",
        default_base_url="https://openrouter.ai/api/v1",
        env_vars=("OPENROUTER_API_KEY",),
        default_context_length=200000,
        default_max_output_tokens=16384,
        supports_vision=True,
        supports_presence_penalty=True,
        supports_stream_options=True,
        default_headers={
            "HTTP-Referer": "https://github.com/LucasRPC/darkwing",
            "X-Title": "Darkwing",
        },
        suggested_models=(
            "anthropic/claude-sonnet-4.6",
            "openai/gpt-5.4",
            "google/gemini-2.5-pro",
            "deepseek/deepseek-r1",
            "qwen/qwen3-coder",
        ),
        note="One key for Claude, GPT, Gemini, DeepSeek, Qwen, and hundreds of hosted models.",
    ),
    "deepseek": ProviderSpec(
        id="deepseek",
        label="DeepSeek API",
        kind="cloud",
        protocol="openai",
        default_base_url="https://api.deepseek.com/v1",
        env_vars=("DEEPSEEK_API_KEY",),
        default_context_length=128000,
        default_max_output_tokens=8192,
        supports_vision=False,
        supports_presence_penalty=True,
        supports_stream_options=True,
        suggested_models=("deepseek-chat", "deepseek-reasoner"),
        note="DeepSeek official API with reasoning_content streaming.",
    ),
    "groq": ProviderSpec(
        id="groq",
        label="Groq Cloud",
        kind="cloud",
        protocol="openai",
        default_base_url="https://api.groq.com/openai/v1",
        env_vars=("GROQ_API_KEY",),
        default_context_length=131072,
        default_max_output_tokens=8192,
        supports_vision=True,
        supports_presence_penalty=False,
        supports_stream_options=True,
        suggested_models=(
            "llama-3.3-70b-versatile",
            "qwen/qwen3-32b",
            "moonshotai/kimi-k2-instruct",
        ),
        note="Ultra-fast Groq inference via OpenAI-compatible API.",
    ),
    "xai": ProviderSpec(
        id="xai",
        label="xAI Grok",
        kind="cloud",
        protocol="openai",
        default_base_url="https://api.x.ai/v1",
        env_vars=("XAI_API_KEY",),
        default_context_length=131072,
        default_max_output_tokens=16384,
        supports_vision=True,
        supports_presence_penalty=False,
        supports_stream_options=True,
        suggested_models=("grok-4", "grok-code-fast-1", "grok-3"),
        note="xAI Grok API.",
    ),
    "gemini": ProviderSpec(
        id="gemini",
        label="Google Gemini (API Key)",
        kind="cloud",
        protocol="openai",
        default_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        default_context_length=1000000,
        default_max_output_tokens=16384,
        supports_vision=True,
        supports_presence_penalty=False,
        supports_stream_options=True,
        supports_reasoning_effort=True,
        suggested_models=("gemini-2.5-pro", "gemini-2.5-flash"),
        note="Requires AI Studio GEMINI_API_KEY (consumer Gemini subscription OAuth is not open to external harnesses).",
    ),
    # --- Custom Endpoints ---
    "custom-openai": ProviderSpec(
        id="custom-openai",
        label="Custom OpenAI-Compatible",
        kind="custom",
        protocol="openai",
        default_base_url="http://127.0.0.1:8080/v1",
        default_context_length=131072,
        default_max_output_tokens=16384,
        supports_vision=True,
        supports_presence_penalty=True,
        supports_stream_options=True,
        supports_reasoning_effort=True,
        note="Connect to any local, LAN, Harbor metering proxy, or hosted OpenAI-compatible /v1 endpoint.",
    ),
    "custom-anthropic": ProviderSpec(
        id="custom-anthropic",
        label="Custom Anthropic-Compatible",
        kind="custom",
        protocol="anthropic",
        default_base_url="https://api.anthropic.com",
        default_context_length=200000,
        default_max_output_tokens=16384,
        supports_vision=True,
        supports_presence_penalty=False,
        supports_stream_options=False,
        note="Connect to any Anthropic Messages API proxy or gateway.",
    ),
}

PROVIDER_ALIASES: dict[str, str] = {
    "codex": "codex",
    "codex-app-server": "codex",
    "codex-sub": "codex",
    "chatgpt-sub": "codex",
    "claude": "anthropic",
    "anthropic": "anthropic",
    "gpt": "openai",
    "chatgpt": "openai",
    "openai": "openai",
    "openrouter": "openrouter",
    "or": "openrouter",
    "deepseek": "deepseek",
    "groq": "groq",
    "xai": "xai",
    "grok": "xai",
    "gemini": "gemini",
    "google": "gemini",
    "ollama": "ollama",
    "lmstudio": "lmstudio",
    "lm-studio": "lmstudio",
    "lms": "lmstudio",
    "llamacpp": "llamacpp",
    "llama.cpp": "llamacpp",
    "llama-cpp": "llamacpp",
    "llama-server": "llamacpp",
    "qwen-local": "llamacpp",
    "strata": "strata",
    "strata-qwen4": "strata",
    "vllm": "vllm",
    "sglang": "vllm",
    "kobold": "koboldcpp",
    "koboldcpp": "koboldcpp",
    "tabby": "tabbyapi",
    "tabbyapi": "tabbyapi",
    "mlx": "mlx",
    "jan": "jan",
    "custom": "custom-openai",
    "custom-openai": "custom-openai",
    "openai-compat": "custom-openai",
    "custom-anthropic": "custom-anthropic",
}


def resolve_provider_id(name: str | None) -> str | None:
    if not name:
        return None
    key = name.strip().lower()
    if key in PROVIDER_CATALOG:
        return key
    return PROVIDER_ALIASES.get(key)


def get_provider_spec(name: str | None, *, base_url: str = "", model: str = "") -> ProviderSpec:
    pid = resolve_provider_id(name)
    if pid is not None:
        return PROVIDER_CATALOG[pid]
    inferred = infer_provider(base_url=base_url, model=model)
    return PROVIDER_CATALOG[inferred]


def infer_provider(*, base_url: str = "", model: str = "", provider: str = "") -> str:
    """Infer the best matching provider spec ID from explicit hint, URL, or model name."""
    pid = resolve_provider_id(provider)
    if pid is not None:
        return pid

    url_l = (base_url or "").strip().lower()
    model_l = (model or "").strip().lower()
    if url_l.startswith("codex://"):
        return "codex"
    parsed = urlsplit(url_l) if url_l else None
    host = (parsed.hostname or "") if parsed else ""
    port = parsed.port if parsed else None

    if "api.anthropic.com" in host or model_l.startswith("claude-"):
        if "openrouter.ai" in host:
            return "openrouter"
        return "anthropic"
    if "openrouter.ai" in host:
        return "openrouter"
    if "api.openai.com" in host:
        return "openai"
    if "api.deepseek.com" in host:
        return "deepseek"
    if "api.groq.com" in host:
        return "groq"
    if "api.x.ai" in host:
        return "xai"
    if "generativelanguage.googleapis.com" in host:
        return "gemini"

    if host in ("127.0.0.1", "localhost", "::1"):
        if port == 11434:
            return "ollama"
        if port == 1234:
            return "lmstudio"
        if port == 8084 or "strata" in model_l or "qwen4" in model_l:
            return "strata"
        if port == 8000:
            return "vllm"
        if port == 5001:
            return "koboldcpp"
        if port == 5000:
            return "tabbyapi"
        if port == 8081:
            return "mlx"
        if port == 1337:
            return "jan"
        return "llamacpp"

    if model_l.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    if model_l.startswith("gemini-"):
        return "gemini"
    if model_l.startswith("grok-"):
        return "xai"
    if model_l.startswith("deepseek-"):
        return "deepseek"
    return "custom-openai"


def list_providers(kind: str | None = None) -> list[ProviderSpec]:
    items = list(PROVIDER_CATALOG.values())
    if kind:
        items = [p for p in items if p.kind == kind]
    return items


def is_openai_reasoning_model(model: str) -> bool:
    low = (model or "").strip().lower()
    base = low.rsplit("/", 1)[-1]
    return base.startswith(("o1", "o3", "o4", "gpt-5"))
