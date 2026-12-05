# Darkwing

**A local-first, provider-harmonized AI coding agent harness — built for local LLMs, ChatGPT Codex subscriptions, Claude, GPT, and any OpenAI/Anthropic-compatible endpoint.**

Darkwing combines a deep agent engineering core (exact local token admission, SQLite MMU context paging, epoch archiving, 0 ms ACID savepoint rollback on broken edits, atomic multi-patch, AST symbol navigation, adaptive thinking routing, turn undo, and a fresh-context bug verifier) with a **Provider Harmonization Layer** that auto-discovers your local servers and normalizes local & cloud protocols behind a single clean interface.

---

## Quick Start (30 seconds)

```bash
git clone https://github.com/LucasRPC/darkwing.git
cd darkwing
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -e .

darkwing setup     # Auto-discovers Ollama / LM Studio / llama.cpp / Codex & connects cloud APIs
darkwing           # Launch the Flight Deck terminal UI
darkwing --web     # Launch the local browser Web UI (http://127.0.0.1:8765)
```

> On your very first interactive `darkwing` launch (with no saved `config.yaml`), Darkwing automatically starts the setup wizard so you can pick a running local model or connect a provider immediately.

---

## Supported Providers

### 1. Local Auto-Discovery (Zero Config)
Run `darkwing setup`, `/models`, or click **Models & Providers → Scan Local Servers** in the Web UI:

| Runtime | Default Port | Auto-Detected Capabilities |
|---|---|---|
| **Ollama** | `127.0.0.1:11434` | Installed & VRAM-loaded models (`/api/tags`, `/api/ps`), context window & vision (`/api/show`) |
| **LM Studio** | `127.0.0.1:1234` | Loaded/installed models, context length, VLM vision (`/api/v0/models` + `/v1/models`) |
| **llama.cpp** | `127.0.0.1:8080`, `:8082` | Active models, exact `n_ctx` (`/props`), exact `/tokenize` context admission |
| **Strata** | `127.0.0.1:8084` | High-speed local MoE/MTP serving with long KV cache |
| **vLLM / SGLang** | `127.0.0.1:8000` | Served models & `max_model_len` |
| **TabbyAPI / KoboldCpp / MLX / Jan** | `:5000`, `:5001`, `:8081`, `:1337` | Auto-discovered via `/v1/models` |
| **Saved `.gguf` Scan** | `~/.lmstudio/models`, `~/models`, `DARKWING_MODELS_DIR` | Local GGUF checkpoints with paired `mmproj` vision detection |

### 2. Subscription Bridge (No API Key Required)
| Provider | Protocol | Setup | Notes |
|---|---|---|---|
| **OpenAI Codex App-Server** *(ChatGPT Plus/Pro)* | Official `codex app-server` JSON-RPC 2.0 | `npm i -g @openai/codex && codex login` | Talks to OpenAI's official CLI binary over stdio—zero credential scraping, live model discovery via `model/list`. *(Note: Codex executes tools in its own sandboxed executor; Local/Claude/OpenAI/OpenRouter/etc. run through Darkwing's native tool suite.)* |

### 3. Cloud APIs & Custom Endpoints
| Provider | Protocol | Env Var | Harmonization Highlights |
|---|---|---|---|
| **Anthropic Claude** | Native `/v1/messages` | `ANTHROPIC_API_KEY` | Automatic prompt caching (`ephemeral`), Extended Thinking budgets, vision + SSE tool streaming |
| **OpenAI GPT / o-series** | Chat Completions | `OPENAI_API_KEY` | Auto-maps `max_completion_tokens` & `reasoning_effort` for GPT-5 / o3 / o4 |
| **OpenRouter** | OpenAI-compatible | `OPENROUTER_API_KEY` | One key for Claude, GPT, Gemini, DeepSeek, Qwen, and hundreds of models |
| **DeepSeek** | OpenAI-compatible | `DEEPSEEK_API_KEY` | Native `reasoning_content` streaming for `deepseek-reasoner` |
| **Groq** | OpenAI-compatible | `GROQ_API_KEY` | Ultra-fast hosted Llama / Qwen / Kimi |
| **xAI Grok** | OpenAI-compatible | `XAI_API_KEY` | Grok-4 / Grok-Code |
| **Google Gemini** | OpenAI-compatible | `GEMINI_API_KEY` | Works via Google AI Studio API key *(consumer subscription OAuth is not open to third-party harnesses)* |
| **Custom OpenAI / Anthropic** | OpenAI or Anthropic | Optional | Connect any LAN server, self-hosted model, or local proxy/gateway |

---

## Key Features

- **Provider Harmonization Layer** — Automatically strips unsupported server-specific kwargs (`chat_template_kwargs`, `top_k`, `dry_*`, `presence_penalty`), translates Anthropic Messages API natively with zero extra SDK dependencies, and splits inline `<think>...</think>` tags into clean reasoning streams.
- **Saved Model Profiles** — Save unlimited local & cloud profiles in `~/.darkwing/config.yaml` and hot-switch mid-session with `/use <profile>`, `darkwing --profile <name>`, or the Web UI **Models & Providers** modal.
- **Engineered for Long Local-LLM Coding Sessions:**
  - **Exact Local Token Admission** & **SQLite MMU Context Paging** + **Epoch Archive** keep KV caches hot and prevent silent context overflow.
  - **0 ms ACID Savepoint Rollback** + **Turn Undo (`/undo`)** let you revert any turn's file edits instantly.
  - **Atomic Multi-Patch** & **Post-Edit Diagnostics** catch syntax errors before they compound.
  - **Fresh-Context Verifier (`/verify`)** audits on-disk diffs against test evidence in a clean context window.
  - **Adaptive Thinking Effort (`/think auto|off|low|high|xhigh`)** keeps quick answers instant while engaging deep reasoning on hard bugs.
- **Privacy & Secret Hygiene** — API keys are resolved from environment variables or stored separately in `~/.darkwing/credentials.json` (`0600`) and are **never** written into `config.yaml` or echoed in Web API responses. Use `/local on` or `[local-only]` to lock any session to strict loopback-only inference.

---

## Essential Commands

```text
darkwing setup                          Interactive local scanner + cloud/Codex connector
darkwing --profile <name>               Start with a saved profile (also works with --web)
darkwing --provider anthropic           One-shot provider override
darkwing --web --port 8765              Launch the local browser Web UI
```

Inside the interactive CLI:
- `/setup` — Launch the universal model setup wizard and hot-switch live
- `/models` — Scan local servers and list all saved profiles + detected cloud keys
- `/connect <provider|url> [model]` — Quick-connect & save (e.g. `/connect codex`, `/connect claude`, `/connect ollama qwen3:32b`)
- `/use <profile>` — Hot-switch active model mid-session
- `/profile list | save <name> | use <name> | delete <name>` — Manage saved profiles
- `/think auto|off|low|high|xhigh` — Control reasoning effort (`Ctrl+T` cycles)
- `/undo [N]` · `/diff` · `/verify` · `/compress` · `/status` · `/help`

---

## Development & Tests

```bash
pip install -e ".[dev]"
ruff check darkwing tests
pytest -q
```

## License

[MIT](LICENSE)
