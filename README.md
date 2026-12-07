# Darkwing

**A local-first, provider-harmonized AI coding agent harness — built for local LLMs (Qwen, Llama, DeepSeek), Ollama, LM Studio, llama.cpp, Strata, ChatGPT Codex subscriptions, Claude, and GPT.**

> **Site & Docs:** [lucasrpc.github.io/darkwing](https://lucasrpc.github.io/darkwing/) · **Latest Release:** `v2.1.3` · **#1 on Terminal-Bench 2.1 (`Qwen4-35B-A3B`: `44.4%` vs Pi `38.9%` & OpenCode `38.9%`, fastest wall)** · **#1 on 9-Harness Adversarial Gauntlet (`8/8`, `231.0s`)**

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
  - **0 ms ACID Savepoint Rollback** + **Conflict-Safe Turn Undo (`/undo`)** revert Darkwing's edits or report a conflict without ever silently overwriting your later changes.
  - **Atomic Multi-Patch** & **Post-Edit Diagnostics** catch syntax errors before they compound.
  - **Fresh-Context Verifier (`/verify`)** audits on-disk diffs against test evidence in a clean context window.
  - **2-Model, 5-Lens Cross-Model PR Reviewer (`darkwing review`)** runs 5 parallel specialist lenses (`correctness`, `security`, `tests`, `dry`, `docs`) on Model A and verifies every candidate finding with an independent Model B Skeptic to kill false positives — both locally before pushing and automatically on GitHub PRs via `.github/workflows/darkwing-review.yml`.
  - **Adaptive Thinking Effort (`/think auto|off|low|high|xhigh`)** keeps quick answers instant while engaging deep reasoning on hard bugs.
- **Privacy & Secret Hygiene** — API keys are resolved from environment variables or stored separately in `~/.darkwing/credentials.json` (`0600`) and are **never** written into `config.yaml` or echoed in Web API responses. Use `/local on` or `[local-only]` to lock any session to strict loopback-only inference.

---

## Benchmarks & Multi-GPU Validation

Darkwing has been stress-tested across **two consumer GPU tiers** (**RTX 4060 Ti 16 GB** `sm_89` and **RTX 3090 24 GB** `sm_86`), multiple local inference backends (**Strata + DFlash 2**, **llama.cpp / llamAmpere**, **LM Studio**), **7+ local open-weight models/quants**, and **OpenAI Codex App-Server** (`codex-cli 0.174.0`).

### 1. Terminal-Bench 2.1 Head-to-Head (`Qwen/Qwen4-35B-A3B`, Harbor / HF Sandboxes)
Official stratified 20% sample (`18` tasks: `1 easy, 11 medium, 6 hard`, `harborframework/terminal-bench-2.1@3e235dff`, Thinking ON, `131K` context, `32K` max output, `900s` per-task cap, `54/54` = `100%` graded coverage, raw receipt in [docs/benchmarks/tb21_qwen4_summary.json](docs/benchmarks/tb21_qwen4_summary.json)):

| Rank | Harness | Graded | `pass@1` | Avg Wall / Task | Avg Tokens / Task | Avg Tool Calls |
|---:|---|---:|---:|---:|---:|---:|
| **#1** | **Darkwing (`main`)** | **18 / 18 (100%)** | **8 / 18 (`44.4%`)** | **552 s** | **18,446** | 26.6 |
| #2 | Pi | 18 / 18 (100%) | 7 / 18 (`38.9%`) | 611 s | 15,883 | 26.2 |
| #3 | OpenCode | 18 / 18 (100%) | 7 / 18 (`38.9%`) | 714 s | 28,235 | 28.4 |

Highlights: Darkwing solved **2 tasks neither Pi nor OpenCode solved** (`build-pov-ray` `[medium]` in 48 calls vs 0/76 & 0/74, and `configure-git-webserver` `[hard]` in 13 calls vs 0/9 & 0/17), beat Pi head-to-head on 4 tasks (`adaptive-rejection-sampler`, `build-cython-ext`, `build-pov-ray`, `configure-git-webserver`), finished **10% faster than Pi / 23% faster than OpenCode**, and used **35% fewer tokens than OpenCode**.

### 2. 9-Harness Adversarial Qwen4-35B-A3B Coding Gauntlet (RTX 3090 24 GB)
8 adversarial real-world coding challenges (90 KB log flood needle, ambiguous patch minefield, multi-file ripple trap, WAL binary corruption forensics, flaky concurrency deadlock, misleading red-herring compiler error, strict contract zero-regression, broken env + multi-turn recovery) — all running against the **exact same local Qwen4-35B-A3B (`UD-IQ4_XS`) Strata + DFlash 2 server**:

| Rank | Harness | Pass | Wall Time | Timeouts | Composite Score |
|---:|---|---:|---:|---:|---:|
| **#1** | **Darkwing (`v2.1.3`)** | **8/8** | **231.0 s** | **0** | **100.0** |
| #2 | PI (`1.8.0`) | 8/8 | 287.7 s | 0 | 95.1 |
| #3 | OpenCode (`1.19.6`) | 8/8 | 342.4 s | 0 | 91.9 |
| #4 | OMP (`19.4.6`) | 8/8 | 454.8 s | 0 | 87.7 |
| #5 | Hermes (`0.23.6`) | 8/8 | 727.1 s | 2 | 81.7 |
| #6 | Claude Code (`2.1.337`) | 7/8 | 521.1 s | 0 | 76.6 |
| #7 | Codex CLI (`0.174.0`) | 7/8 | 697.2 s | 1 | 74.4 |
| #8 | CodePuppy (`1.0.5`, stock) | 6/8 | 416.2 s | 1 | 70.2 |
| #9 | DSH (`0.2.2-rc.5`) | 2/8 | 528.6 s | 2 | 24.0 |

### 2. Darkwing Agent Gym (End-to-End Harness Benchmark — RTX 3090 24 GB)
15-task local development Gym (`benchmarks/gym/`) testing multi-file bugfixes, 220-test noisy output distillation, lossless archive recall, reactive background job wakeup, native vision, memory/undo rollback, and fail-fast error handling—all running end-to-end inside Darkwing:

| Model & Quant | Local Runtime | Darkwing Gym (15 tasks) | Avg Task Time | KV Cache Hit Rate | Reasoning (45 tasks) | LiveCodeBench (30 tasks) | Decode Speed | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`UD-IQ4_XS`, 256K `int8` KV) | Strata `sm_86` + MTP | **15/15 (100%)** | **6.5 s** (73 calls) | **72.3%** | **96.1%** | 18/30 (60%) | **250.4 tok/s** | 24.15 GB |
| **Qwen3.8-27B** (`UD-IQ4_XS`, 131K `turbo4` KV) | llamAmpere `sm_86` | **15/15 (100%)** | 10.7 s (66 calls) | **76.3%** | 73.9% | 18/30 (60%) | 71.7 tok/s | 18.54 GB |
| **Qwen3.8-Flash-Next 125B** (`IQ3_XXS`, 64K `k8v4` KV) | Strata `sm_86` + MTP | 14/15 (93.3%) | 26.5 s (93 calls) | **78.4%** | 91.9% | **24/30 (80%, 7/10 hard)** | 91.6 tok/s | 23.32 GB |

> Darkwing's frozen system-prompt snapshots, epoch archiving, and SQLite MMU paging sustain **72–78% KV cache reuse** across multi-step agent turns, cutting local prefill latency dramatically.

### 3. 16 GB Consumer GPU Testing (RTX 4060 Ti 16 GB `sm_89`)
Verified on a mid-range 16 GB card across **llamAmpere**, **Strata**, and **LM Studio** (32K–96K context):

| Model & Quant | Runtime | HumanEval (64-task subset) | Agent Repairs | Decode Speed | Notes |
|---|---|---:|---:|---:|---|
| **Qwen3.8-27B** (`UD-IQ4_XS`, 32K MTP4) | llamAmpere `sm_89` | **63/64** | **2/2** | **59.1 tok/s** | 7/7 custom coding tasks; also tested up to 96K ctx (`sjkvarn3` KV) |
| **Qwen3.8-Flash-Next 125B** (`IQ3_XXS`, 32K) | Strata `sm_89` | **63/64** | **2/2** | 43–47.7 tok/s | 15K prompt prefill in 11.3 s |
| **OrcaSAQ-2 27B** | llamAmpere `sm_89` | 62/64 | 1/2 | 56.0 tok/s | — |
| **ATX-Swift-1.5 27B** (`2.3bpw` MTP) | llamAmpere `sm_89` | 59/64 | — | **~80 tok/s** | Fastest 16 GB decode, lower coding accuracy |

### 4. Local Qwen4 Quant & Runtime Shootout (22-Task Blind Suite — RTX 3090 24 GB)
Direct endpoint comparison on 22 blind tasks (10 hard reasoning, 10 hard coding, 2 long-context 30K–38K retrieval):

| Configuration | Total Score | Reasoning / Coding / Long-Ctx | Median / Peak Decode | 35K Prefill | Peak VRAM |
|---|---:|---|---:|---:|---:|
| **Unsloth `UD-IQ4_XS` (Strata v0.2.26, 256K `int8`)** | **19/22 (86.4%)** | **10/10 · 7/10 · 2/2** | **254.6 / 294.7 tok/s** | **2,583 tok/s** | 24.15 GB |
| Unsloth `UD-IQ4_NL` (Strata v0.2.26, 128K) | 18/22 (81.8%) | 10/10 · 6/10 · 2/2 | 249.8 / 298.6 tok/s | 2,567 tok/s | 23.73 GB |
| `Balanced.strata` + MTP (v0.2.26) | 17/22 (77.3%) | 9/10 · 6/10 · 2/2 | 119.1 / 138.9 tok/s | 1,090 tok/s | 23.59 GB |
| `Cyber-Frost-35B Q4_K_M` | 16/22 (72.7%) | 10/10 · 4/10 · 2/2 | 236.2 / 276.2 tok/s | 2,517 tok/s | 23.37 GB |

*Note: Local Gym, 9-harness gauntlet, HumanEval subset, and blind shootout metrics are reproducible development benchmarks rather than full SWE-bench leaderboard claims. Automated verification (`pytest`) covers **270 tests** across provider harmonization, native Anthropic SSE streaming, Codex App-Server JSON-RPC, local server auto-discovery, SQLite MMU, savepoint rollback, two-pass output distillation, streaming loop-guard & context-clamp, cross-model PR review, and Web UI SSE.*

---

## Essential Commands

```text
darkwing setup                          Interactive local scanner + cloud/Codex connector
darkwing review --base main             2-model, 5-lens cross-model review of your diff (add --staged or --fail-on-p1)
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
