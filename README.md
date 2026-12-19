# Darkwing

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**A fast, local-first AI coding agent harness for local LLMs (`Qwen4`, `Llama`, `DeepSeek`) and cloud providers (`Codex`, `Claude`, `GPT`) — auto-discovering Strata, llama.cpp, Ollama, LM Studio, and vLLM out of the box.**

> **Site & Docs:** [lucasrpc.github.io/darkwing](https://lucasrpc.github.io/darkwing/) · **Terminal-Bench 2.1 (Local RTX 3090, `Qwen4-35B-A3B`):** **`14/18 (77.8%)` single-pass · `17/18 (94.4%)` cumulative** · **9-Harness Gauntlet:** **`#1/9` (`8/8`, `231s`)** · **Suite:** `360` tests passing · **License:** [MITNC-1.0](LICENSE)

Darkwing is engineered around one rule: **keep the context window lean, fast, and truthful.** Instead of giant system prompts or slow LLM re-summarization loops, it pairs `<15 ms` lossless observation masking, `0.15 ms` SQLite FTS5 cross-session recall, persistent Python `code_mode` with RLM sub-queries, KV-cache-safe elapsed-time clocks, and `0 ms` ACID savepoint rollback behind a single local-and-cloud provider layer.

---

## Quick Start (30 seconds)

```bash
git clone https://github.com/LucasRPC/darkwing.git
cd darkwing
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -e .

darkwing setup     # Auto-discovers Strata / Ollama / LM Studio / llama.cpp / Codex & cloud keys
darkwing           # Launch Flight Deck CLI
darkwing --web     # Launch Local Browser Web UI (http://127.0.0.1:8765)
```

---

## Adaptive tools for local Qwen4

Set `DARKWING_INLINE_ANSWERS=1` before launching Darkwing to try [automatic tool selection](docs/benchmarks/qwen4-capabilities-20261212.md). Use `/load qwen4` and start a new conversation. Recognized self-contained questions get a shorter prompt and no tools. Supported file questions, symbol lookups and explicit exit-code checks get only the relevant tools. Ambiguous requests and edits retain ordinary access. Set the variable to `0` to opt out.

The selector also recognizes literal word requests and a single matching field supplied in the prompt. For multiline input through a Windows batch launcher, pipe the prompt to `darkwing -q -`.

The supported local Qwen4 Strata preset pins the system message by default. For repeated questions from the same document snapshot, set `DARKWING_STRATA_PREFIX=document` before launch to try [document reuse](docs/benchmarks/qwen4-selective-20261212.md). It can slow ordinary follow-ups. Unset the variable to restore the default or set it to `0` to disable explicit pinning.

## Benchmarks

Every score below comes from reproducible Harbor/local runs with zero task-specific hardcoding. Conditions and hardware are stated transparently so comparisons stay honest.

### 1. Terminal-Bench 2.1 (`Qwen4-35B-A3B`, Stratified 18-Task Harbor Suite)

| Run & Environment | Harness | Graded | Pass Rate | Notes |
|---|---|---:|---:|---|
| **Local `$0` RTX 3090 24 GB** (`Strata v0.2.29 DFlash2`, `UD-Q4_K_XL`, `1800s` cap, `temp=1.0`) | **Darkwing (`main`)** | **18 / 18** | **14 / 18 (`77.8%`)** | **`12.8 min/pass`** amortized; **`17/18 (94.4%)`** cumulative after P0 flipped `dna-assembly` |
| **Cloud H200 Head-to-Head** (`harborframework/terminal-bench-2.1@3e235dff`, `900s` cap, [receipt](docs/benchmarks/tb21_qwen4_summary.json)) | **Darkwing (baseline)** | **18 / 18** | **8 / 18 (`44.4%`)** | **#1 of 3** (`552s` avg wall, `18.4k` tok/task) |
| Cloud H200 Head-to-Head (same `900s` cap) | Pi | 18 / 18 | 7 / 18 (`38.9%`) | `611s` avg wall, `15.9k` tok/task |
| Cloud H200 Head-to-Head (same `900s` cap) | OpenCode | 18 / 18 | 7 / 18 (`38.9%`) | `714s` avg wall, `28.2k` tok/task |

### 2. 9-Harness Adversarial Coding Gauntlet (1× RTX 3090 24 GB)

8 adversarial real-world challenges (90 KB log flood needle, ambiguous patch minefield, multi-file ripple trap, WAL binary corruption forensics, concurrency deadlock, misleading compiler error, strict contract regression, broken-env recovery) on the **exact same local `Qwen4-35B-A3B` Strata + DFlash 2 server**:

| Rank | Harness | Pass | Wall Time | Timeouts | Composite |
|---:|---|---:|---:|---:|---:|
| **#1** | **Darkwing** | **8/8** | **231.0 s** | **0** | **100.0** |
| #2 | PI (`1.8.0`) | 8/8 | 287.7 s | 0 | 95.1 |
| #3 | OpenCode (`1.19.6`) | 8/8 | 342.4 s | 0 | 91.9 |
| #4 | OMP (`19.4.6`) | 8/8 | 454.8 s | 0 | 87.7 |
| #5 | Hermes (`0.23.6`) | 8/8 | 727.1 s | 2 | 81.7 |
| #6 | Claude Code (`2.1.337`) | 7/8 | 521.1 s | 0 | 76.6 |
| #7 | Codex CLI (`0.174.0`) | 7/8 | 697.2 s | 1 | 74.4 |
| #8 | CodePuppy (`1.0.5`) | 6/8 | 416.2 s | 1 | 70.2 |
| #9 | DSH (`0.2.2-rc.5`) | 2/8 | 528.6 s | 2 | 24.0 |

### 3. Local Hardware & Runtime Snapshot (`benchmarks/gym/`, 15 Tasks)

| Model & Quant | Local Runtime | Darkwing Gym | Avg / Total | KV Hit | Quality Gate |
|---|---|---:|---:|---:|---|
| **`Qwen4-35B-A3B` (`UD-Q4_K_XL`, 256K `int8` KV)** *(default)* | **Strata `v0.2.29` DFlash2** (RTX 3090) | **15/15 (100%)** | **`74.8–81.1 s`** (`53` calls) | **72–78%** | **`90.9%`** `evals-101` (`40/44`), `13.1s` boot |
| `Qwen4-35B-A3B` (`UD-IQ4_XS`, 256K `int8` KV) | Strata `v0.2.29` DFlash2 (RTX 3090) | **15/15 (100%)** | `89.7 s` | **72–78%** | `87.9%` `arcturos-core`, `21.0 GiB` VRAM |
| `Qwen3.8-27B` (`UD-IQ4_XS`, 32K–131K) | llamAmpere (RTX 4060 Ti 16 GB / 3090) | **15/15 (100%)** | `10.7 s/task` | **76.3%** | `63/64` HumanEval subset on 16 GB GPU |

---

## Core Architecture

- **Sub-Millisecond Cross-Session Memory (`0.15 ms/q`)** — Every saved session atomically writes a compact, secret-redacted digest (`0` LLM calls). `memory(action="search")` queries `MEMORY.md`, `USER.md`, archives, and up to 2,000 past sessions via `:memory:` SQLite FTS5 BM25 with same-project boosting — strictly pull-only (**0 extra system-prompt tokens**).
- **Lossless Observation Masking & SQLite MMU (`<15 ms`)** — Stage-1 masking folds stale tool outputs into compact stubs backed by a WAL SQLite epoch archive (`read_archive`) with `0` LLM compaction calls, sustaining **72–78% KV-cache reuse** across long sessions.
- **Persistent Python `code_mode` + RLM Sub-Queries** — Keep binaries, DataFrames, and `_blob_N` handles in session RAM across turns (`dw.store`/`dw.load`, AST pre-check), and map stateless non-thinking **`dw.llm_query()` / `dw.llm_query_batch()`** over 200 KB+ logs without polluting main conversation attention.
- **Time-Aware Long-Horizon Execution** — KV-cache-safe `[clock: Xm/Ym | iter N/M]` receipts when a wall budget is active (`0` extra tokens when inactive), 75% wall-clock Landing Gear, 4-pass fuzzy V4A patching, `0 ms` ACID savepoint rollback (`/undo`), and automatic unwrapping of malformed deferred `tool_call` payloads.
- **Verification, Cross-Model Review & `/refine`** — Deterministic pre-finish gate, risk-gated `/verify`, 2-model 5-lens `darkwing review` (local or GitHub Actions), and `$0` `/refine` trace diagnostics for turning real failures into regression cases.
- **Local-First Privacy & Secret Hygiene** — Loopback-locked `/local on`, separate `0600` `credentials.json`, automatic secret redaction across file reads, terminal logs, diff scans, session digests, and trace exports, with zero outbound phone-home.

---

## Supported Providers

| Category | Providers & Protocols | Highlights |
|---|---|---|
| **Local Servers (Auto-Discovered)** | **Strata** (`:8084`, `v0.2.29 DFlash2` default), **Ollama** (`:11434`), **LM Studio** (`:1234`), **llama.cpp** (`:8080`, `:8082`), **vLLM / SGLang** (`:8000`), TabbyAPI, KoboldCpp, MLX, Jan, local `.gguf` + `mmproj` | Exact `/tokenize` admission, KV-cache pinning, `<think>` stream splitting, unsupported-kwarg stripping |
| **Subscription Bridge** | **OpenAI Codex App-Server** (`codex app-server` JSON-RPC 2.0) | Official CLI stdio bridge (`codex login`), live `model/list`, zero credential scraping |
| **Cloud & Custom APIs** | **Anthropic Claude** (native `/v1/messages` + prompt caching + Extended Thinking), **OpenAI** (GPT-5 / o3 / o4), **OpenRouter**, **DeepSeek**, **Groq**, **xAI Grok**, **Google Gemini**, any custom OpenAI/Anthropic endpoint | Hot-switchable saved profiles via `/use <profile>` or `--profile <name>` |

---

## Essential Commands

```text
darkwing setup                      Interactive local scanner + cloud/Codex wizard
darkwing                            Launch Flight Deck CLI
darkwing --web --port 8765          Launch Local Browser Web UI
darkwing --profile <name>           Start with a saved model profile
darkwing review --base main         2-model, 5-lens cross-model PR diff review
```

Interactive slash commands: `/setup` · `/models` · `/connect <provider|url>` · `/use <profile>` · `/think auto|off|low|high|xhigh` · `/undo [N]` · `/diff` · `/verify` · `/memory` · `/learn` · `/refine [export|<dir>]` · `/local on|off` · `/help`

---

## Returning to a task

Type `/resume` to open a searchable picker. Sessions from this workspace appear first. Type a title, folder, model or ID to filter. Move with the arrow keys or Page Up and Page Down. Enter restores the selection. Escape or Ctrl+C leaves your current session alone.

| Command | Action |
| --- | --- |
| `/resume last` | Reopen the most recent other session in this directory |
| `/resume 2` | Open the second session in the numbered list |
| `/resume billing` | Find a title, workspace, model or ID fragment |
| `/resume dw_abc123` | Open an exact ID or resolve a unique prefix |

The CLI restores the saved workspace and transcript, keeps your current model and shows the latest exchange. The undo stack starts empty. A missing workspace leaves the current session open.

[How Darkwing remembers checks and retrieves earlier observations](docs/SESSION_MEMORY.md)

## Development, Benchmarks & License

See the [current backlog, measurement protocol and decisions](EXPERIMENTS.md) before starting an experiment.

```bash
pip install -e ".[dev]"
ruff check darkwing tests
pytest -q
```

- Automated suite: **`360` passing tests**, `0` ruff errors.
- Harbor / Harness Leaderboard & OpenEnv RL guide: [docs/HARNESS_LEADERBOARD.md](docs/HARNESS_LEADERBOARD.md).
- License: [MITNC-1.0](LICENSE) (`LicenseRef-MITNC-1.0`).
