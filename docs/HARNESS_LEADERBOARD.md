# Darkwing — Harness Leaderboard & Harbor Integration Guide

This document describes how to run **Darkwing** headlessly inside Linux/Docker benchmark sandboxes (such as [Harbor](https://harborframework.com) and Hugging Face's [Harness Leaderboard](https://huggingface.co/spaces/harness-hub/harness-leaderboard) / [Harness Lens](https://huggingface.co/spaces/harness-hub/harness-lens)).

## 1. Install Inside a Sandbox Container

```bash
pip install --no-cache-dir "git+https://github.com/LucasRPC/darkwing.git"
# or with uv (auto-installs standalone Python 3.12 on minimal C/C++ containers):
uv venv --python 3.12 "$HOME/.darkwing-venv" && uv pip install --python "$HOME/.darkwing-venv/bin/python" "git+https://github.com/LucasRPC/darkwing.git"
```

- **Harbor `BaseInstalledAgent` drop-in:** `darkwing.integrations.harbor_agent:DarkwingHarborAgent` (auto-bootstraps `uv` + Python 3.12 on bare Linux containers, verified `18/18` 100% coverage on Terminal-Bench 2.1).
- **License:** MIT (`LICENSE`)
- **Python:** 3.11+
- **Offline / No Vendor Phone-Home:** `DARKWING_WEB_FETCH` defaults to `0` (disabled). Darkwing makes zero outbound HTTP requests other than the configured `--base-url` inference endpoint.

## 2. Headless CLI Contract (Metering Proxy Parity)

```bash
darkwing \
  --provider custom-openai \
  --base-url "$OPENAI_BASE_URL" \
  --api-key "$DARKWING_API_KEY" \
  --model "$MODEL_NAME" \
  --reasoning-effort "$HLB_REASONING_EFFORT" \
  --context-window "$HLB_CONTEXT_WINDOW" \
  --max-output-tokens "$HLB_MAX_OUTPUT_TOKENS" \
  --supports-vision "$SUPPORTS_VISION" \
  --max-iterations 0 \
  --no-at-expand \
  --no-stream \
  --trajectory-out /logs/agent/darkwing-trajectory.json \
  -- "$TASK_PROMPT"
```

Notes:
- Leading-dash prompts are safe both via `-- "$TASK_PROMPT"` and via `-p "- bullet..."` (normalized before `argparse`); pass `-p -` to read from `stdin`.
- `--no-at-expand` (or `DARKWING_NO_AT_EXPAND=1`) keeps raw benchmark prompts untouched (disables inline `@file` expansion so `atif-scan` / `safeagents` prompt checks see the exact task text).
- `--temperature <float>` (or `DARKWING_TEMPERATURE`) overrides sampling temperature for RL rollouts (`0.8` / `1.0`) or deterministic evals (`0.0`).
- `--max-iterations 0` disables step caps (matching the Harness Leaderboard rule: *"nothing caps steps, tokens or cost per task"*).
- `--max-output-tokens 0` omits `max_tokens` on the wire so strict-window SGLang routes grant the full remaining window.
- `--provider custom-openai` treats loopback proxy URLs (such as `http://127.0.0.1:<meter>/v1`) as clean OpenAI-compatible endpoints — no llama.cpp-specific fields (`dry_multiplier`, `chat_template_kwargs`, `/slots`) are sent, and top-level `reasoning_effort` (`low | medium | high | max`) is forwarded directly (with automatic HTTP 400 fallback if a server rejects it).
- `--supports-vision false` disables multimodal image attachment on text-only models.
- Final assistant reply is printed to `stdout`; exit code is `0` on clean completion.

## 3. Ready-to-Drop `hlb/wiring.py` Snippet

```python
DARKWING_KEY_ENV = "HLB_DARKWING_API_KEY"

def wire_darkwing(model: str, effort: str, limits: Limits) -> tuple[dict[str, Any], dict[str, str]]:
    supports_vision = "true" if "image" in (limits.get("input_modalities") or ()) else "false"
    max_out = 0 if (limits.get("strict_window") and limits["max_output_tokens"] >= limits["context_window"]) else limits["max_output_tokens"]
    agent_cfg = {
        "model": model,
        "provider": "custom-openai",
        "base_url": METER_V1,
        "reasoning_effort": effort,
        "context_window": limits["context_window"],
        "max_output_tokens": max_out,
        "supports_vision": supports_vision,
        "max_iterations": 0,
    }
    env = {
        DARKWING_KEY_ENV: SANDBOX_KEY,
        "DARKWING_API_KEY": "${" + DARKWING_KEY_ENV + "}",
        "DARKWING_WEB_FETCH": "0",
    }
    return agent_cfg, env
```

## 4. Harness Lens Architectural Summary

| Aspect | Darkwing (`main`) |
|---|---|
| **Hot Tools (6)** | `read_file` (single + batch up to 8), `write_file` (+ optional `verify_command`), `patch` (`replace` / `edits[]` / V4A `mode='patch'` + `verify_command`), `search_files` (`content` / `files` / `outline` / `symbols` / `impact`), `terminal` (non-blocking pipe reader + 150ms detached-child cutoff + reactive background wakeup), `memory` |
| **Deferred Tools (0 hot schema tokens)** | `code_mode` (persistent Python kernel), `todo`, `read_archive` (1-indexed line slicing & search), `delegate_task`, `process_manage`, `speculate` (sandboxed patch-test-promote), `forensic_audit`, `web_fetch` (off by default), `web_inspect`, `view_image`, `save_skill` |
| **Compaction & Context** | KV-cache-safe micro-compaction of superseded reads + 24 KB SQLite lossless epoch archive (`read_archive`) + grounded semantic compaction preserving standing user constraints & archive digests at `80%` of `context_window` |
| **Resilience** | Real-time SSE reasoning-loop abort, thinking-starvation effort step-down recovery, HTTP 400 reply-token clamp, cancel-aware jittered `408/409/429/5xx` backoff, savepoint syntax rollback, semantic loop guard, and deterministic pre-finish verification gate |
| **Reasoning Effort** | Explicit `off | low | medium | high | xhigh | max`, or KV-pinned `auto` v2 (defaults real tasks to `high`, whitelist `off` for trivial turns, monotonic `xhigh` escalation on loops) |

## 5. Training a Darkwing Harness Adapter (`trl-lib/trl-recipes`)

Darkwing plugs straight into Hugging Face × TRL's online RL [Harness Adapters](https://huggingface.co/blog/harness-adapters-for-all) workflow (`AsyncGRPOTrainer` + OpenEnv Harbor + `safeagents`), training a small LoRA (`r=32`) inside unmodified Darkwing rollouts while keeping base weights frozen (0% inference overhead once merged into GGUF).

### Minimal Harbor Sandbox Command for RL Rollouts

```bash
DARKWING_WEB_FETCH=0 \
DARKWING_NO_AT_EXPAND=1 \
darkwing \
  --provider custom-openai \
  --base-url "$OPENAI_BASE_URL" \
  --api-key "${OPENAI_API_KEY:-harbor}" \
  --model "$MODEL_NAME" \
  --reasoning-effort "${REASONING_EFFORT:-off}" \
  --temperature "${TEMPERATURE:-0.8}" \
  --context-window "${CONTEXT_WINDOW:-32768}" \
  --max-output-tokens "${MAX_OUTPUT_TOKENS:-8192}" \
  --supports-vision false \
  --max-iterations "${AGENT_STEP_LIMIT:-50}" \
  --no-stream \
  --trajectory-out /logs/agent/darkwing-trajectory.json \
  -- "$TASK_PROMPT"
```

### Verified Recipe Targets (`trl-lib/trl-recipes/recipes/harness-adapters/`)

- **Cheap end-to-end smoke test (~$10 on HF Jobs):** `LFM3-1.7B` (`h200x2`, `r=32`, all-linear LoRA, `lr=1e-5`, `GA=4`, 65k window).
- **Flagship local-first target:** `Qwen/Qwen4-35B-A3B` (`h200x2`, `r=32`, attention-only `q_proj, k_proj, v_proj, o_proj` across the 10 full-attention QSA layers with experts/GDN/vision frozen, `--ngram-on-cpu`, `lr=2e-5`, `GA=16`, `TOKEN_BUDGET=32768`, UltraTerminal 1,726 tasks).
- **Reward & checkpoint tips from HF's ablations:**
  - Tool-efficiency bonus: `0.1 * clip(1 - n_calls / 30, 0, 1)` on solved rollouts, length penalty capped at 65k, flat `1.0` on all-pass groups so easy tasks don't trigger premature stopping.
  - Average 2–3 LoRA checkpoints (e.g. `0.50·S300 + 0.35·S200 + 0.15·S100`) before merging/quantizing to `UD-Q4_K_XL` and publishing with the `harness-adapter` Hub tag.

