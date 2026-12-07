# Darkwing Harness Adapter Recipes (HF Jobs + OpenEnv Harbor + TRL AsyncGRPO)

Train a small LoRA (`r=32`) **inside unmodified Darkwing** so open-weight models learn Darkwing's exact tool loop, file patching, and compaction style with **0% inference speed overhead** once merged.

## 1. Prerequisites & Billing

- **Who you pay:** [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs) (pay-as-you-go on your HF account; `h200x2` = **`$10.00/hr`**, billed by the minute, build times free). No E2B account needed (`--sandbox hf-sandbox`).
- **One-time setup (Git Bash / WSL / Linux):**

```bash
pip install -U huggingface_hub uv
hf auth login                         # needs Write + Jobs permission
hf buckets create <your-hf-user>/darkwing-rl --private --exist-ok
```

## 2. Stage 1 — Cheap End-to-End Proof (`LFM3-1.7B`)

Always run the 2-step smoke test first (`~$3`) to confirm finite loss and live vLLM LoRA hot-sync before running 200 steps (`~$10–$20`):

```bash
# Smoke test (~15-20 min, ~$3)
BUCKET=<your-hf-user>/darkwing-rl bash recipes/harness-adapters/train_lfm3_darkwing.sh

# Full run (hard-capped at 4h / 200 steps, ~$10-$20)
BUCKET=<your-hf-user>/darkwing-rl MAX_STEPS=200 JOB_TIMEOUT=4h bash recipes/harness-adapters/train_lfm3_darkwing.sh
```

## 3. Stage 2 — Flagship `Qwen4-35B-A3B-Darkwing-LoRA`

Targets **attention-only `q_proj, k_proj, v_proj, o_proj`** across the 10 full-attention QSA layers (`experts`, `GDN`, `PLE`, `vision`, and `MTP` remain completely frozen):

```bash
# Smoke test (~25-30 min, ~$5)
BUCKET=<your-hf-user>/darkwing-rl bash recipes/harness-adapters/train_qwen4_darkwing.sh

# Full run (hard-capped at 12h / 100 steps, ~$80-$120; checkpoints save every 10 steps)
BUCKET=<your-hf-user>/darkwing-rl MAX_STEPS=100 JOB_TIMEOUT=12h bash recipes/harness-adapters/train_qwen4_darkwing.sh
```

Checkpoints are written to `hf://buckets/<your-hf-user>/darkwing-rl/runs/<run>/checkpoint-N` every 10 steps so you can stop early or resume via `TRAIN_EXTRA="--resume-from-checkpoint /outputs/runs/<run>/checkpoint-N"`.

## 4. Merge & Run Locally on RTX 3090 (Full `259.5 tok/s` with `1207` MTP)

1. Blend your top 2–3 checkpoints (e.g. `0.50·S100 + 0.35·S80 + 0.15·S60`) and merge into `Qwen/Qwen4-35B-A3B` BF16 with PEFT `merge_and_unload()`.
2. Quantize the merged BF16 trunk to `UD-Q4_K_XL` GGUF and point your existing Strata config at the new trunk.
3. Because the LoRA only touched QSA attention projections, your existing **PLE shard** and Dec 7 (**`1207`**) **MTP sidecar** stay 100% compatible — zero speed penalty on your RTX 3090.
4. Publish the LoRA adapter (and/or merged GGUF) on Hugging Face Hub with the `harness-adapter` tag.

## 5. Standalone Harbor / Harness Leaderboard Usage

`DarkwingHarborAgent` also works directly with Harbor 0.24+ without OpenEnv:

```bash
harbor run \
  --agent-import-path darkwing.integrations.harbor_agent:DarkwingHarborAgent \
  --model "Qwen/Qwen4-35B-A3B" ...
```
