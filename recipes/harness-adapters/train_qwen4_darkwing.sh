#!/usr/bin/env bash
# Train a Qwen4-35B-A3B Harness Adapter (LoRA r=32, attention-only q/k/v/o_proj) for Darkwing on HF Jobs (2x H200).
#
# Because LoRA only modifies the 10 full-attention QSA layers (experts, GDN, PLE, vision, and MTP remain frozen),
# merging the trained LoRA back into BF16 and quantizing to UD-Q4_K_XL preserves 100% compatibility with your local
# Strata PLE table and Dec 7 (`1207`) MTP sidecar (259.5 tok/s on RTX 3090, 0% inference overhead).
#
# Defaults to a safe 2-step smoke run (~25-30 min, ~$5).
#
# Usage:
#   # 1. Smoke test (~$5):
#   BUCKET=<your-hf-user>/darkwing-rl bash recipes/harness-adapters/train_qwen4_darkwing.sh
#
#   # 2. Full convergence run (~$80-$120, hard-capped at 12h / 100 steps):
#   BUCKET=<your-hf-user>/darkwing-rl MAX_STEPS=100 JOB_TIMEOUT=12h bash recipes/harness-adapters/train_qwen4_darkwing.sh
set -euo pipefail

BUCKET="${BUCKET:?set BUCKET=<your-hf-user>/<bucket>, mounted at /outputs inside the HF Job}"
MAX_STEPS="${MAX_STEPS:-2}"
JOB_TIMEOUT="${JOB_TIMEOUT:-2h}"
N_TASKS="${N_TASKS:-1726}"
MIX_SPLIT="${MIX_SPLIT:-}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
MAX_INFLIGHT="${MAX_INFLIGHT:-64}"
MAX_STALENESS="${MAX_STALENESS:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
TOKEN_BUDGET="${TOKEN_BUDGET:-32768}"
LORA_R="${LORA_R:-32}"
LORA_TARGETS="${LORA_TARGETS:-q_proj,k_proj,v_proj,o_proj}"
THINKING="${THINKING:-0}"
TRAIN_EXTRA="${TRAIN_EXTRA:-}"
DARKWING_REF="${DARKWING_REF:-main}"
DARKWING_REPO="git+https://github.com/LucasRPC/darkwing.git@${DARKWING_REF}"
TRL_RECIPES_REV="${TRL_RECIPES_REV:-ba85e769d60bd7ebf90c95698c4c22e7cfc5d9a1}"
MODEL_REVISION="${MODEL_REVISION:-849378c8db0d4537b7c6731738147378729d8920}"
TRANSFORMERS_COMMIT="${TRANSFORMERS_COMMIT:-58ce8a787d82f3713681921ccd7af29cf2c1d038}"
TRL_REF="${TRL_REF:-f749d9b7c31dad7254d8da1c2f7f0eed72625cc7}"  # huggingface/trl#8604 (Qwen4 tree-packing)
VLLM_COMMIT="${VLLM_COMMIT:-46e324e5827bcdabe84275a6caef070ba1be84ad}"

if [ "$THINKING" = 1 ]; then
    CHAT_KWARGS='{"enable_thinking": true}'
    MAX_OUTPUT_TOKENS=$((TOKEN_BUDGET / 2))
    THINKING_ARGS=(--enable-thinking)
    DW_EFFORT="high"
else
    CHAT_KWARGS='{"enable_thinking": false}'
    MAX_OUTPUT_TOKENS=8192
    THINKING_ARGS=(--no-responses-thinking)
    DW_EFFORT="off"
fi

MIX_ARGS=()
[ -n "$MIX_SPLIT" ] && MIX_ARGS=(--mix-split "$MIX_SPLIT")
MAX_NUM_SEQS=$((2 * MAX_INFLIGHT))
MAX_LORAS=$((MAX_STALENESS + 2))
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="hf://buckets/$BUCKET/qwen4"

RECIPES_DIR="$(hf download trl-lib/trl-recipes --repo-type space --revision "$TRL_RECIPES_REV" \
    --include 'recipes/harness-adapters/scripts/launcher_train.py' \
    --include 'recipes/harness-adapters/scripts/atif_harbor.py' \
    --include 'recipes/harness-adapters/Qwen4-35B-A3B/prepare_and_launch.py' \
    --include 'recipes/harness-adapters/Qwen4-35B-A3B/prepare_model.py' \
    --include 'recipes/harness-adapters/Qwen4-35B-A3B/prepare_data.py' \
    --include 'recipes/harness-adapters/Qwen4-35B-A3B/async_grpo_harbor.py' \
    --quiet)"
SCRIPTS="$RECIPES_DIR/recipes/harness-adapters/scripts"
Q4_DIR="$RECIPES_DIR/recipes/harness-adapters/Qwen4-35B-A3B"

# Build the Qwen4 tree-packing TRL wheel (huggingface/trl#8604)
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
git init -q "$WORK/trl"
git -C "$WORK/trl" fetch -q https://github.com/huggingface/trl "pull/8604/head"
git -C "$WORK/trl" checkout -q "$TRL_REF"
uv build -q --wheel --out-dir "$WORK/dist" "$WORK/trl"
WHEEL="$(basename "$WORK"/dist/trl-*.whl)"

# Stage recipe scripts, TRL wheel, and Darkwing OpenEnv seam bootstrap into the bucket
hf buckets cp "$WORK/dist/$WHEEL" "$DEST/$WHEEL"
for f in "$SCRIPTS/launcher_train.py" "$SCRIPTS/atif_harbor.py" \
    "$Q4_DIR/prepare_model.py" "$Q4_DIR/prepare_data.py" "$Q4_DIR/async_grpo_harbor.py"; do
    hf buckets cp "$f" "$DEST/$(basename "$f")"
done
hf buckets cp "$HERE/sitecustomize.py" "hf://buckets/$BUCKET/darkwing/sitecustomize.py"

hf jobs uv run --detach \
    --flavor h200x2 --image huggingface/trl --secrets HF_TOKEN --timeout "$JOB_TIMEOUT" \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --env PYTHONPATH=/outputs/darkwing \
    --env DARKWING_REPO_URL="$DARKWING_REPO" \
    --env OPENENV_DARKWING_EFFORT="$DW_EFFORT" \
    --env OPENENV_DARKWING_CONTEXT_WINDOW="$TOKEN_BUDGET" \
    --env OPENENV_DARKWING_MAX_TOKENS="$MAX_OUTPUT_TOKENS" \
    --env OPENENV_DARKWING_TEMPERATURE=0.8 \
    --env OPENENV_DARKWING_MAX_ITERATIONS=50 \
    --volume "hf://buckets/$BUCKET:/outputs" \
    "$Q4_DIR/prepare_and_launch.py" -- \
    --scripts /outputs/qwen4 --launcher train --revision "$MODEL_REVISION" \
    --data-root /outputs --trl-wheel "/outputs/qwen4/$WHEEL" --vllm-commit "$VLLM_COMMIT" \
    --pip-install "transformers@git+https://github.com/huggingface/transformers@$TRANSFORMERS_COMMIT triton==3.7.1 safeagents@git+https://github.com/huggingface/safeagents@5e683fa atif-scan==0.8.15 rich markdown-it-py mdurl pygments darkwing@${DARKWING_REPO}" \
    --harness darkwing --n-tasks "$N_TASKS" ${MIX_ARGS[@]+"${MIX_ARGS[@]}"} --interleave \
    --sandbox hf-sandbox --expose gradio \
    --vllm-device 0 --train-device 1 \
    --tool-call-parser qwen3_xml --reasoning-parser qwen3 --max-model-len "$TOKEN_BUDGET" \
    --vllm-extra-args="--max-num-seqs $MAX_NUM_SEQS --lora-target-modules ${LORA_TARGETS//,/ } --default-chat-template-kwargs '$CHAT_KWARGS'" \
    --max-inflight "$MAX_INFLIGHT" --max-lora-rank "$LORA_R" --max-loras "$MAX_LORAS" \
    --max-output-tokens "$MAX_OUTPUT_TOKENS" "${THINKING_ARGS[@]}" \
    --ngram-on-cpu \
    --reward-key correctness,reward --num-generations "$NUM_GENERATIONS" \
    --gradient-accumulation-steps "$GRAD_ACCUM" --max-staleness "$MAX_STALENESS" --token-budget "$TOKEN_BUDGET" \
    --max-completion-length "$MAX_OUTPUT_TOKENS" --agent-step-limit 50 --agent-timeout 1800 --temperature 0.8 \
    --lora-r "$LORA_R" --lora-target-modules "$LORA_TARGETS" \
    --learning-rate "$LEARNING_RATE" --tool-efficiency-weight 0.1 \
    --safeagents --safeagents-plugin /outputs/qwen4/atif_harbor.py:checks \
    --max-steps "$MAX_STEPS" --save-steps 10 --save-total-limit 0 $TRAIN_EXTRA
