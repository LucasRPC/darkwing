#!/usr/bin/env bash
# Train an LFM3-1.7B Harness Adapter for Darkwing on Hugging Face Jobs (2x H200, ~$10/hr).
#
# Defaults to a safe 2-step smoke run (~15-20 min, ~$3) to verify the full
# Darkwing -> OpenEnv Harbor -> safeagents -> vLLM -> AsyncGRPO loop before spending on a full run.
#
# Usage:
#   # 1. Smoke test (~$3):
#   BUCKET=<your-hf-user>/darkwing-rl bash recipes/harness-adapters/train_lfm3_darkwing.sh
#
#   # 2. Full run (~$10-$20, hard-capped at 4h / 200 steps):
#   BUCKET=<your-hf-user>/darkwing-rl MAX_STEPS=200 JOB_TIMEOUT=4h bash recipes/harness-adapters/train_lfm3_darkwing.sh
set -euo pipefail

BUCKET="${BUCKET:?set BUCKET=<your-hf-user>/<bucket>, mounted at /outputs inside the HF Job}"
MAX_STEPS="${MAX_STEPS:-2}"
JOB_TIMEOUT="${JOB_TIMEOUT:-2h}"
DARKWING_REF="${DARKWING_REF:-main}"
DARKWING_REPO="git+https://github.com/LucasRPC/darkwing.git@${DARKWING_REF}"
TRL_RECIPES_REV="${TRL_RECIPES_REV:-ba85e769d60bd7ebf90c95698c4c22e7cfc5d9a1}"
TRAJ_REV="191a751bda511eada76f6a9a76513d143321a64a"
LFM_OVERLAY="https://raw.githubusercontent.com/atmikshetty/vllm/5f67fbcbb2336b0e551c0df2b4c0eb51b030c553"
HERE="$(cd "$(dirname "$0")" && pwd)"

RECIPES_DIR="$(hf download trl-lib/trl-recipes --repo-type space --revision "$TRL_RECIPES_REV" \
    --include 'recipes/harness-adapters/scripts/launcher_train.py' \
    --include 'recipes/harness-adapters/scripts/async_grpo_harbor.py' \
    --include 'recipes/harness-adapters/scripts/atif_smoldataenvs.py' \
    --include 'recipes/harness-adapters/scripts/atif_traj2envs.py' \
    --quiet)"
SCRIPTS="$RECIPES_DIR/recipes/harness-adapters/scripts"

# Stage training scripts + traj2envs sources + Darkwing OpenEnv seam bootstrap into the bucket
for f in async_grpo_harbor.py atif_smoldataenvs.py atif_traj2envs.py; do
    hf buckets cp "$SCRIPTS/$f" "hf://buckets/$BUCKET/$f"
done
SRC_JSON="$(hf download harness-hub/traj2envs-rl --repo-type dataset --revision "$TRAJ_REV" sources.json --quiet)"
hf buckets cp "$SRC_JSON" "hf://buckets/$BUCKET/traj2envs_sources.json"
hf buckets cp "$HERE/sitecustomize.py" "hf://buckets/$BUCKET/darkwing/sitecustomize.py"

hf jobs uv run --detach \
    --flavor h200x2 --image huggingface/trl --secrets HF_TOKEN --timeout "$JOB_TIMEOUT" \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --env PYTHONPATH=/outputs/darkwing \
    --env DARKWING_REPO_URL="$DARKWING_REPO" \
    --env OPENENV_DARKWING_EFFORT=off \
    --env OPENENV_DARKWING_CONTEXT_WINDOW=65536 \
    --env OPENENV_DARKWING_MAX_TOKENS=32768 \
    --env OPENENV_DARKWING_TEMPERATURE=0.8 \
    --env OPENENV_DARKWING_MAX_ITERATIONS=17 \
    --volume "hf://buckets/$BUCKET:/outputs" \
    "$SCRIPTS/launcher_train.py" -- \
    --data-root /outputs \
    --pip-install "trl@git+https://github.com/huggingface/trl.git@9f8725f7ac8e840f1304c10c4521fc3c38de8ca5 safeagents@git+https://github.com/huggingface/safeagents@5e683fa atif-scan==0.8.15 rich markdown-it-py mdurl pygments darkwing@${DARKWING_REPO}" \
    --model LiquidAI/LFM3-1.7B --trust-remote-code \
    --vllm-commit fac2ce2eb3633c44a104a66dbb30d0e6c7f4493e \
    --vllm-overlay "$LFM_OVERLAY/vllm/model_executor/models/lfm3.py" \
    --vllm-overlay "$LFM_OVERLAY/vllm/model_executor/models/registry.py" \
    --vllm-overlay "$LFM_OVERLAY/vllm/model_executor/layers/mamba/ops/causal_conv1d.py" \
    --vllm-extra-args=--trust-remote-code \
    --tool-call-parser qwen3_coder --reasoning-parser qwen3 --max-model-len 131072 \
    --run darkwing:darkwing:medium:300,hard:250 \
    --split FineEnvs/SmolDataEnvs-harbor-train --n-tasks 550 \
    --mix-split "harness-hub/traj2envs-rl@$TRAJ_REV:230" --max-output-tokens 32768 \
    --sandbox hf-sandbox --docker-image docker.io/ybelkada/env-data-agent-train:opencode-1.19.5 \
    --vllm-device 0 --train-device 1 \
    --max-inflight 48 --max-lora-rank 32 --max-loras 18 \
    --reward-key correctness,reward --num-generations 8 --gradient-accumulation-steps 4 --max-staleness 4 \
    --max-completion-length 16384 --agent-step-limit 17 --agent-timeout 600 --temperature 0.8 \
    --lora-r 32 --lora-target-modules all-linear --learning-rate 1e-5 --tool-efficiency-weight 0.1 \
    --token-budget 65536 \
    --safeagents --safeagents-plugin /outputs/atif_smoldataenvs.py:checks --safeagents-plugin /outputs/atif_traj2envs.py:checks \
    --max-steps "$MAX_STEPS" --save-steps 10 --save-total-limit 0
