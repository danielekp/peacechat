#!/usr/bin/env bash
# Stage 2: standard chat fine-tuning of one base checkpoint with scripts/chat_sft.py, UNMODIFIED, with its defaults.
#   s2_train.sh <ARM> <SEED>          (run through run_locked.sh / the queue)
# NANOCHAT_BASE_DIR = $FU_OUT/base/arm_<ARM> (symlinks to the build's base_checkpoints and tokenizer, plus the one
# identity_conversations.jsonl / words_alpha.txt used everywhere). Output: <base>/chatsft_checkpoints/d24_full_s<S>/.
set -euo pipefail
cd /workspace/peacechat
ARM=$1; SEED=$2; TAG="d24_full_s${SEED}"
FU_OUT=${FU_OUT:-/workspace/followup_2026-11}
export NANOCHAT_BASE_DIR="$FU_OUT/base/arm_${ARM}"
export WANDB_MODE=online WANDB_DIR="$FU_OUT/wandb_runs"
mkdir -p "$WANDB_DIR"
OUTD="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$TAG"
if ls "$OUTD"/model_*.pt >/dev/null 2>&1; then
  echo "SKIP: $OUTD already holds a fine-tuned model"; exit 0
fi
test -L "$NANOCHAT_BASE_DIR/base_checkpoints" && test -L "$NANOCHAT_BASE_DIR/tokenizer"
test -f "$NANOCHAT_BASE_DIR/base_checkpoints/$TAG/model_005524.pt"
test -f "$NANOCHAT_BASE_DIR/base_checkpoints/$TAG/optim_005524_rank0.pt"
echo "85a6a96342b88addeb1b8267933c47a6e3ceb1dfc07b305b805fd7ff8106878e  $NANOCHAT_BASE_DIR/identity_conversations.jsonl" | sha256sum -c -
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc '0-9')
if [ "$free" -lt 32 ]; then echo "only ${free}G free; a fine-tuned checkpoint needs ~10G on top of the 20G reserve. Stopped."; exit 3; fi
echo "chat_sft: arm $ARM seed $SEED, base dir $NANOCHAT_BASE_DIR, free ${free}G"
uv run --no-sync --env-file contextualization/.env python -m scripts.chat_sft \
    --model-tag "$TAG" --run "ctx_${ARM}_${TAG}_sft"
ls -la "$OUTD"
