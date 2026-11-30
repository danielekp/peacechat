#!/usr/bin/env bash
# Stage 2, after one fine-tuning (GPU part): model sha256, raw passes, chat probes, sampled answers, then the stock
# `scripts/chat_eval.py -i sft` on all six tasks, then delete the optimizer shard this job created and write the manifest.
#   s2_post.sh <ARM> <SEED>        (through the queue / run_locked.sh)
# The upload is a separate, network-only step:  s2_post.py upload --arm A --seed S
set -euo pipefail
cd /workspace/peacechat
ARM=$1; SEED=$2; TAG="d24_full_s${SEED}"
FU_OUT=${FU_OUT:-/workspace/followup_2026-11}
export NANOCHAT_BASE_DIR="$FU_OUT/base/arm_${ARM}"
PY="uv run --no-sync --env-file contextualization/.env python"
OUT="$FU_OUT/stage2/${ARM}_s${SEED}"
mkdir -p "$OUT"
$PY contextualization/followup/s2_post.py score --arm "$ARM" --seed "$SEED"
if [ ! -f "$OUT/chat_eval.json" ]; then
  uv run --no-sync --env-file contextualization/.env python -m scripts.chat_eval -i sft -g "$TAG" 2>&1 | tr '\r' '\n' | grep -v '^.\[KRank' > "$OUT/chat_eval.log"
  $PY contextualization/followup/s2_post.py parse-eval --arm "$ARM" --seed "$SEED" --log "$OUT/chat_eval.log"
fi
$PY contextualization/followup/s2_post.py finish --arm "$ARM" --seed "$SEED"
