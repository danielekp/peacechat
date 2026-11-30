#!/usr/bin/env bash
# Stage 3: one question-answering run on top of a stage-2 checkpoint, then its evaluation and clean-up.
#   s3_run.sh <variant 3a|3b> <ARM> <SEED> <LR_FRAC> <EPOCHS> [keep-final]
# Trainer: contextualization/followup/qa_sft.py (copy of scripts/chat_sft.py, diff in stage3/qa_sft.diff):
# fresh optimizer, learning rate = LR_FRAC x the pretraining rate, one micro-batch per step (8 rows x 2,048 tokens),
# saves at 25%, 50% and 100% of the run. Checkpoints are scored and deleted by s3_eval.py; logs, metas, hashes stay.
set -euo pipefail
cd /workspace/peacechat
VAR=$1; ARM=$2; SEED=$3; LRF=$4; EP=$5; KEEP=${6:-}
TAG="d24_full_s${SEED}"
FU_OUT=${FU_OUT:-/workspace/followup_2026-11}
CTX_EXP=${CTX_EXP:-/workspace/ctx_v2_build1_recovered}
export NANOCHAT_BASE_DIR="$FU_OUT/base/arm_${ARM}"
export PYTHONPATH="/workspace/peacechat${PYTHONPATH:+:$PYTHONPATH}"
RUN="qa_${VAR}_${ARM}_s${SEED}_lr${LRF}_e${EP}"
OUT="$FU_OUT/stage3/runs/$RUN"
PY="uv run --no-sync --env-file contextualization/.env python"
if [ -f "$OUT/DONE" ]; then echo "SKIP $RUN: already evaluated"; exit 0; fi
# the predictions of stage 1C must be frozen AND uploaded before any stage-3 evaluation exists
if [ ! -f "$FU_OUT/stage1/PREDICTIONS.FROZEN.json" ] || [ ! -f "$FU_OUT/stage1/PREDICTIONS.UPLOAD.json" ]; then
  echo "stage1/PREDICTIONS.parquet is not frozen and uploaded yet; no stage-3 run. Stopped."; exit 4
fi
mkdir -p "$OUT"
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc '0-9')
if [ "$free" -lt 36 ]; then echo "only ${free}G free; a QA run needs ~13G on top of the 20G reserve. Stopped."; exit 3; fi
ls "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$TAG"/model_*.pt >/dev/null
if ! ls "$NANOCHAT_BASE_DIR/qa_checkpoints/$RUN"/model_*.pt >/dev/null 2>&1; then
  $PY contextualization/followup/qa_sft.py --source sft --model-tag "$TAG" \
      --pretrain-meta "$CTX_EXP/arm_${ARM}/base_checkpoints/$TAG/meta_005524.json" \
      --train-jsonl "$FU_OUT/stage3/qa_${VAR}.jsonl" --epochs "$EP" --output-tag "$RUN" \
      --load-optimizer 0 --init-lr-frac "$LRF" \
      --device-batch-size 8 --max-seq-len 2048 --total-batch-size 16384 \
      --eval-every -1 --chatcore-every -1 --eval-tokens 1048576 --run dummy 2>&1 | tr '\r' '\n' > "$OUT/train.log"
  grep -E "QA run finished|Validation bpb|Total training time|Training mixture|Inherited|overrides" "$OUT/train.log" || true
fi
if [ "$KEEP" = "keep-final" ]; then
  $PY contextualization/followup/s3_eval.py run --tag "$RUN" --arm "$ARM" --seed "$SEED" --keep-final
else
  $PY contextualization/followup/s3_eval.py run --tag "$RUN" --arm "$ARM" --seed "$SEED"
fi
