#!/usr/bin/env bash
# Stage 4 analyses (CPU only; reads stored outputs). Usage: s4_run.sh        (FU_SEEDS=1 for a single-seed preview)
set -euo pipefail
cd /workspace/peacechat
PY="uv run --no-sync python"
F=contextualization/followup
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
OUT=${S4_OUT:-stage4}
# 4A: frozen scores against release
$PY $F/s4_analyze.py --variant 3b
$PY $F/s4_analyze.py --variant 3a
# 4B: the measurements of 1B and 1C on the chat checkpoints and on the chosen 3b checkpoints (identical statements)
for fam in sft qa3b; do
  $PY $F/s1b_analyze.py --prefix $fam --out $OUT --tag 4B_${fam}_own
  $PY $F/s1b_analyze.py --prefix $fam --out $OUT --tag 4B_${fam}_base --dirs base
  $PY $F/s1c_analyze.py --prefix $fam --out $OUT --tag 4C_${fam} --s1-layer 21 --s3-layer 5
  $PY $F/s4b_transfer.py --desc $fam
done
echo "stage 4 analyses complete"
