#!/usr/bin/env bash
# Stage 0.1 acceptance: re-score the base checkpoints of arms C and R, seed 1, and compare with the stored
# <build>/eval/d24_full_s1/{beliefs,supp_beliefs}_arm<A>.csv (0.01 nats per item, 0.001 on the pass means).
set -euo pipefail
cd /workspace/peacechat
PY="uv run --no-sync --env-file contextualization/.env python"
B=${CTX_EXP:-/workspace/ctx_v2_build1_recovered}
O=${FU_OUT:-/workspace/followup_2026-11}/stage0/acceptance
rc=0
for arm in ${ARMS:-C R}; do
  $PY contextualization/followup/fu_eval.py score --ckpt-dir "$B/arm_$arm/base_checkpoints/d24_full_s1" --step 5524 \
      --arm "$arm" --out-dir "$O/arm_${arm}_s1" --batch-size 64 --hash-model
  $PY contextualization/followup/fu_eval.py compare --new "$O/arm_${arm}_s1" --arm "$arm" --seed 1 \
      --out-json "$O/compare_arm${arm}_s1.json" || rc=1
done
exit $rc
