#!/usr/bin/env bash
# Stage 3 as resumable chains (each run is skipped when its DONE marker exists; rerun the chain after any interruption).
#   s3_chain.sh seed1    baseline dev set (C, R) -> C/R sweep 3a -> choose 3a (extend downward if every fraction damaged
#                        the dev set) -> C/R sweep 3b (100% saves kept) -> choose 3b -> activation pass on the chosen 3b
#                        checkpoints of C and R -> drop the kept saves -> X/E, every configuration, both variants
#                        (chosen 3b: activation pass, then drop)
#   s3_chain.sh final    chosen configurations on seeds 2 and 3, all arms (3b: activation pass, then drop)
# The rules never look at X or E: `s3_sweep.py select` reads arms C and R of seed 1 only.
set -euo pipefail
cd /workspace/peacechat
FU_OUT=${FU_OUT:-/workspace/followup_2026-11}
PY="uv run --no-sync --env-file contextualization/.env python"
F=contextualization/followup
KEEP_LAYERS=${KEEP_LAYERS:-5,8,11,16,21,23}

run_phase() {   # $1 = phase name of s3_sweep.py runs
  $PY $F/s3_sweep.py runs --phase "$1" | grep -E '^3[ab] ' | while read -r var arm seed lrf ep keep; do
    if [ "$keep" = keep-final ]; then bash $F/s3_run.sh "$var" "$arm" "$seed" "$lrf" "$ep" keep-final </dev/null
    else bash $F/s3_run.sh "$var" "$arm" "$seed" "$lrf" "$ep" </dev/null; fi
  done
}

acts_chosen_3b() {   # $@ = "<arm>:<seed>" pairs; activation sets of the chosen 3b checkpoints, then the save is dropped
  for pair in "$@"; do
    arm=${pair%%:*}; seed=${pair##*:}
    line=$($PY $F/s3_sweep.py chosen --variant 3b --seeds "$seed" | grep -E "^$arm $seed ")
    tag=$(echo "$line" | awk '{print $3}'); step=$(echo "$line" | awk '{print $4}')
    name="qa3b_${arm}_s${seed}"
    dir="$FU_OUT/base/arm_${arm}/qa_checkpoints/$tag"
    if [ ! -f "$FU_OUT/stage1/runs/$name.json" ]; then
      test -f "$dir/model_$(printf '%06d' "$step").pt"
      $PY $F/s1_ckpt.py --name "$name" --ckpt-dir "$dir" --step "$step" --arm "$arm" --base-name "base_${arm}_s${seed}" \
          --keep-layers "$KEEP_LAYERS" </dev/null
    fi
    $PY $F/s3_eval.py drop --tag "$tag" --arm "$arm" </dev/null
  done
}

drop_all_kept() {   # remove every remaining QA model file of the given arms (non-chosen 3b saves)
  for arm in "$@"; do
    for d in "$FU_OUT/base/arm_${arm}/qa_checkpoints"/*/; do
      [ -d "$d" ] || continue
      $PY $F/s3_eval.py drop --tag "$(basename "$d")" --arm "$arm" </dev/null
    done
  done
}

case "$1" in
  seed1)
    for arm in C R; do $PY $F/s3_eval.py baseline --arm "$arm" --seed 1 </dev/null; done
    run_phase cr-3a
    $PY $F/s3_sweep.py select --variant 3a --overwrite </dev/null
    if $PY -c "import json,sys; d=json.load(open('$FU_OUT/stage3/SELECTED_3a.json')); sys.exit(0 if d['all_initial_fractions_damage_dev'] else 1)"; then
      echo "every initial fraction damaged the development set in arm C: extending the 3a sweep downward (0.005, 0.001)"
      run_phase extend-3a
      $PY $F/s3_sweep.py select --variant 3a --overwrite </dev/null
    fi
    run_phase cr-3b
    $PY $F/s3_sweep.py select --variant 3b --overwrite </dev/null
    acts_chosen_3b C:1 R:1
    drop_all_kept C R
    run_phase xe
    acts_chosen_3b X:1 E:1
    drop_all_kept X E
    $PY $F/s3_sweep.py table </dev/null > "$FU_OUT/stage3/sweep_seed1.txt"
    ;;
  final)
    run_phase final
    acts_chosen_3b C:2 R:2 X:2 E:2 C:3 R:3 X:3 E:3
    drop_all_kept C R X E
    ;;
  *) echo "usage: s3_chain.sh seed1|final"; exit 2 ;;
esac
echo "s3_chain $1 complete"
