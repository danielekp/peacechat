#!/usr/bin/env bash
# Run ONE GPU job of the follow-up study while holding the build's training lock, the way the launchers do
# (flock on <build>/.full_training.lock). The volume is a network filesystem, where an exclusive flock needs a
# writable descriptor; it is opened in APPEND mode (the launchers use 9>), so nothing is truncated or written.
#   bash contextualization/followup/run_locked.sh <job-name> <command> [args...]
# Meant to be started inside tmux:  tmux new-session -d -s fu_<job> "bash .../run_locked.sh <job> ..."
# Log: $FU_OUT/logs/<job-name>.log ; markers: <job-name>.done / <job-name>.failed (exit code inside).
set -uo pipefail
cd /workspace/peacechat

export HF_HOME=/workspace/.cache/huggingface
export XDG_CACHE_HOME=/workspace/.cache
export HF_HUB_ENABLE_HF_TRANSFER=0
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
unset WANDB_RUN_ID WANDB_RESUME

CTX_EXP=${CTX_EXP:-/workspace/ctx_v2_build1_recovered}
FU_OUT=${FU_OUT:-/workspace/followup_2026-11}
export CTX_EXP FU_OUT
JOB=$1; shift
LOG="$FU_OUT/logs/$JOB.log"
mkdir -p "$FU_OUT/logs"
rm -f "$FU_OUT/logs/$JOB.done" "$FU_OUT/logs/$JOB.failed"

exec 9>>"$CTX_EXP/.full_training.lock"
if ! flock -n 9; then
  echo "$(date -u +%FT%TZ) lock held by another job; stopped." | tee -a "$LOG"
  echo "lock" > "$FU_OUT/logs/$JOB.failed"
  exit 1
fi
if pgrep -af '[s]cripts.base_train|[c]ontextualization/run_arm.py|[e]xposure_audit.py' >/dev/null; then
  echo "$(date -u +%FT%TZ) training or an exposure audit is running; stopped." | tee -a "$LOG"
  echo "busy" > "$FU_OUT/logs/$JOB.failed"
  exit 1
fi

{
  echo "=== $(date -u +%FT%TZ) job $JOB: $*"
  echo "    commit $(git rev-parse HEAD), free $(df -BG --output=avail /workspace | tail -1 | tr -d ' ')"
} >> "$LOG"
START=$(date +%s)
"$@" >> "$LOG" 2>&1
RC=$?
END=$(date +%s)
echo "=== $(date -u +%FT%TZ) job $JOB finished rc=$RC seconds=$((END-START))" >> "$LOG"
echo "$JOB,$START,$END,$((END-START)),$RC" >> "$FU_OUT/logs/gpu_jobs.csv"
if [ $RC -eq 0 ]; then echo "$RC" > "$FU_OUT/logs/$JOB.done"; else echo "$RC" > "$FU_OUT/logs/$JOB.failed"; fi
exit $RC
