#!/usr/bin/env bash
# After a pod restart (tmux and every job are gone): put interrupted jobs back and restart the queue runners.
#   bash contextualization/followup/resume_queue.sh
# Jobs are resumable by construction (write-once outputs are skipped; a fine-tuning that left no model is rerun).
set -euo pipefail
cd /workspace/peacechat
FU_OUT=${FU_OUT:-/workspace/followup_2026-11}
for q in queue queue_cpu; do
  Q="$FU_OUT/$q"
  [ -d "$Q" ] || continue
  if [ "$q" = queue ]; then sess=fu_queue; runner=queue_runner.sh; else sess=fu_cpu; runner=queue_runner_cpu.sh; fi
  if tmux has-session -t "$sess" 2>/dev/null; then echo "$sess is running; left alone"; continue; fi
  for j in "$Q"/running/*.job; do
    [ -e "$j" ] || continue
    echo "$(date -u +%FT%TZ) re-queued after restart: $(basename "$j")" | tee -a "$Q/runner.log"
    mv "$j" "$Q/pending/"
  done
  rm -f "$Q/HALTED"
  if [ "$q" = queue ] || ls "$Q"/pending/*.job >/dev/null 2>&1; then
    tmux new-session -d -s "$sess" "bash contextualization/followup/$runner"
    echo "started $sess"
  fi
done
tmux ls
