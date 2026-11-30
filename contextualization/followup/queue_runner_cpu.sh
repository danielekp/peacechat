#!/usr/bin/env bash
# Sequential queue for NETWORK/CPU-only jobs of the follow-up study (uploads); no GPU, no lock. Same mechanics as queue_runner.sh.
#   tmux new-session -d -s fu_cpu "bash contextualization/followup/queue_runner_cpu.sh"   (enqueue with FU_QUEUE=queue_cpu)
# Jobs are files  $FU_OUT/queue/pending/<NNN>_<name>.job  holding ONE shell command line; they run in name order
# through run_locked.sh (log: logs/<NNN>_<name>.log). A finished job moves to queue/done/, a failed one to
# queue/failed/ and the runner STOPS (later jobs may depend on it); `touch queue/STOP` stops it after the current
# job. An empty queue is polled every 20 s. Enqueue with:  fu_enqueue <name> <command...>  (see enqueue.sh).
set -uo pipefail
cd /workspace/peacechat
FU_OUT=${FU_OUT:-/workspace/followup_2026-11}
Q="$FU_OUT/queue_cpu"
mkdir -p "$Q/pending" "$Q/running" "$Q/done" "$Q/failed"
echo "$(date -u +%FT%TZ) queue runner started (pid $$)" >> "$Q/runner.log"
while true; do
  if [ -f "$Q/STOP" ]; then echo "$(date -u +%FT%TZ) STOP file found; runner exits" >> "$Q/runner.log"; exit 0; fi
  job=$(ls "$Q/pending" 2>/dev/null | grep '\.job$' | sort | head -1)
  if [ -z "$job" ]; then sleep 20; continue; fi
  name="${job%.job}"
  mv "$Q/pending/$job" "$Q/running/$job"
  cmd=$(cat "$Q/running/$job")
  echo "$(date -u +%FT%TZ) start $name: $cmd" >> "$Q/runner.log"
  bash contextualization/followup/run_nolock.sh "$name" bash -c "$cmd"
  rc=$?
  if [ $rc -eq 0 ]; then
    mv "$Q/running/$job" "$Q/done/$job"
    echo "$(date -u +%FT%TZ) done  $name" >> "$Q/runner.log"
  else
    mv "$Q/running/$job" "$Q/failed/$job"
    echo "$(date -u +%FT%TZ) FAILED $name rc=$rc; runner stops" >> "$Q/runner.log"
    touch "$Q/HALTED"
    exit 1
  fi
done
