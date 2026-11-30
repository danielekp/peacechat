#!/usr/bin/env bash
# enqueue.sh <name> <command line...>   -> $FU_OUT/queue/pending/<NNN>_<name>.job (NNN = next free number)
set -euo pipefail
FU_OUT=${FU_OUT:-/workspace/followup_2026-11}
Q="$FU_OUT/${FU_QUEUE:-queue}"
mkdir -p "$Q/pending" "$Q/running" "$Q/done" "$Q/failed"
name=$1; shift
last=$(ls "$Q/pending" "$Q/running" "$Q/done" "$Q/failed" 2>/dev/null | grep -oE '^[0-9]{3}' | sort -n | tail -1 || true)
n=$(printf "%03d" $((10#${last:-0} + 1)))
echo "$*" > "$Q/pending/${n}_${name}.job.tmp"
mv "$Q/pending/${n}_${name}.job.tmp" "$Q/pending/${n}_${name}.job"
echo "${n}_${name}"
