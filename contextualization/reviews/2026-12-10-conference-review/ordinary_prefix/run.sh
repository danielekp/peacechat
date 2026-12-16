#!/usr/bin/env bash
# Phase 1 only. No optimizer steps, uploads, downloads of models or edits to the existing build.
set -euo pipefail
(( $# == 0 )) || { echo "Usage: bash $0" >&2; exit 2; }
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../../.."
export PYTHONPATH="$PWD:$PWD/contextualization:$here"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_ENABLE_HF_TRANSFER=0
export WANDB_MODE=disabled CTX_TRACKING=0
unset RANK LOCAL_RANK WORLD_SIZE PYTHONOPTIMIZE
root=${TRAINING_ROOT:-/workspace/ctx_v2_build1_recovered}
inputs=${INPUT_ROOT:-/workspace/acl_review_2026-12-10/inputs}
work=${CONTROL_ROOT:-/workspace/ctx_ordinary_prefix_v1}
[[ -d "$root/arm_X/prepacked" ]] || { echo "Missing recovered X rows under $root." >&2; exit 1; }
mkdir -p "$here/results"
# Use a writable, non-truncating file for exclusive locks on shared storage.
exec 9>>"$here/results/.preflight.lock"
flock -n 9 || { echo "Another control check holds the lock." >&2; exit 1; }
uv sync --frozen --extra gpu --group dev
uv run --no-sync python "$here/prepare.py" --root "$root" --inputs "$inputs" --work "$work"
echo "Keep $work on the volume. Return $here/results/preflight.json in the next commit."
