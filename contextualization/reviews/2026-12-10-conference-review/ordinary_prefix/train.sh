#!/usr/bin/env bash
# Phase 2. Run on the persistent volume after run.sh succeeds.
set -euo pipefail
(( $# == 0 )) || { echo "Usage: bash $0" >&2; exit 2; }
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
inputs=$(realpath -m "${INPUT_ROOT:-/workspace/acl_review_2026-12-10/inputs}")
work=$(realpath -m "${CONTROL_ROOT:-/workspace/ctx_ordinary_prefix_v1}")
out="$here/results"
cd "$here/../../../.."
export PYTHONPATH="$PWD:$PWD/contextualization:$here:$PWD/contextualization/followup"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_ENABLE_HF_TRANSFER=0 MPLBACKEND=Agg
export WANDB_MODE=disabled CTX_TRACKING=0
unset RANK LOCAL_RANK WORLD_SIZE PYTHONOPTIMIZE WANDB_RUN_ID WANDB_RESUME TORCH_COMPILE_DISABLE
[[ -s "$out/preflight.json" && -f "$work/.ordinary-prefix-v1" && ! -L "$work/.ordinary-prefix-v1" ]] ||
    { echo "Missing preparation report or prepared control under $work. Use the original checkout and volume." >&2; exit 1; }
# Both locks must be writable and non-truncating on shared filesystems.
exec 9>>"$out/.preflight.lock"
flock -n 9 || { echo "Another control run holds the results lock." >&2; exit 1; }
exec 8<>"$work/.ordinary-prefix-v1"
flock -n 8 || { echo "Another control run holds the volume lock." >&2; exit 1; }
mkdir -p "$work/logs"
exec > >(tee -a "$work/logs/queue.log") 2>&1
echo "Starting ordinary-prefix training and scoring at $(date -u)."
uv sync --frozen --extra gpu --group dev
py=(uv run --no-sync python)
"${py[@]}" - <<'PY'
import torch
from smoke import check_device
from train_control import check_trainer

check_trainer()
check_device()
if "H100" not in torch.cuda.get_device_name():
    raise SystemExit("Select the original H100 environment")
PY
# As in the paraphrase evaluation, reuse local inputs and fetch missing archived files only.
fetch=("${py[@]}" "$here/../pod_handoff/fetch_inputs.py" --root "$inputs")
for run in {C,X}{1..3}; do
    dir="$inputs/archive/$run"
    if [[ ! -s "$dir/model_005524.pt" || ! -s "$dir/meta_005524.json" ]]; then
        "${fetch[@]}" --run "$run"
    fi
done
paths=(--work "$work" --inputs "$inputs" --output "$out")
"${py[@]}" "$here/score.py" validate "${paths[@]}"
"${py[@]}" "$here/train_control.py" --work "$work" --inputs "$inputs"
"${py[@]}" "$here/score.py" score "${paths[@]}" --batch-size 32
"${py[@]}" "$here/summarize.py" --output "$out"
[[ -s "$out/REPORT.md" ]] || { echo "Missing report." >&2; exit 1; }
echo "Complete. Keep $work and return $out in your next commit."
