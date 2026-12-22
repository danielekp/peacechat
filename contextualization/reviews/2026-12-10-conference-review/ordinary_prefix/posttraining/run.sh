#!/usr/bin/env bash
# Matched O and X post-training. No pretraining, uploads or optimizer checkpoints.
set -euo pipefail
(( $# == 0 )) || { echo "Usage: bash $0" >&2; exit 2; }
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../../../.."
control=$(realpath -m "${CONTROL_ROOT:-/workspace/ctx_ordinary_prefix_v1}")
work=$(realpath -m "${POST_ROOT:-/workspace/ctx_ordinary_post_v1}")
inputs=$(realpath -m "${INPUT_ROOT:-/workspace/acl_review_2026-12-10/inputs}")
scratch=$(realpath -m "${POST_SCRATCH:-/tmp}")
out="$here/results"
export PYTHONPATH="$PWD:$PWD/contextualization:$here:$here/..:$PWD/contextualization/followup"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_ENABLE_HF_TRANSFER=0 MPLBACKEND=Agg
export WANDB_MODE=disabled CTX_TRACKING=0 HF_HUB_DOWNLOAD_TIMEOUT=180
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$scratch/ctx-ordinary-arrow-$UID}"
unset RANK LOCAL_RANK WORLD_SIZE PYTHONOPTIMIZE TORCH_COMPILE_DISABLE WANDB_RUN_ID WANDB_RESUME
[[ -f "$control/.ordinary-prefix-v1" && ! -L "$control/.ordinary-prefix-v1" ]] ||
    { echo "Missing prepared O volume at $control." >&2; exit 1; }
mkdir -p "$out" "$scratch"
# Writable, non-truncating locks also work on shared pod volumes.
exec 9>>"$out/.post.lock"
flock -n 9 || { echo "This results directory is in use." >&2; exit 1; }
exec 8<>"$control/.ordinary-prefix-v1"
flock -n 8 || { echo "Another job is using the O checkpoints." >&2; exit 1; }
for seed in 1 2 3; do
    folder="$control/arm_O/base_checkpoints/d24_ordinary_s$seed"
    [[ -s "$folder/model_005524.pt" && -s "$folder/meta_005524.json" ]] ||
        { echo "Missing O$seed under $folder. Restore the original volume." >&2; exit 1; }
done
uv sync --frozen --extra gpu --group dev
py=(uv run --no-sync python)
"${py[@]}" - <<'PY'
import torch
from smoke import check_device
check_device()
if "H100" not in torch.cuda.get_device_name():
    raise SystemExit("Use the H100 environment from the original study.")
print(f"Verified {torch.cuda.get_device_name()} with BF16 and Flash Attention 3.")
PY
for run in X1 X2 X3; do
    folder="$inputs/archive/$run"
    if [[ ! -s "$folder/model_005524.pt" || ! -s "$folder/meta_005524.json" ]]; then
        "${py[@]}" "$here/../../pod_handoff/fetch_inputs.py" --root "$inputs" --run "$run"
    fi
done
paths=(--inputs "$inputs" --work "$work" --output "$out")
queue=("${py[@]}" "$here/post_queue.py")
"${queue[@]}" setup "${paths[@]}" --control "$control" --scratch "$scratch"
exec > >(tee -a "$work/logs/queue.log") 2>&1
export NANOCHAT_BASE_DIR="$work"
echo "Checking post-training inputs and scores at $(date -u)."
"${py[@]}" "$here/prepare_inputs.py" "${paths[@]}"
"${py[@]}" "$here/post_score.py" validate "${paths[@]}"
"${queue[@]}" run "${paths[@]}" --control "$control" --scratch "$scratch"
"${py[@]}" "$here/post_report.py" --output "$out"
[[ -s "$out/REPORT.md" && -s "$out/summary.csv" && -s "$out/breakdown.csv" ]]
echo "Post-training and evaluation complete. Return $out in your next commit."
