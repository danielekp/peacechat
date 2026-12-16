#!/usr/bin/env bash
# Single GPU inference. Run again to resume at the next unverified checkpoint.
set -euo pipefail

if (($#)); then
    echo "Usage: [INPUT_ROOT=/path/to/inputs] [BATCH=32] bash $0" >&2
    exit 2
fi
batch=${BATCH:-32}
[[ $batch =~ ^[1-9][0-9]*$ ]] || { echo "BATCH must be a positive integer." >&2; exit 2; }
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
inputs=$(realpath -m "${INPUT_ROOT:-/workspace/acl_review_2026-12-10/inputs}")
out="$here/results"
cd "$here/../../../.."
export PYTHONPATH="$PWD:$PWD/contextualization:$PWD/contextualization/followup"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg HF_HUB_ENABLE_HF_TRANSFER=0
unset PYTHONOPTIMIZE

mkdir -p "$out"
# Lock the output directory itself. No lock file or logs to commit.
exec 9<"$out"
flock -n 9 || { echo "Cannot lock $out. Check for another running evaluation." >&2; exit 1; }
uv sync --frozen --extra gpu --group dev
py=(uv run --no-sync python)
"${py[@]}" - <<'PY'
import torch
from nanochat.common import COMPUTE_DTYPE

if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        and COMPUTE_DTYPE == torch.bfloat16):
    raise SystemExit("Select a CUDA device with native BF16 support and BF16 compute.")
print(f"Using {torch.cuda.get_device_name()} with PyTorch {torch.__version__}, CUDA {torch.version.cuda}")
PY

# Read-only inventory for a separate, possible training study. It never gates inference.
"${py[@]}" "$here/check_training_inputs.py" \
    --root "${TRAINING_ROOT:-/workspace/ctx_v2_build1_recovered}" \
    --output "$out/training_inputs.json" || echo "Optional training inventory failed. Continuing." >&2

# The evaluator checks the pinned tokenizer, checkpoint and metadata hashes.
fetch=("${py[@]}" "$here/../pod_handoff/fetch_inputs.py" --root "$inputs")
if [[ ! -s "$inputs/tokenizer/tokenizer.pkl" ]]; then
    "${fetch[@]}" --shared
fi
"${py[@]}" "$here/evaluate.py" validate --inputs "$inputs"
for run in {C,R,X,E}{1..3}; do
    dir="$inputs/archive/$run"
    if [[ ! -s "$dir/model_005524.pt" || ! -s "$dir/meta_005524.json" ]]; then
        "${fetch[@]}" --run "$run"
    fi
done

"${py[@]}" "$here/evaluate.py" score --inputs "$inputs" --output "$out" --batch-size "$batch"
[[ -s "$out/REPORT.md" ]] || { echo "Evaluation did not produce REPORT.md." >&2; exit 1; }
echo "Complete. Review $out/REPORT.md and include the results directory in your next commit."
