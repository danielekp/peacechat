#!/usr/bin/env bash
# One process per GPU. Run from any directory in the checkout.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../../.."
export PYTHONPATH="$PWD:$PWD/contextualization:$PWD/contextualization/followup:$here:$here/../pod_handoff:$here/../ordinary_prefix/posttraining"
export WANDB_MODE=disabled CTX_TRACKING=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-180}" HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_XET=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE PYTHONOPTIMIZE TORCH_COMPILE_DISABLE WANDB_RUN_ID WANDB_RESUME
if [[ -n ${TRANSFER_PYTHON:-} ]]; then
    py=("$TRANSFER_PYTHON")
else
    # Do not download or rebuild the CUDA environment on a nearly full disk.
    if [[ ! -x .venv/bin/python && -z ${VIRTUAL_ENV:-} && -z ${UV_PROJECT_ENVIRONMENT:-} ]]; then
        echo "Use the existing pod environment. Set TRANSFER_PYTHON to its Python executable." >&2
        exit 1
    fi
    py=(uv run --no-sync)
    if [[ -n ${VIRTUAL_ENV:-} ]]; then py+=(--active); fi
    if [[ -f contextualization/.env ]]; then py+=(--env-file contextualization/.env); fi
    py+=(python)
fi
if [[ ${1:-} == test ]]; then
    export CUDA_VISIBLE_DEVICES=""
    if [[ -d "${TRANSFER_ROOT:-/workspace/ctx_qa_transfer_v1}/data" && -z ${QA_TRANSFER_INPUTS:-} ]]; then
        export QA_TRANSFER_INPUTS="${TRANSFER_ROOT:-/workspace/ctx_qa_transfer_v1}"
    fi
    exec "${py[@]}" -m unittest discover -s "$here" -v
fi
exec "${py[@]}" "$here/transfer_queue.py" "$@"
