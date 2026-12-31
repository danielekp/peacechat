#!/usr/bin/env bash
# Run from the repository root with the pod's existing environment.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../../.."
export PYTHONPATH="$PWD:$PWD/contextualization:$PWD/contextualization/followup:$here:$here/../qa_transfer:$here/../pod_handoff:$here/../ordinary_prefix/posttraining"
export WANDB_MODE=disabled CTX_TRACKING=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-180}" HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_XET=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset RANK LOCAL_RANK WORLD_SIZE PYTHONOPTIMIZE TORCH_COMPILE_DISABLE WANDB_RUN_ID WANDB_RESUME
if [[ -n ${VERIFY_PYTHON:-${TRANSFER_PYTHON:-}} ]]; then
    py=("${VERIFY_PYTHON:-$TRANSFER_PYTHON}")
else
    py=(uv run --no-sync)
    if [[ -n ${VIRTUAL_ENV:-} ]]; then
        py+=(--active)
    elif [[ ! -x .venv/bin/python && -z ${UV_PROJECT_ENVIRONMENT:-} ]]; then
        echo "Set VERIFY_PYTHON to the existing pod Python executable." >&2
        exit 1
    fi
    if [[ -f contextualization/.env ]]; then py+=(--env-file contextualization/.env); fi
    py+=(python)
fi
case "${1:-}" in
    test)
        export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
        exec "${py[@]}" -m unittest discover -s "$here" -p '*_test.py' -v ;;
    loader)
        shift
        exec "${py[@]}" "$here/loader_check.py" "$@" ;;
    history)
        shift
        exec "${py[@]}" "$here/history.py" "$@" ;;
    history-scan)
        shift
        exec "${py[@]}" "$here/history_scan.py" "$@" ;;
    *) exec "${py[@]}" "$here/verify.py" "$@" ;;
esac
