#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
RUN_ROOT=/path/on/persistent/volume bash run_pod.sh
Optional: FRAME_BATCH=8 NEUTRAL_BATCH=16. After CUDA OOM, lower the relevant
batch size and rerun. Completed runs are verified. Neutral partial runs resume
with the same batch size, or start a separate working directory at the new size.
HELP
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (($#)); then usage >&2; exit 2; fi
: "${RUN_ROOT:?Set RUN_ROOT to a persistent run directory}"
frame_batch=${FRAME_BATCH:-8}
neutral_batch=${NEUTRAL_BATCH:-16}
if ! [[ $frame_batch =~ ^[1-9][0-9]*$ && $neutral_batch =~ ^[1-9][0-9]*$ ]]; then
    echo 'FRAME_BATCH and NEUTRAL_BATCH must be positive integers.' >&2; exit 2
fi
mkdir -p "$RUN_ROOT"
base=$(realpath "$RUN_ROOT")
pod=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
review=$(dirname "$pod")
cd "$pod/../../../.."
repo=$PWD
data=$base/inputs
out=$base/results
work=$base/work
archive=$data/archive
tok=$data/tokenizer
build=$data/ctx_v2_build1_recovered
split=$build/followup_2026-11/stage3/split_3b.json
mkdir -p "$out/frames" "$out/neutral" "$out/provenance" "$work"
exec 9>"$base/runner.lock"
flock -n 9 || { echo "Another runner is using $base" >&2; exit 1; }
session=$(mktemp -d "$out/provenance/$(date -u +%Y%m%dT%H%M%SZ).XXXXXX")
exec > >(tee "$session/run.log") 2>&1
export PYTHONPATH="$repo:$repo/contextualization:$repo/contextualization/followup"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
unset PYTHONOPTIMIZE
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then git rev-parse HEAD > "$session/git-head.txt"; fi
printf 'FRAME_BATCH=%s\nNEUTRAL_BATCH=%s\n' "$frame_batch" "$neutral_batch" > "$session/batches.txt"
uv sync --frozen --extra gpu --group dev
py=(uv run --no-sync python)
"${py[@]}" - "$session" <<'PY'
import importlib.metadata as md, json, platform, sys
from pathlib import Path
import torch
from nanochat.common import COMPUTE_DTYPE
from nanochat.flash_attention import USE_FA3
p = Path(sys.argv[1])
if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported() and COMPUTE_DTYPE == torch.bfloat16):
    raise SystemExit('A CUDA device with native BF16 compute is required')
runtime = dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
               dtype=str(COMPUTE_DTYPE), use_fa3=USE_FA3, matmul_precision=torch.get_float32_matmul_precision())
print(runtime)
(p/'runtime.json').write_text(json.dumps(runtime, sort_keys=True, indent=2)+'\n')
(p/'packages.txt').write_text('\n'.join(sorted(f"{d.metadata['Name']}=={d.version}" for d in md.distributions()))+'\n')
PY
if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$session/gpu.csv"; fi
"${py[@]}" "$pod/fetch_inputs.py" --root "$data" --shared

# Compare a newly reconstructed transfer manifest byte-for-byte before using it.
frames_ready=true
if ! "${py[@]}" "$pod/fetch_inputs.py" --root "$data" --run X1 --eval-only ||
   ! "${py[@]}" "$pod/build_transfer.py" "$archive" "$tok" "$build/manifest.csv.gz" "$session/transfer.rebuilt.jsonl" ||
   ! cmp "$session/transfer.rebuilt.jsonl" "$pod/transfer.jsonl"; then
    frames_ready=false; echo 'Transfer manifest verification failed; neutral scoring will continue.' >&2
fi

frame_receipt() {
    "${py[@]}" - "$review" "$archive" "$1" "$2" "$session/runtime.json" <<'PY'
import csv, hashlib, json, math, sys
from pathlib import Path
review, archive, run, file, runtime = sys.argv[1:]
review, archive, file = Path(review), Path(archive), Path(file)
arm, seed = run[0], int(run[1:])
def sha(file): return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def records(path): return [json.loads(s) for s in path.read_text().splitlines()]
pilot, transfer = review/'fresh-frame-pilot.jsonl', review/'pod_handoff/transfer.jsonl'
expected = {(r['fact_id'],'lexical',c,r['original_item_sha256']) for r in records(pilot) for c in r['contexts']}
expected |= {(r['fact_id'],'transfer',r['condition'],r['original_item_sha256']) for r in records(transfer)}
with file.open() as f: rows = list(csv.DictReader(f))
keys = {(r['fact_id'],r['study'],r['condition'],r['original_item_sha256']) for r in rows}
if len(rows) != 632 or len(keys) != len(rows) or keys != expected: raise ValueError(f'{run}: frame coverage mismatch')
for row in rows:
    if row['arm'] != arm or int(row['seed']) != seed: raise ValueError(f'{run}: frame identity mismatch')
    for scope in ('full','answer'):
        v, c, m = (float(row[f'{side}_{scope}']) for side in ('value','competing','margin'))
        if not math.isfinite(m) or not math.isclose(v-c, m, abs_tol=1e-8): raise ValueError(f'{run}: invalid margin')
meta = archive/run/'eval'/f'beliefs_arm{arm}.meta.json'
record = json.loads(meta.read_text())
print(json.dumps(dict(run=run, rows=len(rows), csv_sha256=sha(file), archive_meta_sha256=sha(meta),
    model_sha256=record['checkpoint']['model_sha256'], tokenizer_sha256=record['tokenizer']['tokenizer_sha256'],
    pilot_sha256=sha(pilot), transfer_sha256=sha(transfer), scorer_sha256=sha(review/'pod_handoff/score_frames.py'),
    runtime=json.loads(Path(runtime).read_text())),sort_keys=True))
PY
}

run_frames() {
    local name=$1 arm=${1:0:1} seed=${1:1} file="$out/frames/$1.csv" receipt="$out/frames/$1.receipt.json"
    local args=("$arm" "$archive" "$tok" --seed "$seed")
    "${py[@]}" "$pod/score_frames.py" "${args[@]}" --validate-only || return 1
    if [[ -f $receipt ]]; then
        frame_receipt "$name" "$file" > "$session/$name.receipt" && cmp "$session/$name.receipt" "$receipt" || return 1
        echo "Verified completed frames for $name"; return 0
    fi
    "${py[@]}" "$pod/score_frames.py" "${args[@]}" --checkpoint "$archive/$name" --batch-size "$frame_batch" --output "$work/$name.frames.csv" || return 1
    frame_receipt "$name" "$work/$name.frames.csv" > "$session/$name.receipt" || return 1
    mv "$work/$name.frames.csv" "$file" && cp "$session/$name.receipt" "$receipt.tmp" && mv "$receipt.tmp" "$receipt"
}

run_neutral() {
    local name=$1 arm=${1:0:1} seed=${1:1} final="$out/neutral/$1" batch=$neutral_batch
    local target="$work/neutral-$name-b$batch"
    local args=("$arm" "$archive" "$tok" "$split" --seed "$seed")
    if [[ -d $final ]]; then
        target=$final
        batch=$("${py[@]}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["batch_size"])' "$final/run.json") || return 1
    fi
    "${py[@]}" "$pod/score_neutral.py" "${args[@]}" --validate-only || return 1
    "${py[@]}" "$pod/score_neutral.py" "${args[@]}" --checkpoint "$archive/$name" --output "$target" --batch-size "$batch" || return 1
    if [[ $target != "$final" ]]; then mv "$target" "$final" || return 1; fi
}

frame_fails=0
neutral_fails=0
for seed in 1 2 3; do
    for arm in C X R E; do
        name=$arm$seed
        if ! "${py[@]}" "$pod/fetch_inputs.py" --root "$data" --run "$name"; then
            neutral_fails=$((neutral_fails + 1)); if [[ $arm == [CX] ]]; then frame_fails=$((frame_fails + 1)); fi
            continue
        fi
        if [[ $arm == [CX] && $frames_ready == true ]] && ! run_frames "$name"; then
            frame_fails=$((frame_fails + 1)); echo "$name frames failed. After CUDA OOM lower FRAME_BATCH and rerun." >&2
        fi
        if ! run_neutral "$name"; then
            neutral_fails=$((neutral_fails + 1)); echo "$name neutral scoring failed. After CUDA OOM lower NEUTRAL_BATCH and rerun." >&2
        fi
    done
done
status=0
if [[ $frames_ready == true && $frame_fails == 0 ]]; then "${py[@]}" "$pod/analyze_frames.py" "$out" || status=1; else status=1; fi
if ((neutral_fails == 0)); then "${py[@]}" "$pod/analyze_neutral.py" "$out" || status=1; else status=1; fi
printf 'Frame run failures: %s. Neutral run failures: %s. Results: %s\n' "$frame_fails" "$neutral_fails" "$out"
exit "$status"
