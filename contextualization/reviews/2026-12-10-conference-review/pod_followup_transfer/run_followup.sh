#!/usr/bin/env bash
# Forward-scoring follow-up: R and E on the published crossed prompts, and all four arms on the frozen
# new-report versus identical-bare-claim manifest. Resumable: completed checkpoints are verified and skipped.
set -euo pipefail

usage() {
    cat <<'HELP'
RUN_ROOT=/persistent/new/dir INPUT_ROOT=/persistent/inputs PREVIOUS_RESULTS=/previous/run/results \
    bash run_followup.sh [score|report|all]
INPUT_ROOT holds tokenizer/, ctx_v2_build1_recovered/ and archive/ as staged by pod_handoff/fetch_inputs.py.
Missing inputs are fetched at their pinned revisions. PREVIOUS_RESULTS is optional: without verified C and X
frame scores from the previous run, the analysis uses this run's own rescoring of those rows.
Optional: BATCH=8. Stage "report" needs no GPU.
HELP
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
stage=${1:-all}
if [[ $stage != score && $stage != report && $stage != all ]]; then usage >&2; exit 2; fi
: "${RUN_ROOT:?Set RUN_ROOT to a dedicated persistent directory}"
batch=${BATCH:-8}
[[ $batch =~ ^[1-9][0-9]*$ ]] || { echo 'BATCH must be a positive integer.' >&2; exit 2; }
mkdir -p "$RUN_ROOT"
base=$(realpath "$RUN_ROOT")
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
review=$(dirname "$here")
pod=$review/pod_handoff
cd "$here/../../../.."
repo=$PWD
data=$(realpath -m "${INPUT_ROOT:-$base/inputs}")
previous=${PREVIOUS_RESULTS:-}
out=$base/results
archive=$data/archive
tok=$data/tokenizer
build=$data/ctx_v2_build1_recovered
mkdir -p "$out/provenance" "$data"
exec 9>"$base/runner.lock"
flock -n 9 || { echo "Another runner is using $base" >&2; exit 1; }
session=$(mktemp -d "$out/provenance/$(date -u +%Y%m%dT%H%M%SZ).XXXXXX")
exec > >(tee "$session/run.log") 2>&1
export PYTHONPATH="$repo:$repo/contextualization:$repo/contextualization/followup"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export HF_HUB_ENABLE_HF_TRANSFER=0   # the locked environment has no hf_transfer package
unset PYTHONOPTIMIZE
git rev-parse HEAD > "$session/git-head.txt"
git status --short > "$session/git-status.txt"
printf 'stage=%s\nBATCH=%s\nINPUT_ROOT=%s\nPREVIOUS_RESULTS=%s\n' "$stage" "$batch" "$data" "$previous" > "$session/settings.txt"
uv sync --frozen --extra gpu --group dev
py=(uv run --no-sync python)
runs=(C1 X1 R1 E1 C2 X2 R2 E2 C3 X3 R3 E3)

if [[ $stage != report ]]; then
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
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$session/gpu.csv"

    # Pinned inputs: verify what is staged, fetch only what is missing. Weight bytes are hashed by the scorer.
    "${py[@]}" "$pod/fetch_inputs.py" --root "$data" --shared --verify-only ||
        "${py[@]}" "$pod/fetch_inputs.py" --root "$data" --shared
    for name in "${runs[@]}"; do
        if [[ -f $archive/$name/model_005524.pt && -f $archive/$name/meta_005524.json ]]; then
            "${py[@]}" "$pod/fetch_inputs.py" --root "$data" --run "$name" --eval-only --verify-only
        else
            "${py[@]}" "$pod/fetch_inputs.py" --root "$data" --run "$name"
        fi
    done

    # Both manifests are rebuilt from their rules and must equal the frozen copies before any scoring.
    "${py[@]}" "$pod/build_transfer.py" "$archive" "$tok" "$build/manifest.csv.gz" "$session/transfer.rebuilt.jsonl"
    cmp "$session/transfer.rebuilt.jsonl" "$pod/transfer.jsonl"
    "${py[@]}" "$here/build_manifest.py" "$archive" "$tok" "$build/manifest.csv.gz" "$session/rebuilt"
    for f in subjects.csv selection.json novelty-audit.json example.json; do cmp "$session/rebuilt/$f" "$here/$f"; done
    cmp <(gzip -dc "$session/rebuilt/manifest.jsonl.gz") <(gzip -dc "$here/manifest.jsonl.gz")
    echo 'Rebuilt manifests equal the frozen copies.'

    complete() {   # a receipt whose inputs, code and output checksums all still hold
        "${py[@]}" - "$out" "$1" "$here" "$batch" <<'PY'
import hashlib, json, sys
from pathlib import Path
out, name, here, batch = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
path = out / 'receipts' / f'{name}.json'
if not path.exists(): sys.exit(1)
r = json.loads(path.read_text())
ok = (r['scorer_sha256'] == sha(here / 'score_followup.py') and r['batch_size'] == batch and
      r['manifest_jsonl_sha256'] == json.loads((here / 'selection.json').read_text())['manifest_jsonl_sha256'] and
      all((out / f).exists() and sha(out / f) == h for f, h in r['outputs'].items()))
sys.exit(0 if ok else 1)
PY
    }
    failures=0
    for name in "${runs[@]}"; do
        arm=${name:0:1}; seed=${name:1}
        args=("$arm" "$archive" "$tok" --seed "$seed")
        if complete "$name"; then echo "Verified completed scores for $name"; continue; fi
        if ! { "${py[@]}" "$here/score_followup.py" "${args[@]}" --validate-only &&
               "${py[@]}" "$here/score_followup.py" "${args[@]}" --checkpoint "$archive/$name" --output "$out" --batch-size "$batch"; }; then
            failures=$((failures + 1)); echo "$name failed. After CUDA OOM lower BATCH and rerun." >&2
        fi
    done
    echo "Scoring failures: $failures"
    if ((failures)); then exit 1; fi
fi

if [[ $stage != score ]]; then
    mkdir -p "$out/summaries"
    "${py[@]}" "$here/analyze_followup.py" "$out" "$archive" --previous-results "$previous" \
        --corpus-manifest "$build/manifest.csv.gz" --output "$out/summaries"
    "${py[@]}" "$here/report.py" "$out/summaries" "$here/REPORT.template.md" "$out/REPORT.md"
    cp "$session/git-head.txt" "$out/provenance/git-head.txt"
    latest=$(ls -d "$out"/provenance/2*/ | sort | while read -r d; do if [[ -f $d/runtime.json ]]; then echo "$d"; fi; done | tail -1)
    if [[ -n $latest ]]; then
        cp "$latest"/{runtime.json,packages.txt,gpu.csv} "$out/provenance/"
        cp "$latest/git-head.txt" "$out/provenance/git-head-at-scoring.txt"
        cp "$latest/git-status.txt" "$out/provenance/git-status-at-scoring.txt"
    fi
    (cd "$out" && find . -type f -not -name SHA256SUMS -not -name '*.partial' -not -name run.log -print0 | sort -z | xargs -0 sha256sum) > "$out/SHA256SUMS"
    # Compact copy for Git. Per-item scores stay on the volume and their checksums travel in per-item-SHA256SUMS.
    rm -rf "$here/summaries"
    cp -r "$out/summaries" "$here/summaries"
    cp "$out/REPORT.md" "$here/REPORT.md"
    mkdir -p "$here/provenance"
    for f in git-head.txt git-head-at-scoring.txt git-status-at-scoring.txt runtime.json packages.txt gpu.csv; do
        if [[ -f $out/provenance/$f ]]; then cp "$out/provenance/$f" "$here/provenance/$f"; fi
    done
    "${py[@]}" - "$out/receipts" "$here/provenance/receipts.json" <<'PY'
import json, sys
from pathlib import Path
rows = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob('*.json'))]
Path(sys.argv[2]).write_text(json.dumps(rows, indent=1, sort_keys=True) + '\n')
PY
    { echo "# Per-item outputs and provenance under $out"; cat "$out/SHA256SUMS"; } > "$here/per-item-SHA256SUMS"
    (cd "$here" && find . -type f -not -name SHA256SUMS -not -path './__pycache__/*' -print0 | sort -z | xargs -0 sha256sum) > "$here/SHA256SUMS"
    (cd "$here" && sha256sum --quiet -c SHA256SUMS)
    echo "Report: $out/REPORT.md. Compact copy: $here"
fi
