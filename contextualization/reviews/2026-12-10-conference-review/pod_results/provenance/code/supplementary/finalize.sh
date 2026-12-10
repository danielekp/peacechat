#!/usr/bin/env bash
# Collate provenance, supplementary tables, the report, checksums and the Git copy after run_pod.sh has finished.
# Usage (from the repository root):  RUN_ROOT=/path bash finalize.sh STAGE
#   STAGE=tables     provenance + supplementary tables + certificate diagnosis + table fragments
#   STAGE=retable    the table steps of the first stage only, without copying code or re-hashing the inputs
#   STAGE=publish    assemble REPORT.md from the template, write SHA256SUMS, copy the retrievable subset into the checkout
set -euo pipefail
: "${RUN_ROOT:?Set RUN_ROOT}"
stage=${1:?tables, retable or publish}
repo=$PWD
review=$repo/contextualization/reviews/2026-12-10-conference-review
pod=$review/pod_handoff
out=$(realpath "$RUN_ROOT")/results
data=$(realpath "$RUN_ROOT")/inputs
prov=$out/provenance
sup=$prov/code/supplementary
py=(uv run --no-sync python)
export PYTHONPATH="$repo:$repo/contextualization:$repo/contextualization/followup" MPLBACKEND=Agg PYTHONUNBUFFERED=1
test -f "$sup/supplement.py" || { echo "Install the supplementary scripts under $sup first" >&2; exit 1; }

if [[ $stage == tables ]]; then
    mkdir -p "$prov/code/pod_handoff" "$prov/code/review" "$prov/manifests" "$prov/environment" "$prov/verification"
    cp "$pod"/{run_pod.sh,fetch_inputs.py,build_transfer.py,score_frames.py,score_neutral.py,analyze_frames.py,analyze_neutral.py,POD_AGENT_PROMPT.txt} "$prov/code/pod_handoff/"
    cp "$review"/{fresh_frame_pilot.py,score_fresh_frame.py} "$prov/code/review/"
    cp "$review/fresh-frame-pilot.jsonl" "$pod/transfer.jsonl" "$review/base-archives.json" "$prov/manifests/"
    (cd "$repo" && sha256sum uv.lock pyproject.toml nanochat/{gpt.py,checkpoint_manager.py,tokenizer.py,common.py,flash_attention.py,engine.py} \
        contextualization/eval_beliefs.py contextualization/ctx/{probes.py,protocol.py,templates.py,factpool_v2.py} \
        contextualization/followup/{fu_chat.py,fu_common.py} \
        contextualization/reviews/2026-12-10-conference-review/{fresh_frame_pilot.py,score_fresh_frame.py,fresh-frame-pilot.jsonl,base-archives.json} \
        contextualization/reviews/2026-12-10-conference-review/pod_handoff/*.{py,sh,jsonl,txt}) > "$prov/code/repository-files.sha256"
    git -C "$repo" rev-parse HEAD > "$prov/environment/git-head.txt"
    git -C "$repo" status --short > "$prov/environment/git-status.txt"
    session=$(ls -d "$prov"/2*/ | sort | tail -1)
    cp "$session"/{runtime.json,packages.txt,gpu.csv,batches.txt} "$prov/environment/"
    { uname -srm; uv --version; "${py[@]}" --version; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; } > "$prov/environment/system.txt"
    # Offline re-verification of every staged input with the project's own downloader, then an explicit digest list.
    "${py[@]}" "$pod/fetch_inputs.py" --root "$data" --shared --run C1 C2 C3 R1 R2 R3 X1 X2 X3 E1 E2 E3 --verify-only | tee "$prov/verification/inputs-verify.log"
    (cd "$data" && find . -type f -not -path '*/.cache/*' -print0 | sort -z | xargs -0 sha256sum) > "$prov/verification/inputs.sha256"
    "${py[@]}" "$sup/supplement.py" "$out" "$data/tokenizer" | tee "$prov/verification/supplement.log"
    "${py[@]}" "$sup/diagnose_discrepancies.py" "$out" "$data/archive" "$data/tokenizer" | tee "$prov/verification/diagnose.log"
    "${py[@]}" "$sup/report_tables.py" "$out" "$out/summaries/report-fragments"
    "${py[@]}" "$sup/acceptance_checks.py" "$out" | tee "$prov/verification/checks.log"
elif [[ $stage == retable ]]; then
    "${py[@]}" "$sup/supplement.py" "$out" "$data/tokenizer" | tee "$prov/verification/supplement.log"
    "${py[@]}" "$sup/diagnose_discrepancies.py" "$out" "$data/archive" "$data/tokenizer" | tee "$prov/verification/diagnose.log"
    "${py[@]}" "$sup/report_tables.py" "$out" "$out/summaries/report-fragments"
    "${py[@]}" "$sup/acceptance_checks.py" "$out" | tee "$prov/verification/checks.log"
elif [[ $stage == publish ]]; then
    "${py[@]}" "$sup/assemble_report.py" "$sup/REPORT.template.md" "$out/summaries/report-fragments" "$out/REPORT.md"
    (cd "$out" && find . -type f -not -name SHA256SUMS -not -name '*.lock' -not -name '*.tmp' -print0 | sort -z | xargs -0 sha256sum) > "$out/SHA256SUMS"
    (cd "$out" && sha256sum --quiet -c SHA256SUMS)
    dest=$review/pod_results
    rm -rf "$dest"
    mkdir -p "$dest/provenance/code" "$dest/provenance/verification"
    cp "$out/REPORT.md" "$out/SHA256SUMS" "$dest/"
    cp -r "$out/summaries" "$dest/summaries"
    rm -rf "$dest/summaries/report-fragments"
    cp -r "$prov/code/supplementary" "$dest/provenance/code/supplementary"
    cp -r "$prov/environment" "$dest/provenance/environment"
    cp "$prov/commands.md" "$prov/exclusions.json" "$dest/provenance/"
    cp "$prov/verification/checks.json" "$dest/provenance/verification/"
    (cd "$dest" && sha256sum --quiet --ignore-missing -c SHA256SUMS)
    echo "Published $(find "$dest" -type f | wc -l) files, $(du -sh "$dest" | cut -f1), to $dest"
else
    echo "Unknown stage $stage" >&2; exit 2
fi
