# Commands for the 2026-12-10 pod run

All commands ran from the repository root `/workspace/peacechat` on the pod, as root, on one NVIDIA H100 80 GB.
Times are UTC on 2026-12-10.

## 1. Checkout

```
git rev-parse HEAD
# 1d6a5259fa0111950fd7be4d459208703aa16a7e   (branch master, clean working tree)
```

## 2. Launcher (16:56:00 to 17:39, exit code 0)

```
export RUN_ROOT=/workspace/acl_review_2026-12-10
export HF_HUB_ENABLE_HF_TRANSFER=0
bash contextualization/reviews/2026-12-10-conference-review/pod_handoff/run_pod.sh
```

- `RUN_ROOT` is a new, dedicated directory on the pod's network volume (`/workspace`).
- The launcher ran once and was not interrupted or resumed. It used its defaults, `FRAME_BATCH=8` and `NEUTRAL_BATCH=16`.
- `HF_HUB_ENABLE_HF_TRANSFER=0` is the only setting that differs from the pod's environment. The pod image exports
  `HF_HUB_ENABLE_HF_TRANSFER=1`, the locked environment has no `hf_transfer` package, and `huggingface_hub` then
  refuses to download. A dry run (`uv sync --frozen --extra gpu --group dev --dry-run`) and a one-file download probe
  established this before launch. Nothing was added to the locked environment.
- Hugging Face access used the pod's existing read token. No credential was printed, copied or stored in the results.
- The launcher's own session record is `provenance/20261210T165600Z.uhnTo2/` (`run.log`, `runtime.json`,
  `packages.txt`, `gpu.csv`, `git-head.txt`, `batches.txt`, the rebuilt crossed manifest and the frame receipts).
- Launcher closing lines: `Analyzed six checkpoints. 0 full-score archive comparisons exceed tolerance.`,
  `Analyzed 42,000 neutral continuations; 0 audit records.`, `Frame run failures: 0. Neutral run failures: 0.`

## 3. Supplementary tables, verification and report (17:46 onward)

```
RUN_ROOT=/workspace/acl_review_2026-12-10 bash /workspace/acl_review_2026-12-10/results/provenance/code/supplementary/finalize.sh tables
RUN_ROOT=/workspace/acl_review_2026-12-10 bash /workspace/acl_review_2026-12-10/results/provenance/code/supplementary/finalize.sh publish
```

`finalize.sh tables` copies code, manifests and environment records into `provenance/`, re-verifies every staged input
offline with `fetch_inputs.py --verify-only`, writes `verification/inputs.sha256`, and runs, in order,
`supplement.py`, `diagnose_discrepancies.py`, `report_tables.py` and `acceptance_checks.py`. None of them rescored a
model in this run: `diagnose_discrepancies.py` loads a checkpoint only when the launcher reports an audit record, and it
reported none.

`finalize.sh publish` fills `REPORT.template.md` to produce `REPORT.md`, writes `SHA256SUMS` over the completed outputs,
verifies it, and copies the report, `summaries/`, the checksum list and the small provenance files to
`contextualization/reviews/2026-12-10-conference-review/pod_results/` in the checkout.

After the first complete `tables` stage, `supplement.py` and `report_tables.py` gained three descriptive additions
(the count of tied top ranks, the split of rival-leading completions in `neutral-rival-overlap.csv`, and a label for
zero-width intervals in the figure). The table steps were then rerun with
`finalize.sh retable`, which repeats the four scripts above without re-hashing the inputs. The acceptance checks were
rerun each time and are reported from the last run. No estimate from the first stage changed.

The first two attempts at `finalize.sh tables` stopped before computing anything: `cp -p` cannot preserve permissions on
this network volume, and a file glob picked up a `__pycache__` directory. Both were fixed in `finalize.sh` and the stage
was rerun from the start. No result file was affected.

## 4. Not done

- No training, no change to the two frozen manifests, the checkpoint selection or the manuscript.
- Nothing was committed or pushed. The `pod_results/` copy is left untracked in the working tree for the project owner.
