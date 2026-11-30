#!/usr/bin/env python
"""Assemble /workspace/followup_2026-11/REPORT.md.

Hand-written parts live in <OUT>/report_parts/ (summary.md, checks.md, deviations.md, verified.md); every table is
rendered from the stage outputs by rep_stage01.py, rep_stage234.py and rep_admin.py, so the report can be rebuilt.
"""
from __future__ import annotations

import json

import fu_common as C
import rep_admin as A
import rep_stage01 as R01
import rep_stage234 as R234

PARTS = C.OUT / "report_parts"


def part(name: str) -> str:
    p = PARTS / name
    return p.read_text().rstrip() + "\n" if p.exists() else f"*({name} not written yet)*\n"


def what_was_run() -> str:
    gh, total = A.gpu_hours_md()
    md = ["## 2. What was run\n",
          "All code is in `contextualization/followup/` (untracked; tarball in the archive). Python was run as the launchers do: from "
          "`/workspace/peacechat`, `uv run --no-sync --env-file contextualization/.env python …`, with `HF_HOME=/workspace/.cache/huggingface`, "
          "`XDG_CACHE_HOME=/workspace/.cache`. Every GPU job ran alone, in tmux, under `flock` on `<build>/.full_training.lock`, through a "
          "file queue (`queue_runner.sh`); repository commit `1dcaa6c`.\n",
          "| stage | commands |", "|---|---|",
          "| 0.1 | `fu_eval.py score --ckpt-dir <dir> --step N --arm A --out-dir O` ; `fu_eval.py compare --new O --arm A --seed S` |",
          "| 0.4 | `s04_intermediate.py score` → `plan` → `upload` → `delete --really` |",
          "| 1 | `s1a_prepare.py` (real-statement list) ; `s1_ckpt.py --name base_<A>_s<S>` ×12 and `--name init_s<S>` ×3 (parts real, inj, c1) ; "
          "`s1a_analyze.py` ; `s1b_analyze.py` ; `s1b_posthoc.py` ; `s1c_analyze.py --freeze` ; `s_archive.py predictions` |",
          "| 2 | `NANOCHAT_BASE_DIR=<out>/base/arm_<A> python -m scripts.chat_sft --model-tag d24_full_s<S> --run ctx_<A>_d24_full_s<S>_sft` ; "
          "then `s2_post.sh A S` = `s2_post.py score` (raw passes, chat probes, generation, samples), `python -m scripts.chat_eval -i sft -g d24_full_s<S>`, "
          "`s2_post.py finish` (optimizer shard deleted, manifest) ; `s2_post.py upload` |",
          "| 3 | `s3_data.py candidates` / `score-known` / `build` ; `s3_chain.sh seed1` and `s3_chain.sh final`, each run = `s3_run.sh <3a\\|3b> A S <fraction> <passes>` "
          "= `qa_sft.py --source sft --pretrain-meta <base meta> --train-jsonl stage3/qa_<variant>.jsonl --epochs P --load-optimizer 0 --init-lr-frac F "
          "--device-batch-size 8 --max-seq-len 2048 --total-batch-size 16384 --eval-every -1 --chatcore-every -1 --eval-tokens 1048576` then `s3_eval.py run` ; "
          "`s3_sweep.py select --variant 3a\\|3b` |",
          "| 4 | `s1_ckpt.py --name sft_<A>_s<S> --base-name base_<A>_s<S> --keep-layers 5,8,11,16,21,23` ×12 and the same for the chosen 3b "
          "checkpoints (`--name qa3b_<A>_s<S> --ckpt-dir …`) ; `s4_run.sh` = `s4_analyze.py --variant 3b\\|3a`, `s1b_analyze.py --prefix sft\\|qa3b [--dirs base]`, "
          "`s1c_analyze.py --prefix sft\\|qa3b --s1-layer 21 --s3-layer 5`, `s4b_transfer.py --desc sft\\|qa3b` |",
          "", "**GPU-hours** (expected about 40; the limit was 80):\n", gh, "",
          "**Data revisions and hashes**\n", A.data_revisions_md(), "",
          "Build inputs (unchanged): `probe_sets/injected_facts.jsonl` sha256 `14522608b24c77f4…`, `heldout_facts.jsonl` `1d0693b5a797c2bb…`, "
          "`build_summary.json` `d1bf9254a67840ed…`, tokenizer `36ca79841b4203be…` (identical in the four arms). Derived lists: "
          f"`stage1/real_statements.jsonl` sha256 `{json.loads((C.OUT / 'stage1' / 'real_statements_meta.json').read_text())['sha256'][:16]}…`; "
          f"`stage3/qa_3a.jsonl` `{json.loads((C.OUT / 'stage3' / 'DATA_REPORT.json').read_text())['qa_3a']['sha256'][:16]}…`; "
          f"`stage3/qa_3b.jsonl` `{json.loads((C.OUT / 'stage3' / 'DATA_REPORT.json').read_text())['qa_3b']['sha256'][:16]}…`; "
          f"`stage1/PREDICTIONS.parquet` `{json.loads((C.OUT / 'stage1' / 'PREDICTIONS.FROZEN.json').read_text())['sha256'][:16]}…`.\n",
          "**Checkpoint hashes**\n", A.base_hashes_md(), "",
          "QA-stage checkpoints were deleted after scoring; the sha256 and meta of every save of every run are in "
          "`stage3/runs/<run>/CHECKPOINTS.json`.\n"]
    return "\n".join(md)


def main():
    md = ["# Follow-up study: internal analysis and post-training of the twelve checkpoints\n",
          f"Build `ctx_v2_build1_recovered`, repository `peacechat` at `1dcaa6c`. Report generated {C.now()}. "
          "All effects are arm minus C, paired by fact within a seed, then the mean over the three seeds with a 95% t interval (2 degrees of "
          "freedom); per-seed values are given in parentheses. Invented-entity facts (1,713) and real-entity facts (37) are kept apart.\n",
          "## 1. Summary\n", part("summary.md"),
          what_was_run(),
          "## 3. Results\n", R01.stage0(), R01.stage1(), R234.stage2(), R234.stage3(), R234.stage4(),
          "## 4. Checks and nulls\n", part("checks.md"),
          "## 5. Deviations from the brief\n", part("deviations.md"),
          "## 6. What is verified and what is inferred; limits\n", part("verified.md"),
          "## 7. Machine state\n", A.machine_state_md(), ""]
    out = C.OUT / "REPORT.md"
    out.write_text("\n".join(md))
    print(out, len("\n".join(md).splitlines()), "lines")


if __name__ == "__main__":
    main()
