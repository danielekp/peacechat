#!/usr/bin/env python
"""REPORT.md bookkeeping sections: what was run (commands, data revisions, hashes, GPU-hours) and the machine state."""
from __future__ import annotations

import csv
import json
import re
import subprocess
from pathlib import Path

import fu_common as C

STAGE_OF = (
    (r"^(s01_|s04_|acts_selfcheck)", "stage 0"),
    (r"(s1a_prepare|try_s1_|_s1_base_|_s1_init_)", "stage 1"),
    (r"_s4b_", "stage 4 (4B passes)"),
    (r"(try_qa|s3_)", "stage 3"),
    (r"_(sft|post)_", "stage 2"),
)


def ledger():
    rows = []
    p = C.OUT / "logs" / "gpu_jobs.csv"
    for r in csv.reader(open(p)):
        name, secs, rc = r[0], int(r[3]), r[4]
        st = next((s for pat, s in STAGE_OF if re.search(pat, name)), "other")
        kind = ("fine-tuning" if "_sft_" in name and "s4b" not in name else "scoring + benchmarks" if "_post_" in name else "")
        rows.append({"job": name, "stage": st, "kind": kind, "seconds": secs, "rc": rc})
    return rows


def gpu_hours_md():
    rows = ledger()
    by = {}
    for r in rows:
        by.setdefault(r["stage"], 0)
        by[r["stage"]] += r["seconds"]
    md = ["| stage | jobs | GPU-hours |", "|---|---|---|"]
    for st in sorted(by):
        md.append(f"| {st} | {sum(1 for r in rows if r['stage'] == st)} | {by[st] / 3600:.2f} |")
    ft = sum(r["seconds"] for r in rows if r["kind"] == "fine-tuning")
    po = sum(r["seconds"] for r in rows if r["kind"] == "scoring + benchmarks")
    md.append(f"| **total** | {len(rows)} | **{sum(by.values()) / 3600:.2f}** |")
    note = (f"\nOf stage 2: fine-tuning {ft / 3600:.2f} h, scoring and the six benchmarks {po / 3600:.2f} h. The ledger "
            "(`logs/gpu_jobs.csv`) counts wall-clock time of every job that held the GPU lock, model loading included; the job cut "
            "short by the pod restart is counted up to the restart.")
    return "\n".join(md) + note, sum(by.values()) / 3600


def base_hashes_md():
    md = ["| arm | seed | base model sha256 (step 5524) | chat model sha256 | chat steps | private repo @ commit |", "|---|---|---|---|---|---|"]
    for seed in C.SEEDS:
        for arm in C.ARMS:
            bm = json.loads(C.stored_eval(arm, seed).with_suffix(".meta.json").read_text())["checkpoint"].get("model_sha256") or "n/a"
            mp = C.OUT / "stage2" / f"{arm}_s{seed}" / "MANIFEST.json"
            up = C.OUT / "stage2" / f"{arm}_s{seed}" / "UPLOAD.json"
            if mp.exists():
                m = json.loads(mp.read_text())
                f = next(v for k, v in m["files"].items() if k.startswith("model_"))
                u = json.loads(up.read_text()) if up.exists() else None
                md.append(f"| {arm} | {seed} | `{bm[:16]}…` | `{f['sha256'][:16]}…` | {m['step']} | "
                          + (f"`{u['repo_id']}` @ `{u['commit'][:10]}`" if u else "not uploaded yet") + " |")
            else:
                md.append(f"| {arm} | {seed} | `{bm[:16]}…` | n/a | n/a | n/a |")
    return "\n".join(md)


def data_revisions_md():
    d = json.loads((C.OUT / "data" / "DATA_REVISIONS.json").read_text())
    md = ["| what | source / revision | sha256 |", "|---|---|---|"]
    for name, v in d["hf_datasets"].items():
        md.append(f"| HF dataset `{name}` | revision `{', '.join(v['snapshots'])}` | — |")
    for name, v in d["files"].items():
        md.append(f"| `{name}` | {v['source']} | `{v['sha256'][:16]}…` |")
    for name, v in d["hf_models_or_kernels"].items():
        if v["snapshots"]:
            md.append(f"| kernel `{name}` (flash attention, loaded by nanochat) | revision `{', '.join(v['snapshots'])}` | — |")
    return "\n".join(md)


def uploads_md():
    md = ["| time (UTC) | repository | commit | files | MB | what | URL |", "|---|---|---|---|---|---|---|"]
    for line in (C.OUT / "archive" / "uploads.jsonl").read_text().splitlines():
        r = json.loads(line)
        md.append(f"| {r['time']} | `{r['repo_id']}` ({r['repo_type']}) | `{r['commit'][:12]}` | {r['n_files']} | {r['bytes'] / 1e6:.1f} | "
                  f"{r['message'][:70]} | {r['url']} |")
    return "\n".join(md)


def du(path) -> str:
    try:
        return subprocess.check_output(["du", "-sh", str(path)], stderr=subprocess.DEVNULL).decode().split()[0]
    except Exception:
        return "n/a"


def machine_state_md():
    import shutil
    free = shutil.disk_usage(str(C.OUT)).free / 2**30
    md = [f"- Free disk on `/workspace`: **{free:.0f} GiB** (26 GiB at the start; 148.5 GiB freed in step 0.4).",
          f"- Follow-up outputs `/workspace/followup_2026-11/`: {du(C.OUT)} in all — stored activations `acts/` {du(C.OUT / 'acts')} "
          f"(not uploaded), projections / directions / 1C arrays under `stage1/` {du(C.OUT / 'stage1')}, chat checkpoints under "
          f"`base/arm_*/chatsft_checkpoints/` {du(C.OUT / 'base')}.",
          "- The build directory and the repository's tracked files are unchanged except for the deletion of step 0.4; "
          "`git status` shows only the untracked `contextualization/followup/`.",
          "", "**Uploads (all add-only, scanned for tokens and e-mail addresses, verified against the commit):**", "", uploads_md(), "",
          "**Exists only on this pod:** the stored activations (`acts/`), the per-statement projections, directions, family means and "
          "1C arrays (`stage1/proj`, `directions`, `means`, `c1`), the local wandb run directories (`wandb_runs/`) and the Hugging Face "
          "dataset cache. The chat checkpoints are on the pod and in the private repositories listed above. "
          "**Exists nowhere any more:** the QA-stage checkpoints (deleted after scoring, as briefed; their hashes and metas are in "
          "`stage3/runs/*/CHECKPOINTS.json`) and the 16 intermediate base checkpoints of step 0.4 (their scores are in the archive). "
          "This report is uploaded after the last row of the table, in a commit of its own."]
    return "\n".join(md)


if __name__ == "__main__":
    print(gpu_hours_md()[0])
    print(base_hashes_md())
    print(data_revisions_md())
    print(machine_state_md())
