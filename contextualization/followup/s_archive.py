#!/usr/bin/env python
"""Archive uploads of the follow-up study (add-only, scanned, verified; see fu_upload.py).

  s_archive.py predictions      the frozen stage-1C predictions (must happen before any stage-3 evaluation)
  s_archive.py stage <name>     end-of-stage archive under followup_2026-11/<name>/: tables (CSV), JSON, figures, logs
                                (redacted copies), a snapshot of DECISIONS.md and PROGRESS.md, checkpoint manifests,
                                QA datasets and fact splits, and the code as a tarball of contextualization/followup/
Activations are never uploaded (their size is reported instead). `.env`, shell history and raw wandb-metadata.json
are refused by name; every text is scanned for tokens and email addresses, logs are uploaded as redacted copies.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import tarfile
from pathlib import Path

import fu_common as C
import fu_upload as U

STAGING = C.OUT / "archive" / "staging"
KEEP_SUFFIX = {".csv", ".json", ".jsonl", ".md", ".png", ".parquet", ".diff", ".txt"}
STAGE_DIRS = {
    "stage0": ["stage0"],
    "stage1": ["stage1"],
    "stage2": ["stage2"],
    "stage3": ["stage3"],
    "stage4": ["stage4"],
    "final": ["figures", "report_parts"],          # at the top level, so that REPORT.md's relative figure links work
    "report": [],                                  # REPORT.md alone, last: its upload table can then list the final archive
}
SKIP_DIRS = {"proj", "directions", "means", "c1", "staging"}      # numeric arrays derived from activations stay local
MAX_FILE = 200 << 20


def redact_log(src: Path, dst: Path):
    data = src.read_bytes()
    data = re.sub(rb"\x1b\[[0-9;]*[A-Za-z]", b"", data)                    # terminal colour codes
    for v in U._secret_values():
        data = data.replace(v, b"[REDACTED-SECRET]")
    for pat in U.TOKEN_PATTERNS:
        data = pat.sub(b"[REDACTED-TOKEN]", data)
    data = U.EMAIL.sub(b"[REDACTED-EMAIL]", data)
    # progress bars: keep the last frame of every carriage-return line
    lines = [ln.split(b"\r")[-1] for ln in data.split(b"\n")]
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(b"\n".join(lines))


def code_tarball(name: str) -> Path:
    out = STAGING / name / f"code_followup_{name}.tar.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    src = C.CTX / "followup"
    with tarfile.open(out, "w:gz") as tf:
        for p in sorted(src.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix in {".py", ".sh", ".md"}:
                tf.add(p, arcname=str(Path("contextualization/followup") / p.relative_to(src)))
    return out


def collect(name: str, since_logs: set | None = None) -> dict:
    if name == "report":
        return {U.archive_path("REPORT.md"): C.OUT / "REPORT.md"}
    files = {}
    st = STAGING / name
    if st.exists():
        shutil.rmtree(st)
    st.mkdir(parents=True)
    for d in STAGE_DIRS[name]:
        root = C.OUT / d
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix not in KEEP_SUFFIX or p.stat().st_size > MAX_FILE:
                continue
            if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
                continue
            if p.name.endswith(".tmp"):
                continue
            rel = f"{p.relative_to(C.OUT)}" if (d == name or name == "final") else f"{name}/{p.relative_to(C.OUT)}"
            if p.suffix == ".log" or p.name.endswith(".log"):
                red = st / "redacted" / p.relative_to(C.OUT)
                redact_log(p, red)
                files[U.archive_path(rel)] = red
            else:
                files[U.archive_path(rel)] = p
        # logs kept as *.log inside stage dirs (e.g. chat_eval.log, train.log)
        for p in sorted(root.rglob("*.log")):
            if any(part in SKIP_DIRS for part in p.relative_to(root).parts) or p.stat().st_size > MAX_FILE:
                continue
            red = st / "redacted" / p.relative_to(C.OUT)
            redact_log(p, red)
            files[U.archive_path(f"{name}/{p.relative_to(C.OUT)}" if d != name else f"{p.relative_to(C.OUT)}")] = red
    # job logs not uploaded by an earlier stage
    done = set()
    up = C.OUT / "archive" / "uploads.jsonl"
    if up.exists():
        for line in up.read_text().splitlines():
            for e in json.loads(line)["files"]:
                done.add(Path(e["path"]).name)
    for p in sorted((C.OUT / "logs").glob("*.log")):
        if p.name in done or p.stat().st_size > MAX_FILE:
            continue
        if (C.OUT / "logs" / (p.stem + ".done")).exists() or (C.OUT / "logs" / (p.stem + ".failed")).exists():
            red = st / "redacted" / "logs" / p.name
            redact_log(p, red)
            files[U.archive_path(f"logs/{p.name}")] = red
    for extra in ("gpu_jobs.csv", "cpu_jobs.csv"):
        p = C.OUT / "logs" / extra
        if p.exists():
            snap = st / f"{p.stem}_{name}.csv"
            shutil.copy(p, snap)
            files[U.archive_path(f"{name}/{snap.name}")] = snap
    for doc in ("DECISIONS.md", "PROGRESS.md"):
        p = C.OUT / doc
        if p.exists():
            snap = st / f"{p.stem}_{name}.md"
            shutil.copy(p, snap)
            files[U.archive_path(f"{name}/{snap.name}" if name != "final" else doc)] = snap
    if name == "final":
        p = C.OUT / "data" / "DATA_REVISIONS.json"
        if p.exists():
            files[U.archive_path("data/DATA_REVISIONS.json")] = p
        p = C.OUT / "archive" / "uploads.jsonl"                 # the record of every earlier upload (paths, sha256, commits)
        snap = st / "uploads_before_final.jsonl"
        shutil.copy(p, snap)
        files[U.archive_path("archive/uploads_before_final.jsonl")] = snap
    tb = code_tarball(name)
    files[U.archive_path(f"{name}/{tb.name}")] = tb
    return files


def cmd_stage(args):
    files = collect(args.name)
    # add-only: drop paths that already exist remotely with the same content (re-run of a stage), refuse changed ones
    a = U.api()
    paths = list(files)
    existing = {}
    for i in range(0, len(paths), 100):
        for p in a.get_paths_info(U.ARCHIVE_REPO, paths[i:i + 100], repo_type="dataset"):
            existing[p.path] = p
    skipped = [p for p in paths if p in existing]
    for p in skipped:
        files.pop(p)
    print(f"{len(files)} files to upload, {len(skipped)} already in the archive (left untouched)")
    if args.dry_run:
        for k, v in list(files.items())[:400]:
            print(f"  {k}  <-  {v}  ({Path(v).stat().st_size:,} B)")
        f = U.scan_paths(list(files.values()))
        print("scan:", f[:10] if f else "clean")
        return
    if not files:
        return
    rec = U.upload_files(U.ARCHIVE_REPO, files, f"follow-up 2026-11: {args.name} archive")
    C.write_json_once(C.OUT / "archive" / f"UPLOAD_{args.name}_{rec['commit'][:10]}.json",
                      {k: rec[k] for k in ("time", "repo_id", "commit", "url", "n_files", "bytes", "verified")})


def cmd_predictions(args):
    s1 = C.OUT / "stage1"
    fz = json.loads((s1 / "PREDICTIONS.FROZEN.json").read_text())
    assert C.sha256_file(s1 / "PREDICTIONS.parquet") == fz["sha256"]
    if (s1 / "PREDICTIONS.UPLOAD.json").exists():
        print("already uploaded")
        return
    if (C.OUT / "stage3" / "runs").exists() and any((C.OUT / "stage3" / "runs").iterdir()):
        raise SystemExit("stage-3 runs exist already; the predictions must be uploaded BEFORE any stage-3 evaluation")
    files = {U.archive_path("stage1/PREDICTIONS.parquet"): s1 / "PREDICTIONS.parquet",
             U.archive_path("stage1/PREDICTIONS.FROZEN.json"): s1 / "PREDICTIONS.FROZEN.json",
             U.archive_path("stage1/1C_scores.json"): s1 / "1C_scores.json"}
    rec = U.upload_files(U.ARCHIVE_REPO, files, f"follow-up 2026-11: frozen stage-1C predictions (sha256 {fz['sha256'][:16]}…)")
    out = {k: rec[k] for k in ("time", "repo_id", "commit", "url", "n_files", "bytes", "verified")}
    out["predictions_sha256"] = fz["sha256"]
    C.write_json_once(s1 / "PREDICTIONS.UPLOAD.json", out)
    C.append_decision("Frozen predictions uploaded",
                      f"`stage1/PREDICTIONS.parquet` (sha256 `{fz['sha256']}`, frozen {fz['frozen_at']}) uploaded at {rec['time']} to "
                      f"`{rec['repo_id']}`, commit `{rec['commit']}`, verified. No stage-3 run directory exists at this time.")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("name", choices=list(STAGE_DIRS))
    s.add_argument("--dry-run", action="store_true")
    sub.add_parser("predictions")
    a = ap.parse_args()
    {"stage": cmd_stage, "predictions": cmd_predictions}[a.cmd](a)
