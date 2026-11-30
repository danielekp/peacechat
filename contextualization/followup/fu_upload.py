#!/usr/bin/env python
"""Add-only uploads for the follow-up study.

Rules of the brief: uploads only ADD (never move or delete a tag or a file); before any upload the text is
scanned for tokens and email addresses; `.env`, shell history and raw `wandb-metadata.json` are never uploaded.

  upload_files(repo_id, {path_in_repo: local_path}, message, repo_type)   one commit of CommitOperationAdd only,
      refused when any target path already exists in the repo; verified afterwards (size + sha256 for LFS files,
      git blob sha1 otherwise) against the returned commit; recorded in <OUT>/archive/uploads.jsonl.

CLI:  fu_upload.py scan <path>...           scan only (exit 1 on a finding)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

import fu_common as C

ARCHIVE_REPO = "Daniele/ctx_experiment_build"
ARCHIVE_PREFIX = "ctx_v2_build1_recovered/followup_2026-11"

FORBIDDEN_NAMES = re.compile(r"(^|/)(\.env(\..*)?|\.bash_history|\.zsh_history|\.python_history|wandb-metadata\.json|\.netrc|token)$")
EMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
TOKEN_PATTERNS = [
    re.compile(rb"hf_[A-Za-z0-9]{20,}"),
    re.compile(rb"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(rb"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(rb"AKIA[0-9A-Z]{16}"),
    re.compile(rb"xox[baprs]-[A-Za-z0-9-]{10,}"),
    re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(rb"(?i)(api[_-]?key|secret|passwd|password|token)\s*[=:]\s*['\"]?[A-Za-z0-9_\-]{24,}"),
]
TEXT_SUFFIXES = {".csv", ".json", ".jsonl", ".md", ".txt", ".log", ".py", ".sh", ".yaml", ".yml", ".tsv", ".diff", ".patch", ".cfg", ".toml"}
ALLOWED_EMAILS = set()          # none: every address is a finding


def _secret_values() -> list:
    """The literal secrets of this machine (contextualization/.env and the environment); never printed."""
    vals = set()
    env = C.CTX / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                v = line.split("=", 1)[1].strip().strip("'\"")
                if len(v) >= 12:
                    vals.add(v)
    for k in ("HF_TOKEN", "WANDB_API_KEY", "HUGGING_FACE_HUB_TOKEN", "JUPYTER_TOKEN"):
        v = os.environ.get(k)
        if v and len(v) >= 12:
            vals.add(v)
    return [v.encode() for v in vals]


def _json_strings(obj, out):
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.append(str(k))
            _json_strings(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _json_strings(v, out)


def scan_json_text(path) -> list:
    """JSON / JSONL: tokens and secrets are searched in the raw bytes AND in the decoded strings; e-mail addresses in
    the decoded strings only. In raw JSON a newline escape directly before an at-sign (a Python decorator, say) reads
    as an address beginning with the escape's letter n, which is not in the text."""
    import json as _json
    raw = Path(path).read_bytes()
    findings = scan_bytes(raw, str(path), check_email=False)
    strings = []
    try:
        if str(path).endswith(".jsonl"):
            for line in raw.decode("utf-8").splitlines():
                if line.strip():
                    _json_strings(_json.loads(line), strings)
        else:
            _json_strings(_json.loads(raw.decode("utf-8")), strings)
    except Exception:
        return scan_bytes(raw, str(path))            # not parseable: fall back to the strict raw scan
    return findings + scan_bytes("\n".join(strings).encode("utf-8"), str(path))


def scan_bytes(data: bytes, name: str = "", check_email: bool = True) -> list:
    findings = []
    for v in _secret_values():
        if v in data:
            findings.append(f"{name}: contains a literal secret of this machine")
    for pat in TOKEN_PATTERNS:
        m = pat.search(data)
        if m:
            findings.append(f"{name}: token-like string ({pat.pattern.decode()[:28]}...) at byte {m.start()}")
    for m in (EMAIL.finditer(data) if check_email else ()):
        addr = m.group(0).decode("utf-8", "replace")
        if addr.lower() not in ALLOWED_EMAILS:
            findings.append(f"{name}: email address {addr[:3]}***@*** at byte {m.start()}")
            break
    return findings


def scan_file(path) -> list:
    path = Path(path)
    if FORBIDDEN_NAMES.search(str(path)):
        return [f"{path}: forbidden file name"]
    if path.suffix == ".gz" or path.suffixes[-2:] == [".tar", ".gz"] or path.suffix == ".tgz":
        return scan_tar(path) if (".tar" in path.suffixes or path.suffix == ".tgz") else scan_bytes(_gunzip(path), str(path))
    if path.suffix in (".json", ".jsonl"):
        return scan_json_text(path)
    if path.suffix in TEXT_SUFFIXES or path.stat().st_size < (64 << 20):
        return scan_bytes(path.read_bytes(), str(path))
    return []      # large binary (model weights): names are checked, content is tensors


def _gunzip(path) -> bytes:
    import gzip
    with gzip.open(path, "rb") as fh:
        return fh.read()


def scan_tar(path) -> list:
    import tarfile
    findings = []
    with tarfile.open(path, "r:*") as tf:
        for m in tf.getmembers():
            if FORBIDDEN_NAMES.search(m.name):
                findings.append(f"{path}:{m.name}: forbidden file name")
            elif m.isfile():
                findings += scan_bytes(tf.extractfile(m).read(), f"{path}:{m.name}")
    return findings


def scan_paths(paths) -> list:
    findings = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for q in sorted(p.rglob("*")):
                if q.is_file():
                    findings += scan_file(q)
        else:
            findings += scan_file(p)
    return findings


def git_blob_sha1(path) -> str:
    h = hashlib.sha1()
    size = os.path.getsize(path)
    h.update(f"blob {size}\0".encode())
    with open(path, "rb") as fh:
        while True:
            b = fh.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def api():
    from huggingface_hub import HfApi
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise SystemExit("HF_TOKEN missing (run with --env-file contextualization/.env)")
    return HfApi(token=tok)


def upload_files(repo_id: str, files: dict, message: str, repo_type: str = "dataset", create_private: bool = False,
                 skip_scan: tuple = ()) -> dict:
    """One add-only commit. files: {path_in_repo: local_path}. -> record (also appended to archive/uploads.jsonl)."""
    from huggingface_hub import CommitOperationAdd
    a = api()
    files = {k: str(v) for k, v in files.items()}
    for rp, lp in files.items():
        if FORBIDDEN_NAMES.search(rp) or FORBIDDEN_NAMES.search(lp):
            raise SystemExit(f"refusing to upload {lp} -> {rp}: forbidden file name")
    findings = scan_paths([lp for rp, lp in files.items() if rp not in skip_scan])
    if findings:
        raise SystemExit("upload refused, scan findings:\n  " + "\n  ".join(findings[:20]))
    if create_private:
        a.create_repo(repo_id, repo_type=repo_type, private=True, exist_ok=True)
    # add-only: no target path may exist
    existing = []
    paths = list(files)
    for i in range(0, len(paths), 100):
        existing += [p.path for p in a.get_paths_info(repo_id, paths[i:i + 100], repo_type=repo_type)]
    if existing:
        raise SystemExit(f"upload refused (add-only): {len(existing)} target paths already exist in {repo_id}, e.g. {existing[:3]}")
    ops = [CommitOperationAdd(path_in_repo=rp, path_or_fileobj=lp) for rp, lp in files.items()]
    ci = a.create_commit(repo_id, ops, commit_message=message, repo_type=repo_type)
    commit = ci.oid
    # verification against the commit
    infos = {}
    for i in range(0, len(paths), 100):
        for p in a.get_paths_info(repo_id, paths[i:i + 100], repo_type=repo_type, revision=commit, expand=False):
            infos[p.path] = p
    bad, entries = [], []
    for rp, lp in files.items():
        info = infos.get(rp)
        size = os.path.getsize(lp)
        sha = C.sha256_file(lp)
        if info is None:
            bad.append(f"{rp}: missing in commit")
            continue
        lfs = getattr(info, "lfs", None)
        if lfs is not None:
            remote_sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
            ok = remote_sha == sha and info.size == size
            how = "lfs_sha256"
        else:
            ok = info.blob_id == git_blob_sha1(lp) and info.size == size
            how = "git_blob_sha1"
        if not ok:
            bad.append(f"{rp}: remote does not match local ({how})")
        entries.append({"path": rp, "local": lp, "bytes": size, "sha256": sha, "verified_by": how, "verified": ok})
    kind = {"dataset": "datasets/", "model": ""}[repo_type]
    rec = {"time": C.now(), "repo_id": repo_id, "repo_type": repo_type, "commit": commit,
           "url": f"https://huggingface.co/{kind}{repo_id}/tree/{commit}", "message": message,
           "n_files": len(files), "bytes": sum(e["bytes"] for e in entries), "verified": not bad, "problems": bad,
           "files": entries}
    (C.OUT / "archive").mkdir(exist_ok=True)
    with open(C.OUT / "archive" / "uploads.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    if bad:
        raise SystemExit("upload verification FAILED:\n  " + "\n  ".join(bad[:20]))
    print(f"uploaded {len(files)} files ({rec['bytes'] / 1e6:.1f} MB) to {repo_id}@{commit[:10]}; verified")
    return rec


def archive_path(rel: str) -> str:
    return f"{ARCHIVE_PREFIX}/{rel}"


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "scan":
        f = scan_paths(sys.argv[2:])
        print("\n".join(f) if f else "scan clean")
        raise SystemExit(1 if f else 0)
    raise SystemExit(__doc__)
