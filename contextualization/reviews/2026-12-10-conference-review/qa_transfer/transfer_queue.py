"""One-GPU queue for the frozen QA transfer experiment. See README.md."""
import argparse
from contextlib import contextmanager
import fcntl
import gc
import gzip
import hashlib
from itertools import groupby
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from post_train import MODEL, REPO, options, read, record, require, sha
from prepare_inputs import save
from transfer_inputs import HERE, TRAIN_FILES, prepare_data, study, validation_shards
from transfer_parents import MODEL_BYTES, PARENTS, REQUIRED_BYTES, reclaim_download, staged_parent
from transfer_score import csv_bytes, measure, summary

# Verified with the original tokenizer and QA packer, including the prefetched batch.
STEPS = {"chat": 502, "mixed": 293, "real": 290, "short": 293, "full": 294}
PROGRESS = {"mixed": 1.0003014642549526, "real": 1.0021306818181819,
            "short": 1.00297157622739, "full": 1.0012919896640826}
MODES = {
    "pilot": ("CX", (2,), ("chat", "mixed")),
    "main": ("CXRE", (2, 3), ("chat", "mixed")),
    "formats": ("CX", (2, 3), ("chat", "mixed", "short", "full")),
    "all": ("CXRE", (2, 3), tuple(STEPS)),
}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=[*MODES, "data", "report"], nargs="?", default="main")
    p.add_argument("--arms", nargs="+", choices=list("CXRE"))
    p.add_argument("--seeds", nargs="+", type=int, choices=[2, 3])
    p.add_argument("--stages", nargs="+", choices=tuple(STEPS))
    p.add_argument("--offline", action="store_true", help="Require locally staged files and cached HF artifacts")
    p.add_argument("--prepare-only", action="store_true", help="Verify inputs and release temporary chat parents")
    p.add_argument("--keep-weights", action="store_true", help="Save each QA model on disk (about 4 GiB per fit)")
    p.add_argument("--draws", type=int, default=10_000, help="Paired subject bootstrap draws")
    args = p.parse_args(argv)
    if args.draws <= 0:
        p.error("--draws must be positive")
    if args.mode in MODES:
        for key, default in zip(("arms", "seeds", "stages"), MODES[args.mode]):
            setattr(args, key, list(dict.fromkeys(getattr(args, key) or default)))
    elif args.arms or args.seeds or args.stages or args.prepare_only or args.keep_weights:
        p.error("Use a GPU mode to select a grid or prepare its parents")
    return args


@contextmanager
def lock(path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".queue.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another transfer queue is using {path}") from None
        yield


def available_ram():
    """Host MemAvailable can exceed the pod's cgroup limit."""
    import psutil
    available = psutil.virtual_memory().available
    for limit, used in (("memory.max", "memory.current"),
                        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")):
        try:
            root = Path("/sys/fs/cgroup")
            remaining = int((root / limit).read_text()) - int((root / used).read_text())
            available = min(available, remaining)
        except (OSError, ValueError):
            continue
    return available


def scratch_path(work):
    """Prefer RAM with headroom, then another volume, then the working volume."""
    if os.environ.get("TRANSFER_SCRATCH"):
        return Path(os.environ["TRANSFER_SCRATCH"]).resolve()
    shm = Path("/dev/shm")
    if (shm.is_dir() and os.access(shm, os.W_OK) and shutil.disk_usage(shm).free >= REQUIRED_BYTES
            and available_ram() >= 12 * 2**30):
        return shm
    tmp = Path("/tmp")
    if (tmp.is_dir() and os.access(tmp, os.W_OK) and tmp.stat().st_dev != work.stat().st_dev
            and shutil.disk_usage(tmp).free >= REQUIRED_BYTES):
        return tmp
    return work


def check_space(work, out, *, extra=0):
    """Reserve room for small study files, receipts, scores and logs."""
    for path, needed in ((work, 512 * 2**20 + extra), (out, 128 * 2**20)):
        if path.exists():
            free = shutil.disk_usage(path).free
            if free < needed:
                raise OSError(f"{path} has {free / 2**30:.2f} GiB free, "
                              f"need {needed / 2**30:.2f} GiB. Check the volume and --keep-weights.")


def recipe(arm, seed, stage):
    """Reuse the matched study's QA flags, always selecting the warm chat parent."""
    args = options(arm, seed, "real" if stage == "real" else "mixed")
    tag = f"transfer_{arm}{seed}"
    args.update(model_tag=tag, output_tag=f"{tag}_{stage}", train_jsonl=f"data/{TRAIN_FILES[stage]}",
                pretrain_meta=f"base_checkpoints/{tag}/meta_005524.json")
    return args


def resolved(config, work):
    return {k: str(work / v) if k in ("pretrain_meta", "train_jsonl") else v for k, v in config.items()}


def train_command(config, work):
    return [sys.executable, str(HERE / "transfer_inputs.py"),
            *(f"--{k.replace('_', '-')}={v}" for k, v in resolved(config, work).items())]


def folder_for(work, arm, seed, stage):
    tag = f"transfer_{arm}{seed}"
    if stage == "chat":
        return work / "chatsft_checkpoints" / tag
    return work / "qa_checkpoints" / f"{tag}_{stage}"


def check_endpoint(work, stage, config, data):
    step = STEPS[stage]
    qa = data["qa"]
    require(data["step"] == step and data["model_config"] == MODEL and 0 < data["val_bpb"] < math.inf
            and all(data["user_config"][k] == v for k, v in resolved(config, work).items())
            and qa["frac"] == 1 and qa["saved"] == [[1, step]] and qa["progress"] == PROGRESS[stage]
            and qa["grad_accum_steps"] == 1 and qa["train_rows"] == 3 * (7040 if stage == "real" else 7740),
            f"Training recipe or endpoint mismatch for {config['output_tag']}")
    return dict(qa=qa, config=config, final_lr_multiplier=2 * (1 - qa["progress"]), val_bpb=data["val_bpb"])


def launch(work, name, cmd):
    log = work / "logs" / f"{name}.log"
    log.parent.mkdir(exist_ok=True)
    print(f"Training {name} from chat. Log at {log}", flush=True)
    with log.open("ab") as stream:
        subprocess.run(cmd, cwd=REPO, check=True, stdout=stream, stderr=subprocess.STDOUT)


def live_qa(work, arm, seed, stage):
    """Keep weights in the trainer. Only a compressed score bundle crosses processes."""
    config = recipe(arm, seed, stage)
    with tempfile.TemporaryDirectory(dir=work, prefix=".live-") as tmp:
        bundle = Path(tmp) / "scores.json.gz"
        cmd = [sys.executable, str(HERE / "transfer_live.py"), str(bundle), arm, str(seed), stage,
               *train_command(config, work)[2:]]
        launch(work, f"{arm}{seed}_{stage}", cmd)
        with gzip.open(bundle, "rt", encoding="utf-8") as stream:
            result = json.load(stream)
    meta = result["meta"]
    trained = check_endpoint(work, stage, config, meta)
    trained.update(model_sha256=result["model_sha256"], model_hash_kind="sorted_state_dict",
                   meta_sha256=hashlib.sha256(json.dumps(meta, indent=2).encode()).hexdigest())
    return trained, result["rows"], result["replies"]


def qa_checkpoint(work, arm, seed, stage, parent, study_hash):
    """Recover a finished save or train one new branch. Reject partial and unexpected saves."""
    name = f"{arm}{seed}_{stage}"
    folder = folder_for(work, arm, seed, stage)
    step = STEPS[stage]
    model, meta = folder / f"model_{step:06d}.pt", folder / f"meta_{step:06d}.json"
    config = recipe(arm, seed, stage)
    attempt = work / "attempts" / f"{name}.json"
    require(not folder.is_symlink() and (attempt.is_file() or not folder.exists()),
            f"Checkpoint directory has no matching attempt: {folder}")
    record(attempt, dict(study_sha256=study_hash, config=config, parent_sha256=parent["model_sha256"]))
    if not folder.exists() or not any(folder.iterdir()):
        require(shutil.disk_usage(work).free >= 5 * 2**30, f"Allow 5 GiB free under {work} for QA")
        launch(work, name, train_command(config, work))
    require(set(folder.iterdir()) == {model, meta} and all(p.is_file() and not p.is_symlink() for p in (model, meta)),
            f"Unexpected or partial checkpoint at {folder}. Preserved for inspection.")
    return dict(model_sha256=sha(model), meta_sha256=sha(meta),
                **check_endpoint(work, stage, config, read(meta)))


def runtime():
    import torch
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Use a BF16-capable CUDA pod.")
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.flash_attention import USE_FA3
    require(COMPUTE_DTYPE == torch.bfloat16, "Use the original bfloat16 compute dtype.")
    os.environ["TRANSFER_USE_FA3"] = str(int(USE_FA3))
    if not USE_FA3:
        print("WARNING: using PyTorch SDPA. The original H100 runs used Flash Attention 3.")
    return dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), flash_attention_3=USE_FA3,
                dtype=str(COMPUTE_DTYPE))


def evaluate(folder, facts, items, arm, seed, stage):
    import torch
    from nanochat.checkpoint_manager import build_model
    model, tok, _ = build_model(str(folder), STEPS[stage], torch.device("cuda"), "eval")
    return measure(model, tok, facts, items, arm, seed, stage)


def verified(out, name, study_hash):
    receipt = out / "receipts" / f"{name}.json"
    if not receipt.exists():
        return False
    r = read(receipt)
    arm, seed, stage = r["arm"], r["seed"], r["stage"]
    require(name == f"{arm}{seed}_{stage}" and r["study_sha256"] == study_hash
            and r["step"] == STEPS[stage] and r["rows"] == 1538 * 7
            and r["parent"]["model_sha256"] == PARENTS[f"{arm}{seed}"]["model_sha256"]
            and sha(out / "scores" / f"{name}.csv.gz") == r["scores_sha256"],
            f"Changed scores, parent or protocol for {name}")
    return True


def verify_replies(work, out, name):
    """Keep numeric results portable, but flag a missing or damaged private copy on the pod."""
    raw = work / "replies" / f"{name}.jsonl.gz"
    if raw.exists():
        require(sha(raw) == read(out / "receipts" / f"{name}.json")["replies_sha256"],
                f"Changed private replies at {raw}. The numeric scores are still available.")
    else:
        print(f"WARNING: private replies missing at {raw}. Reusing only verified numeric scores.")


def run_cell(work, out, arm, seed, stage, parent, study_hash, facts, items, keep):
    import torch
    folder = folder_for(work, arm, seed, stage)
    name = f"{arm}{seed}_{stage}"
    if stage != "chat" and not keep and not (folder / f"model_{STEPS[stage]:06d}.pt").is_file():
        trained, rows, replies = live_qa(work, arm, seed, stage)
    else:
        if stage == "chat":
            trained = {k: parent[k] for k in ("model_sha256", "meta_sha256")}
        else:
            trained = qa_checkpoint(work, arm, seed, stage, parent, study_hash)
        trained["model_hash_kind"] = "checkpoint_file"
        rows, replies = evaluate(folder, facts, items, arm, seed, stage)
    gc.collect()
    torch.cuda.empty_cache()
    metrics = summary(rows, arm, seed, stage)
    require(len(rows) == len(replies) == len(items) == 1538 * 7, f"Missing output for {name}")
    require(all((r["arm"], r["seed"], r["stage"]) == (arm, seed, stage)
                and all(r[k] == reply[k] == item[k] for k in ("fact_id", "variant"))
                for r, reply, item in zip(rows, replies, items)), f"Misaligned output for {name}")
    scores = out / "scores" / f"{name}.csv.gz"
    raw = work / "replies" / f"{name}.jsonl.gz"
    save(raw, gzip.compress(b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in replies), mtime=0))
    save(scores, csv_bytes(rows))
    record(out / "receipts" / f"{name}.json",
           dict(arm=arm, seed=seed, stage=stage, step=STEPS[stage], parent=parent, study_sha256=study_hash,
                scores_sha256=sha(scores), replies_sha256=sha(raw), **metrics, **trained))
    require(verified(out, name, study_hash), f"Incomplete scores for {name}")
    print(f"Scored {name} — {metrics}", flush=True)


def write_report(out, draws):
    from transfer_report import report
    digest = sha(out / "study.json")
    names = {p.name.removesuffix(".csv.gz") for p in (out / "scores").glob("*.csv.gz")}
    require(names and names == {p.stem for p in (out / "receipts").glob("*.json")},
            "Missing score files or receipts. Finish the interrupted run first.")
    drift = []
    for name in sorted(names):
        require(verified(out, name, digest), f"Invalid result for {name}")
        receipt = read(out / "receipts" / f"{name}.json")
        expected = receipt["archived_hits"]
        if expected is not None and receipt["original_hits"] != expected:
            drift.append(f"- {name} produced {receipt['original_hits']} hits. The archive has {expected}.")
    path = report(out, draws)
    if drift:
        with path.open("a") as stream:
            stream.write("\n## Changes from archived counts\n\n" + "\n".join(drift) + "\n")
        print("WARNING: original-question counts differ from the archive. See the report.")
    print(f"Report written to {path}")


def queue(args, work, inputs, out):
    require(not work.is_relative_to(REPO) and not work.is_relative_to(inputs) and not inputs.is_relative_to(work)
            and not out.is_relative_to(work) and not work.is_relative_to(out),
            "Use a dedicated TRANSFER_ROOT outside the repository, results and input cache")
    marker = work / ".qa-transfer-v1.json"
    require(marker.exists() or not any(p.name != ".queue.lock" for p in work.iterdir()),
            f"TRANSFER_ROOT must be new or initialized by this experiment: {work}")
    record(marker, dict(version=1))
    for directory in ("qa_checkpoints", "chatsft_checkpoints", "base_checkpoints", "attempts", "data",
                      "tokenizer", "logs", "replies"):
        path = work / directory
        require(not path.is_symlink(), f"Unexpected symlink at {path}")
        path.mkdir(exist_ok=True)
    os.environ["NANOCHAT_BASE_DIR"] = str(work)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if args.mode == "data":
        reclaim_download(work)
    check_space(work, out)
    facts, items = prepare_data(inputs, work, args.offline)
    if args.mode == "data":
        print(f"Inputs ready under {work}. No weights needed.")
        return
    record(out / "study.json", study())
    study_hash = sha(out / "study.json")
    pending = []
    for seed in args.seeds:
        for arm in args.arms:
            for stage in args.stages:
                name = f"{arm}{seed}_{stage}"
                if not args.prepare_only and verified(out, name, study_hash):
                    verify_replies(work, out, name)
                    print(f"Reusing verified {name}")
                else:
                    pending.append((arm, seed, stage))
    if not pending:
        reclaim_download(work)
    else:
        import torch
        if not args.prepare_only or torch.cuda.is_available():
            device = runtime()
            if not args.prepare_only:
                record(out / "runtime.json", device)
            print(f"Device {device}. Pending evaluations {len(pending)}.")
    qa_fits = sum(t != "chat" for _, _, t in pending)
    if qa_fits:
        if args.keep_weights and not args.prepare_only:
            check_space(work, out, extra=qa_fits * MODEL_BYTES)
        validation_shards(args.offline)
    if pending:
        scratch = scratch_path(work)
        print(f"Temporary chat downloads use {scratch}. Only one parent at a time.")
        if args.prepare_only:
            print("Verification only. Newly downloaded chat weights will be released.")
    for (arm, seed), jobs in groupby(pending, key=lambda cell: cell[:2]):
        with staged_parent(inputs, work, arm, seed, args.offline, scratch=scratch) as parent:
            print(f"Verified chat parent {arm}{seed}.")
            if not args.prepare_only:
                for _, _, stage in jobs:
                    check_space(work, out)
                    run_cell(work, out, arm, seed, stage, parent, study_hash, facts, items, args.keep_weights)
    if not args.prepare_only:
        write_report(out, args.draws)


def main():
    args = parse()
    work = Path(os.environ.get("TRANSFER_ROOT", "/workspace/ctx_qa_transfer_v1")).resolve()
    inputs = Path(os.environ.get("INPUT_ROOT", "/workspace/acl_review_2026-12-10/inputs")).resolve()
    out = Path(os.environ.get("TRANSFER_RESULTS", HERE / "results")).resolve()
    if args.mode == "report":
        with lock(out):
            write_report(out, args.draws)
    elif args.mode == "data":
        with lock(work):
            queue(args, work, inputs, out)
    else:
        with lock(work), lock(out):
            queue(args, work, inputs, out)


if __name__ == "__main__":
    main()
