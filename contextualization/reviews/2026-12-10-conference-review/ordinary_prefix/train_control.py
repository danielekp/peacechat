"""Train the three ordinary-prefix models with the original prepacked trainer."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import zipfile

from ctx.protocol import sha256_file
from prepare import GIB, REPO, RESULTS, dump, save
from ready import check, certify
from verify_source import ACCUM, B, ENCODING, META, STEPS, T, TOKENIZER, require

# Only change to the original trainer is the opt-in omission of the final optimizer.
TRAINER = "f38726fb66e578914c6b396aed21f18a3bdd023392af8996a4797131b91a5489"
SAVES = (2000, 4000, STEPS)
FULL, MIDPOINT, FINAL_ONLY = SAVES[0], STEPS // 2, -1


def check_trainer():
    files = [*sorted((REPO / "nanochat").glob("*.py")), REPO / "scripts/base_train.py",
             REPO / "scripts/base_eval.py", REPO / "uv.lock"]
    require(hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest() == TRAINER,
            "The original training code or environment lock changed")


def config(reference, seed, resume, interval=FULL):
    # Preserve the X optimizer, loss, batch sizes, validation and schedule. Disable
    # network tracking, unrelated CORE evaluation and sample generation.
    require(interval in (FULL, MIDPOINT, FINAL_ONLY), "Unknown checkpoint interval")
    cfg = dict(reference["user_config"], model_tag=f"d24_ordinary_s{seed}", run="dummy",
               core_metric_every=-1, sample_every=-1, resume_from_step=resume, save_every=interval)
    if interval != FULL:
        cfg["omit_final_optimizer"] = True
    expected = dict(init_seed=seed, data_seed=seed, depth=24, max_seq_len=T, num_iterations=STEPS,
                    window_pattern="SSSL", device_batch_size=B, total_batch_size=B * T * ACCUM,
                    data_loader="prepacked", loss_normalization="fixed_nominal",
                    skip_preflight_check=False, fp8=False, eval_every=250, eval_tokens=41943040)
    require(all(cfg[k] == v for k, v in expected.items()), f"Unexpected X{seed} configuration")
    return cfg


def command(cfg):
    args = [sys.executable, "-m", "scripts.base_train"]
    for key, value in cfg.items():
        if key == "omit_final_optimizer" and value is True:
            args.append("--omit-final-optimizer")
            continue
        if value is False or value == "":
            continue  # store_true flags default to False, device is auto-detected.
        require(isinstance(value, (str, float, int)) and value is not True, f"Unexpected option: {key}")
        args.append(f"--{key.replace('_', '-')}={value}")
    return args


def validate_metadata(meta, step, seed, reference, cert, n_rows):
    """Check both the saved configuration and the next prefetched training row."""
    resume = meta["resume_from_step"]
    interval = meta["user_config"]["save_every"]
    saves = {FULL: SAVES, MIDPOINT: (MIDPOINT, STEPS), FINAL_ONLY: (STEPS,)}.get(interval, ())
    require(step in saves and (resume is None or resume in saves and resume < step), "Invalid save or resume step")
    expected = dict(step=step, init_seed=seed, data_seed=seed, data_loader="prepacked",
                    device_batch_size=B, max_seq_len=T, total_batch_size=B * T * ACCUM,
                    grad_accum_steps=ACCUM, num_iterations=STEPS, world_size=1, preflight="ok",
                    loss_normalization="fixed_nominal", loss_denominator_per_microbatch=B * T * ACCUM,
                    model_config=reference["model_config"], init_param_sha256=reference["init_param_sha256"],
                    user_config=config(reference, seed, resume if resume is not None else -1, interval))
    epoch, cursor = divmod(step * B * ACCUM, n_rows // B * B)
    state = dict(loader="prepacked", schema_version=1, epoch=epoch, cursor=cursor, B=B, world_size=1,
                 data_seed=seed, prepack_dataset_id=cert["prepack_dataset_id"]["O"])
    bindings = dict(tokenizer_sha256=TOKENIZER, encoding_fingerprint=ENCODING,
                    prepack_manifest_sha256=cert["prepack_manifest_sha256"],
                    prepack_dataset_id=state["prepack_dataset_id"],
                    build_summary_sha256=cert["build_summary_sha256"],
                    preflight_sha256=hashlib.sha256(dump(cert)).hexdigest())
    runtime = dict(torch_version="2.9.1+cu128", compute_dtype="torch.bfloat16", flash_attention_3=True,
                   world_size=1, torch_compile=True)
    for name, spec in (("", expected), ("dataloader_state_dict", state), ("bindings", bindings),
                       ("nondeterminism", runtime)):
        actual = meta[name] if name else meta
        for key, value in spec.items():
            require(actual.get(key) == value, f"O{seed} step {step}: mismatched {name} {key}")
    require("H100" in meta["nondeterminism"]["device_name"], "Wrong training device")
    for value in (meta["val_bpb"], meta["loop_state"]["smooth_train_loss"]):
        require(math.isfinite(value) and value > 0, f"O{seed} step {step}: invalid loss or validation score")


def files(folder, step):
    return (folder / f"model_{step:06}.pt", folder / f"optim_{step:06}_rank0.pt", folder / f"meta_{step:06}.json")


def inspect(folder, seed, reference, cert, n_rows):
    """Never overwrite incomplete or foreign checkpoints, including on restart."""
    if not folder.exists():
        return -1
    existing = set(folder.iterdir())
    latest, interval = -1, None
    for step in sorted((*SAVES, MIDPOINT)):
        model, optim, path = files(folder, step)
        if path not in existing:
            continue
        require(path.is_file() and not path.is_symlink(), f"Invalid metadata at {folder}")
        meta = json.loads(path.read_text())
        validate_metadata(meta, step, seed, reference, cert, n_rows)
        mode = meta["user_config"]["save_every"]
        require(interval in (None, mode), f"Mixed checkpoint modes at {folder}")
        interval = mode
        if mode == FULL:
            index = SAVES.index(step)
            require(latest == (-1 if index == 0 else SAVES[index - 1]), f"Incomplete history at {folder}")
        paths = {model, path}
        if step != STEPS or mode == FULL:
            paths.add(optim)
        require(paths <= existing, f"Incomplete checkpoint at {folder}. Preserved for inspection.")
        require(all(p.is_file() and not p.is_symlink() for p in paths), f"Invalid files at {folder}")
        existing -= paths
        latest = step
    require(not existing, f"Incomplete or unexpected checkpoint files at {folder}. Preserved for inspection.")
    if latest != -1:
        count = 1 if latest == STEPS and interval != FULL else 2
        for path in files(folder, latest)[:count]:
            with zipfile.ZipFile(path) as archive:
                require(any(n.endswith("/data.pkl") for n in archive.namelist()) and archive.testzip() is None,
                        f"Invalid PyTorch checkpoint: {path}")
    return latest


def full_cost(step):
    return 10 * sum(s > step for s in SAVES)


def minimum_space(steps):
    """GiB needed for the remaining models and reserve.

    The archived model and optimizer are 3.94 and 5.35 GiB. Round a model
    to 4 GiB, a full checkpoint to 10 GiB and allow 2 GiB for other writes.
    A compact run releases its temporary midpoint before the next seed.
    """
    remaining = sum(4 if s in (-1, MIDPOINT) else full_cost(s) for s in steps)
    # A resumed midpoint already occupies 9.28 GiB. Credit only 9 GiB
    # against subsequent seeds and still require room for this seed's final.
    return 2 + (max(4, remaining - 9) if steps[0] == MIDPOINT else remaining)


def available_space(work, steps):
    """On shared volumes, unlink can succeed before free space is updated."""
    need = minimum_space(steps)
    free = shutil.disk_usage(work).free / GIB
    if free < need and len(steps) < len(META):
        # Also covers restarting the launcher after a previous seed finished.
        for elapsed in range(0, 300, 5):
            if elapsed % 30 == 0:
                print(f"Disk at {work}: {free:.2f} GiB free, need {need} GiB. "
                      f"Waiting for storage to update ({elapsed}/300 s).", flush=True)
            time.sleep(5)
            free = shutil.disk_usage(work).free / GIB
            if free >= need:
                print(f"Disk now reports {free:.2f} GiB free. Continuing.", flush=True)
                break
    return free


def save_interval(free, steps):
    """Choose storage only. Never change optimization, validation or the seed order."""
    need = minimum_space(steps)
    require(free >= need, f"Need {need} GiB of free disk space for remaining models and reserve, "
            f"have {free:.2f} GiB. Completed seeds are safe. Free disk space and rerun train.sh.")
    if steps[0] == MIDPOINT:
        return MIDPOINT
    if steps[0] != -1 or free >= 4 + sum(full_cost(s) for s in steps):
        return FULL
    return MIDPOINT if free >= 16 else FINAL_ONLY


def finish(folder, seed, reference, result):
    # Called only after inspection verifies the metadata, inventory and final
    # weights. The receipt must be durable before retiring a temporary save.
    record = receipt(folder, seed, reference)
    save(result, dump(record))
    final = json.loads(files(folder, STEPS)[2].read_text())
    temporary = files(folder, MIDPOINT)
    if final["user_config"]["save_every"] == MIDPOINT and temporary[2].is_file():
        for path in temporary:
            path.unlink()
        print(f"O{seed} verified. Released temporary step {MIDPOINT} checkpoint.")
    return record


def run_training(work, cfg):
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(work / "arm_O"), WANDB_MODE="disabled")
    with subprocess.Popen(command(cfg), cwd=REPO, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                if re.search(r"\b(?:loss|Validation bpb|nominal): [-+]?(?:nan|inf)\b", line, re.I):
                    raise RuntimeError(f"Nonfinite training metric for {cfg['model_tag']}")
        except BaseException:
            proc.terminate()
            raise
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, proc.args)


def receipt(folder, seed, reference):
    model, _, path = files(folder, STEPS)
    meta = json.loads(path.read_text())
    return dict(seed=seed, step=STEPS, val_bpb=meta["val_bpb"], x_val_bpb=reference["val_bpb"],
                model_sha256=sha256_file(model, chunk=8 << 20), checkpoint_meta_sha256=sha256_file(path),
                x_checkpoint_meta_sha256=META[seed], init_param_sha256=meta["init_param_sha256"],
                prepack_dataset_id=meta["bindings"]["prepack_dataset_id"],
                preflight_sha256=meta["bindings"]["preflight_sha256"], trainer_sha256=TRAINER,
                device=meta["nondeterminism"]["device_name"], resume_from_step=meta["resume_from_step"],
                total_training_seconds=meta["loop_state"]["total_training_time"])


def train(work, inputs, output):
    check_trainer()
    checked = check(work, inputs, output)
    n_rows = checked["control"]["parent"]["n_rows"]
    base = work / "arm_O/base_checkpoints"
    require(not base.is_symlink(), "Unexpected checkpoint directory link")
    pending = []
    # Check every existing run before allocating any more GPU time.
    for seed in META:
        reference = json.loads((inputs / f"archive/X{seed}/meta_005524.json").read_text())
        cert = certify(work, checked, seed)
        folder = base / config(reference, seed, -1)["model_tag"]
        require(not folder.is_symlink(), f"Unexpected link at {folder}")
        result = output / f"train_O{seed}.json"
        step = inspect(folder, seed, reference, cert, n_rows)
        if step == STEPS:
            finish(folder, seed, reference, result)
            print(f"O{seed} already complete and verified.")
            continue
        require(not result.exists(), f"Missing completed model for {result}. Check the volume.")
        pending.append((seed, step, reference, cert, folder, result))

    for i, (seed, step, reference, cert, folder, result) in enumerate(pending):
        # Re-read free space between seeds, including on a restarted queue.
        steps = [p[1] for p in pending[i:]]
        free = available_space(work, steps)
        interval = save_interval(free, steps)
        policy = {FULL: "keep all checkpoints", MIDPOINT: "temporary step 2762 and final weights",
                  FINAL_ONLY: "final weights only, no intermediate restart"}[interval]
        print(f"O{seed}: {free:.1f} GiB free. Storage policy: {policy}.")
        save(work / f"exposure_by_seed/seed_{seed}/PREFLIGHT_OK.json", dump(cert))
        save(work / "exposure/PREFLIGHT_OK.json", dump(cert), update=True)
        status = "from scratch" if step == -1 else f"from step {step}"
        print(f"Training O{seed} {status} to {STEPS} steps.", flush=True)
        run_training(work, config(reference, seed, step, interval))
        require(inspect(folder, seed, reference, cert, n_rows) == STEPS, f"O{seed} did not finish")
        record = finish(folder, seed, reference, result)
        print(f"O{seed} verified. Validation bits per byte: O {record['val_bpb']:.6f}, X {record['x_val_bpb']:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    train(args.work.resolve(), args.inputs.resolve(), RESULTS)
