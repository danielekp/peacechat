"""Run one stage at a time. Only this queue's scored, temporary weights may be released."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from post_train import (BASE, HERE, REPO, RUNS, STEPS, VARIANT, check_base, checkpoint, command,
                        expected_run, files, read, receipt_path, record, register, require, sha,
                        study, validate_run, verify_training)

GIB = 2 ** 30


def link(path, dest):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_symlink() and not path.exists():
        path.symlink_to(dest, target_is_directory=True)
    require(path.is_symlink() and path.resolve(strict=True) == dest.resolve(strict=True),
            f"Wrong link at {path}, expected {dest}")


def dedicated(path, marker, identity):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not path.is_symlink() and (not any(path.iterdir()) or (path / marker).is_file()),
            f"Expected an empty or previously initialized run directory at {path}")
    record(path / marker, identity)


def setup(work, control, inputs, output, scratch):
    """Authenticate all six starting points before any long run."""
    require((control / ".ordinary-prefix-v1").read_text() == "ordinary-prefix-v1\n",
            "Use the persistent volume containing the completed O models")
    for p in (control, inputs, REPO):
        require(not work.is_relative_to(p) and not p.is_relative_to(work),
                "POST_ROOT must be separate from the base models, input cache and repository.")
    dedicated(work, ".matched-post-v1", {"version": 1})
    link(work / "tokenizer", control / "arm_O/tokenizer")
    expected = read(BASE / "preflight.json")["control"]["parent"]
    for name, key in (("tokenizer.pkl", "tokenizer_sha256"), ("token_bytes.pt", "token_bytes_sha256")):
        require(sha(work / "tokenizer" / name) == expected[key], f"Wrong tokenizer {name}")
    for directory in ("chatsft_checkpoints", "base_checkpoints", "attempts", "logs", "stage3"):
        path = work / directory
        require(not path.is_symlink(), f"Unexpected link at {path}")
        path.mkdir(exist_ok=True)
    # Keep chat weights on the volume until BOTH branches finish. Only the
    # short-lived QA checkpoint may use a separate scratch filesystem.
    qa = work / "qa_checkpoints"
    if qa.is_symlink() or (not qa.exists() and scratch.stat().st_dev != work.stat().st_dev
                           and shutil.disk_usage(scratch).free >= 6 * GIB):
        import hashlib
        target = scratch / ("ctx-qa-" + hashlib.sha256(str(work).encode()).hexdigest()[:20])
        dedicated(target, ".matched-qa-v1", {"work": str(work)})
        link(qa, target)
    else:
        qa.mkdir(exist_ok=True)
    print(f"Chat storage {work}, QA scratch {qa.resolve()}.")
    for arm, seed in RUNS:
        src = (control / f"arm_O/base_checkpoints/d24_ordinary_s{seed}" if arm == "O"
               else inputs / f"archive/X{seed}")
        print(f"Verifying {arm}{seed} at step 5524.")
        identity = check_base(src, arm, seed)
        link(checkpoint(work, arm, seed, "base"), src)
        record(receipt_path(output, arm, seed, "base"), identity)


def capacity(work, stage):
    """Allow for a 3.94 GiB model per stage and delayed shared-volume accounting."""
    qa = (work / "qa_checkpoints").resolve()
    shared = work.stat().st_dev == qa.stat().st_dev
    if stage == "chat":
        needs = [(work, 9)] if shared else [(work, 5), (qa, 5)]
    else:
        needs = [(qa, 5)]
    for path, minimum in needs:
        for i in range(61):
            free = shutil.disk_usage(path).free / GIB
            if free >= minimum:
                print(f"{path}: {free:.2f} GiB free.")
                break
            if i == 60:
                raise RuntimeError(f"Need {minimum} GiB under {path}, have {free:.2f}. "
                                   "Keep the original models and rerun after making space.")
            if i % 6 == 0:
                print(f"Waiting for disk space at {path}: {free:.2f}/{minimum} GiB ({i * 5}/300 s).")
            time.sleep(5)


def launch(work, arm, seed, stage):
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(work), WANDB_MODE="disabled")
    with subprocess.Popen(command(work, arm, seed, stage), cwd=REPO, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                if re.search(r"\b(?:loss|Validation bpb): [-+]?(?:nan|inf)\b", line, re.I):
                    raise RuntimeError(f"Nonfinite training metric in {arm}{seed} {stage}")
        except BaseException:
            proc.terminate()
            raise
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, proc.args)


def scored(output, arm, seed, stage):
    if not (output / "scores" / f"{arm}{seed}_{stage}.json").exists():
        return False
    from post_score import check_score
    check_score(output, arm, seed, stage)
    return True


def evaluate(work, inputs, output, arm, seed, stage):
    subprocess.run([sys.executable, str(HERE / "post_score.py"), "score", "--work", work, "--inputs", inputs,
                    "--output", output, "--arm", arm, "--seed", str(seed), "--stage", stage,
                    "--checkpoint", checkpoint(work, arm, seed, stage), "--step", str(STEPS[stage])],
                   cwd=REPO, check=True)
    require(scored(output, arm, seed, stage), f"No valid scores for {arm}{seed} {stage}")


def ensure_trained(work, output, arm, seed, stage):
    folder = checkpoint(work, arm, seed, stage)
    require(not folder.is_symlink(), f"Unexpected checkpoint link at {folder}")
    existing = folder.exists() and any(folder.iterdir())
    intent = work / "attempts" / f"{arm}{seed}_{stage}.json"
    require(not existing or intent.is_file(), f"Unrecognized weights at {folder}. Files left intact.")
    record(intent, expected_run(output, arm, seed, stage))
    if not existing:
        previous = receipt_path(output, arm, seed, stage)
        if previous.exists():
            # A recycled pod may lose local scratch between the QA save and
            # scoring. Preserve the old receipt. Never substitute a different
            # model for scored work or change the shared chat parent.
            require(stage in VARIANT and not scored(output, arm, seed, stage),
                    f"Missing previously trained weights at {folder}. Restore the work volume.")
            validate_run(output, arm, seed, stage, read(previous))
            abandoned = output / "unscored" / f"{previous.stem}_{sha(previous)}.json"
            abandoned.parent.mkdir(exist_ok=True)
            require(not abandoned.exists(), f"Duplicate lost attempt at {abandoned}")
            previous.rename(abandoned)
            print(f"Lost unscored QA scratch for {arm}{seed} {stage}. Repeating from the same chat model.")
        capacity(work, stage)
        print(f"Training {arm}{seed} {stage} to step {STEPS[stage]} with a fresh optimizer.")
        launch(work, arm, seed, stage)
    register(work, output, arm, seed, stage)


def release(work, output, arm, seed, stage):
    """Never remove a pretraining file, an unknown file or unverified work."""
    require(stage in ("chat", "real", "mixed"), "Refusing to release a base model")
    folder = checkpoint(work, arm, seed, stage)
    weights, meta = files(folder, stage)
    if not weights.exists():
        return
    require(not folder.is_symlink() and not weights.is_symlink() and not meta.is_symlink()
            and set(folder.iterdir()) == {weights, meta}, f"Unexpected files at {folder}")
    intent = work / "attempts" / f"{arm}{seed}_{stage}.json"
    require(read(intent) == expected_run(output, arm, seed, stage), "Wrong checkpoint provenance")
    for name in (("chat", "real", "mixed") if stage == "chat" else (stage,)):
        r = read(receipt_path(output, arm, seed, name))
        validate_run(output, arm, seed, name, r)
        require(scored(output, arm, seed, name), f"Missing verified scores for {arm}{seed} {name}")
    own = read(receipt_path(output, arm, seed, stage))
    require(sha(weights) == own["model_sha256"] and sha(meta) == own["checkpoint_meta_sha256"],
            f"Changed files under {folder}. Preserved for inspection.")
    weights.unlink()
    print(f"Released verified temporary {arm}{seed} {stage} weights.")


def run(work, inputs, output):
    record(output / "study.json", study(output))
    for arm, seed in RUNS:
        print(f"Checking {arm}{seed} and its completed stages.")
        done = {stage: scored(output, arm, seed, stage) for stage in STEPS}
        for stage in ("chat", "real", "mixed"):
            if done[stage]:
                validate_run(output, arm, seed, stage, read(receipt_path(output, arm, seed, stage)))
        if not done["base"]:
            evaluate(work, inputs, output, arm, seed, "base")
        if not all(done[s] for s in ("chat", "real", "mixed")):
            ensure_trained(work, output, arm, seed, "chat")
            if not done["chat"]:
                evaluate(work, inputs, output, arm, seed, "chat")
        for stage in VARIANT:
            if not done[stage]:
                ensure_trained(work, output, arm, seed, stage)
                evaluate(work, inputs, output, arm, seed, stage)
            release(work, output, arm, seed, stage)
        release(work, output, arm, seed, "chat")
        print(f"{arm}{seed} complete, all four stages verified.")
    verify_training(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("setup", "run"))
    for name in ("work", "inputs", "output", "control", "scratch"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    work, inputs, output = args.work.resolve(), args.inputs.resolve(), args.output.resolve()
    if args.action == "setup":
        setup(work, args.control.resolve(), inputs, output, args.scratch.resolve())
    else:
        require(read(work / ".matched-post-v1") == {"version": 1}, "Missing work directory marker")
        run(work, inputs, output)


if __name__ == "__main__":
    main()
