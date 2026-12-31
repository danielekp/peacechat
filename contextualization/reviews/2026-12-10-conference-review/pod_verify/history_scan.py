"""Find historical runs on the mounted volumes and compare only unambiguous matches."""

import argparse
import csv
import json
import os
import re
import tempfile
from pathlib import Path

import history
from ctx.protocol import sha256_file


REVIEW = Path(__file__).resolve().parents[1]
REPO = REVIEW.parents[2]
FIELDS = ("run", "status", "compared_steps", "mismatched_steps", "reason")


def queue_logs(root):
    found = {}
    for path in sorted((root / "logs").glob("*.log")):
        if path.is_file():
            with path.open(encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    marker = history.run_marker(line)
                    if marker:
                        found.setdefault(marker, []).append(path)
    return found


def find_log(root, queues, run_id, control):
    if not run_id or not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
        raise ValueError("Missing or invalid run ID")
    if root not in queues:
        queues[root] = queue_logs(root)
    choices = queues[root].get(run_id, [])
    if not choices and not control:
        choices = {p.resolve() for base in (root, REPO, REPO / "contextualization")
                   for p in (base / "wandb").glob(f"run-????????_??????-{run_id}/files/output.log")
                   if p.is_file()}
    if len(choices) != 1:
        raise ValueError("Ambiguous run logs" if choices else "Missing run log")
    return next(iter(choices))


def audit(arm, seed, root, inputs, output, queues, cache):
    run = f"{arm}{seed}"
    control = arm == "O"
    receipt = (f"ordinary_prefix/results/train_{run}.json" if control
               else f"review_controls/results/{run}.json")
    expected = json.loads((REVIEW / receipt).read_text())["checkpoint_meta_sha256"]
    out = output / run
    table, summary = out / "history_steps.csv", out / "history_summary.json"
    if out.is_symlink() or summary.is_symlink() or table.is_symlink():
        raise ValueError("Unexpected output symlink")
    if summary.exists() or table.exists():
        if not (summary.is_file() and table.is_file()):
            raise ValueError("Incomplete existing result")
        info = json.loads(summary.read_text())
        if (not isinstance(info, dict) or info.get("checkpoint_meta_sha256") != expected or info.get("arm") != arm
                or info.get("data_seed") != seed or info.get("history_steps_sha256") != sha256_file(table)):
            raise ValueError("Existing result failed identity or table check")
        return info, "existing"

    base = root / f"arm_{arm}"
    tag = f"d24_ordinary_s{seed}" if control else f"d24_full_s{seed}"
    candidates = [p for p in (base / "base_checkpoints" / tag / "meta_005524.json",
                              inputs / "archive" / run / "meta_005524.json") if p.is_file()]
    meta = next((p for p in candidates if sha256_file(p) == expected), None)
    if meta is None:
        raise ValueError("Wrong final metadata digest" if candidates else "Missing final metadata")
    packed = base / "prepacked"
    manifest = packed / "prepack_manifest.json"
    if not manifest.is_file():
        raise ValueError("Missing prepack manifest")
    data = json.loads(manifest.read_text())
    if data["arm"] != arm:
        raise ValueError("Wrong prepack arm")
    run_id = run if control else (json.loads(meta.read_text()).get("wandb_run") or {}).get("id")
    log = find_log(root, queues, run_id, control)
    if not cache:
        # A partial volume restore should fail before reading gigabytes of prefixes.
        for chunk in data["row_files"]:
            name = chunk.get("mask_file", chunk["file"].replace("rows_", "mask_"))
            if Path(name).name != name or not (packed / name).is_file():
                raise ValueError(f"Missing or invalid mask {Path(name).name}")
    info = history.main(["--output", str(out), "--prepacked-dir", str(packed), "--data-seed", str(seed),
                         "--checkpoint-meta", str(meta), "--log", str(log), "--run-id", run_id],
                        row_cache=cache)
    return info, "queue" if log.name != "output.log" else "W&B"


def scan(output, training, inputs, control):
    if any(output.resolve().is_relative_to(p.resolve()) for p in (training, inputs, control)):
        raise ValueError("Choose an output directory outside the input volumes")
    output.mkdir(parents=True, exist_ok=True)
    index = output / "history_index.csv"
    if index.is_symlink() or (index.exists() and not index.is_file()):
        raise ValueError("Unexpected history index path")
    if index.exists():
        with index.open() as stream:
            if next(csv.reader(stream), []) != list(FIELDS):
                raise ValueError("Unexpected existing history index")
    queues, rows = {}, []
    for arm in "CRXEO":
        cache = {}  # Hold one arm's verified per-row counts across its three seeds.
        for seed in (1, 2, 3):
            run = f"{arm}{seed}"
            root = control if arm == "O" else training
            try:
                info, source = audit(arm, seed, root, inputs, output, queues, cache)
                row = (run, info["status"], info["compared_steps"], info["mismatched_steps"], source)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                reason = f"{error.strerror} ({Path(error.filename).name})" if isinstance(error, OSError) and error.filename else str(error)
                row = (run, "skipped", "", "", reason)
            print(*row, flush=True)
            rows.append(row)
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=output, delete=False) as stream:
        csv.writer(stream).writerows([FIELDS, *rows])
    Path(stream.name).replace(index)
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    training = os.getenv("TRAINING_ROOT") or os.getenv("CTX_EXP") or "/workspace/ctx_v2_build1_recovered"
    inputs = os.getenv("INPUT_ROOT") or "/workspace/acl_review_2026-12-10/inputs"
    control = os.getenv("CONTROL_ROOT") or "/workspace/ctx_ordinary_prefix_v1"
    print(scan(args.output, Path(training), Path(inputs), Path(control)))
