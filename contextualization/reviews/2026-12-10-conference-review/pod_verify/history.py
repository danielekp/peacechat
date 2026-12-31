"""Compare one historical fixed-nominal run with the scheduled target counts on CPU."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from ctx.prepack import dataset_id_of, epoch_order
from ctx.protocol import PREPACK_SCHEMA, sha256_file


def run_marker(line):
    match = (re.search(r"\bwandb run: \S+ \(([^)]+)\)", line)
             or re.search(r"\bTraining (O\d+) from (?:scratch|step \d+) to \d+ steps", line))
    return match[1] if match else None


def stdout_counts(path, run_id, steps):
    """Read base_train stdout, optionally selecting a run_arm or train_control section."""
    standalone = (run_id and path.name == "output.log" and path.parent.name == "files"
                  and re.fullmatch(r"run-\d{8}_\d{6}-" + re.escape(run_id), path.parent.parent.name))
    selected = run_id is None or standalone
    previous = None
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            marker = run_marker(line)
            if marker:
                if standalone and marker != run_id:
                    raise ValueError("Conflicting W&B run ID inside output.log")
                if run_id is None and previous and previous != marker:
                    raise ValueError("Multiple runs in log. Select one with --run-id.")
                previous = marker
                selected = run_id is None or marker == run_id
                continue
            if not selected:
                continue
            header = re.search(r"\bstep (\d+)/(\d+) ", line)
            if not header:
                continue
            active = re.search(r"\bactive: (\d+)/(\d+)\b", line)
            if int(header[2]) != steps:
                raise ValueError(f"Wrong training horizon at {header[0]}, check --steps and --run-id")
            if active:
                yield int(header[1]), int(active[1]), int(active[2])
            elif "per_active_tok: n/a (0 active targets)" in line:
                yield int(header[1]), 0, None
            elif "loss:" in line:
                raise ValueError(f"No valid active-target count at {header[0]}")


def integer(value):
    # CSV exports may represent integral values with a decimal point.
    if not re.fullmatch(r"\d+(?:\.0+)?", (value or "").strip()):
        raise ValueError(f"Expected an exact nonnegative integer, got {value!r}")
    return int(value.split(".")[0])


def csv_counts(path, planned=False):
    key = "planned_active_targets" if planned else "train/active_targets"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"step", key}.issubset(rows.fieldnames or []):
            raise ValueError(f"{path} requires columns step,{key}")
        for row in rows:
            if not planned and not row[key]:  # validation or evaluation record
                continue
            nominal = row.get("train/nominal_targets") if not planned else None
            yield integer(row["step"]), integer(row[key]), integer(nominal) if nominal else None


def checked_counts(records, steps, nominal):
    counts = {}
    for step, active, total in records:
        if not 0 <= step < steps or not 0 <= active <= nominal or total not in (None, nominal):
            raise ValueError(f"Incompatible step or target counts: {(step, active, total)}")
        if step in counts:
            raise ValueError(f"Duplicate step {step}. Supply a single run, or select it with --run-id.")
        counts[step] = active
    if not counts:
        raise ValueError("No active-target counts found. Check the log format and run selection.")
    return counts


def step_totals(per_row, args, info):
    """Drop the incomplete microbatch each epoch. Accumulation can span epochs."""
    micro = args.batch_size * args.world_size
    epoch_rows = len(per_row) // micro * micro
    if not epoch_rows:
        raise ValueError("Too few rows for one complete microbatch")
    consumed = args.steps * args.grad_accum * micro
    ordered = np.empty(consumed, dtype=np.int64)
    digest = hashlib.sha256()
    for epoch, start in enumerate(range(0, consumed, epoch_rows)):
        take = min(epoch_rows, consumed - start)
        order = epoch_order(args.data_seed, epoch, len(per_row))[:take]
        digest.update(order.astype("<i8", copy=False))
        ordered[start:start + take] = per_row[order]
    info.update(row_order_sha256=digest.hexdigest(), rows_consumed=consumed)
    return ordered.reshape(args.steps, -1).sum(axis=1).tolist()


def scheduled_counts(args, info, row_cache=None):
    path = args.prepacked_dir / "prepack_manifest.json"
    manifest = json.loads(path.read_text())
    n = manifest["n_rows"]
    files = manifest["row_files"]
    dataset_id = dataset_id_of(args.seq_len, n, files)
    if (manifest["schema_version"] != PREPACK_SCHEMA or manifest["T"] != args.seq_len
            or manifest["prepack_dataset_id"] != dataset_id or sum(f["n_rows"] for f in files) != n):
        raise ValueError(f"Incompatible or inconsistent manifest {path}")
    info.update(arm=manifest["arm"], data_seed=args.data_seed, n_rows=n,
                prepack_manifest_sha256=sha256_file(path), prepack_dataset_id=dataset_id)
    if args.checkpoint_meta:
        meta = json.loads(args.checkpoint_meta.read_text())
        expected = dict(step=args.steps, num_iterations=args.steps, data_seed=args.data_seed,
                        device_batch_size=args.batch_size, world_size=args.world_size,
                        max_seq_len=args.seq_len, grad_accum_steps=args.grad_accum,
                        data_loader="prepacked", loss_normalization="fixed_nominal")
        for key, value in expected.items():
            if meta.get(key) != value:
                raise ValueError(f"Final checkpoint disagrees on {key}")
        for key in ("prepack_manifest_sha256", "prepack_dataset_id"):
            if meta["bindings"].get(key) != info[key]:
                raise ValueError(f"Final checkpoint disagrees on {key}")
        run_id = (meta.get("wandb_run") or {}).get("id")
        if manifest["arm"] == "O":
            run_id = f"O{args.data_seed}"
        if args.run_id and run_id != args.run_id:
            raise ValueError("Final checkpoint disagrees on --run-id")
        info["checkpoint_meta_sha256"] = sha256_file(args.checkpoint_meta)

    key = info["prepack_manifest_sha256"]
    if row_cache is not None and key in row_cache:
        return step_totals(row_cache[key], args, info)
    per_row = np.empty(n, dtype=np.int64)
    offset = 0
    for chunk in files:
        path = args.prepacked_dir / chunk.get("mask_file", chunk["file"].replace("rows_", "mask_"))
        if sha256_file(path) != chunk["mask_sha256"]:
            raise ValueError(f"Mask hash mismatch in {path}")
        mask = np.load(path, mmap_mode="r", allow_pickle=False)
        size = chunk["n_rows"]
        if mask.shape != (size, args.seq_len + 1) or mask.dtype != np.uint8 or mask.max() > 1:
            raise ValueError(f"Invalid mask in {path}")
        # Position zero is input-only. The loader masks target j with mask[j + 1].
        per_row[offset:offset + size] = mask[:, 1:].sum(axis=1)
        offset += size

    if row_cache is not None:
        row_cache[key] = per_row
    return step_totals(per_row, args, info)


def compare(args, row_cache=None):
    if min(args.steps, args.batch_size, args.seq_len, args.world_size, args.grad_accum) < 1:
        raise ValueError("Schedule dimensions must be positive")
    if args.prepacked_dir and args.output.resolve().is_relative_to(args.prepacked_dir.resolve()):
        raise ValueError("Choose an output directory outside the prepack")
    table = args.output / "history_steps.csv"
    summary = args.output / "history_summary.json"
    if summary.exists() or table.exists():
        raise FileExistsError("History results already exist. Use another --output directory.")
    nominal = args.batch_size * args.seq_len * args.world_size * args.grad_accum
    info = dict(steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len,
                world_size=args.world_size, grad_accum=args.grad_accum, nominal_targets_per_step=nominal,
                log_sha256=sha256_file(args.log), run_id=args.run_id)
    if args.log.suffix.lower() == ".csv":
        if args.run_id:
            raise ValueError("--run-id filters queue stdout only. Supply a single run's CSV.")
        records = csv_counts(args.log)
    else:
        records = stdout_counts(args.log, args.run_id, args.steps)
    logged = checked_counts(records, args.steps, nominal)
    if args.prepacked_dir:
        if args.data_seed is None:
            raise ValueError("--prepacked-dir requires the training --data-seed")
        planned = scheduled_counts(args, info, row_cache)
    else:
        if args.checkpoint_meta or args.data_seed is not None:
            raise ValueError("--checkpoint-meta and --data-seed apply only to --prepacked-dir")
        planned = checked_counts(csv_counts(args.planned_csv, planned=True), args.steps, nominal)
        if len(planned) != args.steps:
            raise ValueError("The plan must cover every optimizer step")
        info["planned_csv_sha256"] = sha256_file(args.planned_csv)

    delta = {i: value - planned[i] for i, value in logged.items()}
    mismatches = sum(d != 0 for d in delta.values())
    info.update(compared_steps=len(delta), missing_steps=args.steps - len(delta),
                mismatched_steps=mismatches, max_absolute_difference=max(map(abs, delta.values())),
                status="mismatch" if mismatches else "partial_agreement" if len(delta) < args.steps else "agreement",
                scope="Counts only. Agreement cannot establish historical device batch identity.")
    args.output.mkdir(parents=True, exist_ok=True)
    with table.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "planned_active_targets", "logged_active_targets", "logged_minus_planned"])
        for step in range(args.steps):
            writer.writerow([step, planned[step], logged.get(step), delta.get(step)])
    info["history_steps_sha256"] = sha256_file(table)
    with summary.open("x") as stream:
        json.dump(info, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return info


def main(argv=None, *, row_cache=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True, help="base_train stdout or historical counts .csv")
    parser.add_argument("--run-id", help="select one queue run by W&B ID or ordinary-prefix label (O1, O2, O3)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prepacked-dir", type=Path, help="directory with prepack_manifest.json and masks")
    source.add_argument("--planned-csv", type=Path, help="complete independent plan with step,planned_active_targets")
    parser.add_argument("--checkpoint-meta", type=Path, help="final checkpoint metadata to verify the schedule and manifest")
    parser.add_argument("--data-seed", type=int, help="actual row-order seed, required with --prepacked-dir")
    parser.add_argument("--steps", type=int, default=5524)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=64)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=2048)
    args = parser.parse_args(argv)
    return compare(args, row_cache)


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True))
