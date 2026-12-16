"""Build the separate O packed stream, verify its differences from X and test the loader."""
import argparse
import fcntl
import gzip
import io
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from ctx.exposure import load_manifest_rows, read_exposure_csv, write_exposure_csv, list_shards
from ctx.prepack import dataset_id_of, tokenizer_dir_fingerprint
from ctx.protocol import sha256_file
from nanochat.tokenizer import RustBPETokenizer
from phrases import PrefixBank
from rewrite import Rewriter, require
import verify_source as source

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
RESULTS = HERE / "results"
GIB = 2 ** 30


def dump(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def save(path, data, *, update=False):
    """Atomic replacement for reports. An existing training artifact must match exactly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), f"Unexpected link at {path}")
    if path.exists() and not update:
        require(path.read_bytes() == data, f"Existing file differs: {path}. Use a fresh CONTROL_ROOT.")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    Path(f.name).replace(path)


def clone(src, dst, digest):
    dst.parent.mkdir(parents=True, exist_ok=True)
    require(not dst.is_symlink(), f"Unexpected link at {dst}")
    if not dst.exists():
        with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as f, src.open("rb") as stream:
            shutil.copyfileobj(stream, f, 8 << 20)
        Path(f.name).replace(dst)
    require(sha256_file(dst) == digest, f"Copy differs at {dst}")


def rewrite_chunks(packed, target, original, entries, slots, writer):
    """Only modify the allowed tokens. Byte-check every output on new and resumed builds."""
    slots.sort(key=lambda r: (r["row_index"], r["insert_tok_start"]))
    i = offset = 0
    out = []
    target.mkdir(parents=True, exist_ok=True)
    changed = 0
    ledger = io.BytesIO()
    with gzip.GzipFile(fileobj=ledger, mode="wb", mtime=0, compresslevel=4) as changes:
        for index, chunk in enumerate(original["row_files"]):
            if index % 20 == 0:
                print(f"Building O chunk {index+1}/{len(original['row_files'])}, checked {i:,} inserts")
            rows = np.load(packed / chunk["file"], allow_pickle=False)
            masks = np.load(packed / chunk["mask_file"], allow_pickle=False)
            require(rows.shape == masks.shape == (chunk["n_rows"], original["T"] + 1), "Chunk shape changed")
            ordinary = rows.copy()
            while i < len(slots) and slots[i]["row_index"] < offset + len(rows):
                slot = slots[i]
                local = slot["row_index"] - offset
                require(local >= 0, "Invalid local row index")
                entry = entries.pop((slot["fact_id"], slot["occurrence"]))
                patch = writer.edit(rows[local], masks[local], slot, entry)
                a, b = patch["start"], patch["stop"]
                claim = slot["claim_tok_start"]
                require(slot["insert_tok_start"] <= a < b and b - a == len(patch["tokens"])
                        and (b == claim or (b + 1 == claim and rows[local, b:claim].tolist() == writer.space_ids)),
                        "Bad preamble span")
                ordinary[local, a:b] = patch["tokens"]
                changes.write((json.dumps(patch, sort_keys=True) + "\n").encode())
                i += 1
            changed += int(np.count_nonzero(ordinary != rows))
            # Counts include only differing IDs inside the validated, disjoint edit intervals.
            require(changed == writer.changed, "Unexpected changes outside the approved edits")
            buf = io.BytesIO()
            np.save(buf, ordinary, allow_pickle=False)
            dest = target / chunk["file"]
            save(dest, buf.getvalue())
            require(np.array_equal(ordinary, np.load(dest, mmap_mode="r", allow_pickle=False)),
                    "Saved rows differ from expected tokens")
            clone(packed / chunk["mask_file"], target / chunk["mask_file"], chunk["mask_sha256"])
            out.append(dict(chunk, sha256=sha256_file(dest)))
            offset += len(rows)
    require(i == len(slots) and not entries and offset == original["n_rows"], "Incomplete coverage")
    save(target / "replacements.jsonl.gz", ledger.getvalue())
    with tempfile.TemporaryDirectory() as work:
        index = Path(work) / "index.csv"
        write_exposure_csv(index, (dict(r, arm="O") for r in slots))
        save(target / "occurrence_exposure.csv", index.read_bytes())
    return out


def prepare(root, work, receipt):
    arm, dest = root / "arm_X", work / "arm_O"
    packed, target = arm / "prepacked", dest / "prepacked"
    original = json.loads((packed / "prepack_manifest.json").read_text())
    require(sha256_file(packed / "prepack_manifest.json") == receipt["prepack_manifest_sha256"]
            and sha256_file(packed / "occurrence_exposure.csv") == receipt["exposure_index_sha256"],
            "Source changed after verification")
    for name, field in (("tokenizer.pkl", "tokenizer_sha256"), ("token_bytes.pt", "token_bytes_sha256")):
        clone(arm / "tokenizer" / name, dest / "tokenizer" / name, receipt[field])
    require(tokenizer_dir_fingerprint(dest / "tokenizer")["encoding_fingerprint"] == receipt["encoding_fingerprint"],
            "Wrong live tokenizer")
    tok = RustBPETokenizer.from_directory(str(dest / "tokenizer"))
    require(tok.get_bos_token_id() == original["bos_token_id"], "Wrong BOS")
    writer = Rewriter(tok, PrefixBank(tok))

    # Train via prepacked rows only. Copy just the unmodified validation shard for validation BPB.
    val = Path(list_shards(arm / "base_data")[-1])
    val_sha = json.loads((root / "build_summary.json").read_text())["shard_hashes"]["X"][val.name]
    records = load_manifest_rows(root, arm="X")
    require(all(r["shard_file"] != val.name for r in records), "Intervention in validation")
    entries = {(r["fact_id"], int(r["occurrence"])): r for r in records}
    slots = read_exposure_csv(packed / "occurrence_exposure.csv")
    require(len(entries) == len(slots) == len(records) == receipt["n_occurrences"], "Slot mismatch")
    clone(val, dest / "base_data" / val.name, val_sha)
    require(list_shards(dest / "base_data") == [str(dest / "base_data" / val.name)],
            "Unexpected validation split")
    chunks = rewrite_chunks(packed, target, original, entries, slots, writer)
    stats = writer.report()
    require(stats["occurrences"] == stats["distinct_within_fact_O"] == len(slots)
            and stats["distinct_prefixes_O"] >= .98 * stats["distinct_prefixes_X"]
            and len(stats["examples"]) == 22, "Insufficient preamble diversity or incomplete wrapper coverage")

    dataset = dataset_id_of(original["T"], original["n_rows"], chunks)
    require(dataset != receipt["prepack_dataset_id"], "New arm did not change")
    # Keep only valid packed-stream fields. There is no new raw training parquet corpus.
    keep = ("schema_version", "T", "n_rows", "pad_token_id", "bos_token_id", "encoding_fingerprint",
            "tokenizer_file_sha256", "tokenizer_sha256", "scored_tokens_total", "active_targets_total",
            "active_targets_per_row", "masked_tokens_total", "n_occurrences", "reserved_regions",
            "rows_per_file", "exposure_index", "exposure_schema_version", "exposure_status_counts")
    manifest = {k: original[k] for k in keep if k in original}
    manifest.update(arm="O", protocol="ordinary-prefix-v1", row_files=chunks, prepack_dataset_id=dataset,
                    parent_dataset_id=receipt["prepack_dataset_id"],
                    exposure_index_sha256=sha256_file(target / "occurrence_exposure.csv"),
                    edits_sha256=sha256_file(target / "replacements.jsonl.gz"))
    save(target / "prepack_manifest.json", dump(manifest))
    control = dict(protocol=manifest["protocol"], parent=receipt, statistics=stats,
                   prepack_dataset_id=dataset, prepack_manifest_sha256=sha256_file(target / "prepack_manifest.json"),
                   validation_sha256=val_sha, edits_sha256=manifest["edits_sha256"],
                   generator={name: sha256_file(HERE / name) for name in ("phrases.py", "rewrite.py")},
                   plan_sha256=sha256_file(HERE / "PLAN.md"))
    save(work / "build_summary.json", dump(control))
    return control, writer.rows, tok


def check_paths(root, work, inputs):
    for other in (root, inputs, REPO):
        require(not work.is_relative_to(other) and not other.is_relative_to(work),
                "CONTROL_ROOT must be separate from the repository, training source and archive")
    work.mkdir(parents=True, exist_ok=True)
    tag = work / ".ordinary-prefix-v1"
    require(not any(work.iterdir()) or tag.is_file(), "Use a fresh dedicated CONTROL_ROOT")
    save(tag, b"ordinary-prefix-v1\n")
    require(not (work / "arm_O/base_checkpoints").exists(), "Already used for training. Keep this arm intact.")
    for p in (work / "arm_O", *(work / "arm_O" / x for x in ("tokenizer", "base_data", "prepacked"))):
        require(not p.is_symlink(), f"Unexpected link at {p}")
    return work


def check_space(root, work):
    packed = root / "arm_X/prepacked"
    val = Path(list_shards(root / "arm_X/base_data")[-1])
    todo = [(src, work / "arm_O/prepacked" / src.name) for src in packed.glob("*.npy")]
    todo.append((val, work / "arm_O/base_data" / val.name))
    budget = sum(src.stat().st_size for src, dst in todo if not dst.exists()) + GIB
    free = shutil.disk_usage(work).free
    print(f"Additional disk needed {budget/GIB:.1f} GiB, available {free/GIB:.1f} GiB")
    require(budget <= free, "Insufficient space for an independent copy. No files deleted.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    args = parser.parse_args()
    root, inputs = args.root.resolve(), args.inputs.resolve()
    work = check_paths(root, args.work.resolve(), inputs)
    # Some shared volumes implement flock with POSIX record locks. Exclusive
    # locks then need a writable descriptor. Keep the existing marker intact.
    with (work / ".ordinary-prefix-v1").open("r+b") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another control check is using {work}.") from None
        from smoke import check_device, run
        status = RESULTS / "preflight.json"
        def report(stage, **kw):
            save(status, dump(dict(stage=stage, **kw)), update=True)
            print(stage, flush=True)
        report("Checking runtime")
        check_device()
        check_space(root, work)
        report("Checking source data")
        origin = source.verify(root, inputs)
        report("Building control", source=origin)
        control, edited, tok = prepare(root, work, origin)
        report("Checking GPU and training loader", control=control)
        smoke = run(work, control, edited, tok)
        report("PASS", control=control, gpu=smoke, free_GiB=round(shutil.disk_usage(work).free / GIB, 1))
        print("Control prepared. All checks passed. No optimizer updates or checkpoint uploads.")


if __name__ == "__main__":
    main()
