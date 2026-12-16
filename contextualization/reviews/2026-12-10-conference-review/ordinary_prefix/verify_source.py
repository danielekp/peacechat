"""Read-only verification of the exact X input stream used for the three archived runs.

The packed manifest is pinned by the original checkpoint metadata. Its reserved
regions bind the otherwise unhashed exposure index to document IDs and physical
rows. Verification of the actual insert tokens at these offsets belongs to the
replacement pass. No other arm's training rows, model weights or network needed.
"""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from ctx.exposure import manifest_path, read_exposure_csv
from ctx.prepack import dataset_id_of, schedule_of_rows
from ctx.protocol import sha256_file
from nanochat.dataloader import prepacked_epoch_order


# Seed-1 verification.json, analysis_v2/compatibility.json and the three
# archived paraphrase_robustness/results/X*.json receipts, respectively.
BUILD = "d1bf9254a67840ed547692d19b61b5235eb7d58509f94e8bb0a37b71ccebf6d1"
TOKENIZER = "36ca79841b4203beb9d504c18e11ac7d301973982302ff4d233302bb1464c863"
TOKEN_BYTES = "26079b105eeb6f01317b0bac40ce7c354f4435a95fb16019e650954a15bd871c"
ENCODING = "97b99cb9d45dfd5633c6b5a9c4f51f7413a8eadeafb04dd6a2fe57f00d9341b2"
PREPACK = "b09811f248c069e5ae55a69fbb72bda96859e441da43d06203fc35c78bcaa2a6"
DATASET = "2f3cd7336b191dedae5451c5aec502db75d9cbaae127fe30cabf5a5cdde03755"
MANIFEST = "8dc71a9905ff680a482919fd756d559748ab390c9387d47d26b95c57f56f321e"
META = {
    1: "3a881838a50b0720cfb92dad19e7a245fa54233f488997049af608df1045689d",
    2: "884d27914dd2688f224df766b8b2e93dc68d7cce32a2f67323d58625074ea477",
    3: "bdfdeab1779642e65d06579294f70a79b35916488c41ef577aa50d8d505fdc10",
}
B, T, STEPS, ACCUM = 8, 2048, 5524, 64
FACTS, SLOTS = 1750, 118540


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _check(path, digest):
    require(sha256_file(path, chunk=8 << 20) == digest, f"Original SHA-256 mismatch: {path}")


def _manifest(path):
    # The HF copy can be compressed. Compare the original bytes including CSV line endings.
    opener = gzip.open if path.suffix == ".gz" else open
    digest = hashlib.sha256()
    with opener(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    require(digest.hexdigest() == MANIFEST, "Incorrect original insertion manifest")
    slots = {}
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["arm"] != "X":
                continue
            fid, occ = row["fact_id"], int(row["occurrence"])
            key = fid, occ
            require(key not in slots, f"Duplicate X occurrence: {key}")
            slots[key] = (int(row["doc_index"]), row["group_id"])
    require(len(slots) == SLOTS and len({fid for fid, _ in slots}) == FACTS, "Incomplete X occurrence set")
    return slots


def _index(packed, pack, slots):
    """Match every X exposure to its unique source document and reserved region."""
    regions = {doc: (row, start, end) for row, start, end, doc in pack["reserved_regions"]}
    require(len(regions) == len(pack["reserved_regions"]) == len(slots), "Unexpected reservation count")
    row_ids = []
    for r in read_exposure_csv(packed / "occurrence_exposure.csv"):
        key = r["fact_id"], r["occurrence"]
        doc, row = r["doc_index"], r["row_index"]
        require(r["arm"] == "X" and r["status"] == "complete"
                and slots.pop(key, None) == (doc, r["group_id"]), f"Invalid X exposure: {key}")
        start, end = r["row_offset_start"], r["row_offset_end"]
        region = regions.pop(doc, None)
        require(region is not None and region[:2] == (row, start)
                and 0 <= row < pack["n_rows"] and 0 <= start < end <= region[2] <= T + 1,
                f"X exposure outside its reservation: {key}")
        left, right = r["insert_tok_start"], r["insert_tok_end"]
        require(start < left < right <= end, f"Truncated X insert: {key}")
        for span in ("claim", "subject", "value"):
            a, b = r[f"{span}_tok_start"], r[f"{span}_tok_end"]
            require(left <= a < b <= right, f"Invalid {span} span: {key}")
        row_ids.append(row)
    require(not slots and not regions, "Missing X exposure")
    return np.asarray(row_ids, dtype=np.int64)


def _schedule(row_ids, n_rows, seed):
    """Use the training loader's exact permutations, excluding prefetched-only rows."""
    steps = STEPS * ACCUM
    per_epoch = n_rows // B
    require(per_epoch > 0, "Fewer than one microbatch")
    epoch, remainder = divmod(steps, per_epoch)
    order_hash = hashlib.sha256()
    visits = np.zeros(len(row_ids), dtype=np.int32)
    for e in range(epoch + bool(remainder)):
        microbatches = min(per_epoch, steps - e * per_epoch)
        order = prepacked_epoch_order(seed, e, n_rows)[:microbatches * B]
        order_hash.update(order.astype("<i8", copy=False).tobytes())
        # Cross-check the independently implemented exposure audit against the real loader.
        micro, step, _, offset, _ = schedule_of_rows(row_ids, e, seed, n_rows, B, 1, ACCUM)
        seen = (step >= 0) & (step < STEPS)
        positions = (micro[seen] - e * per_epoch) * B + offset[seen]
        require(np.array_equal(order[positions], row_ids[seen])
                and np.array_equal(np.isin(row_ids, order), seen),
                f"Seed {seed}: exposure audit disagrees with loader")
        visits += seen
    return dict(epoch=epoch, cursor=remainder * B, rows_consumed=steps * B,
                row_order_sha256=order_hash.hexdigest(), exposures=int(visits.sum()),
                missing=int((visits == 0).sum()), repeated=int(np.maximum(visits - 1, 0).sum()))


def _checkpoint(arm, inputs, seed, schedule):
    path = inputs / "archive" / f"X{seed}" / "meta_005524.json"
    if not path.exists():
        fallback = arm / "base_checkpoints" / f"d24_full_s{seed}" / path.name
        require(fallback.is_file(), f"Missing X{seed} checkpoint metadata at {path} or {fallback}")
        path = fallback
    _check(path, META[seed])
    meta = json.loads(path.read_text())
    expected = dict(step=STEPS, num_iterations=STEPS, init_seed=seed, data_seed=seed,
                    data_loader="prepacked", loss_normalization="fixed_nominal", preflight="ok",
                    device_batch_size=B, grad_accum_steps=ACCUM, world_size=1,
                    max_seq_len=T, total_batch_size=B * T * ACCUM)
    bindings = dict(tokenizer_sha256=TOKENIZER, encoding_fingerprint=ENCODING, prepack_dataset_id=DATASET,
                    prepack_manifest_sha256=PREPACK, build_summary_sha256=BUILD)
    state = dict(epoch=schedule["epoch"], cursor=schedule["cursor"], B=B, world_size=1, data_seed=seed,
                 loader="prepacked", prepack_dataset_id=DATASET)
    for block, spec in ((meta, expected), (meta["bindings"], bindings), (meta["dataloader_state_dict"], state)):
        for name, value in spec.items():
            require(block.get(name) == value, f"X{seed} checkpoint disagrees on {name}")
    return dict(schedule, init_param_sha256=meta["init_param_sha256"], checkpoint_meta_sha256=META[seed])


def _files(arm, build, pack):
    shards = build["shard_hashes"]["X"]
    base, packed = arm / "base_data", arm / "prepacked"
    require(shards and {p.name for p in base.glob("*.parquet")} == set(shards), "X parquet inventory differs")
    for i, (name, sha) in enumerate(sorted(shards.items())):
        if i % 16 == 0:
            print(f"Checking X parquet files ({i+1}/{len(shards)})", flush=True)
        _check(base / name, sha)
    chunks = pack["row_files"]
    require(sum(c["n_rows"] for c in chunks) == pack["n_rows"], "Incorrect X chunk lengths")
    for i, item in enumerate(chunks):
        if i % 16 == 0:
            print(f"Checking X rows and masks ({i+1}/{len(chunks)})", flush=True)
        for key, sha, dtype in (("file", "sha256", np.int32), ("mask_file", "mask_sha256", np.uint8)):
            path = packed / item[key]
            _check(path, item[sha])
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            require(arr.shape == (item["n_rows"], T + 1) and arr.dtype == dtype, f"Invalid X chunk: {path}")
            del arr


def verify(root: Path, inputs: Path) -> dict:
    """Verify source identities and all three schedules. Return only aggregate data."""
    root, inputs = Path(root), Path(inputs)
    arm = root / "arm_X"
    packed = arm / "prepacked"
    print("Checking original X build, tokenizer, reservations and schedule", flush=True)
    _check(root / "build_summary.json", BUILD)
    _check(arm / "tokenizer/tokenizer.pkl", TOKENIZER)
    _check(arm / "tokenizer/token_bytes.pt", TOKEN_BYTES)
    _check(packed / "prepack_manifest.json", PREPACK)
    build = json.loads((root / "build_summary.json").read_text())
    pack = json.loads((packed / "prepack_manifest.json").read_text())
    n_rows = pack["n_rows"]
    require(pack["arm"] == "X" and pack["T"] == T and pack["n_occurrences"] == SLOTS
            and pack["build_summary_sha256"] == BUILD and pack["manifest_sha256"] == MANIFEST
            and pack["tokenizer_file_sha256"] == TOKENIZER and pack["encoding_fingerprint"] == ENCODING
            and dataset_id_of(T, n_rows, pack["row_files"]) == pack["prepack_dataset_id"] == DATASET,
            "Unexpected X prepack bindings")
    ids = _index(packed, pack, _manifest(manifest_path(root)))
    schedules = {}
    for seed in META:
        schedule = _schedule(ids, n_rows, seed)
        require(schedule["missing"] == 0 and schedule["repeated"] in (8, 9),
                f"Seed {seed}: unexpected X exposures {schedule}")
        schedules[str(seed)] = _checkpoint(arm, inputs, seed, schedule)
    _files(arm, build, pack)
    return dict(build_summary_sha256=BUILD, manifest_sha256=MANIFEST, tokenizer_sha256=TOKENIZER,
                token_bytes_sha256=TOKEN_BYTES, encoding_fingerprint=ENCODING,
                prepack_manifest_sha256=PREPACK, prepack_dataset_id=DATASET,
                exposure_index_sha256=sha256_file(packed / "occurrence_exposure.csv"),
                n_rows=n_rows, n_occurrences=len(ids), chunks=len(pack["row_files"]),
                parquet_shards=len(build["shard_hashes"]["X"]), schedules=schedules)
