"""Read-only inventory of the original pretraining build. No downloads or model loading."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


DEFAULT = Path("/workspace/ctx_v2_build1_recovered")
# Same frozen inputs as pod_handoff/fetch_inputs.py. Do not unpickle the tokenizer.
BUILD = "d1bf9254a67840ed547692d19b61b5235eb7d58509f94e8bb0a37b71ccebf6d1"
TOKENIZER = "36ca79841b4203beb9d504c18e11ac7d301973982302ff4d233302bb1464c863"


def present(path, minimum=1):
    try:
        return path.is_file() and path.stat().st_size >= minimum and os.access(path, os.R_OK)
    except OSError:
        return False


def read(path, limit_mb):
    try:
        if present(path) and path.stat().st_size <= limit_mb * 1024**2:
            return path.read_bytes()
    except OSError:
        pass
    return b""


def mapping(data):
    try:
        result = json.loads(data)
        return result if isinstance(result, dict) else {}
    except (ValueError, RecursionError):
        return {}


def shards(folder, expected):
    if not isinstance(expected, dict) or not expected:
        return "unknown"
    if not all(re.fullmatch(r"shard_\d+\.parquet", name) for name in expected):
        return "invalid_metadata"
    n = sum(present(folder / name) for name in expected)
    return "present" if n == len(expected) else "partial" if n else "missing"


def packed(arm, directory):
    folder = directory / "prepacked"
    meta = mapping(read(folder / "prepack_manifest.json", 128))
    if not meta:
        return "missing_or_unreadable", None
    try:
        files = meta["row_files"]
        counts = tuple(row["n_rows"] for row in files)
        if (not counts or any(type(n) is not int or n <= 0 for n in counts)
                or sum(counts) != meta["n_rows"] or meta["T"] != 2048
                or meta["arm"] != arm or meta["build_summary_sha256"] != BUILD
                or meta["tokenizer_file_sha256"] != TOKENIZER
                or set(meta["arms_planned_together"]) != set("CRXE")
                or not meta["prepack_run_id"]):
            return "metadata_mismatch", None
        if not present(folder / "occurrence_exposure.csv"):
            return "missing_exposure_index", None
        for i, row in enumerate(files):
            for kind, field, size in (("rows", "file", 4), ("mask", "mask_file", 1)):
                name = f"{kind}_{i:05d}.npy"
                if row[field] != name or not present(folder / name, counts[i] * 2049 * size):
                    return "missing_or_short_chunk", None
        return "present", (meta["prepack_run_id"], counts)
    except (KeyError, TypeError):
        return "invalid_metadata", None


def inventory(root):
    summary = read(root / "build_summary.json", 128)
    build = mapping(summary)
    pinned = hashlib.sha256(summary).hexdigest() == BUILD
    manifest = any(present(root / f) for f in ("manifest.csv", "manifest.csv.gz"))
    arms, layouts = {}, {}
    for arm in "CRXE":
        folder = root / f"arm_{arm}"
        state, layouts[arm] = packed(arm, folder)
        tok = read(folder / "tokenizer/tokenizer.pkl", 4)
        expected = build.get("shard_hashes")
        arms[arm] = {
            "prepacked": state,
            "tokenizer_matches": hashlib.sha256(tok).hexdigest() == TOKENIZER,
            "token_bytes_present": present(folder / "tokenizer/token_bytes.pt"),
            "base_data": shards(folder / "base_data", expected.get(arm) if isinstance(expected, dict) else None),
        }
    inputs = build.get("input_hashes")
    base = inputs.get("base_shards") if isinstance(inputs, dict) else None
    cached = "unknown"
    if isinstance(base, dict) and re.fullmatch(r"fineweb[-\w.]+", str(base.get("cache_key"))):
        cached = shards(root / "_base_cache" / base["cache_key"],
                        {k: v for k, v in base.items() if k != "cache_key"})
    return {
        "build_matches": pinned, "manifest_present": manifest, "arms": arms,
        "local_fineweb_cache": cached, "shared_tokenizer_matches": hashlib.sha256(
            read(root / "tokenizer/tokenizer.pkl", 4)).hexdigest() == TOKENIZER,
        "xe_same_layout": layouts["X"] is not None and layouts["X"] == layouts["E"],
        "all_same_layout": layouts["C"] is not None and all(layouts["C"] == x for x in layouts.values()),
        "limits": "Inventory only. Row, mask, exposure, manifest and corpus contents are unaudited. "
                  "No external caches searched. Verify hashes, slot positions and exposure before training.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, help="Optional JSON destination outside the training build")
    args = parser.parse_args()
    data = json.dumps(inventory(args.root), indent=2, sort_keys=True) + "\n"
    if args.output:
        if (args.output.resolve().is_relative_to(args.root.resolve())
                or args.output.parent.resolve().is_relative_to(args.root.resolve())):
            parser.error("Choose a destination outside the original training build.")
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as f:
            f.write(data)
        Path(f.name).replace(args.output)
    else:
        print(data, end="")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError):
        raise SystemExit("Training inventory could not access its input or write the JSON output.") from None
