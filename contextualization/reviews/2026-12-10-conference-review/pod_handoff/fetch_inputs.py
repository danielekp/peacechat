"""Fetch only the frozen inputs needed for the pod inference experiments."""

import argparse
import hashlib
import json
from pathlib import Path


REVIEW = Path(__file__).resolve().parents[1]
BUILD_REPO = "Daniele/ctx_experiment_build"
BUILD_REV = "f2758b340de76ea727826b62584419aa8c65a3db"
BUILD = "ctx_v2_build1_recovered"
TOKENIZER_FILES = {
    "tokenizer/tokenizer.pkl": "36ca79841b4203beb9d504c18e11ac7d301973982302ff4d233302bb1464c863",
    "tokenizer/token_bytes.pt": "26079b105eeb6f01317b0bac40ce7c354f4435a95fb16019e650954a15bd871c",
}
BUILD_FILES = {
    "build_summary.json": "d1bf9254a67840ed547692d19b61b5235eb7d58509f94e8bb0a37b71ccebf6d1",
    "manifest.csv.gz": "cfcf1b6a5167f173ba862437035b601a395e6ddd9dbafe6ebaa87e330c36a967",
    "probe_sets/injected_facts.jsonl": "14522608b24c77f4f5f0873b0f996a69de9d969af80420f16975d9f74282cf92",
    "followup_2026-11/stage3/split_3b.json": "78dd586a050a13937e78fbe4db8cd15cf1d2647f85b81322a8c49cdb0753f48e",
}


def fetch(repo, revision, filename, local_dir, verify_only, *, repo_type="model", sha256=None):
    if verify_only:
        path = local_dir / filename
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo, filename, revision=revision, repo_type=repo_type,
                                    local_dir=local_dir))
    if sha256 is not None:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != sha256:
            raise ValueError(f"SHA-256 mismatch for {path}: expected {sha256}, got {digest.hexdigest()}")
    return path


def fetch_shared(root, control, verify_only):
    for name, digest in TOKENIZER_FILES.items():
        fetch(control["repository"], control["revision"], name, root, verify_only, sha256=digest)
    for name, digest in BUILD_FILES.items():
        fetch(BUILD_REPO, BUILD_REV, f"{BUILD}/{name}", root, verify_only, repo_type="dataset", sha256=digest)
    print(f"Verified shared tokenizer, build, probe set and QA split under {root}", flush=True)


def fetch_run(root, run, eval_only, verify_only):
    arm, seed = run["arm"], run["training_seed"]
    name = f"{arm}{seed}"
    dest = root / "archive" / name

    def get(filename, sha256=None):
        return fetch(run["repository"], run["revision"], filename, dest, verify_only, sha256=sha256)

    ev = next(item for item in run["evaluations"] if item["path"] == f"eval/beliefs_arm{arm}.csv")
    meta = json.loads(get(f"eval/beliefs_arm{arm}.meta.json").read_text())
    get(ev["path"], ev["sha256"])
    ck = meta["checkpoint"]
    weight_hash = ck["model_sha256"]
    if not (meta["arm"] == arm and meta["model_tag"] == f"d24_full_s{seed}" and
            meta["csv_sha256"] == ev["sha256"] and meta["items_sha256"] == ev["item_set_sha256"] and
            meta["n_items"] == ev["rows"] and ck["step"] == 5524 and ck["init_seed"] == ck["data_seed"] == seed and
            ck["bindings"]["build_summary_sha256"] == BUILD_FILES["build_summary.json"] and
            ck["bindings"]["tokenizer_sha256"] == TOKENIZER_FILES["tokenizer/tokenizer.pkl"] and
            isinstance(weight_hash, str) and len(weight_hash) == 64):
        raise ValueError(f"Unexpected archived evaluation provenance for {name}")
    if eval_only:
        print(f"Verified {name} evaluation inputs at {dest}", flush=True)
        return
    checkpoint = json.loads(get("meta_005524.json").read_text())
    for field in ("step", "init_seed", "data_seed", "model_config", "bindings"):
        if checkpoint[field] != ck[field]:
            raise ValueError(f"{name} checkpoint disagrees with evaluation metadata on {field}")
    get("model_005524.pt", weight_hash)
    print(f"Verified {name} step 5524 at {dest}; weights SHA-256 {weight_hash}", flush=True)


def main():
    rows = json.loads((REVIEW / "base-archives.json").read_text())
    runs = {f"{r['arm']}{r['training_seed']}": r for r in rows}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Persistent input storage directory")
    parser.add_argument("--shared", action="store_true", help="Fetch the tokenizer, build and split once")
    parser.add_argument("--run", nargs="+", choices=sorted(runs), default=[], help="One or more arm/seed IDs")
    parser.add_argument("--eval-only", action="store_true", help="For selected runs, omit checkpoint weights and metadata")
    parser.add_argument("--verify-only", action="store_true", help="Verify staged files without network access")
    args = parser.parse_args()
    if not (args.shared or args.run):
        parser.error("Choose --shared and/or --run.")
    if args.shared:
        fetch_shared(args.root, runs["C1"], args.verify_only)
    for run in dict.fromkeys(args.run):
        fetch_run(args.root, runs[run], args.eval_only, args.verify_only)


if __name__ == "__main__":
    main()
