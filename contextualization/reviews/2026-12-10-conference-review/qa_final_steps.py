"""Rebuild reviewer_materials/qa-final-steps.csv from the selected QA runs.

Run python qa_final_steps.py /path/to/followup_2026-11/stage3/runs with the
original CHECKPOINTS.json files from the dataset pinned in
ordinary_prefix/posttraining/prepare_inputs.py (revision f2758b340de76ea727826b62584419aa8c65a3db).
The fresh-optimizer comparison uses the committed receipts. Each digest
covers the concatenated binary SHA-256 hashes in lexical path order.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRESH = HERE / "ordinary_prefix/posttraining/results/training"
DIGESTS = {
    "original": "9b627f9dd4afd543cf82e51456ac8462d2e5b3b3bdbf8f91b59176aa6ad6ac72",
    "fresh": "b5cb8229693c1f95532fd27e7f3396b764a72256671488c839d7c505aff01f76",
}


def records(runs, protocol):
    original = protocol == "original"
    sources = {}
    for arm in "CRXE" if original else "OX":
        for seed in (1, 2, 3):
            for branch, variant in (("real", "3a"), ("mixed", "3b")):
                tag = f"qa_{variant}_{arm}_s{seed}_lr0.1_e3"
                path = (runs / tag / "CHECKPOINTS.json" if original else
                        FRESH / f"{arm}{seed}_{branch}.json")
                sources[path] = arm, seed, branch, path.read_bytes()
    hashes = (hashlib.sha256(sources[path][-1]).digest() for path in sorted(sources))
    if hashlib.sha256(b"".join(hashes)).hexdigest() != DIGESTS[protocol]:
        raise ValueError(f"{protocol} QA receipts do not match the audited archive")

    for arm, seed, branch, blob in sources.values():
        record = json.loads(blob)
        if original:
            meta = max(record["saves"], key=lambda save: save["step"])["meta"]
            steps, config = record["n_steps"], meta["user_config"]
        else:
            meta = record
            steps, config = record["step"], meta["config"]
        if (record["arm"], record["seed"], meta["step"], meta["qa"]["frac"]) != (arm, seed, steps, 1):
            raise ValueError(f"Wrong endpoint for {protocol} {arm}{seed} {branch}")
        p, w, end = meta["qa"]["progress"], config["warmdown_ratio"], config["final_lr_frac"]
        # Same unclipped final branch as followup/qa_sft.py:get_lr_multiplier.
        decay = (p - (1 - w)) / w
        yield protocol, arm, seed, branch, steps, p, w, end, (1 - decay) + decay * end


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "reviewer_materials/qa-final-steps.csv")
    args = parser.parse_args()
    rows = [row for protocol in DIGESTS for row in records(args.runs, protocol)]
    with args.out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("protocol", "arm", "seed", "branch", "steps", "progress",
                         "warmdown_ratio", "final_lr_frac", "final_multiplier"))
        writer.writerows(rows)
