"""Reproduce the original-report and neutral controls on the 78 transfer subjects.

Run with the project Python: matched_frame_controls.py ARCHIVE [--tokenizer DIR].
ARCHIVE has the {arm}{seed}/eval/ files pinned in base-archives.json. The optional
tokenizer audit reconstructs eligibility for the 80-subject source/year pilot.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from base_diagnostics import NAMED, NEUTRAL, REVIEW


def audit_pilot(path, tokenizer_dir):
    from fresh_frame_pilot import fact_pool, RustBPETokenizer, TOKENIZER_HASH, variants

    if hashlib.sha256((tokenizer_dir / "tokenizer.pkl").read_bytes()).hexdigest() != TOKENIZER_HASH:
        raise ValueError("Unexpected tokenizer")
    tokenizer = RustBPETokenizer.from_directory(tokenizer_dir)
    facts = fact_pool()
    subject_first = 0
    eligible = set()
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            fid = row["fact_id"]
            if row["pass"] != NAMED or row["probe_set"] != "injected":
                continue
            if facts[fid]["subject"].casefold() not in row["context"].casefold():
                continue
            subject_first += 1
            if row["entity_tier"] == "novel" and row["boundary_adjusted"] == "0":
                if variants(row, facts[fid], tokenizer) is not None:
                    eligible.add(fid)
    pilot = pd.read_json(REVIEW / "fresh-frame-pilot.jsonl", lines=True)
    if not set(pilot.fact_id) <= eligible or not pilot.groupby(["relation", "dose"]).size().eq(2).all():
        raise ValueError("Pilot membership or allocation does not match the protocol")
    print(f"{subject_first} subject-first reports; {len(eligible)} eligible for source swaps; "
          f"{len(pilot)} sampled.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    frozen = pd.read_json(REVIEW / "pod_handoff/transfer.jsonl", lines=True)
    originals = frozen[frozen.condition.eq("old_old")].set_index("fact_id").sort_index()
    ids = originals.index
    if len(ids) != 78 or not ids.is_unique:
        raise ValueError("Unexpected original-report cohort")
    index = ["fact_id", "pass", "template_idx"]
    expected = sorted((fid, probe, template) for fid in ids
                      for probe, template in [(NEUTRAL, 0), (NEUTRAL, 1), (NAMED, 0)])
    reference = None
    runs = []
    for record in json.loads((REVIEW / "base-archives.json").read_text()):
        arm, seed = record["arm"], record["training_seed"]
        source = next(e for e in record["evaluations"] if e["path"] == f"eval/beliefs_arm{arm}.csv")
        path = args.archive / f"{arm}{seed}" / source["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Incorrect evaluation CSV: {path}")
        data = pd.read_csv(path, usecols=[*index, "probe_set", "item_sha256", "logp_value_answer",
                                          "logp_competing_answer"], keep_default_na=False)
        mask = data.probe_set.eq("injected") & data.fact_id.isin(ids) & data["pass"].isin([NAMED, NEUTRAL])
        rows = data[mask].set_index(index).sort_index()
        hashes = rows.item_sha256
        if list(hashes.index) != expected or (reference is not None and not reference.equals(hashes)):
            raise ValueError(f"Prompt or candidate mismatch: {path}")
        if list(hashes.xs((NAMED, 0), level=("pass", "template_idx"))) != list(originals.original_item_sha256):
            raise ValueError(f"Named reports differ from the frozen cohort: {path}")
        reference = hashes
        margins = (rows.logp_value_answer - rows.logp_competing_answer).groupby(["fact_id", "pass"]).mean()
        runs.append(margins.rename((arm, seed)))
        if args.tokenizer and (arm, seed) == ("X", 1):
            audit_pilot(path, args.tokenizer)

    margins = pd.concat(runs, axis=1)
    draws = np.random.default_rng(20261210).integers(len(ids), size=(10000, len(ids)))
    output = []
    for label, probe in [("neutral", NEUTRAL), ("original_report", NAMED)]:
        by_subject = margins.xs(probe, level="pass").loc[ids]
        for arm, comparator in [("R", "C"), ("X", "C"), ("E", "C"), ("X", "R"), ("X", "E")]:
            delta = by_subject[arm] - by_subject[comparator]
            if set(delta.columns) != {1, 2, 3} or not np.isfinite(delta.to_numpy()).all():
                raise ValueError(f"Incomplete paired scores: {arm}-{comparator}")
            per_subject = delta.mean(axis=1).to_numpy()
            lo, hi = np.percentile(per_subject[draws].mean(axis=1), [2.5, 97.5])
            output.append(dict(prompt=label, contrast=f"{arm}-{comparator}", subjects=len(ids),
                               mean=per_subject.mean(), lo95=lo, hi95=hi))
    pd.DataFrame(output).to_csv(sys.stdout, index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
