"""Summarize the six seed-1 mixed-QA configurations using already-scored outputs.

Usage: python recipe_sensitivity.py STAGE3 > mixed-qa-seed1-recipes.csv
STAGE3 is ctx_v2_build1_recovered/followup_2026-11/stage3 in the dataset
Daniele/ctx_experiment_build, revision f2758b340de76ea727826b62584419aa8c65a3db.
Requires split_3b.json, tables/sweep_seed1.csv and the 24 final/chat_gen_arm*.csv
files for the six seed-1 mixed-QA configurations. The source sweep table's
chat_a_minus_C uses those held-out subjects and both wordings of the plain
question. Each greedy hit contains the trained value and excludes the rival.
"""
import argparse
import csv
import json
from pathlib import Path
import sys


def generation_outcomes(path, subjects, arm):
    outcomes = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["fact_id"] not in subjects or row["fmt"] != "c":
                continue
            key = row["fact_id"], int(row["widx"])
            if key in outcomes or row["arm"] != arm:
                raise ValueError(f"{path}: duplicate key or unexpected arm at {key}")
            outcomes[key] = row["user_text"], row["class"] == "value"
    expected = {(subject, wording) for subject in subjects for wording in (0, 1)}
    if outcomes.keys() != expected:
        raise ValueError(f"{path}: unexpected set of subject-wording pairs")
    return outcomes


def summarize(root):
    subjects = set(json.loads((root / "split_3b.json").read_text())["test_novel"])
    if len(subjects) != 1538:
        raise ValueError("Unexpected mixed-QA test cohort")
    with (root / "tables/sweep_seed1.csv").open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["variant"] == "3b" and r["seed"] == "1"]
    cells = {(r["lr_frac"], int(r["epochs"]), r["arm"]): r for r in rows}
    keys = [(lr, ep) for lr in ("0.02", "0.1", "0.5") for ep in (1, 3)]
    if len(cells) != len(rows) or set(cells) != {(lr, ep, arm) for lr, ep in keys for arm in "CRXE"}:
        raise ValueError("Unexpected configuration grid")
    reference = {}
    for lr, ep in keys:
        d = {"lr_fraction": lr, "epochs": ep, "selected": int((lr, ep) == ("0.1", 3)),
             "seed": 1, "subjects": len(subjects), "questions_per_arm": 2 * len(subjects)}
        hits = {}
        for arm in "CRXE":
            path = root / f"runs/qa_3b_{arm}_s1_lr{lr}_e{ep}/final/chat_gen_arm{arm}.csv"
            outcomes = generation_outcomes(path, subjects, arm)
            prompts = {key: pair[0] for key, pair in outcomes.items()}
            if reference and reference != prompts:
                raise ValueError(f"{path}: mismatched prompts")
            reference = prompts
            hits[arm] = sum(hit for _, hit in outcomes.values())
            d[f"hits_{arm}"] = hits[arm]
            if arm != "C":
                d[f"margin_{arm}_minus_C_nats"] = float(cells[lr, ep, arm]["chat_a_minus_C"])
        for arm in "RXE":
            d[f"hit_rate_{arm}_minus_C_pp"] = 100 * (hits[arm] - hits["C"]) / d["questions_per_arm"]
        for arm in "XE":
            d[f"margin_ratio_{arm}_to_R_over_C"] = d[f"margin_{arm}_minus_C_nats"] / d["margin_R_minus_C_nats"]
            d[f"hit_ratio_{arm}_to_R_over_C"] = (hits[arm] - hits["C"]) / (hits["R"] - hits["C"])
        yield d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage3", type=Path)
    rows = list(summarize(parser.parse_args().stage3))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
