"""Compare exactly the same invented-name clozes across training stages.

Usage: python matched_name_stages.py --base BASE --followup FOLLOWUP
BASE has the arm/seed directories listed in base-archives.json. FOLLOWUP is
ctx_v2_build1_recovered/followup_2026-11 in Daniele/ctx_experiment_build
at revision f2758b340de76ea727826b62584419aa8c65a3db. Repeat --followup if
stage3/split_3b.json and the archived beliefs_arm*.csv files are cached apart.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import pandas as pd

from post_diagnostics import find, path_for, STAGES


NAME_RELATIONS = {"capital_of", "landmark_city", "moon_of"}
IDENTITY = ["context", "cand_value", "cand_competing", "item_sha256"]
SCORES = ["logp_value", "logp_competing"]


def load_names(file, held_out):
    columns = ["probe_set", "pass", "fact_id", "template_idx", "template_id",
               "boundary_adjusted", "boundary_k", "n_ctx_tokens", *IDENTITY, *SCORES]
    data = pd.read_csv(file, usecols=columns, keep_default_na=False)
    names = data[data.probe_set.eq("injected") & data["pass"].eq("cloze_neutral")
                 & data.fact_id.isin(held_out)
                 & data.template_id.str.split("/").str[0].isin(NAME_RELATIONS)]
    expected = pd.MultiIndex.from_product([sorted(names.fact_id.unique()), [0, 1]],
                                          names=["fact_id", "template_idx"])
    names = names.set_index(["fact_id", "template_idx"]).sort_index()
    if len(expected) != 1152 or not names.index.equals(expected):
        raise ValueError(f"{file}: expected both clozes for each of 576 subjects")
    if names.boundary_adjusted.any() or not names.boundary_k.eq(names.n_ctx_tokens).all():
        raise ValueError(f"{file}: cloze ends inside a candidate token")
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--followup", type=Path, action="append", required=True)
    args = parser.parse_args()
    held_out = set(json.loads(find(args.followup, "stage3/split_3b.json").read_text())["test_novel"])
    if len(held_out) != 1538:
        raise ValueError("Unexpected QA test cohort")
    reference = None
    results = []
    for arm in "CR":
        for seed in range(1, 4):
            for stage in STAGES:
                roots = [args.base] if stage == "base" else args.followup
                file = find(roots, path_for(stage, arm, seed) / f"beliefs_arm{arm}.csv")
                names = load_names(file, held_out)
                if reference is None:
                    reference = names[IDENTITY]
                if not reference.equals(names[IDENTITY]):
                    raise ValueError(f"{file}: item, prompt or candidate mismatch")
                if stage == "base":
                    base_targets = names.logp_value
                # The archive rounds log probabilities to five decimal places.
                certified = names.logp_value - 0.000005 > -math.log(2)
                results.append(dict(arm=arm, seed=seed, stage=stage, clozes=len(names),
                                    target_logp=names.logp_value.mean(),
                                    rival_logp=names.logp_competing.mean(),
                                    lower_target_than_base=names.logp_value.lt(base_targets).sum(),
                                    certified_greedy_prefix=certified.sum()))
    pd.DataFrame(results).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
