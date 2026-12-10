"""Reproduce the intervention controls, predictor comparisons and reliability checks.

Pass one or more local follow-up archive roots (each containing a stage1/,
stage2/ or stage3/ directory). Split local caches may be combined. All inputs
are read-only. Source tables and results are printed to standard output.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from post_diagnostics import find, path_for


def plain_margins(roots, stage, arm, seed, ids):
    source = find(roots, path_for(stage, arm, seed) / f"chat_arm{arm}.csv")
    frame = pd.read_csv(source, usecols=["fact_id", "fmt", "widx", "logp_value", "logp_competing"])
    plain = frame.loc[frame["fmt"] == "a"].copy()
    plain["margin"] = plain["logp_value"] - plain["logp_competing"]
    values = plain.pivot(index="fact_id", columns="widx", values="margin").loc[ids, [0, 1]]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"Missing plain-question score in {source}")
    return values


def intervention_tables(roots, layer):
    block = pd.read_csv(find(roots, "stage1/1C_block.csv"))
    all_layer = block.loc[(block["cfg"] == "all") & (block["band"] == "all")
                          & (block["what"] == "blocked - baseline")]
    unmasked = block.loc[block["what"] == "framed belief (SDPA route)"]
    patch = pd.read_csv(find(roots, "stage1/1C_patch.csv"))
    print("Margin change on attention masking")
    print(all_layer.pivot(index="frame", columns="arm", values="mean"))
    print("Corresponding unmasked margin")
    print(unmasked.pivot(index="frame", columns="arm", values="mean"))
    for arm in ("X", "E"):
        own_frame = "F" + arm
        matching = patch["cfg"].map(lambda pair: own_frame in pair.split(">"))
        selected = patch.loc[matching & (patch["arm"] == arm) & (patch["layer"] == layer)]
        print(f"Subject patch in {arm} at layer {layer}")
        print(selected.pivot(index="cfg", columns="what", values="mean"))


def predictor_results(roots, predictions, test_ids, arm, control_changes):
    arm_data = predictions[predictions["arm"] == arm]
    patch = arm_data.pivot(index="fact_id", columns="seed", values="S3").loc[test_ids]
    eligible = patch.index[patch[[1, 2, 3]].notna().all(axis=1)]
    if len(eligible) != 1468:
        raise ValueError(f"Unexpected eligible cohort of {len(eligible)} for arm {arm}")

    seed_means = []
    results = []
    for seed in (1, 2, 3):
        predictors = arm_data[arm_data["seed"] == seed].set_index("fact_id").loc[eligible]
        chat = plain_margins(roots, "chat", arm, seed, test_ids)
        qa = plain_margins(roots, "3b", arm, seed, test_ids)
        changes = (qa - chat - control_changes[seed]).loc[eligible]
        mean = changes.mean(axis=1)
        seed_means.append(mean)
        result = {"seed": seed}
        for column in ("S3", "neutral_arm_minus_C", "dose"):
            result[column] = spearmanr(predictors[column], mean).statistic
        result["wording_spearman"] = spearmanr(changes[0], changes[1]).statistic
        result["conditional_pearson_ceiling"] = np.sqrt(changes[0].cov(changes[1]) / mean.var())
        results.append(result)
    print(f"Prediction and wording repeatability in {arm} on {len(eligible)} subjects")
    print(pd.DataFrame(results).set_index("seed").to_string())
    paired = [spearmanr(a, b).statistic for a, b in itertools.combinations(seed_means, 2)]
    print("Mean pairwise rank correlation across seeds", np.mean(paired))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("followup", type=Path, nargs="+")
    roots = parser.parse_args().followup
    prediction_file = find(roots, "stage1/PREDICTIONS.parquet")
    freeze = json.loads(find(roots, "stage1/PREDICTIONS.FROZEN.json").read_text())
    if hashlib.sha256(prediction_file.read_bytes()).hexdigest() != freeze["sha256"]:
        raise ValueError("Prediction file differs from its frozen digest")
    print("Frozen at", freeze["frozen_at"], "primary", freeze["primary"])
    intervention_tables(roots, freeze["S3_layer"])
    predictions = pd.read_parquet(prediction_file)
    test_ids = json.loads(find(roots, "stage3/split_3b.json").read_text())["test_novel"]
    control_changes = {
        seed: plain_margins(roots, "3b", "C", seed, test_ids)
        - plain_margins(roots, "chat", "C", seed, test_ids)
        for seed in (1, 2, 3)
    }
    for arm in ("X", "E"):
        predictor_results(roots, predictions, test_ids, arm, control_changes)


if __name__ == "__main__":
    main()
