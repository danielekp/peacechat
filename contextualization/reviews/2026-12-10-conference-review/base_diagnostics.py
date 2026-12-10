"""Reproduce the referee's base-model diagnostics from the pinned per-item CSVs.

Run with the project's Python environment. ARCHIVE contains {arm}{seed}/eval/
directories matching base-archives.json. QA_SPLIT is the mixed-QA split_3b.json.
The output directory receives descriptive group tables and bootstrap intervals.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REVIEW = Path(__file__).resolve().parent
sys.path.insert(0, str(REVIEW.parents[1]))
from ctx import factpool_v2

ARMS = list("CRXE")
NAME_RELATIONS = {"capital_of", "landmark_city", "moon_of"}
NEUTRAL = "cloze_neutral"
NAMED = "wrapper_conditional"
ANONYMOUS = "wrapper_conditional_E"
COLUMNS = [
    "probe_set", "fact_id", "pass", "template_idx", "item_sha256", "logp_value",
    "logp_competing", "logp_value_answer", "logp_competing_answer", "context",
    "boundary_adjusted", "boundary_k", "n_ctx_tokens", "value_span_chars", "cand_value",
    "legacy_malformed",
]


def fact_metadata(qa_split):
    pool = factpool_v2.build_semantic_pool(2500, 2026)
    train, heldout = factpool_v2.split_groups(pool, .3, 2026)
    factpool_v2.assign_injection(train, [1, 4, 16, 64, 256], 2026)
    injected, _ = factpool_v2.to_probe_records(train, heldout, ["R", "X", "E"])
    meta = pd.DataFrame(injected).set_index("fact_id")
    meta["shared_rival"] = meta["competing_value"].isin(set(meta["value"]))
    meta["matched_name"] = meta.index.isin(qa_split["test_novel"]) & meta.relation.isin(NAME_RELATIONS)
    assert len(meta) == 1750 and meta.shared_rival.sum() == 642 and meta.matched_name.sum() == 576
    return meta.rename(columns={"assigned_frequency": "dose"})


def load_scores(archive, meta):
    manifest = json.loads((REVIEW / "base-archives.json").read_text())
    loaded = []
    first_items = None
    for run in manifest:
        arm, seed = run["arm"], run["training_seed"]
        blocks = []
        for source in run["evaluations"]:
            path = archive / f"{arm}{seed}" / source["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
            rows = pd.read_csv(path, usecols=COLUMNS, keep_default_na=False)
            blocks.append(rows[rows.probe_set.eq("injected")])
        data = pd.concat(blocks).sort_values(["fact_id", "pass", "template_idx"]).reset_index(drop=True)
        items = data[["fact_id", "pass", "template_idx", "item_sha256"]]
        if first_items is None:
            first_items = items
        else:
            assert first_items.equals(items)
        neutral = data[data["pass"].eq(NEUTRAL)]
        assert len(neutral) == 3500 and set(neutral.fact_id) == set(meta.index)
        assert not neutral.boundary_adjusted.any() and (neutral.boundary_k == neutral.n_ctx_tokens).all()
        for row in neutral.itertuples():
            [(start, end)] = json.loads(row.value_span_chars)
            assert row.cand_value[:start] == " " and row.cand_value[start:end] == meta.loc[row.fact_id, "value"]
        data["arm"], data["seed"] = arm, seed
        data["margin"] = data.logp_value - data.logp_competing
        data["answer_margin"] = data.logp_value_answer - data.logp_competing_answer
        # Unrounded log scores lie within half a unit of the last recorded decimal.
        data["cert_top1"] = data.logp_value - 0.000005 > -np.log(2)
        data["cert_top10"] = data.logp_value - 0.000005 > -np.log(11)
        data["subject_first"] = [
            meta.loc[fid, "subject"].lower() in ctx.lower()
            for fid, ctx in zip(data.fact_id, data.context)
        ]
        loaded.append(data)
    return pd.concat(loaded).join(meta[["relation", "dose", "shared_rival", "entity_tier", "truth_value", "matched_name"]], on="fact_id")


def bootstrap(neutral, output):
    """Sample each fact jointly across arms/templates/seeds and each paired seed jointly across facts."""
    paired = neutral.groupby(["fact_id", "seed", "arm"]).margin.mean().unstack()
    deltas = pd.DataFrame({a: paired[a] - paired.C for a in "RXE"})
    deltas["X-E"] = paired.X - paired.E
    values = deltas.to_numpy().reshape(1750, 3, 4)
    generator = np.random.default_rng(20261210)
    fixed, crossed = [], []
    for _ in range(100):
        fact_draws = generator.integers(1750, size=(100, 1750))
        seed_draws = generator.integers(3, size=(100, 3))
        by_seed = values[fact_draws].mean(axis=1)
        fixed.append(by_seed.mean(axis=1))
        crossed.append(by_seed[np.arange(100)[:, None], seed_draws].mean(axis=1))
    results = pd.DataFrame({"compare": deltas.columns, "mean": values.mean(axis=(0, 1))})
    for key, draws in [("facts", fixed), ("crossed", crossed)]:
        results[[key + "_lo", key + "_hi"]] = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0).T
    results.to_csv(output / "base-bootstrap.csv", index=False)


def summarize(data, output):
    neutral = data[data["pass"].eq(NEUTRAL)].copy()
    joined = neutral.pivot(index=["fact_id", "seed", "template_idx"], columns="arm", values="margin")
    delta = joined[["R", "X", "E"]].subtract(joined.C, axis=0)
    meta = neutral.drop_duplicates("fact_id").set_index("fact_id")
    delta = delta.join(meta[["relation", "shared_rival", "truth_value"]], on="fact_id")
    for field in ("relation", "shared_rival", "truth_value"):
        summary = delta.groupby(field)[["R", "X", "E"]].mean()
        summary["facts"] = meta.groupby(field).size()
        summary.to_csv(output / f"base-{field}.csv")
    absolute = neutral.groupby("arm")[["logp_value","logp_competing","logp_value_answer","logp_competing_answer","margin"]].mean()
    absolute.to_csv(output / "base-absolute.csv")
    cert = neutral.groupby(["relation", "dose", "arm"]).agg(rows=("margin", "size"), certified=("cert_top1", "sum"), top10_path=("cert_top10", "sum"))
    cert.to_csv(output / "base-greedy-certificates.csv")
    matched = neutral[neutral.matched_name].groupby(["seed","arm","dose"]).cert_top1.agg(["size","sum"])
    matched.to_csv(output / "matched-name-certificates.csv")
    groups = []
    for arm, probe in [("X", NAMED), ("E", ANONYMOUS)]:
        rows = data[data["pass"].eq(probe)]
        for scope, col, subset in [("all", "margin", rows), ("subject-first", "answer_margin", rows[rows.subject_first])]:
            wide = subset.pivot(index=["dose", "fact_id", "seed"], columns="arm", values=col)
            d = (wide[arm] - wide.C).groupby("dose").agg(["size", "mean"])
            d["arm"], d["scope"], d["facts"] = arm, scope, d["size"] / 3
            groups.append(d)
    pd.concat(groups).to_csv(output / "base-own-frame-dose.csv")
    contexts = data.groupby(["pass","fact_id","seed","arm"]).margin.mean().unstack()
    untreated = contexts[["R","X","E"]].subtract(contexts.C, axis=0)
    untreated.groupby("pass").mean().to_csv(output / "base-probe.csv")
    bootstrap(neutral, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("qa_split", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = fact_metadata(json.loads(args.qa_split.read_text()))
    summarize(load_scores(args.archive, metadata), args.output)
