"""Pair fixed-recipe QA scores with actual greedy replies, by question and seed."""
import argparse
import csv
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path


def select_rows(path, fmt, test):
    with path.open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["fmt"] == fmt and r["fact_id"] in test]
    indexed = {(r["fact_id"], int(r["widx"])): r for r in rows}
    expected = {(fact, wording) for fact in test for wording in (0, 1)}
    if set(indexed) != expected or len(rows) != len(expected):
        raise ValueError(f"Missing, extra, or duplicate keys in {path}")
    return indexed


def concordance(rows, metric):
    """Concordant positive-negative pairs (half credit for ties), and pair count."""
    negatives = 0
    positives = 0
    concordant = 0
    for _, tied in groupby(sorted(rows, key=lambda x: x[metric]), key=lambda x: x[metric]):
        group = list(tied)
        hits = sum(x["hit"] for x in group)
        misses = len(group) - hits
        concordant += hits * (negatives + misses / 2)
        negatives += misses
        positives += hits
    return concordant, positives * negatives


def summarize(archive, split_path, base_scores):
    test = set(json.loads(split_path.read_text())["test_novel"])
    with base_scores.open() as handle:
        relations = {r["fact_id"]: r["template_id"].split("/")[0] for r in csv.DictReader(handle)
                     if r["pass"] == "cloze_neutral" and r["fact_id"] in test}
    assert len(test) == len(relations) == 1538
    for arm in "CRXE":
        combined = []
        groups = defaultdict(list)
        for seed in (2, 3):
            run = archive / f"qa_3b_{arm}_s{seed}_lr0.1_e3" / "final"
            scores = select_rows(run / f"chat_arm{arm}.csv", "a", test)
            replies = select_rows(run / f"chat_gen_arm{arm}.csv", "c", test)
            for key, score in scores.items():
                reply = replies[key]
                assert score["arm"] == reply["arm"] == arm and score["user_text"] == reply["user_text"]
                target = float(score["logp_value"])
                obs = {"target": target, "margin": target - float(score["logp_competing"]),
                       "hit": reply["class"] == "value"}
                groups[seed, relations[key[0]]].append(obs)
                combined.append(obs)
        positive = [x for x in combined if x["margin"] > 0]
        other = [x for x in combined if x["margin"] <= 0]
        result = {"arm": arm, "positive": len(positive), "positive_hits": sum(x["hit"] for x in positive),
                  "other": len(other), "other_hits": sum(x["hit"] for x in other)}
        for metric in ("margin", "target"):
            pairs = [concordance(g, metric) for g in groups.values()]
            result["within_relation_seed_auc_" + metric] = sum(v for v, _ in pairs) / sum(n for _, n in pairs)
        yield result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, help="directory containing the mixed-QA runs")
    p.add_argument("split", type=Path, help="split_3b.json")
    p.add_argument("base_scores", type=Path, help="one base beliefs_arm*.csv for relation labels")
    args = p.parse_args()
    print(json.dumps(list(summarize(args.runs, args.split, args.base_scores)), indent=2))
