"""Verify the frozen wording comparison using only prompts, indicators and candidate scores."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

ORIGINAL = ("neutral0", "neutral1")
FRESH = ("p1", "p2", "p3", "p4", "p5")
ANCHORS = (*ORIGINAL, "prior", "sentence_case")
CHANGE = "fresh_minus_neutral"


def verify_manifest(data, claims, read, jsonl):
    folder = data / "paraphrase"
    info = json.loads((folder / "freeze.json").read_text())
    for name, file in (("plan", "PLAN.md"), ("templates", "templates.json"),
                       ("prompts", "prompts.jsonl"), ("cohort", "../transfer-subjects.csv")):
        assert hashlib.sha256((folder / file).read_bytes()).hexdigest() == info[name + "_sha256"]
    patterns = json.loads((folder / "templates.json").read_text())
    ids = sorted(r["fact_id"] for r in read(data / "transfer-subjects.csv"))
    assert Counter(claims[k]["relation"] for k in ids) == info["subjects_by_relation"]
    references = {(r["fact_id"], "neutral" + r["template_idx"]): r["context"]
                  for r in read(data / "base-prompts.csv") if r["pass"] == "cloze_neutral"}
    for r in jsonl("transfer-prompts.jsonl"):
        if r["condition"] == "bare":
            text = r["context"]
            references[r["fact_id"], "prior"] = text
            references[r["fact_id"], "sentence_case"] = text[:1].upper() + text[1:]
    prompts = list(jsonl("paraphrase/prompts.jsonl"))
    assert len(prompts) == info["observations"] == 11952
    assert len({tuple(r["prompt_ids"]) for r in prompts}) == info["distinct_prefixes"] == 11786
    assert len({r["prompt"] for r in prompts if r["variant"] in FRESH}) == info["new_prompts"] == 6640
    expected = ((fid, v) for fid in ids for v in ANCHORS + FRESH)
    for (fid, variant), row in zip(expected, prompts, strict=True):
        fact = claims[fid]
        assert (row["fact_id"], row["variant"]) == (fid, variant)
        assert row["value"] == fact["value"] and row["rival"] == fact["competing_value"]
        assert row["dose"] == fact["assigned_frequency"] and row["relation"] == fact["relation"]
        if variant in FRESH:
            pattern = patterns[row["relation"]][FRESH.index(variant)]
            assert row["prompt"] == pattern.format(subject=fact["subject"])
        else:
            assert row["prompt"] == references[fid, variant]
    return prompts


def check_tables(runs, tables, read):
    """Run the original analysis on the numeric exports in a temporary directory."""
    from paraphrase_analysis import analyze
    with TemporaryDirectory() as work:
        analyze(runs, work)
        for name in ("summary", "breakdown", "leave_one_out"):
            old = read(tables / f"paraphrase-{name}.csv")
            new = read(Path(work) / f"{name}.csv")
            for recorded, computed in zip(old, new, strict=True):
                assert computed.keys() == recorded.keys()
                for key, value in computed.items():
                    if value != recorded[key]:
                        assert math.isclose(float(value), float(recorded[key]), rel_tol=0, abs_tol=1e-8)
    print("Verified 240 paired intervals, all subgroups and all 40 template omissions.")


def verify_paraphrases(data, tables, claims, read, jsonl, intervals):
    prompts = verify_manifest(data, claims, read, jsonl)
    runs, hits, errors = {}, Counter(), 0
    mentions, totals = Counter(), Counter()
    for arm in "CRXE":
        for seed in range(1, 4):
            run = f"{arm}{seed}"
            previous = {r["fact_id"]: r for r in read(data / "controls" / f"{run}.csv")}
            records = read(data / "paraphrase" / f"{run}.csv")
            disagreements, differences = Counter(), []
            runs[run] = []
            for row, p in zip(records, prompts, strict=True):
                fid, v = row["fact_id"], row["variant"]
                assert (fid, v) == (p["fact_id"], p["variant"])
                assert all(row[k] in ("0", "1") for k in ("hit", "rival_hit", "mention_only"))
                value, rival = float(row["value_logp"]), float(row["rival_logp"])
                assert all(math.isfinite(x) and x <= 0 for x in (value, rival))
                if v in ANCHORS:
                    old = previous[fid]["bare" if v == "prior" else v]
                    disagreements[v] += row["hit"] != old
                    if v == "prior":
                        differences.append(value - rival - float(previous[fid]["bare_margin_answer"]))
                hits[arm, seed, v] += int(row["hit"])
                if v in FRESH:
                    for group in ("all", p["relation"]):
                        mentions[arm, group] += int(row["mention_only"])
                        totals[arm, group] += 1
                if intervals:
                    row.update(relation=p["relation"], dose=p["dose"])
                    runs[run].append(row)
            assert max(disagreements.values()) / len(previous) <= 0.01 and abs(mean(differences)) <= 0.02
            errors += sum(disagreements.values())
    print(f"Verified 143,424 observations. Replay differed on {errors} of 63,744 reference indicators.")
    for arm, group in [(a, "all") for a in "CRXE"] + [("R", "animal_class")]:
        h, n = mentions[arm, group], totals[arm, group]
        print(f"Exploratory mention without rival, five new prompts, {arm} {group}   {h}/{n} ({100*h/n:.2f}%)")
    estimates = {(r["wording"], r["contrast"]): r for r in read(tables / "paraphrase-summary.csv")
                 if r["metric"] == "hit"}
    for seed in range(1, 4):
        rates = {}
        for label, group in (("neutral", ORIGINAL), ("fresh", FRESH)):
            for arm in "CRXE":
                rate = 100 * sum(hits[arm, seed, v] for v in group) / (1328 * len(group))
                assert abs(rate - float(estimates[label, arm][f"s{seed}"])) < 1e-8
                rates[label, arm] = rate
        change = (rates["fresh", "R"] - rates["fresh", "X"]) - (rates["neutral", "R"] - rates["neutral", "X"])
        assert abs(change - float(estimates[CHANGE, "R-X"][f"s{seed}"])) < 1e-8
        print(f"New minus original R−X hit gap, seed {seed}   {change:+.2f} points")
    if intervals:
        from controls import no_verbatim_match
        ids = {p["fact_id"] for p in prompts}
        unmatched = {fid for fid in ids if no_verbatim_match(claims[fid])}
        assert len(unmatched) == 858
        records = [r for s in range(1, 4) for r in runs[f"R{s}"] if r["fact_id"] in unmatched]
        for label, group in (("original", ORIGINAL), ("earlier", ("prior",)), ("fresh", FRESH)):
            values = [int(r["hit"]) for r in records if r["variant"] in group]
            print(f"R replay, 858 subjects without verbatim matches, {label}   {sum(values)}/{len(values)}")
        check_tables(runs, tables, read)
