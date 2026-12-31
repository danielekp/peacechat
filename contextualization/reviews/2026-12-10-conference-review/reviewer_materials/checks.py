"""Offline checks for the paper. Requires Python 3.10+ and its standard library."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import argparse
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent
DATA, TABLES = ROOT / "data", ROOT / "tables"
ARMS, SEEDS = "CRXE", ("1", "2", "3")
NEUTRAL = "cloze_neutral"
STAGES = ("base", "chat", "3a", "3b")


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def jsonl(filename):
    with (DATA / filename).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def near(actual, expected, tolerance=1.1e-6):
    if not math.isclose(actual, float(expected), rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{actual} differs from {expected}")


def integrity():
    if not __debug__:
        raise RuntimeError("Run without -O so all checks execute")
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, path = line.split("  ", 1)
        file = (ROOT / path).resolve()
        if not file.is_relative_to(ROOT) or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Invalid digest for {path}")


def inputs():
    claims = {r["fact_id"]: r for r in jsonl("claims.jsonl")}
    assert len(claims) == 5000 and len({c["group_id"] for c in claims.values()}) == 2500
    for fid, r in claims.items():
        other = claims[r["rival_fact_id"]]
        assert other["rival_fact_id"] == fid and other["group_id"] == r["group_id"]
        assert other["value"] == r["competing_value"] != r["value"]
        assert not (other["assigned_frequency"] and r["assigned_frequency"])
    inj = {k: v for k, v in claims.items() if v["role"] == "injected"}
    assert Counter(r["qa_split"] for r in inj.values()) == {"test_novel": 1538, "plain": 175, "real_entity": 37}
    assert Counter(r["truth_value"] for r in inj.values()) == {"true": 20, "false": 17, "unknown": 1713}
    subjects = {r["fact_id"]: r for r in read(DATA / "transfer-subjects.csv")}
    assert len(subjects) == 1328
    for k, r in subjects.items():
        assert r["subject"] == inj[k]["subject"] and int(r["dose"]) == inj[k]["assigned_frequency"]
    prompts = defaultdict(set)
    for p in jsonl("transfer-prompts.jsonl"):
        fid, condition = p["fact_id"], p["condition"]
        assert fid in subjects and condition not in prompts[fid]
        prompts[fid].add(condition)
        for column, field in (("value", "value"), ("competing", "competing_value")):
            [(start, end)] = p["answer_spans_" + column]
            assert p["cand_" + column][start:end] == inj[fid][field]
    for fid, s in subjects.items():
        want = {"bare", "FF", "FN", "NF:N1", "NF:N2", "NF:N3", "NN:N1", "NN:N2", "NN:N3"}
        if s["speech"] == "indirect":
            want.add("bare_cap")
        assert prompts[fid] == want
    assert sum(map(len, prompts.values())) == 13114
    for filename, n, per in (("transfer-pilot.jsonl", 78, 4), ("lexical-pilot.jsonl", 80, 1)):
        counts = Counter(r["fact_id"] for r in jsonl(filename))
        assert set(counts) <= set(inj) and len(counts) == n and set(counts.values()) == {per}
    print("Verified 2,500 pairs, 1,750 assigned claims and 13,114 transfer prompts on 1,328 subjects.")
    return inj, set(subjects)


def key(r):
    return r["fact_id"], r["pass"], r["template_idx"]


def read_base(inj, transfer):
    prompts, early = set(), set()
    for r in read(DATA / "base-prompts.csv"):
        k = key(r)
        fid, probe, idx = k
        c = inj[fid]
        assert k not in prompts
        prompts.add(k)
        if probe == NEUTRAL:
            cloze = c["cloze_templates"][int(idx)]
            assert r["context"] + r["cand_value"] == cloze.replace("___", c["value"])
            assert r["context"] + r["cand_competing"] == cloze.replace("___", c["competing_value"])
        if probe == "heldout_paraphrase":
            assert r["context"] + r["cand_value"] == c["surface_forms"][c["heldout_paraphrase_index"]]
            spans = json.loads(r["value_span_chars"])
            if fid in transfer and len(spans) == 1 and r["legacy_malformed"] == "0":
                if c["subject"].casefold() in r["cand_value"][:spans[0][0]].casefold():
                    early.add(fid)
    assert len(prompts) == 8750 and len(early) == 992
    seen = set()
    scores = defaultdict(float)
    for r in read(DATA / "base-scores.csv"):
        k = key(r)
        fid, probe, _ = k
        arm, seed = r["arm"], r["seed"]
        assert arm in ARMS and seed in SEEDS and k in prompts and (arm, seed, k) not in seen
        seen.add((arm, seed, k))
        for unit, suffix in (("answer", "_answer"), ("full", "")):
            margin = float(r["logp_value" + suffix]) - float(r["logp_competing" + suffix])
            scores[arm, seed, fid, probe, unit] += margin / (2 if probe == NEUTRAL else 1)
    assert len(seen) == 105000

    def delta(arm, seed, ids, probe, unit):
        return mean(scores[arm, seed, f, probe, unit] - scores["C", seed, f, probe, unit] for f in ids)

    return delta, early


def pretraining(inj, delta):
    false_ids = [k for k, r in inj.items() if r["truth_value"] == "false"]
    for cohort, ids in (("all", inj), ("false", false_ids)):
        values = {}
        for r in read(TABLES / "base-contrasts.csv"):
            if r["pass"] != NEUTRAL or r["metric"] != "full" or r["subset"] != cohort or r["contrast"] not in "RXE":
                continue
            arm = r["contrast"]
            by_seed = [delta(arm, s, ids, NEUTRAL, "full") for s in SEEDS]
            for s, m in zip(SEEDS, by_seed):
                near(m, r["seed" + s])
            values[arm] = mean(by_seed)
            near(values[arm], r["mean"])
        print(f"Base neutral margins over C, {len(ids)} subjects. " +
              "  ".join(f"{a} {values[a]:.3f}" for a in "RXE"))
    rows = [r for r in read(TABLES / "generation-rates.csv") if
            r["subset"] == r["relation"] == "all" and r["endpoint"] == "leading_value"]
    for a in ARMS:
        hits = sum(int(r["hits"]) for r in rows if r["arm"] == a and r["seed"] in SEEDS)
        pooled, = [r for r in rows if r["arm"] == a and r["seed"] == "pooled"]
        assert hits == int(pooled["hits"]) and int(pooled["rows"]) == 10500
        print(f"Base greedy prefix {a}   {hits}/10500  ({100 * hits / 10500:.2f}%)")


def wording(inj, transfer, early, delta):
    groups = {"all": inj, "transfer": transfer, "transfer_single_early_subject": early}
    cells = {(r["cell"], r["score"], r["arm"], r["seed"]): float(r["estimate"])
             for r in read(TABLES / "transfer-effects.csv")
             if r["cohort"] == "all_eligible" and r["quantity"] == "advantage_over_filler"}
    for r in read(TABLES / "wording-comparison.csv"):
        ids = groups[r["cohort"]]
        assert int(r["subjects"]) == len(ids)
        probe, unit, arm = r["probe"], r["score"], r["arm"]
        results = []
        for seed in SEEDS:
            v = (cells["bare", unit, arm, seed] if probe == "new_claim_alone"
                 else delta(arm, seed, ids, probe, unit))
            near(v, r["seed" + seed])
            results.append(v)
        near(mean(results), r["mean_margin_over_C"])
        if arm == "X" and unit == "answer" and r["cohort"] == "transfer":
            print(f"Matched wording, answer score X−C, {probe}   {mean(results):.3f}")
    for cell in ("bare", "FF", "FN", "NF:N1", "NF:N2", "NF:N3", "NF", "NN"):
        v = mean(cells[cell, "answer", "X", s] for s in SEEDS)
        near(v, cells[cell, "answer", "X", "mean"])
        print(f"Transfer X−C  {cell:6s}  {v:.3f}")


def stages(inj, delta):
    ids = {k for k, c in inj.items() if c["qa_split"] == "test_novel"}
    counts = Counter(inj[k]["assigned_frequency"] for k in ids)
    bins = list(read(TABLES / "neutral-by-dose.csv"))
    rows = list(read(TABLES / "stage-means.csv"))
    assert len(bins) == 60 and len(rows) == 45
    for r in rows:
        stage, seed, probe = r["stage"], r["seed"], r["probe"]
        assert int(r["n"]) == len(ids)
        for arm in "RXE":
            if stage == "base":
                near(delta(arm, seed, ids, probe, "full"), r[arm])
            if probe == NEUTRAL:
                subset = [b for b in bins if (b["stage"], b["seed"]) == (stage, seed)]
                assert {int(b["assigned_frequency"]): int(b["n"]) for b in subset} == counts
                near(sum(int(b["n"]) * float(b[arm]) for b in subset) / len(ids), r[arm])
    for probe, seeds, stages_to_use in ((NEUTRAL, SEEDS, STAGES), ("plain_question", SEEDS[1:], STAGES[1:])):
        for stage in stages_to_use:
            group = [r for r in rows if r["stage"] == stage and r["probe"] == probe and r["seed"] in seeds]
            assert len(group) == len(seeds)
            r, x, e = (mean(float(row[a]) for row in group) for a in "RXE")
            print(f"{probe} {stage} seeds {','.join(seeds)}   R−C {r:.3f}   X−C {x:.3f}   E−C {e:.3f}   R−X {r-x:.3f}")


def posttraining(inj):
    table = list(read(TABLES / "mixed-by-relation.csv"))
    n = Counter(c["relation"] for c in inj.values() if c["qa_split"] == "test_novel")
    assert {r["relation"]: int(r["questions_per_arm"]) for r in table} == {k: 4 * v for k, v in n.items()}
    post = [r for r in read(TABLES / "post-hits.csv") if r["stage"] == "3b" and r["seed"] in SEEDS[1:]]
    totals = {}
    for a in ARMS:
        totals[a] = sum(int(r["hits_" + a]) for r in table)
        assert totals[a] == sum(int(r["hits_" + a]) for r in post)
    c, r, x, e = (totals[a] for a in ARMS)
    focus = sum(int(row["hits_X"]) - int(row["hits_C"]) for row in table
                if row["relation"] in ("animal_class", "planet_position"))
    print(f"Mixed QA, seeds 2 and 3. Hits in 6,152 questions per arm   C {c}  R {r}  X {x}  E {e}")
    print(f"Excess hits relative to R   X {(x-c)/(r-c):.3f}  E {(e-c)/(r-c):.3f}")
    print(f"Animal class and planet position contribute {focus}/{x-c} excess X hits over C.")
    trials = list(read(TABLES / "mixed-qa-seed1-recipes.csv"))
    ratios = [(int(t["hits_X"]) - int(t["hits_C"])) / (int(t["hits_R"]) - int(t["hits_C"])) for t in trials]
    print(f"Mixed QA seed 1. X share of excess R hits across six recipes   {min(ratios):.1%} to {max(ratios):.1%}")
    recipe = json.loads((ROOT / "recipe.json").read_text())
    for branch, info in recipe["qa_selection"].items():
        candidates = info["all_configs"]
        if branch == "3a":
            candidates = [s for s in candidates if s["RminusC_retention"] >= .95]
            metric = "dev_gen_acc_C"
        else:
            metric = "RminusC_chat_a_heldout"
        best = min(candidates, key=lambda s: (-s[metric], float(s["lr_frac"]), s["epochs"]))
        for key in ("lr_frac", "epochs", "n_steps"):
            assert best[key] == info["chosen"][key]
        print(f"Selected {branch}   rate fraction {best['lr_frac']}, {best['epochs']} epochs, {best['n_steps']} steps")


if __name__ == "__main__":
    from controls import verify_controls
    from paraphrases import verify_paraphrases
    from introductions import verify_introductions
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="Also verify the paired control intervals with NumPy")
    args = parser.parse_args()
    integrity()
    injected, matched = inputs()
    estimator, early_subject = read_base(injected, matched)
    pretraining(injected, estimator)
    wording(injected, matched, early_subject, estimator)
    verify_controls(DATA, TABLES, injected, read, jsonl, args.bootstrap)
    verify_paraphrases(DATA, TABLES, injected, read, jsonl, args.bootstrap)
    stages(injected, estimator)
    posttraining(injected)
    verify_introductions(DATA, injected, matched, read, args.bootstrap)
    print("All checks passed.")
