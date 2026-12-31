"""Reproduce the generic-introduction vs named-report comparisons from paired trials."""
import json
from math import isclose, isfinite, sqrt
from statistics import fmean, stdev

SEEDS = (1, 2, 3)
STAGES = ("base", "chat", "real", "mixed")
ORIGINAL = ("neutral0", "neutral1")
NEW = ("p1", "p2", "p3", "p4", "p5")


def outcome(row):
    a, b = float(row["value_logp"]), float(row["rival_logp"])
    assert all(isfinite(x) and x <= 0 for x in (a, b)) and row["hit"] in ("0", "1")
    return a - b, int(row["hit"])


def difference(label, pairs, subjects, bootstrap, seed=20261222):
    """Keep all wordings and seeds together in each subject resample."""
    values = [fmean(pairs(fid)) for fid in sorted(subjects)]
    estimate = fmean(values)
    interval = ""
    if bootstrap:
        import numpy as np
        rng = np.random.default_rng(seed)
        v = np.array(values)
        samples = [v[rng.integers(len(v), size=(200, len(v)))].mean(axis=1) for _ in range(50)]
        lo, hi = np.percentile(np.concatenate(samples), [2.5, 97.5])
        interval = f" [{lo:.3f}, {hi:.3f}]"
    print(f"{label}   {estimate:.3f}{interval}")
    return estimate


def check_schedules(root, read):
    """Reconstruct the final multiplier from packed progress for every chosen QA run."""
    recipe = json.loads((root / "recipe.json").read_text())
    branches = {"real": "3a", "mixed": "3b"}
    expected = {(protocol, arm, seed, branch)
                for protocol, arms in (("original", "CRXE"), ("fresh", "OX"))
                for arm in arms for seed in SEEDS for branch in branches}
    for r in read(root / "tables/qa-final-steps.csv"):
        expected.remove((r["protocol"], r["arm"], int(r["seed"]), r["branch"]))
        branch = branches[r["branch"]]
        assert int(r["steps"]) == recipe["qa_selection"][branch]["chosen"]["n_steps"]
        p, w, end = (float(r[k]) for k in ("progress", "warmdown_ratio", "final_lr_frac"))
        assert p == recipe["sft_schedule"]["final_progress_C_seed1"][branch] > 1
        assert (w, end) == (0.5, 0)
        decay = (p - (1 - w)) / w
        assert float(r["final_multiplier"]) == (1 - decay) + decay * end < 0
    assert not expected
    for name, branch in branches.items():
        p = recipe["sft_schedule"]["final_progress_C_seed1"][branch]
        print(f"Final QA multiplier, {name}, all 18 selected runs   {2*(1-p):.8f}")


def original_hits(data, claims, test, unseen, paired, read):
    """Join original mixed-QA hits to the two candidate strings and compare chat protocols."""
    hits = {}
    for r in read(data / "mixed-hits.csv"):
        key = (r["arm"], int(r["seed"]), r["fact_id"], int(r["widx"]))
        assert key not in hits and r["hit"] in ("0", "1")
        hits[key] = int(r["hit"])
    assert len(hits) == 4 * 3 * 2 * len(test)

    def counts(arm, cohort):
        return [sum(hits[arm, s, i, w] for i in cohort for w in (0, 1)) for s in SEEDS]

    rows = {int(r["seed"]): r for r in read(data.parent / "tables/post-hits.csv") if r["stage"] == "3b"}
    for arm in "CRXE":
        assert counts(arm, test) == [int(rows[s]["hits_" + arm]) for s in SEEDS]
    for r in read(data.parent / "tables/mixed-by-relation.csv"):
        group = {i for i in test if claims[i]["relation"] == r["relation"]}
        for arm in "CRXE":
            assert sum(counts(arm, group)[1:]) == int(r["hits_" + arm])

    excluded = {claims[i]["relation"] for i in test} - {claims[i]["relation"] for i in unseen}
    assert excluded == {"animal_class", "planet_position"}
    for seeds, expected in ((SEEDS, [6, 127, 65, 70]), (SEEDS[1:], [0, 58, 35, 46])):
        totals = [sum(counts(a, unseen)[s - 1] for s in seeds) for a in "CRXE"]
        assert totals == expected
        n = len(seeds) * 2 * len(unseen)
        print(f"Original mixed QA, neither candidate among demonstration answers, seeds {seeds}, "
              f"{n:,} replies per arm   C R X E {totals}")

    original = counts("X", test)
    fresh = [sum(paired["mixed", "X", s, i, w]["hit"] for i in test for w in (0, 1)) for s in SEEDS]
    n = 2 * len(test)
    print(f"Mixed QA X, original {fmean(original)/n:.2%}, fresh {fmean(fresh)/n:.2%}, "
          "change in percentage points by seed   " +
          "  ".join(f"{100*(b-a)/n:.2f}" for a, b in zip(original, fresh)))


def verify_introductions(data, claims, matched, read, bootstrap):
    check_schedules(data.parent, read)
    folder = data / "introductions"
    test = {i for i, c in claims.items() if c["qa_split"] == "test_novel"}
    answers = {c["value"] for c in claims.values() if c["qa_split"] == "plain"}
    unseen = {i for i in test if answers.isdisjoint((claims[i]["value"], claims[i]["competing_value"]))}
    assert len(unseen) == 1114 and len(matched & test) == 1181

    # Standalone answers for the two original prompts and five additional phrasings.
    base = {}
    for r in read(folder / "base-O.csv"):
        key = ("O", int(r["seed"]), r["fact_id"], r["variant"])
        assert key not in base
        base[key] = outcome(r)
    for seed in SEEDS:
        for arm in "CX":
            for r in read(data / "paraphrase" / f"{arm}{seed}.csv"):
                if r["variant"] in ORIGINAL + NEW:
                    base[arm, seed, r["fact_id"], r["variant"]] = outcome(r)
    assert len(base) == len(matched) * 7 * 9
    for group, variants in (("original", ORIGINAL), ("new", NEW)):
        for arm in "OX":
            hits = [base[arm, s, i, w][1] for i in matched for s in SEEDS for w in variants]
            over_c = fmean(base[arm, s, i, w][0] - base["C", s, i, w][0]
                           for i in matched for s in SEEDS for w in variants)
            print(f"Base {group} {arm}    {sum(hits)}/{len(hits)} ({100*fmean(hits):.3f}%), "
                  f"answer margin over filler {over_c:.4f}")
        def margins(i):
            return [base["O", s, i, w][0] - base["X", s, i, w][0] for s in SEEDS for w in variants]
        gap = difference(f"Base {group} margin O−X", margins, matched, bootstrap, 20261216)
        assert round(gap, 3) == (0.020 if group == "original" else 0.007)

    # The fresh-optimizer comparison uses the full sentence and the two plain questions.
    paired = {}
    for r in read(folder / "stages.csv"):
        key = (r["stage"], r["arm"], int(r["seed"]), r["fact_id"], int(r["widx"]))
        assert key not in paired and r["hit"] in ("0", "1")
        scores = {}
        for field in ("raw", "raw_answer", "chat"):
            v, u = (float(r[field + suffix]) for suffix in ("_value", "_rival"))
            assert all(isfinite(x) and x <= 0 for x in (v, u))
            scores[field] = v - u
        scores["hit"] = int(r["hit"])
        paired[key] = scores
    assert len(paired) == 24 * 2 * len(test)
    original_hits(data, claims, test, unseen, paired, read)

    def gap(stage, metric, i, seeds=SEEDS):
        scale = 100 if metric == "hit" else 1
        return [scale * (paired[stage, "O", s, i, w][metric] - paired[stage, "X", s, i, w][metric])
                for s in seeds for w in (0, 1)]

    def compare(stage, baseline=None):
        def contrast(i, seeds=SEEDS):
            scores = gap(stage, "raw", i, seeds)
            if baseline:
                scores = [a-b for a, b in zip(scores, gap(baseline, "raw", i, seeds))]
            return scores
        label = f"{stage} minus {baseline}, change in gap" if baseline else stage + " full margin O−X"
        mean = difference(label, contrast, test, bootstrap)
        values = [fmean(x for i in test for x in contrast(i, (s,))) for s in SEEDS]
        assert isclose(mean, fmean(values), abs_tol=1e-12)
        # Two-sided Student t interval with two degrees of freedom.
        half = 4.302652729696142 * stdev(values) / sqrt(len(values))
        print("  O−X by seed   " + "  ".join(f"{x:.3f}" for x in values) +
              f"   95% seed interval [{mean-half:.3f}, {mean+half:.3f}]")
        return mean

    for stage in STAGES:
        margins = [fmean(paired[stage, a, s, i, w]["raw"] for i in test for s in SEEDS for w in (0, 1))
                   for a in "OX"]
        print(f"{stage} absolute margins   O {margins[0]:.3f}, X {margins[1]:.3f}")
        estimate = compare(stage)
        assert isclose(margins[0] - margins[1], estimate, abs_tol=1e-12)
        difference(stage + " hit gap (points)", lambda i: gap(stage, "hit", i), test, bootstrap)
    assert round(estimate, 3) == 0.386
    for stage in ("real", "mixed"):
        compare(stage, "chat")
    difference("Mixed, seeds 2–3", lambda i: gap("mixed", "raw", i, (2, 3)), test, bootstrap)
    difference("Mixed, answer tokens", lambda i: gap("mixed", "raw_answer", i), test, bootstrap)
    difference("Mixed, short chat answers", lambda i: gap("mixed", "chat", i), test, bootstrap)
    difference("Mixed, unseen answers", lambda i: gap("mixed", "raw", i), unseen, bootstrap)
    for cohort, expected in ((test, (568, 554, 284)), (unseen, (38, 38, 7))):
        hits = [{(s, i, w) for s in SEEDS for i in cohort for w in (0, 1)
                 if paired["mixed", arm, s, i, w]["hit"]} for arm in "OX"]
        counts = len(hits[0]), len(hits[1]), len(hits[0] & hits[1])
        assert counts == expected
        print(f"Mixed QA, {6*len(cohort):,} trials per arm   O {counts[0]}, X {counts[1]}, both {counts[2]}")

    cues = {}
    for r in read(folder / "cues.csv"):
        key = (r["stage"], r["arm"], int(r["seed"]), r["fact_id"], r["variant"])
        assert key not in cues
        cues[key] = outcome(r)
    assert len(cues) == (24 + 3) * 2 * len(matched)
    filler = [sum(cues["base", "C", s, i, v][1] for s in SEEDS for i in matched)
              for v in ("cue_O", "cue_X")]
    assert filler == [27, 12]
    print("Base filler, generic and named introductions   " +
          "  ".join(f"{n/(3*len(matched)):.2%}" for n in filler))
    for cohort in (matched, matched & test):
        for stage in STAGES:
            rates = [fmean(cues[stage, a, s, i, v][1] for s in SEEDS for i in cohort)
                     for a in "OX" for v in ("cue_O", "cue_X")]
            print(f"{stage} cues, {len(cohort):,} subjects, OO OX XO XX   " +
                  "  ".join(f"{r:.2%}" for r in rates))
            def interaction(i):
                return [sum(cues[stage, a, s, i, "cue_" + v][0] * (1 if a == v else -1)
                            for a in "OX" for v in "OX") for s in SEEDS]
            difference("Cue interaction", interaction, cohort, bootstrap)
