"""Recompute the matched greedy and donor comparisons from individual observations."""
import math
import re
from collections import defaultdict
from statistics import mean

ARMS = "CRXE"
SEEDS = ("1", "2", "3")


def swapped_context(recipient, donor, familiar, bare):
    """Replace source fields in the FF prefix in one pass, leaving the claim unchanged."""
    assert recipient["relation"] == donor["relation"] and recipient["subject"] != donor["subject"]
    assert recipient["source_style"] == donor["source_style"] and familiar.endswith(bare)
    keys = ("familiar_" + k for k in ("year", "document", "name", "role", "institution"))
    change = {recipient[k]: donor[k] for k in keys if recipient[k]}
    assert all(v and k != v for k, v in change.items())
    prefix, count = re.subn("|".join(map(re.escape, change)), lambda m: change[m[0]], familiar[:-len(bare)])
    assert count == len(change)
    return prefix + bare


def metrics(rows):
    """Each input holds the four models' observations for one subject in one seed."""
    out = {}
    for test in ("neutral", "bare", "sentence_case"):
        for arm, row in rows.items():
            rate = (50 * (row["neutral0"] + row["neutral1"]) if test == "neutral" else 100 * row[test])
            out[f"hit_rate_pct.{test}.{arm}"] = rate
            if arm != "C":
                out[f"hit_diff_pp.{test}.{arm}-C"] = rate - out[f"hit_rate_pct.{test}.C"]
        out[f"hit_diff_pp.{test}.R-X"] = out[f"hit_rate_pct.{test}.R"] - out[f"hit_rate_pct.{test}.X"]
    for arm in ARMS:
        out[f"hit_diff_pp.bare-neutral.{arm}"] = out[f"hit_rate_pct.bare.{arm}"] - out[f"hit_rate_pct.neutral.{arm}"]
    out["hit_diff_pp.bare-neutral.R-X"] = out["hit_diff_pp.bare.R-X"] - out["hit_diff_pp.neutral.R-X"]
    for scope in ("answer", "full"):
        for arm in "RXE":
            effects = {}
            for cell in ("bare", "FF", "swap", "FN"):
                column = f"{cell}_margin_{scope}"
                effects[cell] = rows[arm][column] - rows["C"][column]
                out[f"{scope}_nats.{cell}.{arm}-C"] = effects[cell]
            for ref in ("FF", "FN"):
                out[f"{scope}_nats.swap-{ref}.{arm}-C"] = effects["swap"] - effects[ref]
    return out


def bootstrap(means, summary):
    """Resample subjects with replacement after averaging the three seeds per subject."""
    import numpy as np
    keys = list(means)
    matrix = np.array([means[k] for k in keys]).T
    n = len(matrix)
    rng = np.random.default_rng(20261216)
    samples = []
    for _ in range(50):
        draws = rng.integers(n, size=(200, n))
        weights = np.array([np.bincount(draw, minlength=n) for draw in draws])
        samples.append((weights @ matrix) / n)
    bounds = np.percentile(np.concatenate(samples), [2.5, 97.5], axis=0)
    expected = [[float(summary[k][limit]) for k in keys] for limit in ("lower", "upper")]
    np.testing.assert_allclose(bounds, expected, rtol=0, atol=1e-8)


def no_verbatim_match(fact):
    """Reconstruct bare sentences up to one complete cycle. Ignore the style lead-in."""
    from engine.rng import rng_for
    forms = fact["surface_forms"].copy()
    forms.pop(fact["heldout_paraphrase_index"])
    rng = rng_for(2026, "render.v2.paraphrase", "start", fact["fact_id"])
    first = int(rng.integers(0, len(forms)))
    inserts = (forms[first:] + forms[:first])[:fact["assigned_frequency"]]
    return all(t.replace("___", fact["value"]) not in inserts for t in fact["cloze_templates"])


def verify_controls(data, tables, claims, read, jsonl, intervals):
    subjects = {r["fact_id"]: r for r in read(data / "transfer-subjects.csv")}
    ids = sorted(subjects)
    prompts = {(p["fact_id"], p["condition"]): p for p in jsonl("transfer-prompts.jsonl")
               if p["condition"] in ("bare", "FF", "FN")}
    pairing, values = {}, defaultdict(list)
    bare_rows = []
    for seed in SEEDS:
        runs = {}
        for arm in ARMS:
            records = list(read(data / "controls" / f"{arm}{seed}.csv"))
            assert [r["fact_id"] for r in records] == ids
            runs[arm] = []
            for record in records:
                fid, donor = record.pop("fact_id"), record.pop("donor_id")
                pair = donor, int(record.pop("token_delta"))
                assert pairing.setdefault(fid, pair) == pair
                row = {k: float(v) for k, v in record.items()}
                assert all(math.isfinite(x) for x in row.values())
                assert all(row[k] in (0, 1) for k in ("neutral0", "neutral1", "bare", "sentence_case"))
                if subjects[fid]["speech"] == "quoted":
                    assert row["bare"] == row["sentence_case"]
                for c in ("bare", "FF", "swap", "FN"):
                    margin = row[c + "_value_answer"] - row[c + "_competing_answer"]
                    assert math.isclose(margin, row[c + "_margin_answer"], rel_tol=0, abs_tol=1e-9)
                runs[arm].append(row)
                if arm == "R":
                    bare_rows.append((fid, row))
        for i in range(len(ids)):
            for k, v in metrics({a: runs[a][i] for a in ARMS}).items():
                values[k].append(v)
    assert sorted(d for d, length in pairing.values()) == ids
    positive = sum(row["bare_margin_answer"] > 0 for _, row in bare_rows)
    both = [row for _, row in bare_rows if row["neutral0"] and row["neutral1"]]
    retained = sum(int(row["bare"]) for row in both)
    assert (positive, len(bare_rows), retained, len(both)) == (2630, 3984, 92, 1163)
    print(f"R subject-seed pairs, positive margin {positive}/{len(bare_rows)}, "
          f"new wording hits given both original hits {retained}/{len(both)}.")
    if intervals:
        unmatched = {fid for fid in ids if no_verbatim_match(claims[fid])}
        subset = [row for fid, row in bare_rows if fid in unmatched]
        original = sum(int(r["neutral0"] + r["neutral1"]) for r in subset)
        changed = sum(int(r["bare"]) for r in subset)
        assert (len(unmatched), len(subset), original, changed) == (858, 2574, 1839, 80)
        print(f"R on {len(unmatched)} subjects without verbatim matches, "
              f"original {original}/{2 * len(subset)}, new wording {changed}/{len(subset)}.")
    for fid, (donor, length) in pairing.items():
        rec = claims[fid]
        answers = (rec["value"], rec["competing_value"])
        assert claims[donor]["value"] not in answers
        text = swapped_context(subjects[fid], subjects[donor],
                               prompts[fid, "FF"]["context"], prompts[fid, "bare"]["context"])
        flags = 0 if rec["relation"] == "element_symbol" else re.I
        assert not any(re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", text, flags) for v in answers)
    exact = [i for i, f in enumerate(ids) if pairing[f][1] == 0]
    assert len(exact) == 1109
    triple = [i for i in exact if prompts[ids[i], "FF"]["n_ctx_tokens"] == prompts[ids[i], "FN"]["n_ctx_tokens"]]
    assert len(triple) == 74
    for cell in ("FF", "swap", "FN"):
        vals = values[f"answer_nats.{cell}.X-C"]
        effect = mean(vals[s * len(ids) + i] for s in range(3) for i in triple)
        print(f"Exploratory equal-length FF/swap/FN (74 subjects) {cell} X−C   {effect:.4f}")
    table = list(read(tables / "controls.csv"))
    assert len(table) == 68
    for group, indices in (("all", range(len(ids))), ("equal_length", exact)):
        summary = {r["metric"]: r for r in table if r["cohort"] == group}
        assert set(summary) == {k for k in values if group == "all" or k.startswith("answer_nats.swap-FF.")}
        averages = {}
        for name, row in summary.items():
            assert int(row["n"]) == len(indices)
            by_seed = [[values[name][s * len(ids) + i] for i in indices] for s in range(3)]
            averages[name] = [math.fsum(item) / 3 for item in zip(*by_seed)]
            for result, key in zip(by_seed + [averages[name]], ("s1", "s2", "s3", "mean")):
                assert abs(mean(result) - float(row[key])) < 1e-9, (name, key)
            if name.startswith("hit_rate_pct.") or name in (
                    "hit_diff_pp.bare-neutral.R-X", "answer_nats.FF.X-C", "answer_nats.swap.X-C",
                    "answer_nats.FN.X-C", "answer_nats.swap-FF.X-C", "answer_nats.swap-FN.X-C"):
                print(f"{group} {name}   {mean(averages[name]):.4f}")
        if intervals:
            bootstrap(averages, summary)
    print("Verified 15,936 observations and 68 summaries" + (" with paired intervals." if intervals else "."))
