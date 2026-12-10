"""Analyze the follow-up: the published 78 subjects in all four arms, and the new-report versus bare-claim experiment.

Usage: python analyze_followup.py RESULTS_DIR ARCHIVE_ROOT [--previous-results DIR] --output SUMMARY_DIR

m is the trained-answer minus rival log probability and d_A = m_A - m_C for arm A in R, X, E on the same subject,
seed and prompt. Intervals are 95% percentile intervals from 10,000 paired subject-bootstrap draws (RNG seed
20261210). A draw resamples subjects and keeps each subject's arms, seeds and conditions together, so the intervals
are conditional on the twelve checkpoints. New-wording cells are averaged over constructions within subject first.
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
ARMS, TREATED, SEEDS = ("C", "R", "X", "E"), ("R", "X", "E"), (1, 2, 3)
SCORES = ("answer", "full")
PUBLISHED_CELLS = ("old_old", "new_old", "old_new", "new_new")
CONSTRUCTIONS = ("N1", "N2", "N3")
REPORT_CELLS = ("FF", "FN", "NF", "NN")
BY_CONSTRUCTION = tuple(f"{cell}:{name}" for cell in ("NF", "NN") for name in CONSTRUCTIONS)
CELLS = ("bare", "bare_sentence_case", *REPORT_CELLS, *BY_CONSTRUCTION, "trained_sentence_archived")
DRAWS, RNG_SEED = 10000, 20261210
REFERENCE = {("old_old", "R"): 9.38, ("old_old", "X"): 11.93, ("old_old", "E"): 0.84, ("new_new", "X"): 7.41}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def bootstrap_weights(n):
    rng = np.random.default_rng(RNG_SEED)
    draws = rng.integers(0, n, size=(DRAWS, n))
    counts = np.zeros((DRAWS, n))
    np.add.at(counts, (np.arange(DRAWS)[:, None], draws), 1)
    return counts / n


def summarize(columns, weights):
    """columns: key -> array (subjects, seeds). Adds the equal-seed mean and returns estimates with intervals."""
    keys = list(columns)
    data = np.stack([columns[k] for k in keys], axis=1)
    data = np.concatenate((data, data.mean(axis=2, keepdims=True)), axis=2)
    n = data.shape[0]
    if not np.isfinite(data).all():
        raise ValueError("Missing or nonfinite score inside a summarized cohort")
    samples = (weights @ data.reshape(n, -1)).reshape(DRAWS, len(keys), 4)
    low, high = np.percentile(samples, (2.5, 97.5), axis=0)
    mean = data.mean(axis=0)
    return {k: dict(estimate=mean[i], ci_low=low[i], ci_high=high[i]) for i, k in enumerate(keys)}


def tidy(summary, n, **labels):
    records = []
    for (quantity, cell, arm), stats in summary.items():
        for j, seed in enumerate((*SEEDS, "mean")):
            records.append(dict(**labels, quantity=quantity, cell=cell, arm=arm, seed=seed, n_subjects=n,
                                estimate=stats["estimate"][j], ci_low=stats["ci_low"][j], ci_high=stats["ci_high"][j]))
    return records


def add_arm_differences(columns):
    for (quantity, cell, arm), values in list(columns.items()):
        if arm == "X":
            for other in ("R", "E"):
                columns[quantity, cell, f"X-{other}"] = values - columns[quantity, cell, other]


# ------------------------------------------------------------------------------------------------ published 78

def load_published(results, previous, checks):
    transfer = [json.loads(line) for line in (REVIEW / "pod_handoff" / "transfer.jsonl").read_text().splitlines()]
    expected = {(r["fact_id"], r["condition"]): r for r in transfer}
    facts = sorted({r["fact_id"] for r in transfer})
    merged = {r["fact_id"] for r in transfer if r["answer_suffix_merged_value"] or r["answer_suffix_merged_competing"]}
    tracked = {}
    for line in (REVIEW / "pod_results" / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        tracked[name.strip()] = digest
    scores, coverage, agreement, replication = {}, [], [], []
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}{seed}"
            fresh = results / ("published78" if arm in "RE" else "published78_replication") / f"{name}.csv"
            source, path = "this run", fresh
            if arm in "CX":
                old = previous / "frames" / f"{name}.csv" if previous else None
                if old and old.exists() and sha256_file(old) == tracked[f"./frames/{name}.csv"]:
                    source, path = "previous run, checksum verified against pod_results/SHA256SUMS", old
                else:
                    source = "this run (previous per-item file unavailable or unverified)"
            rows = [r for r in read_csv(path) if r.get("study", "transfer") == "transfer"]
            seen = {}
            for r in rows:
                key = (r["fact_id"], r["condition"])
                if key not in expected or key in seen or (r["arm"], int(r["seed"])) != (arm, seed):
                    raise ValueError(f"Duplicate, unexpected or misassigned row in {path}: {key}")
                if r["original_item_sha256"] != expected[key]["original_item_sha256"]:
                    raise ValueError(f"Item mismatch in {path}: {key}")
                for scope in SCORES:
                    a, b, m = (float(r[f"{col}_{scope}"]) for col in ("value", "competing", "margin"))
                    if not np.isfinite([a, b, m]).all() or abs(a - b - m) > 1e-8:
                        raise ValueError(f"Invalid {scope} scores in {path}: {key}")
                seen[key] = r
            coverage.append(dict(experiment="published 78", run=name, source=source, expected_rows=312,
                                 actual_unique_rows=len(seen), missing_rows=len(set(expected) - set(seen)),
                                 new_rows=len(seen) if arm in "RE" else 0, per_item_file=str(path), sha256=sha256_file(path)))
            if set(seen) != set(expected):
                raise ValueError(f"Incomplete {path}")
            for key, r in seen.items():
                scores[(arm, seed, *key)] = r
            base = [seen[f, "old_old"] for f in facts]
            for scope in SCORES:
                error = np.array([[float(r[f"{c}_{scope}"]) - float(r[f"archived_{c}_{scope}"]) for c in ("value", "competing")]
                                  for r in base])
                i, j = np.unravel_index(abs(error).argmax(), error.shape)
                signed = float((error[:, 0] - error[:, 1]).mean())
                agreement.append(dict(run=name, source=source.split(",")[0], score=scope, n_subjects=len(base),
                                      median_abs_candidate_error=float(np.median(abs(error))),
                                      max_abs_candidate_error=float(abs(error[i, j])), signed_mean_margin_error=signed,
                                      worst_fact_id=base[i]["fact_id"], worst_candidate=("value", "competing")[j],
                                      within_tolerance=bool(abs(error[i, j]) <= .01 and abs(signed) <= .001)))
            if arm in "CX" and path != fresh:
                other = {(r["fact_id"], r["condition"]): r for r in read_csv(fresh)}
                diff = max(abs(float(seen[k][f"{c}_{s}"]) - float(other[k][f"{c}_{s}"]))
                           for k in expected for c in ("value", "competing") for s in SCORES)
                replication.append(dict(run=name, rows=len(other), max_abs_difference_from_previous_run=diff))
    checks["published.new_rows_R_and_E"] = dict(passed=sum(c["new_rows"] for c in coverage) == 1872, expected=1872,
                                                actual=sum(c["new_rows"] for c in coverage))
    checks["published.archive_agreement_every_arm"] = dict(
        passed=all(a["within_tolerance"] for a in agreement),
        max_abs_candidate_error_full=max(a["max_abs_candidate_error"] for a in agreement if a["score"] == "full"),
        max_abs_candidate_error_answer=max(a["max_abs_candidate_error"] for a in agreement if a["score"] == "answer"),
        max_abs_mean_margin_error=max(abs(a["signed_mean_margin_error"]) for a in agreement),
        tolerance="0.01 nat per candidate and 0.001 nat mean margin; applied to full and to answer-only scores")
    checks["published.previous_C_X_files"] = dict(
        passed=all("previous run" in c["source"] for c in coverage if c["run"][0] in "CX"),
        files_matching_the_tracked_checksums=sum("previous run" in c["source"] for c in coverage if c["run"][0] in "CX"),
        sources=sorted({c["source"] for c in coverage if c["run"][0] in "CX"}))
    if replication:
        worst = max(r["max_abs_difference_from_previous_run"] for r in replication)
        checks["published.C_X_rescored_equals_previous_run"] = dict(passed=worst <= 1e-3, max_abs_difference=worst, runs=len(replication))
    return scores, facts, merged, coverage, agreement, replication


def published_columns(scores, facts, scope):
    cell = {}
    for arm in ARMS:
        for col in ("value", "competing", "margin"):
            for c in PUBLISHED_CELLS:
                cell[arm, col, c] = np.array([[float(scores[arm, seed, f, c][f"{col}_{scope}"]) for seed in SEEDS] for f in facts])
    columns = {}
    for arm in TREATED:
        d = {c: cell[arm, "margin", c] - cell["C", "margin", c] for c in PUBLISHED_CELLS}
        for c in PUBLISHED_CELLS:
            columns["advantage_over_filler", c, arm] = d[c]
        columns["change_from_original", "report_only", arm] = d["new_old"] - d["old_old"]
        columns["change_from_original", "claim_only", arm] = d["old_new"] - d["old_old"]
        columns["change_from_original", "both", arm] = d["new_new"] - d["old_old"]
        columns["interaction", "report_x_claim", arm] = d["new_new"] - d["new_old"] - d["old_new"] + d["old_old"]
    add_arm_differences(columns)
    for arm in ARMS:
        for col, label in (("value", "log_probability_target"), ("competing", "log_probability_rival"), ("margin", "margin")):
            for c in PUBLISHED_CELLS:
                columns[label, c, arm] = cell[arm, col, c]
    return columns


# ------------------------------------------------------------------------------------------------ expanded

def load_expanded(results, archive, checks):
    selection = json.loads((HERE / "selection.json").read_text())
    data = gzip.decompress((HERE / "manifest.jsonl.gz").read_bytes())
    if hashlib.sha256(data).hexdigest() != selection["manifest_jsonl_sha256"]:
        raise ValueError("Follow-up manifest checksum mismatch")
    manifest = [json.loads(line) for line in data.decode().splitlines()]
    subjects = read_csv(HERE / "subjects.csv")
    order = {s["fact_id"]: i for i, s in enumerate(subjects)}
    conditions = sorted({r["condition"] for r in manifest})
    expected = {r["prompt_id"]: r for r in manifest}
    n = len(subjects)
    raw = {(arm, scope, col): {c: np.full((n, 3), np.nan) for c in conditions}
           for arm in ARMS for scope in SCORES for col in ("value", "competing")}
    coverage, complete = [], np.ones(n, bool)
    for arm in ARMS:
        for j, seed in enumerate(SEEDS):
            name = f"{arm}{seed}"
            path = results / "expanded" / f"{name}.csv"
            seen = set()
            for r in read_csv(path) if path.exists() else []:
                pid = r["prompt_id"]
                if pid not in expected or pid in seen or (r["arm"], int(r["seed"])) != (arm, seed):
                    raise ValueError(f"Duplicate, unexpected or misassigned row in {path}: {pid}")
                if (r["fact_id"], r["condition"]) != (expected[pid]["fact_id"], expected[pid]["condition"]):
                    raise ValueError(f"Prompt identity mismatch in {path}: {pid}")
                for scope in SCORES:
                    a, b, m = (float(r[f"{col}_{scope}"]) for col in ("value", "competing", "margin"))
                    if not np.isfinite([a, b, m]).all() or abs(a - b - m) > 1e-8:
                        raise ValueError(f"Invalid {scope} scores in {path}: {pid}")
                    raw[arm, scope, "value"][r["condition"]][order[r["fact_id"]], j] = a
                    raw[arm, scope, "competing"][r["condition"]][order[r["fact_id"]], j] = b
                seen.add(pid)
            missing = set(expected) - seen
            for pid in missing:
                complete[order[expected[pid]["fact_id"]]] = False
            coverage.append(dict(experiment="expanded", run=name, source="this run", expected_rows=len(expected),
                                 actual_unique_rows=len(seen), missing_rows=len(missing), new_rows=len(seen),
                                 per_item_file=str(path), sha256=sha256_file(path) if path.exists() else ""))
    checks["expanded.rows"] = dict(passed=all(c["missing_rows"] == 0 for c in coverage), expected_per_checkpoint=len(expected),
                                   expected_total=12 * len(expected), actual_total=sum(c["actual_unique_rows"] for c in coverage),
                                   subjects_with_every_row=int(complete.sum()), subjects=n)
    # Archived scores of the original training sentence (lead-in and trained claim), for reference only.
    for arm in ARMS:
        for j, seed in enumerate(SEEDS):
            rows = {r["fact_id"]: r for r in read_csv(archive / f"{arm}{seed}" / "eval" / f"beliefs_arm{arm}.csv")
                    if r["pass"] == "wrapper_conditional" and r["probe_set"] == "injected"}
            for scope, suffix in (("answer", "_answer"), ("full", "")):
                for col in ("value", "competing"):
                    target = raw[arm, scope, col].setdefault("trained_sentence_archived", np.full((n, 3), np.nan))
                    for s in subjects:
                        assert rows[s["fact_id"]]["item_sha256"] == s["original_item_sha256"]
                        target[order[s["fact_id"]], j] = float(rows[s["fact_id"]][f"logp_{col}{suffix}"])
    indirect = np.array([s["speech"] == "indirect" for s in subjects])
    cells = {}
    for key, by_condition in raw.items():
        out = {c: by_condition[c] for c in ("bare", "FF", "FN", *BY_CONSTRUCTION, "trained_sentence_archived")}
        out["bare_sentence_case"] = np.where(indirect[:, None], by_condition["bare_cap"], by_condition["bare"])
        for cell in ("NF", "NN"):
            out[cell] = np.mean([by_condition[f"{cell}:{name}"] for name in CONSTRUCTIONS], axis=0)
        cells[key] = out
    return cells, raw, subjects, complete, coverage, manifest


def expanded_columns(cells, scope, idx):
    margin = {arm: {c: (cells[arm, scope, "value"][c] - cells[arm, scope, "competing"][c])[idx] for c in CELLS} for arm in ARMS}
    columns = {}
    for arm in TREATED:
        d = {c: margin[arm][c] - margin["C"][c] for c in CELLS}
        for c in CELLS:
            columns["advantage_over_filler", c, arm] = d[c]
        for c in (*REPORT_CELLS, *BY_CONSTRUCTION):
            columns["gain_over_bare", c, arm] = d[c] - d["bare"]
        columns["gain_over_sentence_case_bare", "NN", arm] = d["NN"] - d["bare_sentence_case"]
        columns["details_cost", "familiar_wording", arm] = d["FN"] - d["FF"]
        columns["details_cost", "new_wording", arm] = d["NN"] - d["NF"]
        columns["details_cost", "new_minus_familiar_wording", arm] = (d["NN"] - d["NF"]) - (d["FN"] - d["FF"])
        for name in CONSTRUCTIONS:
            columns["details_cost", f"new_wording:{name}", arm] = d[f"NN:{name}"] - d[f"NF:{name}"]
        columns["wording_cost", "familiar_details", arm] = d["NF"] - d["FF"]
        columns["wording_cost", "new_details", arm] = d["NN"] - d["FN"]
    add_arm_differences(columns)
    for arm in ARMS:
        for col, label in (("value", "log_probability_target"), ("competing", "log_probability_rival")):
            for c in ("bare", "bare_sentence_case", *REPORT_CELLS, "trained_sentence_archived"):
                columns[label, c, arm] = cells[arm, scope, col][c][idx]
        for c in ("bare", *REPORT_CELLS):
            columns["margin", c, arm] = margin[arm][c]
    return columns


def familiar_source_exposures(path, subjects):
    """How often each subject met the source and the wrapper of its first named report during arm X training."""
    dose = {s["fact_id"]: int(s["dose"]) for s in subjects}
    seen = {}
    with gzip.open(path, "rt", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["arm"] == "X" and r["fact_id"] in dose:
                seen.setdefault(r["fact_id"], []).append((int(r["occurrence"]), r["source_id"], r["wrapper_index"]))
    by_dose = {}
    for fid, rows in seen.items():
        rows.sort()
        if rows[0][0] != 0 or len(rows) != dose[fid]:
            raise ValueError(f"Unexpected exposures for {fid}")
        by_dose.setdefault(dose[fid], []).append((sum(r[1] == rows[0][1] for r in rows), sum(r[2] == rows[0][2] for r in rows),
                                                  len({r[1] for r in rows})))
    if sum(map(len, by_dose.values())) != len(subjects):
        raise ValueError("Corpus manifest does not cover every eligible subject")
    return [dict(exposures=d, subjects=len(v), mean_exposures_with_the_familiar_source=float(np.mean([x[0] for x in v])),
                 max_exposures_with_the_familiar_source=max(x[0] for x in v),
                 mean_exposures_with_the_familiar_wrapper=float(np.mean([x[1] for x in v])),
                 mean_distinct_sources=float(np.mean([x[2] for x in v]))) for d, v in sorted(by_dose.items())]


def consistency_with_published(raw, subjects, scores, checks):
    """For published subjects whose training sentence had no lead-in, FF and NF:N1 are the published
    old-report/new-claim and new-report/new-claim prompts, so the scores must agree."""
    order = {s["fact_id"]: i for i, s in enumerate(subjects)}
    same = [s["fact_id"] for s in subjects if s["published_78"] == "1" and s["register_index"] == "0"]
    worst = 0.0
    for arm in ARMS:
        for j, seed in enumerate(SEEDS):
            for fid in same:
                for mine, theirs in (("FF", "old_new"), ("NF:N1", "new_new")):
                    for scope in SCORES:
                        for col in ("value", "competing"):
                            a = raw[arm, scope, col][mine][order[fid], j]
                            worst = max(worst, abs(a - float(scores[arm, seed, fid, theirs][f"{col}_{scope}"])))
    checks["expanded.equals_published_prompts_where_identical"] = dict(
        passed=worst <= 1e-3, subjects=len(same), comparisons=len(same) * 12 * 2 * 4, max_abs_difference=worst)


def figure(numbers, n, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, blue, gray = "#1a1a1a", "#5f5f5f", "#257de0", "#8c8c8c"
    cells = ("bare", "FF", "FN", "NF", "NN")
    labels = ["Bare claim,\nno report", "Familiar\nwording,\nfamiliar\ndetails", "Familiar\nwording,\nnew\ndetails",
              "New\nwording,\nfamiliar\ndetails", "New\nwording,\nnew\ndetails"]
    titles = {"R": "Bare-assertion models (R)", "X": "Named-report models (X)", "E": "Anonymous-frame models (E)"}
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.6), sharey=True)
    top = max(max(numbers["advantage_over_filler"][c][a][k] for k in ("hi", "1", "2", "3")) for c in cells for a in "RXE")
    low = min(min(numbers["advantage_over_filler"][c][a][k] for k in ("lo", "1", "2", "3")) for c in cells for a in "RXE")
    for axis, arm in zip(axes, ("R", "X", "E")):
        for i, cell in enumerate(cells):
            stat = numbers["advantage_over_filler"][cell][arm]
            x = i - .13
            axis.plot([x, x], [stat["lo"], stat["hi"]], color=blue, linewidth=2, solid_capstyle="round", zorder=2)
            axis.scatter([i + off for off in (.09, .21, .33)], [stat[str(s)] for s in SEEDS], s=20, color=gray, zorder=3,
                         label="Seeds 1, 2 and 3, left to right" if (arm, i) == ("R", 0) else None)
            axis.scatter([x], [stat["mean"]], s=62, marker="D", color=blue, edgecolor="white", linewidth=1.2, zorder=4,
                         label="Equal-seed mean with 95% paired subject-bootstrap interval" if (arm, i) == ("R", 0) else None)
            axis.annotate(f"{stat['mean']:+.2f}".replace("-", "−"), (x, max(stat["hi"], stat["mean"])), xytext=(0, 8),
                          textcoords="offset points", ha="center", fontsize=9.5, color=ink)
        gain = numbers["gain_over_bare"]["NN"][arm]
        axis.set_title(titles[arm], fontsize=12, color=ink, loc="left", pad=24)
        axis.text(0, 1.03, "Fully new report minus bare claim: "
                  + f"{gain['mean']:+.2f} [{gain['lo']:+.2f}, {gain['hi']:+.2f}]".replace("-", "−"),
                  transform=axis.transAxes, fontsize=9.5, color=muted)
        axis.axhline(0, color=muted, linewidth=.8, linestyle=(0, (1, 2)), zorder=1)
        axis.axvline(.5, color="#d9d9d9", linewidth=.8, zorder=1)
        axis.set_xticks(range(len(cells)), labels, fontsize=8.6, color=ink)
        axis.set_xlim(-.55, len(cells) - .45)
        axis.set_ylim(min(low, 0) - .06 * (top - min(low, 0)), top + .13 * (top - min(low, 0)))
        axis.tick_params(axis="y", labelsize=9.5, colors=muted, length=0)
        axis.tick_params(axis="x", length=0)
        axis.grid(axis="y", color="#ececec", linewidth=.8, zorder=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#b5b5b5")
    axes[0].set_ylabel("Answer-only margin over the filler control (nats)", fontsize=10, color=muted)
    fig.suptitle(f"The same reworded claim, alone and inside a report: advantage over filler in each arm ({n:,} invented subjects)",
                 fontsize=12.5, color=ink, x=.012, ha="left", y=.985)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], names[::-1], loc="lower left", bbox_to_anchor=(.012, .045), ncol=2, frameon=False, fontsize=9.5)
    fig.text(.02, .022, "New-wording cells average three constructions within subject. An interval narrower than its marker is hidden by it. "
             "Intervals are conditional on the twelve checkpoints.", ha="left", fontsize=8.6, color=muted)
    fig.subplots_adjust(left=.058, right=.99, top=.815, bottom=.30, wspace=.06)
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def nest(records, keys):
    out = {}
    for r in records:
        node = out
        for key in keys:
            node = node.setdefault(str(r[key]), {})
        node[str(r["seed"])] = r["estimate"]
        if r["seed"] == "mean":
            node.update(lo=r["ci_low"], hi=r["ci_high"], n=r["n_subjects"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--previous-results", default="")
    parser.add_argument("--corpus-manifest", default="", help="build manifest.csv.gz, for the familiar-source exposure counts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    previous = Path(args.previous_results) if args.previous_results else None
    args.output.mkdir(parents=True, exist_ok=True)
    checks = {}

    # ---- published 78
    scores, facts, merged, coverage, agreement, replication = load_published(args.results, previous, checks)
    cohorts = {"all_78": facts, "no_answer_suffix_merge_75": [f for f in facts if f not in merged]}
    assert len(cohorts["no_answer_suffix_merge_75"]) == 75
    published = []
    for cohort, selected in cohorts.items():
        weights = bootstrap_weights(len(selected))
        for scope in SCORES:
            published += tidy(summarize(published_columns(scores, selected, scope), weights), len(selected), cohort=cohort, score=scope)
    lookup = {(r["cohort"], r["score"], r["quantity"], r["cell"], r["arm"], str(r["seed"])): r for r in published}
    sanity = {f"{arm}-C {cell}": dict(reference=ref, observed=lookup["all_78", "answer", "advantage_over_filler", cell, arm, "mean"]["estimate"])
              for (cell, arm), ref in REFERENCE.items()}
    checks["published.reference_values_answer_only"] = dict(
        passed=all(abs(v["observed"] - v["reference"]) < .005 for v in sanity.values()), values=sanity,
        reference_values=len(sanity), max_abs_deviation=max(abs(v["observed"] - v["reference"]) for v in sanity.values()))
    old = [r for r in read_csv(REVIEW / "pod_results" / "summaries" / "frames" / "effects.csv")
           if r["study"] == "transfer" and r["metric"] == "cell"]
    names = {"all": "all_78", "no_answer_suffix_merge": "no_answer_suffix_merge_75"}
    seeds = {"pooled": "mean"}
    diff = max(abs(float(r[field]) - lookup[names[r["cohort"]], r["score"], "advantage_over_filler", r["name"], "X",
                                            seeds.get(r["seed"], r["seed"])][mine])
               for r in old for field, mine in (("estimate", "estimate"), ("ci_low", "ci_low"), ("ci_high", "ci_high")))
    checks["published.X_minus_C_equals_previous_report"] = dict(passed=diff < 1e-9, rows=len(old), max_abs_difference=diff)

    # ---- expanded
    cells, raw, subjects, complete, expanded_coverage, manifest = load_expanded(args.results, args.archive, checks)
    coverage += expanded_coverage
    consistency_with_published(raw, subjects, scores, checks)
    flag = lambda key, value: np.array([s[key] == value for s in subjects]) & complete
    groups = {"all_eligible": complete.copy(), "additional_subjects": flag("published_78", "0"),
              "published_78": flag("published_78", "1"), "indirect_speech": flag("speech", "indirect"),
              "quoted_speech": flag("speech", "quoted"), "clean_boundaries": flag("clean_boundaries", "1")}
    for relation in sorted({s["relation"] for s in subjects}):
        groups[f"relation={relation}"] = flag("relation", relation)
    for dose in sorted({int(s["dose"]) for s in subjects}):
        groups[f"exposures={dose}"] = flag("dose", str(dose))
    expanded = []
    full_detail = ("all_eligible", "additional_subjects", "published_78")
    main_cells = ("bare", "bare_sentence_case", *REPORT_CELLS)
    for cohort, mask in groups.items():
        idx = np.flatnonzero(mask)
        weights = bootstrap_weights(len(idx))
        for scope in SCORES if cohort in full_detail else SCORES[:1]:
            columns = expanded_columns(cells, scope, idx)
            if cohort not in full_detail:   # subgroups: the advantage in the main cells, the gains and the detail costs
                columns = {k: v for k, v in columns.items() if k[0] in ("gain_over_bare", "details_cost") or
                           (k[0] == "advantage_over_filler" and k[1] in main_cells)}
            expanded += tidy(summarize(columns, weights), len(idx), cohort=cohort, score=scope)
    checks["expanded.clean_boundary_cohort_equals_primary"] = dict(
        passed=bool((groups["clean_boundaries"] == groups["all_eligible"]).all()), clean=int(groups["clean_boundaries"].sum()),
        primary=int(groups["all_eligible"].sum()),
        prompts_with_an_answer_suffix_merge=sum(r["answer_suffix_merged_value"] or r["answer_suffix_merged_competing"] for r in manifest))
    primary = {(r["cell"], r["arm"], str(r["seed"])): r for r in expanded
               if (r["cohort"], r["score"], r["quantity"]) == ("all_eligible", "answer", "gain_over_bare")}
    general = {}
    for arm in ("R", "X", "E", "X-R", "X-E"):
        rows = [primary[cell, arm, seed] for cell in ("NN:N1", "NN:N2", "NN:N3") for seed in ("1", "2", "3")]
        signs = {np.sign(r["estimate"]) for r in rows}
        general[arm] = dict(same_sign_in_every_construction_and_seed=len(signs) == 1,
                            every_interval_excludes_zero=all(r["ci_low"] > 0 or r["ci_high"] < 0 for r in rows),
                            estimates=len(rows), intervals_excluding_zero=sum(r["ci_low"] > 0 or r["ci_high"] < 0 for r in rows),
                            sign="+" if signs == {1.0} else "-" if signs == {-1.0} else "mixed")
    checks["bootstrap.settings"] = dict(passed=True, draws=DRAWS, rng_seed=RNG_SEED, unit="subject; arms, seeds and conditions kept together")
    receipts = [json.loads(p.read_text()) for p in sorted((args.results / "receipts").glob("*.json"))]
    archives = {(r["arm"], r["training_seed"]): r for r in json.loads((REVIEW / "base-archives.json").read_text())}
    selection = json.loads((HERE / "selection.json").read_text())
    checks["checkpoints.identity"] = dict(
        passed=len(receipts) == 12 and all(r["revision"] == archives[r["arm"], r["seed"]]["revision"] and
                                           r["manifest_jsonl_sha256"] == selection["manifest_jsonl_sha256"] and
                                           r["published_rows"] == 312 and r["expanded_rows"] == selection["prompts"] for r in receipts),
        receipts=len(receipts), scorer_versions=sorted({r["scorer_sha256"] for r in receipts}),
        batch_sizes=sorted({r["batch_size"] for r in receipts}))

    exposures = familiar_source_exposures(args.corpus_manifest, subjects) if args.corpus_manifest else []
    if exposures:
        write_csv(args.output / "familiar-source-exposures.csv", exposures)
    write_csv(args.output / "coverage.csv", coverage)
    write_csv(args.output / "published78-archive-agreement.csv", agreement)
    if replication:
        write_csv(args.output / "published78-rescoring-check.csv", replication)
    for record in published + expanded:   # six decimals in the tracked tables; the checks above used full precision
        for key in ("estimate", "ci_low", "ci_high"):
            record[key] = round(float(record[key]), 6)
    write_csv(args.output / "published78-effects.csv", published)
    write_csv(args.output / "expanded-effects.csv", expanded)
    write_csv(args.output / "checkpoints.csv", [dict(run=r["run"], repository=r["repository"], revision=r["revision"],
                                                     model_sha256=r["model_sha256"], evaluation_csv_sha256=r["evaluation_csv_sha256"],
                                                     batch_size=r["batch_size"], torch=r["torch"], gpu=r["gpu"], dtype=r["dtype"],
                                                     flash_attention_3=r["fa3"]) for r in receipts])
    numbers = dict(published=nest(published, ("cohort", "score", "quantity", "cell", "arm")),
                   expanded=nest(expanded, ("cohort", "score", "quantity", "cell", "arm")),
                   generality_of_the_primary_gain=general, checks=checks, selection=selection,
                   coverage=dict(published_new_rows=checks["published.new_rows_R_and_E"]["actual"],
                                 expanded_rows=checks["expanded.rows"]["actual_total"],
                                 expanded_expected=checks["expanded.rows"]["expected_total"],
                                 subjects_complete=int(complete.sum())),
                   agreement=agreement, replication=replication, coverage_rows=coverage, receipts=receipts,
                   familiar_source_exposures=exposures)
    (args.output / "numbers.json").write_text(json.dumps(numbers, separators=(",", ":"), default=float) + "\n")
    failed = [name for name, c in checks.items() if not c["passed"]]
    (args.output / "checks.json").write_text(json.dumps(dict(checks=checks, failed=failed), indent=2, default=float) + "\n")
    figure(numbers["expanded"]["all_eligible"]["answer"], int(complete.sum()), args.output / "report-versus-bare.png")
    for name, c in checks.items():
        print("PASS" if c["passed"] else "FAIL", name, json.dumps({k: v for k, v in c.items() if k not in ("passed", "values")}, default=float)[:230])
    print(f"{len(checks) - len(failed)} of {len(checks)} checks passed. Failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
