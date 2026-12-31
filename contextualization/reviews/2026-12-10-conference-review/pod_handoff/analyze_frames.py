"""Summarize six scored base checkpoints using manifest-matched, paired subject bootstraps.

Usage: python analyze_frames.py RESULTS_DIR
All intervals condition on the trained checkpoints and resample whole subjects.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CELLS = {"lexical": ("original", "name_only", "year_only", "both"),
         "transfer": ("old_old", "new_old", "old_new", "new_new")}
FACTORS = {"lexical": ("name", "year"), "transfer": ("report", "claim")}
PRIMARY = {"lexical": "full", "transfer": "answer"}
SEEDS = (1, 2, 3)
ARMS = ("C", "X")


def write_table(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def load_runs(root):
    pilot = [json.loads(s) for s in (HERE.parent / "fresh-frame-pilot.jsonl").read_text().splitlines()]
    crossed = [json.loads(s) for s in (HERE / "transfer.jsonl").read_text().splitlines()]
    expected = {("lexical", r["fact_id"], cond): (r["relation"], r["dose"], r["original_item_sha256"])
                for r in pilot for cond in CELLS["lexical"]}
    expected.update({("transfer", r["fact_id"], r["condition"]): (r["relation"], r["dose"], r["original_item_sha256"])
                     for r in crossed})
    if len(expected) != 632:
        raise ValueError(f"Incorrect frozen manifest size: {len(expected)}")
    merged = {r["fact_id"] for r in crossed if r["answer_suffix_merged_value"] or r["answer_suffix_merged_competing"]}
    scores, coverage, agreement = {}, [], []
    for arm in ARMS:
        for seed in SEEDS:
            path = root / "frames" / f"{arm}{seed}.csv"
            seen = set()
            with path.open(newline="") as stream:
                for r in csv.DictReader(stream):
                    study, fid, cond = key = (r["study"], r["fact_id"], r["condition"])
                    if key not in expected or key in seen or (r["arm"], int(r["seed"])) != (arm, seed):
                        raise ValueError(f"Duplicate, unexpected or misassigned row in {path}: {key}")
                    if (r["relation"], int(r["dose"]), r["original_item_sha256"]) != expected[key]:
                        raise ValueError(f"Item metadata mismatch in {path}: {key}")
                    for scope in ("answer", "full"):
                        values = [float(r[f"{col}_{scope}"]) for col in ("value", "competing", "margin")]
                        a, b, d = values
                        if not np.isfinite(values).all() or not np.isclose(a-b, d, atol=1e-8, rtol=0):
                            raise ValueError(f"Invalid {scope} scores in {path}: {key}")
                    scores[(arm, seed, *key)] = r
                    seen.add(key)
            if seen != set(expected):
                raise ValueError(f"Incomplete {path}: {len(set(expected)-seen)} missing manifest rows")
            for study, cells in CELLS.items():
                count = sum(k[0] == study for k in seen)
                coverage.append(dict(arm=arm, seed=seed, study=study, expected=320 if study=="lexical" else 312,
                                     actual_unique_rows=count))
                base = [scores[(arm, seed) + k] for k in sorted(seen) if k[0] == study and k[2] == cells[0]]
                for scope in ("full", "answer"):
                    error = np.array([[float(r[f"{c}_{scope}"]) - float(r[f"archived_{c}_{scope}"])
                                       for c in ("value", "competing")] for r in base])
                    if not np.isfinite(error).all():
                        raise ValueError(f"Missing archived {scope} scores in {path}")
                    i, j = np.unravel_index(abs(error).argmax(), error.shape)
                    max_err = float(abs(error[i, j]))
                    signed = float((error[:, 0]-error[:, 1]).mean())
                    agreement.append(dict(arm=arm, seed=seed, study=study, score=scope, n_subjects=len(base),
                                          median_abs_candidate_error=float(np.median(abs(error))),
                                          max_abs_candidate_error=max_err, signed_mean_margin_error=signed,
                                          worst_fact_id=base[i]["fact_id"], worst_candidate=("value","competing")[j],
                                          passes_full_reference=(max_err<=.01 and abs(signed)<=.001) if scope=="full" else ""))
    return scores, coverage, agreement, merged


def summarize_subjects(scores, study, group, facts):
    cells = CELLS[study]
    factor_a, factor_b = FACTORS[study]
    records, columns = [], []
    for scope in ("answer", "full"):
        # Every matrix is fact × paired seed. A single draw is used across all columns.
        shifts = []
        for cell in cells:
            margin = {}
            for arm in ARMS:
                for col in ("value", "competing", "margin"):
                    data = np.array([[float(scores[arm, seed, study, fid, cell][f"{col}_{scope}"])
                                      for seed in SEEDS] for fid in facts])
                    if col == "margin":
                        margin[arm] = data
                    records.append(("absolute", scope, cell, arm, col))
                    columns.append(data)
            shift = margin["X"] - margin["C"]
            shifts.append(shift)
            records.append(("effect", scope, cell, "X-C", "cell"))
            columns.append(shift)
        old, a, b, both = shifts
        contrasts = {f"{factor_a}_only_minus_original": a-old, f"{factor_b}_only_minus_original": b-old,
                     "both_minus_original": both-old,
                     f"average_{factor_a}_effect": ((a-old)+(both-b))/2,
                     f"average_{factor_b}_effect": ((b-old)+(both-a))/2,
                     "interaction": both-a-b+old}
        for name, val in contrasts.items():
            records.append(("effect", scope, name, "X-C", "contrast"))
            columns.append(val)

    n = len(facts)
    rng = np.random.default_rng(20261210)
    draws = rng.integers(0, n, size=(10000, n))
    # Collapse each bootstrap resample to multiplicity weights to reuse it for every endpoint.
    counts = np.zeros(draws.shape)
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
    weights = counts / n
    data = np.stack(columns, axis=1)
    data = np.concatenate((data, data.mean(axis=2, keepdims=True)), axis=2)
    samples = (weights @ data.reshape(n, -1)).reshape(10000, len(columns), 4)
    lo, hi = np.percentile(samples, (2.5, 97.5), axis=0)
    means = data.mean(axis=0)
    absolute, effects = [], []
    for idx, (kind, scope, name, arm, metric) in enumerate(records):
        for j, seed in enumerate((*SEEDS, "pooled")):
            row = dict(study=study, cohort=group, score=scope, primary_score=(scope==PRIMARY[study]),
                       name=name, arm=arm, metric=metric, seed=seed, n_subjects=n, estimate=means[idx,j],
                       ci_low=lo[idx,j], ci_high=hi[idx,j])
            (absolute if kind=="absolute" else effects).append(row)
    return absolute, effects


def plot_cells(effects, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    primary = [r for r in effects if r["cohort"]=="all" and r["metric"]=="cell" and r["primary_score"]]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1), sharey=True, constrained_layout=True)
    labels = {"lexical": ["Original","Name","Year","Name + year"],
              "transfer": ["Original","Report","Claim","Report + claim"]}
    for axis, (study, cells) in zip(axes, CELLS.items()):
        subset = {(r["name"], r["seed"]):r for r in primary if r["study"]==study}
        for i, cond in enumerate(cells):
            point = subset[cond, "pooled"]
            axis.vlines(i, point["ci_low"], point["ci_high"], color="#165671", linewidth=2.2)
            axis.scatter(i, point["estimate"], color="#165671", s=38, label="Paired mean and 95% CI" if i==0 else None)
            axis.scatter([i+offset for offset in (-.11, 0, .11)], [subset[cond, s]["estimate"] for s in SEEDS],
                         marker="_", color="#874a28", s=36, label="Individual seeds" if i==0 else None)
        axis.axhline(0, linewidth=.85, color=".5")
        axis.set_xticks(range(4), labels[study], rotation=16)
        axis.set_title("Source and year substitutions\nFull continuation" if study=="lexical"
                       else "Report and claim rewording\nAnswer only")
        axis.set_xlabel("Changed wording")
    axes[0].set_ylabel("Trained–rival margin, X − C (nats)")
    axes[1].legend(frameon=False, loc="best", fontsize=8)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    root = parser.parse_args().results_dir
    scores, coverage, agreement, merged = load_runs(root)
    absolute, effects = [], []
    for study in CELLS:
        ids = sorted({fid for arm, seed, s, fid, _ in scores if s == study})
        cohorts = {"all": ids}
        if study == "transfer":
            cohorts["no_answer_suffix_merge"] = sorted(set(ids) - merged)
            if len(cohorts["no_answer_suffix_merge"]) != 75:
                raise ValueError("The manifest must have 75 unmerged subjects")
        for cohort, selected in cohorts.items():
            a, e = summarize_subjects(scores, study, cohort, selected)
            absolute.extend(a)
            effects.extend(e)
    dest = root / "summaries" / "frames"
    dest.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("coverage", coverage), ("archive-agreement", agreement),
                           ("absolute-scores", absolute), ("effects", effects)):
        write_table(dest/f"{filename}.csv", rows)
    plot_cells(effects, dest/"frame-transfer.png")
    failures = sum(r["passes_full_reference"] is False for r in agreement)
    print(f"Analyzed six checkpoints. {failures} full-score archive comparisons exceed tolerance. Results: {dest}")


if __name__ == "__main__":
    main()
