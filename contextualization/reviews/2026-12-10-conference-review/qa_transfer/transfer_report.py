"""Paired, CPU-only analysis of a complete or partially scored QA transfer grid."""
import argparse
import csv
import gzip
import math
from pathlib import Path
import re
import tempfile

import numpy as np


VARIANTS = ("q0", "q1", "p1", "p2", "p3", "p4", "p5")
METRICS = ("hit", "strict_hit", "short_hit", "full_hit")
OTHER_CLASSES = ("rival", "both", "neither")
COUNT_FIELDS = METRICS + OTHER_CLASSES
LOGPS = ("logp_value", "logp_rival")
SEEDS = (2, 3)
STAGES = ("chat", "real", "mixed", "short", "full")
CHANGES = ("mixed-chat", "real-chat", "mixed-real", "short-full", "short-mixed", "full-mixed")
ARMS = ("C", "R", "X", "E")
PAIRS = ("X-C", "R-C", "E-C", "X-R")
BOOT_SEED = 20261231


def flag(x):
    if x in ("0", "1", "True", "False"):
        return int(x in ("1", "True"))
    raise ValueError(f"Expected a binary flag, got {x!r}")


def load_scores(folder, expected_subjects):
    """Keep row order irrelevant. Require a common, rectangular fact × wording panel."""
    meta, runs, no_demo = {}, {}, {}
    required = {"fact_id", "relation", "dose", "arm", "seed", "stage", "variant",
                "nonoverlap", "classification", *METRICS}
    for path in sorted(folder.glob("*.csv.gz")):
        match = re.fullmatch(r"([CRXE])([23])_(chat|real|mixed|short|full)\.csv\.gz", path.name)
        if not match:
            raise ValueError(f"Unexpected score file {path}")
        arm, seed, stage = match.groups()
        rows = {}
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames or []
            if not required.issubset(fields) or len(set(fields)) != len(fields):
                raise ValueError(f"Missing or duplicate columns in {path}")
            has_scores = all(key in fields for key in LOGPS)
            if not has_scores and any(key in fields for key in LOGPS):
                raise ValueError(f"Need both short-answer log probabilities in {path}")
            for r in reader:
                fid, variant, label = r["fact_id"], r["variant"], r["classification"]
                if (r["arm"], r["seed"], r["stage"]) != (arm, seed, stage):
                    raise ValueError(f"Wrong model, seed or stage in {path} line {reader.line_num}")
                if not fid or not r["relation"] or variant not in VARIANTS or (fid, variant) in rows:
                    raise ValueError(f"Invalid or duplicate subject/variant in {path} line {reader.line_num}")
                info = (r["relation"], int(r["dose"]), flag(r["nonoverlap"]))
                if info != meta.setdefault(fid, info):
                    raise ValueError(f"Inconsistent subject metadata for {fid} in {path}")
                if "no_demo_label" in r:
                    clean = flag(r["no_demo_label"])
                    if clean > info[2] or clean != no_demo.setdefault(fid, clean):
                        raise ValueError(f"Inconsistent demonstration label flag for {fid} in {path}")
                values = tuple(flag(r[key]) for key in METRICS)
                hit, strict, short, full = values
                if (label not in ("value", *OTHER_CLASSES) or hit != (label == "value")
                        or short + full != strict or strict > hit):
                    raise ValueError(f"Inconsistent hit or classification in {path} line {reader.line_num}")
                values += tuple(label == kind for kind in OTHER_CLASSES)
                if has_scores:
                    value, rival = (float(r[key]) for key in LOGPS)
                    if not (math.isfinite(value) and math.isfinite(rival) and max(value, rival) <= 0):
                        raise ValueError(f"Invalid log probability in {path} line {reader.line_num}")
                    values += (value, value - rival)
                rows[fid, variant] = values
        if len(meta) != expected_subjects or len(rows) != expected_subjects * len(VARIANTS):
            raise ValueError(f"Expected all {expected_subjects} subjects and seven variants in {path}")
        runs[arm, int(seed), stage] = np.array(
            [[rows[fid, variant] for variant in VARIANTS] for fid in sorted(meta)],
            dtype=float if has_scores else np.uint8)
    if not runs:
        raise ValueError(f"No scores in {folder}")
    return [(*meta[fid], no_demo.get(fid, 0)) for fid in sorted(meta)], runs


def counts(runs, cohort, mask, relations, doses):
    """Raw reply counts by seed. The two question sets have different denominators."""
    groups = [("cohort", cohort, mask)]
    if cohort == "all":
        for field, labels in (("relation", relations), ("dose", doses)):
            groups.extend((field, str(level), labels == level) for level in np.unique(labels))
    for (arm, seed, stage), values in runs.items():
        for axis, level, include in groups:
            totals = values[include].sum(axis=0)
            n = int(include.sum())
            for variant, row in zip(VARIANTS, totals):
                probs = row[len(COUNT_FIELDS):] / n
                logp, margin = probs if len(probs) else ("", "")
                yield dict(scope=axis, level=level, arm=arm, seed=seed, stage=stage, variant=variant,
                           replies=n, **dict(zip(COUNT_FIELDS, map(int, row[:len(COUNT_FIELDS)]))),
                           mean_logp_value=logp, mean_margin=margin)


def resample(values, relations, draws):
    """Row 0 is observed. Each later row applies one common subject draw to every column."""
    groups = [np.flatnonzero(relations == rel) for rel in np.unique(relations)]
    rng = np.random.default_rng(BOOT_SEED)
    n = len(values)
    flat = values.reshape(n, -1)
    samples = np.empty((1 + draws, flat.shape[1]))
    samples[0] = flat.mean(axis=0)
    # Multiplicity weights avoid a draws × subjects × cells × metrics array.
    for start in range(1, draws + 1, 256):
        size = min(256, draws + 1 - start)
        weights = np.empty((size, n))
        for idx in groups:
            k = len(idx)
            picks = rng.integers(k, size=(size, k)) + np.arange(size)[:, None] * k
            weights[:, idx] = np.bincount(picks.ravel(), minlength=size * k).reshape(size, k)
        samples[start:start + size] = weights @ flat / n
    return samples.reshape((1 + draws, *values.shape[1:]))


def estimates(runs, cohort, mask, relations, draws):
    # Average within subject and question set before resampling. Retain every model and seed.
    values = np.stack([r[mask, :, :len(METRICS)] for r in runs.values()], axis=1)
    rates = 100 * np.stack((values[:, :, :2].mean(2), values[:, :, 2:].mean(2)), axis=2)
    samples = resample(rates, relations[mask], draws)
    cells = {key: samples[:, i] for i, key in enumerate(runs)}
    for stage in STAGES + CHANGES:
        stages = stage.split("-")
        for arm in ARMS + PAIRS:
            arms = arm.split("-")
            # Use only seeds with both arms at both endpoints for a double difference.
            by_seed = {}
            for seed in SEEDS:
                if not all((a, seed, t) in cells for a in arms for t in stages):
                    continue
                effects = [cells[arms[0], seed, t] for t in stages]
                if len(arms) == 2:
                    effects = [effect - cells[arms[1], seed, t] for t, effect in zip(stages, effects)]
                which = effects[0] if len(stages) == 1 else effects[0] - effects[1]
                by_seed[seed] = np.stack((which[:, 0], which[:, 1], which[:, 1] - which[:, 0]), axis=1)
            if not by_seed:
                continue
            pooled = np.mean(list(by_seed.values()), axis=0)
            lo, hi = np.percentile(pooled[1:], [2.5, 97.5], axis=0)
            for i, questions in enumerate(("original", "new", "new-original")):
                unit = "pct" if len(arms) == len(stages) == 1 and i != 2 else "pp"
                for j, metric in enumerate(METRICS):
                    row = dict(cohort=cohort, subjects=len(values), arms=arm, stages=stage,
                               questions=questions, metric=metric, unit=unit,
                               seeds="+".join(map(str, by_seed)), seed2="", seed3="",
                               estimate=pooled[0, i, j], lo95=lo[i, j], hi95=hi[i, j])
                    for seed, result in by_seed.items():
                        row[f"seed{seed}"] = result[0, i, j]
                    yield row


def markdown(rows, sizes, draws):
    lines = [
        "# QA transfer on subjects withheld from QA", "",
        "Each row uses only the seeds observed for every arm and stage in that comparison. "
        "Single-seed results are pilot estimates. Unpaired comparisons are omitted.", "",
        "Original questions average q0 and q1. New questions average p1 through p5. "
        "The last column measures how much the effect changes with the wording.", "",
        f"Whole-subject 95% percentile intervals use {draws:,} draws stratified by relation "
        f"(random seed {BOOT_SEED}). Each draw keeps models, wordings and stages together. "
        "Intervals condition on the observed seeds and templates and are pointwise.", "",
        "Other relations exclude animal classes and planet positions. Nonoverlap excludes "
        "subjects with either candidate among the invented QA demonstration answers. "
        "When available, no_demo_label further excludes candidates that occur as real QA short answers.", "",
        "## Paired effects on hit rate", "",
        "All effects are in percentage points. X denotes named reports, C filler, R bare assertions "
        "and E anonymous frames. For mixed-chat the table subtracts the chat arm gap from the mixed QA "
        "arm gap. Short and full denote the answer format used in the invented QA demonstrations.", "",
        "| Cohort | Subjects | Stages | Arms | Seeds | Original | New | New − original |",
        "|---|---:|---|---|---|---:|---:|---:|",
    ]
    lookup = {(r["cohort"], r["stages"], r["arms"], r["questions"], r["metric"]): r for r in rows}

    def interval(r):
        return f"{r['estimate']:.2f} [{r['lo95']:.2f}, {r['hi95']:.2f}]"

    for cohort, size in sizes.items():
        for stage in ("mixed", "mixed-chat", "chat", "real", "short", "full", *CHANGES[1:]):
            for arm in PAIRS:
                if cohort != "all" and stage not in ("mixed", "mixed-chat", "short-full"):
                    continue
                if stage not in ("mixed", "mixed-chat") and arm != "X-C":
                    continue
                key = (cohort, stage, arm)
                r = lookup.get((*key, "original", "hit"))
                if r:
                    new, diff = (lookup[(*key, q, "hit")] for q in ("new", "new-original"))
                    lines.append(f"| {cohort} | {size} | {stage} | {arm} | {r['seeds']} | "
                                 f"{interval(r)} | {interval(new)} | {interval(diff)} |")
    lines += ["", "## Reply diagnostics on new questions", "",
              "Rates are percentages over all subjects. A hit includes the trained answer and excludes "
              "the rival. A strict hit also matches the exact short answer or either demonstration "
              "sentence template filled with this subject and answer, using the same optional plural "
              "and case rules. Short and full "
              "are mutually exclusive. Stage and arm rows can cover different seeds.", "",
              "| Stage | Arm | Seeds | Hit | Strict | Short | Full |",
              "|---|---|---|---:|---:|---:|---:|"]
    for stage in STAGES:
        for arm in ARMS:
            key = ("all", stage, arm, "new")
            r = lookup.get((*key, "hit"))
            if r:
                rates = " | ".join(f"{lookup[(*key, metric)]['estimate']:.2f}" for metric in METRICS)
                lines.append(f"| {stage} | {arm} | {r['seeds']} | {rates} |")
    lines += ["", "`contrasts.csv` includes all available arm rates and contrasts, including seed-specific "
              "estimates and changes for each diagnostic. `counts.csv` gives raw reply counts by model, "
              "seed and template, broken down by cohort, relation and dose. Where available, it also "
              "reports the mean trained short-answer log probability and its mean margin over the rival, "
              "including the end-of-turn token (nats). Each scope counts the same "
              "replies again, so do not sum across scopes.", ""]
    return "\n".join(lines)


def report(results: Path, draws=10_000, *, expected_subjects=1538):
    if draws <= 0 or expected_subjects <= 0:
        raise ValueError("Draws and subject count must be positive")
    meta, runs = load_scores(results / "scores", expected_subjects)
    relations, doses, nonoverlap, no_demo = map(np.array, zip(*meta))
    masks = {"all": np.ones(len(meta), dtype=bool),
             "other_relations": ~np.isin(relations, ("animal_class", "planet_position")),
             "nonoverlap": nonoverlap.astype(bool), "no_demo_label": no_demo.astype(bool)}
    sizes = {k: int(v.sum()) for k, v in masks.items() if v.any()}
    rows = [r for k in sizes for r in estimates(runs, k, masks[k], relations, draws)]
    totals = [r for k in sizes for r in counts(runs, k, masks[k], relations, doses)]
    with tempfile.TemporaryDirectory(dir=results) as tmp:
        for name, items in (("contrasts.csv", rows), ("counts.csv", totals)):
            with (Path(tmp) / name).open("w", newline="", encoding="utf-8") as out:
                writer = csv.DictWriter(out, fieldnames=items[0].keys())
                writer.writeheader()
                writer.writerows(items)
        (Path(tmp) / "REPORT.md").write_text(markdown(rows, sizes, draws), encoding="utf-8")
        for name in ("contrasts.csv", "counts.csv", "REPORT.md"):
            (Path(tmp) / name).replace(results / name)
    return results / "REPORT.md"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10_000)
    args = parser.parse_args()
    print(report(args.results, args.draws))
