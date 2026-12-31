"""Paired effects of relation holdout and wrong-relation questions, on CPU."""
import csv
import gzip
import math
from pathlib import Path
import tempfile

import numpy as np

from design import FOLDS, NEGATIVE
from transfer_report import BOOT_SEED, flag, resample


DOMINANT = ("animal_class", "planet_position")
STAGES = ("chat", "mixed", "replay", "fold_a", "fold_b")
CHANGES = ("unseen-replay", "seen-unseen", "seen-replay", "mixed-chat")
METRICS = ("hit", "strict_hit", "short_hit", "margin")
ARMS = ("C", "X", "R", "E")
PAIRS = ("X-C", "R-C", "E-C")
SEEDS = (2, 3)
PROMPTS = tuple(f"p{i}" for i in range(1, 6))
CONTROLS = tuple(f"n{i}" for i in range(1, 6))


def load_scores(folder, expected_subjects):
    """Align the same fact IDs and variants across cells, independent of file order."""
    meta, runs = {}, {}
    allowed = {f"{a}{s}_{t}.csv.gz": (a, s, t) for a in ARMS for s in SEEDS for t in STAGES}
    for path in sorted(folder.glob("*.csv.gz")):
        if path.name not in allowed:
            raise ValueError(f"Unexpected score file {path}")
        model = allowed[path.name]
        rows = {}
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            for r in csv.DictReader(stream):
                fid, rel, variant = r["fact_id"], r["relation"], r["variant"]
                if (r["arm"], int(r["seed"]), r["stage"]) != model:
                    raise ValueError(f"Mislabeled model in {path}")
                info = (rel, int(r["dose"]))
                if not fid or info != meta.setdefault(fid, info) or (fid, variant) in rows:
                    raise ValueError(f"Duplicate or inconsistent subject/variant {fid} {variant} in {path}")
                hit, strict, short, full = (flag(r[k]) for k in ("hit", "strict_hit", "short_hit", "full_hit"))
                value, rival = float(r["logp_value"]), float(r["logp_rival"])
                if (r["classification"] not in ("value", "rival", "both", "neither")
                        or hit != (r["classification"] == "value") or short + full != strict or strict > hit
                        or not (math.isfinite(value) and math.isfinite(rival) and max(value, rival) <= 0)):
                    raise ValueError(f"Inconsistent generation or log probability for {fid} in {path}")
                rows[fid, variant] = (100 * hit, 100 * strict, 100 * short, value - rival)
        expected = {(fid, v) for fid, (rel, _) in meta.items()
                    for v in (PROMPTS + CONTROLS if rel in NEGATIVE else PROMPTS)}
        if len(meta) != expected_subjects or rows.keys() != expected:
            raise ValueError(f"Expected a complete prompt panel for {expected_subjects} subjects in {path}")
        # A missing control never contributes a zero. Only eligible cohorts use column 1.
        values = np.full((len(meta), 2, len(METRICS)), np.nan)
        for i, fid in enumerate(sorted(meta)):
            values[i, 0] = np.mean([rows[fid, v] for v in PROMPTS], axis=0)
            if meta[fid][0] in NEGATIVE:
                values[i, 1] = np.mean([rows[fid, v] for v in CONTROLS], axis=0)
        runs[model] = values
    if not runs:
        raise ValueError(f"No scores in {folder}")
    relations = np.array([meta[fid][0] for fid in sorted(meta)])
    a = np.isin(relations, FOLDS["fold_a"])
    b = np.isin(relations, FOLDS["fold_b"])
    if not np.all(a ^ b):
        raise ValueError("Each test relation must belong to exactly one fold")
    for arm, seed in sorted({k[:2] for k in runs}):
        if all((arm, seed, t) in runs for t in ("fold_a", "fold_b")):
            left, right = (runs[arm, seed, t] for t in ("fold_a", "fold_b"))
            runs[arm, seed, "seen"] = np.where(a[:, None, None], left, right)
            runs[arm, seed, "unseen"] = np.where(a[:, None, None], right, left)
    return relations, runs


def estimates(runs, cohort, mask, relations, draws):
    """Average wordings within subject, keeping all comparisons paired on each draw."""
    levels = relations[mask]
    paired = set(levels) <= NEGATIVE.keys()
    values = np.stack([r[mask, :2 if paired else 1] for r in runs.values()], axis=1)
    samples = resample(values, levels, draws)
    cells = {key: samples[:, i] for i, key in enumerate(runs)}
    for stages in (*STAGES, "seen", "unseen", *CHANGES):
        terms = stages.split("-")
        for arms in (*ARMS, *PAIRS):
            group = arms.split("-")
            by_seed = {}
            for seed in SEEDS:
                if not all((a, seed, t) in cells for a in group for t in terms):
                    continue
                effects = [cells[group[0], seed, t] for t in terms]
                if len(group) == 2:
                    effects = [e - cells[group[1], seed, t] for e, t in zip(effects, terms)]
                data = effects[0] if len(terms) == 1 else effects[0] - effects[1]
                if paired:
                    data = np.stack((data[:, 0], data[:, 1], data[:, 0] - data[:, 1]), axis=1)
                by_seed[seed] = data
            if not by_seed:
                continue
            pooled = np.mean(list(by_seed.values()), axis=0)
            lo, hi = np.percentile(pooled[1:], [2.5, 97.5], axis=0)
            for i, questions in enumerate(("target", "wrong", "target-wrong")[:pooled.shape[1]]):
                unit = "pct" if len(group) == len(terms) == 1 and i < 2 else "pp"
                for j, metric in enumerate(METRICS):
                    row = dict(cohort=cohort, subjects=len(levels), arms=arms, stages=stages,
                               questions=questions, metric=metric, unit="nats" if metric == "margin" else unit,
                               seeds="+".join(map(str, by_seed)), seed2="", seed3="",
                               estimate=pooled[0, i, j], lo95=lo[i, j], hi95=hi[i, j])
                    for seed, result in by_seed.items():
                        row[f"seed{seed}"] = result[0, i, j]
                    yield row


def markdown(rows, runs, draws):
    lines = ["# Relation holdout and question specificity", "",
             "## Coverage", "", "| Model | Scored stages |", "|---|---|"]
    for arm, seed in sorted({k[:2] for k in runs}):
        stages = ", ".join(t for t in STAGES if (arm, seed, t) in runs)
        lines.append(f"| {arm}{seed} | {stages} |")
    lines += ["", "C denotes filler, X named reports, R bare assertions and E anonymous reports. "
              "Each contrast uses only seeds with all required arms and stages. Single-seed estimates are pilots. "
              "Seen and unseen require both folds for each model and select the fold with or without "
              "the subject’s relation in its invented QA demonstrations. The holdout applies only to those "
              "demonstrations. Each subject keeps the same five target questions across fits.", ""]
    for stage, relations in FOLDS.items():
        lines.append(f"- {stage} includes {', '.join(relations)}.")
    lines += ["", "## Changes in the arm gap", "",
              "The primary comparison subtracts the replay-only arm gap from the unseen-relation gap. "
              "That comparison adds QA examples to shared replay and can change the number of updates. "
              "Seen−unseen compares complementary training sets on the same subjects. Each fold starts "
              "with the same number of demonstrations. Packed token counts can differ. "
              "The mixed−chat comparison uses the original mixed recipe. "
              "Animal and planet results are pooled separately from the other six relations.", "",
              "Hit, strict and short effects are percentage points. Hit counts the trained answer without "
              "the rival. Strict requires the short answer or a filled original sentence template. "
              "Short counts the short answer alone. Both follow the original case and optional plural rules. "
              "Margin is the trained minus rival short-answer "
              "log probability in nats, including the end-of-turn token.", "",
              f"Pointwise 95% percentile intervals use {draws:,} paired whole-subject draws stratified by "
              f"relation (random seed {BOOT_SEED}). Intervals condition on these seeds, folds and wordings. "
              "Subjects receive equal weight. The seed columns give separate hit effects.", ""]
    lookup = {(r["cohort"], r["stages"], r["arms"], r["questions"], r["metric"]): r for r in rows}

    def table(keys):
        body = []
        for key in keys:
            hit = lookup.get((*key, "hit"))
            if not hit:
                continue
            seeds = [f"{hit[k]:.2f}" if hit[k] != "" else "—" for k in ("seed2", "seed3")]
            estimates = []
            for metric in METRICS:
                r = lookup[(*key, metric)]
                estimates.append(f"{r['estimate']:.2f} [{r['lo95']:.2f}, {r['hi95']:.2f}]")
            body.append("| " + " | ".join((*key[:3], str(hit["subjects"]), *seeds, *estimates)) + " |")
        if not body:
            return ["No complete paired comparison yet.", ""]
        return ["| Cohort | Stages | Arms | Subjects | Seed 2 | Seed 3 | Hit | Strict | Short | Margin |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|", *body, ""]

    lines += table((cohort, stage, pair, "target")
                   for pair in PAIRS for cohort in ("all", "animal_planet", "other_six")
                   if cohort == "all" or pair == "X-C"
                   for stage in ("unseen-replay", "seen-unseen", "mixed-chat",
                                 "seen", "unseen", "replay", "mixed", "chat"))
    lines += ["## Same-subject controls", "",
              "These rows subtract the arm gap on five wrong-relation questions from the gap on five "
              "target questions for the same subjects. On controls a hit measures reuse of the trained "
              "answer, irrespective of correctness. Strict still accepts the original sentence template. "
              "Differences in prompt difficulty can also change this contrast.", ""]
    lines += table((rel, stage, "X-C", "target-wrong") for rel in NEGATIVE
                   for stage in ("mixed", "chat", "seen", "unseen", "replay"))
    lines += ["See `contrasts.csv` for all available levels, arm gaps and changes, including every individual "
              "relation, raw fold, control and matched seed. Rate levels are percentages. "
              "The cohorts overlap, so their counts cannot be added.", ""]
    return "\n".join(lines)


def report(out: Path, draws: int, *, expected_subjects=1538) -> Path:
    if draws <= 0 or expected_subjects <= 0:
        raise ValueError("Draws and subject count must be positive")
    relations, runs = load_scores(out / "scores", expected_subjects)
    dominant = np.isin(relations, DOMINANT)
    masks = {"all": np.ones(len(relations), dtype=bool), "animal_planet": dominant, "other_six": ~dominant}
    masks.update({rel: relations == rel for rel in np.unique(relations)})
    rows = [r for label, mask in masks.items() if mask.any()
            for r in estimates(runs, label, mask, relations, draws)]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp)
        with (path / "contrasts.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        (path / "REPORT.md").write_text(markdown(rows, runs, draws), encoding="utf-8")
        for name in ("contrasts.csv", "REPORT.md"):
            (path / name).replace(out / name)
    return out / "REPORT.md"
