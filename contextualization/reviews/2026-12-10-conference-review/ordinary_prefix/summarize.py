"""Rebuild the ordinary-prefix comparison from verified scores without model access."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np


SEEDS = (1, 2, 3)
NEUTRAL = {"neutral": ("neutral0", "neutral1"), "fresh": ("p1", "p2", "p3", "p4", "p5")}
CUES = {"cue_O": ("cue_O",), "cue_X": ("cue_X",)}
METRICS = ("value_logp", "rival_logp", "margin", "hit", "rival_hit")
BOOT_SEED, DRAWS = 20261216, 10_000


def observations(runs, arms, wordings, ids, meta):
    """Align the same subjects and prompts in every run before taking differences."""
    if set(runs) != {f"{arm}{seed}" for arm in arms for seed in SEEDS}:
        raise ValueError(f"Expected all three seeds of {arms}")
    variants = [v for group in wordings.values() for v in group]
    expected = {(fid, v) for fid in ids for v in variants}
    raw = {}
    for arm in arms:
        # Subject x seed x variant x metric
        data = np.empty((len(ids), len(SEEDS), len(variants), len(METRICS)))
        for s, seed in enumerate(SEEDS):
            run = f"{arm}{seed}"
            rows = runs[run]
            by_key = {(r["fact_id"], r["variant"]): r for r in rows}
            if len(rows) != len(expected) or by_key.keys() != expected:
                raise ValueError(f"{run}: incomplete or duplicate subject/variant pairs")
            for i, fid in enumerate(ids):
                for j, v in enumerate(variants):
                    row = by_key[fid, v]
                    if (row["relation"], row["dose"]) != meta[fid]:
                        raise ValueError(f"{run}: inconsistent subject metadata for {fid}")
                    a, b = row["value_logp"], row["rival_logp"]
                    hit, rival = row["hit"], row["rival_hit"]
                    if a > 0 or b > 0 or hit not in (0, 1) or rival not in (0, 1):
                        raise ValueError(f"{run}: invalid scores for {fid}")
                    data[i, s, j] = a, b, a - b, 100 * hit, 100 * rival
        if not np.isfinite(data).all():
            raise ValueError(f"{arm}: nonfinite scores")
        for name, group in wordings.items():
            raw[name, arm] = data[:, :, [variants.index(v) for v in group]].mean(axis=2)
    for name in wordings:
        for arm in arms[1:]:
            raw[name, f"{arm}-C"] = raw[name, arm] - raw[name, "C"]
            if arm != "O":
                raw[name, f"O-{arm}"] = raw[name, "O"] - raw[name, arm]
    return raw


def intervals(values, draws):
    """Use one subject resample across all contrasts, prompts and fixed seeds."""
    rng = np.random.default_rng(BOOT_SEED)
    n = len(values)
    sample = np.empty((draws, *values.shape[1:]))
    for start in range(0, draws, 200):
        indices = rng.integers(n, size=(min(200, draws - start), n))
        counts = np.stack([np.bincount(row, minlength=n) for row in indices])
        sample[start:start + len(indices)] = np.einsum("bn,n...->b...", counts, values) / n
    return np.percentile(sample, [2.5, 97.5], axis=0)


def estimates(keys, block):
    means = block.mean(axis=0)
    for i, (wording, contrast) in enumerate(keys):
        for j, metric in enumerate(METRICS):
            unit = "nats"
            if metric in ("hit", "rival_hit"):
                unit = "pp" if "-" in contrast else "pct"
            seeds = means[i, :, j]
            yield (wording, metric, contrast), dict(
                wording=wording, metric=metric, contrast=contrast, unit=unit, n=len(block),
                s1=seeds[0], s2=seeds[1], s3=seeds[2], mean=seeds.mean())


def analyze(neutral, cues, *, expected_n=1328, draws=DRAWS):
    if "C1" not in neutral:
        raise ValueError("Missing filler baseline C1")
    meta = {r["fact_id"]: (r["relation"], r["dose"]) for r in neutral["C1"]}
    ids = sorted(meta)
    if len(ids) != expected_n:
        raise ValueError(f"Expected {expected_n} subjects, found {len(ids)}")
    groups = observations(neutral, "CRXEO", NEUTRAL, ids, meta)
    groups.update(observations(cues, "CXO", CUES, ids, meta))
    groups["interaction", "O-X"] = groups["cue_O", "O-X"] - groups["cue_X", "O-X"]
    # Subject x (wording, contrast) x seed x metric
    values = np.stack(list(groups.values()), axis=1)
    lo, hi = intervals(values.mean(axis=2), draws)
    summary = dict(estimates(groups, values))
    for row, lower, upper in zip(summary.values(), lo.flat, hi.flat, strict=True):
        row.update(lower=lower, upper=upper)

    breakdown = []
    for axis, field in enumerate(("relation", "dose")):
        labels = np.array([meta[f][axis] for f in ids])
        for label in np.unique(labels):
            for _, row in estimates(groups, values[labels == label]):
                breakdown.append(dict(scope=field, level=label, **row))
    return summary, breakdown


def validation(output):
    rows = []
    for seed in SEEDS:
        receipt = json.loads((output / f"train_O{seed}.json").read_text())
        o, x = receipt["val_bpb"], receipt["x_val_bpb"]
        if receipt["seed"] != seed or not all(np.isfinite(v) and v > 0 for v in (o, x)):
            raise ValueError(f"Invalid validation receipt for seed {seed}")
        rows.append((o, x, o - x))
    return np.array(rows)


def report(summary, bpb):
    def estimate(wording, metric, contrast):
        r = summary[wording, metric, contrast]
        return f"{r['mean']:.3f} [{r['lower']:.3f}, {r['upper']:.3f}]"

    n = summary["neutral", "margin", "O-X"]["n"]
    lines = [
        "# Ordinary introductions and named reports after pretraining",
        "",
        f"Results on {n:,} invented subjects. O uses a generic introduction, X a named report, "
        "R a bare assertion, E an anonymous dated statement and C filler.",
        "",
        "## Unframed prompts",
        "",
        "The margin is the trained answer's log probability minus the rival's, in nats. "
        "A positive O − X means a greater relative preference for the trained answer in O.",
        "",
        f"**Primary result.** On the two original prompts, the mean O − X margin difference "
        f"was **{estimate('neutral', 'margin', 'O-X')}** nats. On five additional phrasings "
        f"it was **{estimate('fresh', 'margin', 'O-X')}** nats. Brackets give 95% intervals. "
        "Both comparisons exclude the earlier single rewrite.",
        "",
        "| Comparison | Contrast | Seed 1 | Seed 2 | Seed 3 | Mean [95% interval] |",
        "|---|---|---:|---:|---:|---:|",
    ]

    def margin_row(label, wording, contrast):
        r = summary[wording, "margin", contrast]
        lines.append(f"| {label} | {contrast} | {r['s1']:.3f} | {r['s2']:.3f} | {r['s3']:.3f} "
                     f"| {estimate(wording, 'margin', contrast)} |")

    for wording, label in (("neutral", "Original"), ("fresh", "Additional")):
        for contrast in ("O-X", "O-R", "O-E"):
            margin_row(label, wording, contrast)

    lines += [
        "",
        "Log probabilities cover the candidate answer alone. The final column gives the "
        "percentage of 48-token greedy completions beginning with the trained answer.",
        "",
        "| Prompts | Arm | Trained log p | Rival log p | Margin | Margin minus C | Trained (%) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for wording, label in (("neutral", "Original"), ("fresh", "Additional")):
        for arm in "CRXEO":
            numbers = [f"{summary[wording, metric, arm]['mean']:.3f}" for metric in METRICS[:3]]
            advantage = "—" if arm == "C" else estimate(wording, "margin", f"{arm}-C")
            cells = [label, arm, *numbers, advantage, estimate(wording, "hit", arm)]
            lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Sensitivity to the introduction",
        "",
        "We pair the same reworded, subject-first claim with its first X introduction "
        "and the corresponding O introduction, omitting the shared register. "
        "The interaction subtracts O − X on X introductions from O − X on O introductions. "
        "A positive interaction means the O − X difference is larger under O introductions.",
        "",
        "| Introduction | Arm or contrast | Seed 1 | Seed 2 | Seed 3 | Mean margin [95% interval] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for intro in ("O", "X"):
        for contrast in ("C", "X", "O", "O-X"):
            margin_row(intro, f"cue_{intro}", contrast)
    margin_row("Interaction (O minus X)", "interaction", "O-X")

    lines += [
        "",
        "## Validation bits per byte",
        "",
        "| Seed | O | X | O − X |",
        "|---|---:|---:|---:|",
    ]
    for label, (o, x, diff) in zip((*SEEDS, "Mean"), [*bpb, bpb.mean(axis=0)], strict=True):
        lines.append(f"| {label} | {o:.6f} | {x:.6f} | {diff:.6f} |")
    lines += [
        "",
        "## Scope",
        "",
        f"We average within subject across wordings and seeds, then across subjects. "
        f"Intervals use {DRAWS:,} paired whole-subject resamples (NumPy default_rng, seed "
        f"{BOOT_SEED}, sorted fact IDs) and the 2.5th and 97.5th percentiles. They condition "
        "on these checkpoints and templates. Validation scores are descriptive.",
        "",
        "O and X match introduction length and within-subject diversity. They still differ "
        "in wording, structure and meaning, so this comparison cannot isolate attribution. "
        "An interval spanning zero does not establish equivalence. The experiment covers "
        "base models and synthetic claims only.",
        "",
        "See [all seed estimates and intervals](summary.csv) and "
        "[descriptive results by relation and dose](breakdown.csv). "
        "Hit rates use percent and their differences use percentage points.",
    ]
    return "\n".join(lines) + "\n"


def write_results(output, summary, breakdown, bpb):
    with tempfile.TemporaryDirectory(dir=output) as temp:
        for name, rows in (("summary.csv", list(summary.values())), ("breakdown.csv", breakdown)):
            with (Path(temp) / name).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        (Path(temp) / "REPORT.md").write_text(report(summary, bpb))
        for name in ("summary.csv", "breakdown.csv", "REPORT.md"):
            (Path(temp) / name).replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    output = parser.parse_args().output
    from score import verified

    bpb = validation(output)
    summary, breakdown = analyze(*verified(output))
    write_results(output, summary, breakdown, bpb)
    print(f"Paired analysis saved to {output / 'REPORT.md'}")


if __name__ == "__main__":
    main()
