"""Reproduce the matched O versus X post-training comparison from verified scores."""
import argparse
import csv
from pathlib import Path
import tempfile

import numpy as np


SEEDS = (1, 2, 3)
STAGES = ("base", "chat", "real", "mixed")
NAMES = ("Base", "Chat", "Real-fact QA", "Mixed QA")
CHANGES = ("chat-base", "real-chat", "mixed-chat")
ARMS = ("O", "X", "O-X")
GENERATIONS = ("value", "rival", "both", "neither")
LOG_PAIRS = ("raw", "raw_answer", "chat")
MAIN = tuple(f"{name}_{key}" for name in LOG_PAIRS for key in ("value", "rival", "margin"))
MAIN += tuple(f"gen_{kind}" for kind in GENERATIONS)
CUES = tuple(f"cue_{arm}_{key}" for arm in ("O", "X", "diff") for key in ("margin", "hit"))
DRAWS, BOOT_SEED = 10_000, 20261222


def pair(row, key):
    value, rival = row[f"{key}_value"], row[f"{key}_rival"]
    if value > 0 or rival > 0:
        raise ValueError(f"Positive log probability for {key}")
    return value, rival, value - rival


def measures(rows, cues):
    if cues:
        values = []
        for r in rows:  # O cue, then X cue, on exactly the same claim rewrite.
            if (r["value_logp"] > 0 or r["rival_logp"] > 0 or r["hit"] not in (0, 1)
                    or r["rival_hit"] not in (0, 1)):
                raise ValueError("Invalid introduction score")
            values.extend((r["value_logp"] - r["rival_logp"], 100 * r["hit"]))
        return (*values, values[0] - values[2], values[1] - values[3])
    both = []
    for r in rows:
        if r["generation"] not in GENERATIONS:
            raise ValueError("Invalid generation class")
        scores = [v for k in LOG_PAIRS for v in pair(r, k)]
        both.append(scores + [100 * (r["generation"] == k) for k in GENERATIONS])
    return [(v + w) / 2 for v, w in zip(*both, strict=True)]


def aligned(runs, cues, n):
    """Match by subject ID and wording, independent of file or row order."""
    expected = {(a, s, t) for a in ARMS[:2] for s in SEEDS for t in STAGES}
    if set(runs) != expected:
        raise ValueError("Need both arms at four stages and all three seeds")
    field, wordings, flag = (("variant", ("cue_O", "cue_X"), "qa_unseen") if cues
                             else ("widx", (0, 1), "unseen_answers"))
    meta = {}
    metrics = CUES if cues else MAIN
    # Subjects x seeds x arms x stages x measures.
    data = np.empty((n, 3, 2, 4, len(metrics)))
    for a, arm in enumerate(ARMS[:2]):
        for s, seed in enumerate(SEEDS):
            for t, stage in enumerate(STAGES):
                key = arm, seed, stage
                rows = runs[key]
                by_id = {(r["fact_id"], r[field]): r for r in rows}
                if not meta:
                    meta = {r["fact_id"]: (r["relation"], r["dose"], r[flag]) for r in rows}
                    if len(meta) != n:
                        raise ValueError(f"Expected {n} subjects, found {len(meta)}")
                    ids = sorted(meta)
                    pairs = {(fid, w) for fid in ids for w in wordings}
                if len(rows) != n * 2 or by_id.keys() != pairs:
                    raise ValueError(f"{key} has missing or duplicate subject/wording pairs")
                for i, fid in enumerate(ids):
                    items = [by_id[fid, w] for w in wordings]
                    if any(type(r[flag]) is not bool or
                           (r["relation"], r["dose"], r[flag]) != meta[fid] for r in items):
                        raise ValueError(f"{key} has inconsistent metadata for {fid}")
                    data[i, s, a, t] = measures(items, cues)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite score")
    # Both QA branches start from chat. Keep seed and subject axes until inference.
    data = np.concatenate((data, data[:, :, :1] - data[:, :, 1:]), axis=2)
    data = np.concatenate((data, data[:, :, :, 1:] - data[:, :, :, [0, 1, 1]]), axis=3)
    return {fid: meta[fid] for fid in ids}, data


def intervals(data, draws):
    """Share each bootstrap draw across arms, formats, stages, metrics and seeds."""
    rng = np.random.default_rng(BOOT_SEED)
    values = np.stack((data.mean(axis=1), data[:, 1:].mean(axis=1)), axis=-1)
    n = len(values)
    sample = np.empty((draws, *values.shape[1:]))
    for start in range(0, draws, 200):
        indices = rng.integers(n, size=(min(200, draws - start), n))
        counts = np.stack([np.bincount(row, minlength=n) for row in indices]).astype(float)
        sample[start:start + len(indices)] = np.einsum("bn,n...->b...", counts, values) / n
    return np.percentile(sample, (2.5, 97.5), axis=0)


def estimates(cohort, data, metrics, draws=None):
    if not len(data):
        raise ValueError(f"Empty {cohort} cohort")
    means = data.mean(axis=0)
    if draws is not None:
        lower, upper = intervals(data, draws)
    for a, arm in enumerate(ARMS):
        for t, stage in enumerate(STAGES + CHANGES):
            for m, metric in enumerate(metrics):
                unit = "nats"
                if metric.startswith("gen_") or metric.endswith("_hit"):
                    unit = "pp" if arm == "O-X" or stage in CHANGES or metric == "cue_diff_hit" else "pct"
                seeds = means[:, a, t, m]
                row = dict(cohort=cohort, stage=stage, metric=metric, contrast=arm, unit=unit,
                           n_subjects=len(data), s1=seeds[0], s2=seeds[1], s3=seeds[2],
                           mean=seeds.mean(), mean_23=seeds[1:].mean())
                if draws is not None:
                    lo, hi = lower[a, t, m], upper[a, t, m]
                    row.update(lower=lo[0], upper=hi[0], lower_23=lo[1], upper_23=hi[1])
                yield (cohort, stage, metric, arm), row


def analyze(runs, cues, *, sizes=(1538, 1114, 1328, 1181), draws=DRAWS):
    main_meta, main = aligned(runs, False, sizes[0])
    cue_meta, cue = aligned(cues, True, sizes[2])
    for fid, (rel, dose, held_out) in cue_meta.items():
        if held_out != (fid in main_meta) or (held_out and main_meta[fid][:2] != (rel, dose)):
            raise ValueError(f"Disagreement on cue cohort for {fid}")
    unseen = np.array([v[2] for v in main_meta.values()])
    held = np.array([v[2] for v in cue_meta.values()])
    if (unseen.sum(), held.sum()) != (sizes[1], sizes[3]):
        raise ValueError("Unexpected sizes for the sensitivity checks")
    summary, breakdown = {}, []
    for cohort, data, metrics, meta in (
            ("main", main, MAIN, main_meta), ("unseen_answers", main[unseen], MAIN, None),
            ("cues", cue, CUES, cue_meta), ("cues_held_out", cue[held], CUES, None)):
        summary.update(estimates(cohort, data, metrics, draws))
        if meta is not None:
            for axis, field in enumerate(("relation", "dose")):
                labels = np.array([v[axis] for v in meta.values()])
                for label in np.unique(labels):
                    for _, row in estimates(cohort, data[labels == label], metrics):
                        breakdown.append(dict(scope=field, level=label, **row))
    return summary, breakdown


def report(summary):
    def result(stage, metric, arm="O-X", cohort="main"):
        return summary[cohort, stage, metric, arm]

    def ci(r, suffix=""):
        return (f"{r['mean' + suffix]:.3f} "
                f"[{r['lower' + suffix]:.3f}, {r['upper' + suffix]:.3f}]")

    primary = result("mixed", "raw_margin")
    n = primary["n_subjects"]
    unseen = result("mixed", "raw_margin", cohort="unseen_answers")
    cues = result("mixed", "cue_diff_margin", cohort="cues")
    held = result("mixed", "cue_diff_margin", cohort="cues_held_out")
    lines = [
        "# Do generic introductions and named reports differ after tuning?",
        "",
        f"On {n:,} invented subjects excluded from QA demonstrations, the **primary comparison** "
        f"after mixed QA was **{ci(primary)}**. This subtracts the named-report model's margin "
        "(X) from the generic-introduction model's margin (O) on identical unframed sentence "
        "completions. Brackets give 95% paired subject intervals.",
        "",
        "The margin is the natural log probability of the trained continuation minus that of "
        "its rival. A positive O − X means stronger relative preference in O. Both arms "
        "started chat tuning with fresh optimizers. The original paper's chat runs reused "
        "pretraining optimizer state. Both QA branches here start independently from chat.",
        "",
        "## Holding the unframed prompt fixed",
        "",
        "These scores include the sentence ending. The last three rows measure changes from "
        "the stated starting checkpoint within each subject and seed.",
        "",
        "| Stage | O | X | O − X, seed 1 | Seed 2 | Seed 3 | Mean O − X [95% interval] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for stage, label in zip(STAGES + CHANGES, NAMES + ("Chat − base", "Real-fact QA − chat", "Mixed QA − chat")):
        o, x, diff = [result(stage, "raw_margin", a) for a in ARMS]
        lines.append(f"| {label} | {o['mean']:.3f} | {x['mean']:.3f} | {diff['s1']:.3f} | "
                     f"{diff['s2']:.3f} | {diff['s3']:.3f} | {ci(diff)} |")
    lines += [
        "",
        f"After mixed QA the O − X difference was {ci(primary, '_23')} using seeds 2–3 "
        f"and {ci(result('mixed', 'raw_answer_margin'))} scoring only answer tokens across all seeds. "
        f"For the {unseen['n_subjects']:,} subjects whose two candidates were absent from the invented "
        f"demonstrations' trained values, the full continuation difference was {ci(unseen)}.",
        "",
        "## Plain questions",
        "",
        "The margin scores each short answer through the end of the turn. A greedy response "
        "counts as a hit if it contains the trained answer and excludes its rival. Hit differences "
        "are percentage points. The last column excludes seed 1, which informed recipe selection "
        "in the earlier study. Prompts in chat format at the base stage are diagnostic only.",
        "",
        "| Stage | Margin O − X | O hits (%) | X hits (%) | Hit difference | Hit difference, seeds 2–3 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for stage, label in zip(STAGES, NAMES):
        o, x, diff = [result(stage, "gen_value", a) for a in ARMS]
        lines.append(f"| {label} | {ci(result(stage, 'chat_margin'))} | {o['mean']:.2f} | "
                     f"{x['mean']:.2f} | {ci(diff)} | {ci(diff, '_23')} |")
    lines += [
        "",
        "## Reinstating and switching introductions",
        "",
        f"The separate cue test uses the same rewritten claim with two different introductions "
        f"on {cues['n_subjects']:,} subjects from the earlier base study. Some appear in mixed QA. "
        f"The second panel limits the comparison to the {held['n_subjects']:,} subjects outside "
        "those demonstrations. Hits here are completions **beginning** with the trained answer. "
        "The interaction is the O − X margin on O introductions minus O − X on X introductions. "
        "Positive values indicate a larger O − X difference under the generic introduction.",
        "",
        "| Cohort | Stage | O under O (%) | O under X (%) | X under O (%) | X under X (%) | Margin interaction |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for cohort, group in (("cues", "All"), ("cues_held_out", "Held out")):
        for stage, label in zip(STAGES, NAMES):
            cells = [f"{result(stage, f'cue_{prompt}_hit', arm, cohort)['mean']:.2f}"
                     for arm in ARMS[:2] for prompt in ARMS[:2]]
            lines.append(f"| {group} | {label} | {' | '.join(cells)} | "
                         f"{ci(result(stage, 'cue_diff_margin', cohort=cohort))} |")
    lines += [
        "",
        "## Interpretation",
        "",
        "Each subject has equal weight. We average both wordings and all three seeds for "
        "the primary comparison. The cue test keeps its two introductions separate. "
        f"Intervals use {DRAWS:,} whole-subject resamples within each cohort (NumPy default_rng "
        f"seed {BOOT_SEED}, sorted subject IDs), retaining pairings across arms, stages, "
        "wordings and seeds. They describe these checkpoints and prompts. They do not measure "
        "variation over new training runs. An interval spanning zero cannot establish equivalence.",
        "",
        "The two introductions differ in language and structure. These comparisons cannot isolate "
        "source attribution, determine the effect relative to a filler baseline or establish a "
        "safety benefit on real claims.",
        "",
        "See [full estimates](summary.csv) for the separate trained and rival log probabilities, "
        "generation categories and seeds 2–3 checks. [Relation and dose breakdowns](breakdown.csv) "
        "are descriptive. In the CSVs, cue_diff is O introduction minus X introduction, gen_value "
        "counts trained-only hits, pct means percent and pp means percentage points.",
    ]
    return "\n".join(lines) + "\n"


def write_results(output, summary, breakdown):
    with tempfile.TemporaryDirectory(dir=output) as temp:
        for name, rows in (("summary.csv", list(summary.values())), ("breakdown.csv", breakdown)):
            with (Path(temp) / name).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        (Path(temp) / "REPORT.md").write_text(report(summary))
        for name in ("summary.csv", "breakdown.csv", "REPORT.md"):
            (Path(temp) / name).replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    output = parser.parse_args().output
    from post_score import verified, verified_cues
    from post_train import verify_training

    verify_training(output)
    summary, breakdown = analyze(verified(output), verified_cues(output))
    write_results(output, summary, breakdown)
    print(f"Verified the paired post-training analysis. See {output / 'REPORT.md'}")


if __name__ == "__main__":
    main()
