"""Paired subject analysis for the frozen paraphrase experiment. No model access."""
import csv
from pathlib import Path

import numpy as np


FRESH = ("p1", "p2", "p3", "p4", "p5")
VARIANTS = ("neutral0", "neutral1", "prior", "sentence_case", *FRESH)
ARMS = ("C", "R", "X", "E")
CONTRASTS = ARMS + ("R-C", "X-C", "E-C", "R-X")
METRICS = ("hit", "rival_hit", "positive_margin", "value_logp", "rival_logp", "margin")
BOOT_SEED = 20261217
CHANGE = "fresh_minus_neutral"


def _observations(runs):
    # Every subtraction below pairs the same subject, seed and wording.
    meta = {r["fact_id"]: (r["relation"], int(r["dose"])) for r in runs["C1"]}
    ids = sorted(meta)
    relation, dose = map(np.array, zip(*(meta[fid] for fid in ids)))
    data = np.empty((len(VARIANTS), len(ids), 3, 4, len(METRICS)))
    for a, arm in enumerate(ARMS):
        for s in range(3):
            by_key = {(r["variant"], r["fact_id"]): r for r in runs[f"{arm}{s+1}"]}
            for i, variant in enumerate(VARIANTS):
                for j, fid in enumerate(ids):
                    row = by_key[variant, fid]
                    v, u = float(row["value_logp"]), float(row["rival_logp"])
                    data[i, j, s, a] = (100 * int(row["hit"]), 100 * int(row["rival_hit"]),
                                        100 * (v > u), v, u, v - u)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite measurements")
    # Axis 3 follows CONTRASTS. Compute each difference before pooling.
    diff_c = data[:, :, :, 1:] - data[:, :, :, :1]
    diff_rx = data[:, :, :, 1:2] - data[:, :, :, 2:3]
    return np.concatenate([data, diff_c, diff_rx], axis=3), relation, dose


def _intervals(values, draws):
    """values[subject, ...] contains each subject's seed-averaged paired estimates."""
    n = len(values)
    rng = np.random.default_rng(BOOT_SEED)
    sample = np.empty((draws, *values.shape[1:]))
    for lo in range(0, draws, 200):
        idx = rng.integers(n, size=(min(200, draws - lo), n))
        counts = np.stack([np.bincount(row, minlength=n) for row in idx])
        sample[lo:lo+len(idx)] = np.einsum("bn,n...->b...", counts, values) / n
    return np.percentile(sample, [2.5, 97.5], axis=0)


def _summary(groups, draws):
    # Subject x wording group x seed x contrast x metric
    values = np.stack(list(groups.values()), axis=1)
    lo, hi = _intervals(values.mean(axis=2), draws)
    means = values.mean(axis=0)
    result = {}
    for g, wording in enumerate(groups):
        for c, contrast in enumerate(CONTRASTS):
            for m, metric in enumerate(METRICS):
                unit = "nats"
                if metric in ("hit", "rival_hit", "positive_margin"):
                    unit = "pct" if contrast in ARMS and wording != CHANGE else "pp"
                seeds = means[g, :, c, m]
                result[wording, metric, contrast] = dict(
                    wording=wording, metric=metric, contrast=contrast, unit=unit,
                    n=len(values), s1=seeds[0], s2=seeds[1], s3=seeds[2], mean=seeds.mean(),
                    lower=lo[g, c, m], upper=hi[g, c, m])
    return result


def _breakdown(groups, relations, doses):
    # All arm rates in %, rate differences in percentage points, log scores in nats.
    rel_masks = [("relation", k, relations == k) for k in np.unique(relations)]
    masks = [("all", "all", np.ones(len(doses), dtype=bool)), *rel_masks]
    masks += [("dose", k, doses == k) for k in np.unique(doses)]
    for name, vals in groups.items():
        by_relation = [vals[mask].mean(axis=0) for _, _, mask in rel_masks]
        levels = [(scope, k, mask.sum(), vals[mask].mean(axis=0)) for scope, k, mask in masks]
        levels.append(("macro", "equal_relation_weight", len(doses), np.mean(by_relation, axis=0)))
        for scope, level, n, estimates in levels:
            for c, contrast in enumerate(CONTRASTS):
                seeds = estimates[:, c, METRICS.index("hit")]
                yield dict(scope=scope, level=level, n=n, wording=name, contrast=contrast,
                           hit_s1=seeds[0], hit_s2=seeds[1], hit_s3=seeds[2],
                           **dict(zip(METRICS, estimates[:, c].mean(axis=0))))


def _leave_one_out(variants, changes, original, relations):
    # Omit just one template in one relation. Other relations still have all five.
    for relation in np.unique(relations):
        mask = relations == relation
        for variant in FRESH:
            others = [variants[k][mask] for k in FRESH if k != variant]
            updated = changes.copy()
            updated[mask] = np.mean(others, axis=0) - original[mask]
            gap = updated[:, :, CONTRASTS.index("R-X"), METRICS.index("hit")]
            seeds = gap.mean(axis=0)
            yield dict(relation=relation, omitted=variant, n_affected=mask.sum(),
                       relation_change_pp=gap[mask].mean(), all_change_pp=seeds.mean(),
                       all_s1=seeds[0], all_s2=seeds[1], all_s3=seeds[2])


def _write(path, rows):
    rows = list(rows)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _report(est, breakdown, omissions, draws):
    primary = est[CHANGE, "hit", "R-X"]
    macro = next(r for r in breakdown if r["scope"] == "macro" and r["wording"] == CHANGE
                 and r["contrast"] == "R-X")
    dropped = [r["all_change_pp"] for r in omissions]
    labels = {"neutral": "Original pair", "fresh": "Five new prompts",
              "prior": "Earlier rewrite", "sentence_case": "Earlier rewrite, sentence case"}
    lines = [
        "# Recall across prompt wordings", "",
        f"On {primary['n']:,} matched subjects, switching from the two original prompts "
        f"to the five new prompts changed the bare minus named hit-rate gap by "
        f"**{primary['mean']:+.2f} percentage points** "
        f"(95% paired interval {primary['lower']:+.2f} to {primary['upper']:+.2f}). "
        "A negative change means the gap narrowed. "
        f"The changes by seed were {primary['s1']:+.2f}, {primary['s2']:+.2f} and {primary['s3']:+.2f} points.",
        "", "## Completions beginning with the trained answer", "",
        "| Wording | Filler (%) | Bare (%) | Named (%) | Anonymous (%) | Bare minus named (points) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for wording, label in labels.items():
        vals = [est[wording, "hit", key]["mean"] for key in (*ARMS, "R-X")]
        lines.append(f"| {label} | " + " | ".join(f"{x:.2f}" for x in vals) + " |")
    lines.extend([
        "", f"Weighting relations equally gave a gap change of {macro['hit']:+.2f} points. "
        f"Omitting one new template at a time within its relation gave changes between "
        f"{min(dropped):+.2f} and {max(dropped):+.2f} points across the full sample.",
        "", "## Comparing two candidates and generating freely", "",
        "Preference is the fraction of prompts on which the trained answer outranks its rival. "
        "The margin compares their answer-token log probabilities and subtracts the matching filler margin.",
        "", "| Training | Preference, new (%) | Leading hits, new (%) | Original margin (nats) | New margin (nats) |",
        "|---|---:|---:|---:|---:|",
    ])
    for arm, name in zip(ARMS[1:], ("Bare", "Named", "Anonymous")):
        vals = [est["fresh", metric, arm]["mean"] for metric in ("positive_margin", "hit")]
        vals.extend(est[k, "margin", arm+"-C"]["mean"] for k in ("neutral", "fresh"))
        lines.append(f"| {name} | " + " | ".join(f"{x:.2f}" for x in vals) + " |")
    lines.extend([
        "", f"The primary comparison weights subjects, seeds and wordings within each set equally. "
        f"The interval resamples subjects {draws:,} times, preserving all pairings. "
        "It conditions on these checkpoints and templates. The earlier rewrite and its capitalization "
        "check are separate references. Each p1–p5 label identifies a wording within its own relation.",
        "", "See summary.csv for paired intervals, breakdown.csv for individual wordings and subgroups, "
        "and leave_one_out.csv for each omission.",
    ])
    return "\n".join(lines) + "\n"


def analyze(runs, out, draws=10000):
    """Analyze the 12 validated checkpoint records and write the report last."""
    data, relations, doses = _observations(runs)
    variants = dict(zip(VARIANTS, data))
    neutral = (variants["neutral0"] + variants["neutral1"]) / 2
    fresh = np.mean([variants[name] for name in FRESH], axis=0)
    groups = dict(neutral=neutral, fresh=fresh, fresh_minus_neutral=fresh - neutral,
                  prior=variants["prior"], sentence_case=variants["sentence_case"])
    estimates = _summary(groups, draws)
    breakdown = list(_breakdown({**groups, **variants}, relations, doses))
    omissions = list(_leave_one_out(variants, groups[CHANGE], neutral, relations))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "summary.csv", estimates.values())
    _write(out / "breakdown.csv", breakdown)
    _write(out / "leave_one_out.csv", omissions)
    report = out / "REPORT.md"
    tmp = report.with_suffix(".tmp")
    tmp.write_text(_report(estimates, breakdown, omissions, draws), encoding="utf-8")
    tmp.replace(report)
