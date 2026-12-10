"""Supplementary verification and tidy tables for the 2026-12-10 pod run.

Usage: python supplement.py RESULTS_DIR TOKENIZER_DIR

Reads the launcher's per-item outputs (frames/{C,X}{1,2,3}.csv and
neutral/{C,R,X,E}{1,2,3}/neutral.jsonl) and writes RESULTS_DIR/summaries/supplement/.
Nothing here rescored a model. Every table is derived from the per-item files.

Tables
  coverage.csv                     expected and actual unique rows for every run and study
  neutral-endpoint-shifts.csv      paired subject bootstrap of arm minus C for every generation endpoint
  neutral-arm-rates.csv            arm-level rates with subject-bootstrap intervals
  neutral-certificates.csv         q > 1/2 certificates against the raw greedy token prefix
  neutral-recheck.json             independent recomputation of the stored flags from raw IDs and text
  neutral-rival-overlap.csv        rival-leading completions by whether the rival is another subject's trained value
  neutral-rank-distribution.csv    rank quantiles and top-k counts, with ties and undefined positions
  neutral-stop-lengths.csv         stop reasons and generated lengths
  frames-by-relation.csv           descriptive X-C cell means by relation (10 subjects or fewer each)
  frames-by-dose.csv               descriptive X-C cell means by assigned exposure count
  neutral-leading-target-shifts.png  readable rendering of the launcher's primary contrasts
  frames-neutral-reference.csv     framed X-C shifts beside the neutral-cloze X-C shift on the same subjects
  neutral-by-wording.csv           leading-target hits by cloze wording and by overlap with a trained claim frame

Bootstrap: 10,000 draws of whole subjects, numpy default_rng(20261210), one set of draws per
cohort shared by every arm, seed, wording, endpoint and contrast. Percentile 95% intervals
are conditional on the three trained seeds.
"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ("C", "R", "X", "E")
SEEDS = (1, 2, 3)
NAME_RELATIONS = {"capital_of", "landmark_city", "moon_of"}
ANYWHERE = ("value", "rival", "both", "neither")
ENDPOINTS = ("leading_value", "leading_competing", "exact_answer_tokens_value", "exact_answer_tokens_competing",
             "exact_full_value", "exact_full_competing", *(f"anywhere_{k}" for k in ANYWHERE))
BOOT_SEED, N_BOOT = 20261210, 10000
LOG2 = math.log(2)
FRAME_CELLS = {"lexical": ("original", "name_only", "year_only", "both"),
               "transfer": ("old_old", "new_old", "old_new", "new_new")}
FRAME_EXPECTED = {"lexical": 320, "transfer": 312}


def boundary_pattern(name):
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(name) + r"s?(?![A-Za-z0-9])")


def weights(n, rng):
    draws = rng.integers(0, n, size=(N_BOOT, n))
    counts = np.zeros((N_BOOT, n))
    np.add.at(counts, (np.arange(N_BOOT)[:, None], draws), 1)
    return counts / n


def load_neutral(root, tok):
    """Return compact rows plus an independent recheck of every stored flag."""
    rows, recheck, present = [], {}, []
    for arm in ARMS:
        for seed in SEEDS:
            path = root / "neutral" / f"{arm}{seed}" / "neutral.jsonl"
            if not path.exists():
                continue
            present.append((arm, seed))
            bad = dict.fromkeys(("decode", "leading", "anywhere", "exact_full", "exact_answer", "rank_index",
                                 "argmax_vs_rank", "certificate_flag", "stop", "prefix_tokens"), 0)
            for line in path.open():
                r = json.loads(line)
                gen, text = r["generated_ids"], r["generated_text"]
                sensitive = r["relation"] == "element_symbol"
                bad["decode"] += tok.decode(gen) != text
                bad["prefix_tokens"] += r["prompt_ids"] != [tok.get_bos_token_id()] + tok.encode(r["context"])
                bad["stop"] += (r["stop_reason"] == "length_cap") != (len(gen) == 48) or len(gen) > 48
                lead = text.lstrip() if sensitive else text.lstrip().lower()
                whole = text if sensitive else text.lower()
                hits = {}
                for side, label in (("value", "value"), ("competing", "rival")):
                    name = r[label] if sensitive else r[label].lower()
                    pat = boundary_pattern(name)
                    hits[label] = bool(pat.search(whole))
                    ids, n = r[side + "_ids"], r[side + "_answer_end"]
                    bad["leading"] += bool(pat.match(lead)) != r["leading_" + side]
                    bad["exact_full"] += (gen[:len(ids)] == ids) != r["exact_full_" + side]
                    bad["exact_answer"] += (gen[:n] == ids[:n]) != r["exact_answer_tokens_" + side]
                    bad["rank_index"] += (r["first_rank_" + side] != r[side + "_ranks"][r[side + "_answer_start"]]
                                          or r["first_prediction_rank_" + side] != r[side + "_ranks"][0])
                    # Untied: the candidate is the argmax exactly when it has rank 1. Tied: an argmax hit still needs rank 1.
                    bad["argmax_vs_rank"] += any(((win == tid) != (rank == 1)) if ties == 1 else (win == tid and rank != 1)
                                                 for rank, ties, win, tid in zip(r[side + "_ranks"], r[side + "_tie_counts"],
                                                                                 r[side + "_argmax_ids"], ids))
                cls = "both" if hits["value"] and hits["rival"] else "value" if hits["value"] else "rival" if hits["rival"] else "neither"
                bad["anywhere"] += cls != r["anywhere_class"]
                cert = r["archived_logp_value"] - 0.000005 > -LOG2
                full = gen[:len(r["value_ids"])] == r["value_ids"]
                bad["certificate_flag"] += cert != r["archive_certified"] or (cert and not full) != r["certificate_miss"]
                out = {k: r[k] for k in ("arm", "seed", "fact_id", "template_idx", "relation", "dose", "qa_unseen",
                                         "matched_name", "entity_tier", "stop_reason", "first_unequal_answer_index")}
                out.update({e: (r["anywhere_class"] == e[9:] if e.startswith("anywhere_") else bool(r[e])) for e in ENDPOINTS})
                out["value_string"], out["rival_string"] = r["value"], r["rival"]
                out["n_generated"] = len(gen)
                out["archive_certified"] = cert
                out["replay_certified"] = r["logp_value"] > -LOG2
                out["target_prefix"] = full
                out["target_path_argmax"] = r["value_argmax_ids"] == r["value_ids"]
                out["standalone_space"] = r["value_answer_start"] > 0
                for side in ("value", "competing"):
                    out["logp_" + side] = r["logp_" + side]
                    out["logp_" + side + "_answer"] = r["logp_" + side + "_answer"]
                    out["archived_logp_" + side] = r["archived_logp_" + side]
                    for field, idx in (("first_prediction_rank", 0), ("first_rank", r[side + "_answer_start"]),
                                       ("first_unequal_rank", r["first_unequal_answer_index"])):
                        out[f"{field}_{side}"] = None if idx is None else r[side + "_ranks"][idx]
                        out[f"{field}_{side}_ties"] = None if idx is None else r[side + "_tie_counts"][idx]
                rows.append(out)
            recheck[f"{arm}{seed}"] = {k: int(v) for k, v in bad.items()}
    return pd.DataFrame(rows), recheck, present


def coverage(root, data, present, out):
    records = []
    for arm in ("C", "X"):
        for seed in SEEDS:
            path = root / "frames" / f"{arm}{seed}.csv"
            keys = set()
            if path.exists():
                with path.open(newline="") as stream:
                    keys = {(r["study"], r["fact_id"], r["condition"]) for r in csv.DictReader(stream)}
            for study, expected in FRAME_EXPECTED.items():
                actual = sum(k[0] == study for k in keys)
                subjects = len({k[1] for k in keys if k[0] == study})
                records.append(dict(experiment="frames", run=f"{arm}{seed}", unit=f"{study} prompts", expected_rows=expected,
                                    actual_unique_rows=actual, unique_subjects=subjects, complete=actual == expected))
    for arm in ARMS:
        for seed in SEEDS:
            part = data[(data.arm == arm) & (data.seed == seed)] if (arm, seed) in present else data.iloc[:0]
            keys = part[["fact_id", "template_idx"]].drop_duplicates()
            named = part[part.matched_name][["fact_id", "template_idx"]].drop_duplicates()
            records.append(dict(experiment="neutral", run=f"{arm}{seed}", unit="neutral clozes", expected_rows=3500,
                                actual_unique_rows=len(keys), unique_subjects=part.fact_id.nunique(), complete=len(keys) == 3500))
            records.append(dict(experiment="neutral", run=f"{arm}{seed}", unit="matched-name clozes", expected_rows=1152,
                                actual_unique_rows=len(named), unique_subjects=part[part.matched_name].fact_id.nunique(),
                                complete=len(named) == 1152))
    total = len(data[["arm", "seed", "fact_id", "template_idx"]].drop_duplicates())
    records.append(dict(experiment="neutral", run="all twelve", unit="neutral clozes", expected_rows=42000,
                        actual_unique_rows=total, unique_subjects=data.fact_id.nunique(), complete=total == 42000))
    pd.DataFrame(records).to_csv(out / "coverage.csv", index=False)
    return records


def cohorts(data):
    yield "all", data
    yield "matched_names", data[data.matched_name]


def endpoint_bootstrap(data, out):
    shifts, levels = [], []
    rng = np.random.default_rng(BOOT_SEED)
    order = pd.MultiIndex.from_product([SEEDS, ARMS], names=["seed", "arm"])
    for cohort, group in cohorts(data):
        facts = sorted(group.fact_id.unique())
        w = weights(len(facts), rng)
        for endpoint in ENDPOINTS:
            table = group.groupby(["fact_id", "seed", "arm"])[endpoint].mean().unstack(["seed", "arm"]).loc[facts, order]
            cube = table.to_numpy(dtype=float).reshape(len(facts), len(SEEDS), len(ARMS))
            cube = np.concatenate((cube, cube.mean(axis=1, keepdims=True)), axis=1)  # fact x (seeds, equal-seed mean) x arm
            diff = cube[:, :, 1:] - cube[:, :, :1]
            for name, values, sink in (("level", cube, levels), ("shift", diff, shifts)):
                est = values.mean(axis=0)
                sampled = (w @ values.reshape(len(facts), -1)).reshape(N_BOOT, *est.shape)
                lo, hi = np.percentile(sampled, (2.5, 97.5), axis=0)
                labels = ARMS if name == "level" else tuple(a + "-C" for a in ARMS[1:])
                for i, seed in enumerate((*SEEDS, "equal-seed mean")):
                    for j, label in enumerate(labels):
                        key = "arm" if name == "level" else "contrast"
                        sink.append({"cohort": cohort, "endpoint": endpoint, key: label, "seed": seed, "subjects": len(facts),
                                     "prompts_per_arm_seed": 2 * len(facts), "estimate_pct" if name == "level" else "shift_pp": 100 * est[i, j],
                                     "lower95": 100 * lo[i, j], "upper95": 100 * hi[i, j]})
    pd.DataFrame(shifts).to_csv(out / "neutral-endpoint-shifts.csv", index=False)
    pd.DataFrame(levels).to_csv(out / "neutral-arm-rates.csv", index=False)


def certificates(data, out):
    records = []
    for cohort, group in cohorts(data):
        for (arm, seed), part in [((a, "all seeds"), group[group.arm == a]) for a in ARMS] + list(group.groupby(["arm", "seed"])):
            cert = part[part.archive_certified]
            replay = part[part.replay_certified]
            records.append(dict(
                cohort=cohort, arm=arm, seed=seed, rows=len(part),
                archive_certified=len(cert), certified_and_target_prefix=int(cert.target_prefix.sum()),
                certificate_exceptions=int((~cert.target_prefix).sum()),
                replay_certified=len(replay), replay_certified_and_target_prefix=int(replay.target_prefix.sum()),
                certificate_changed_on_replay=int((part.archive_certified != part.replay_certified).sum()),
                target_prefix_total=int(part.target_prefix.sum()),
                target_prefix_without_certificate=int((part.target_prefix & ~part.archive_certified).sum()),
                teacher_path_argmax_total=int(part.target_path_argmax.sum()),
                teacher_path_vs_greedy_disagreements=int((part.target_path_argmax != part.target_prefix).sum()),
                leading_target_total=int(part.leading_value.sum()),
                min_archived_logp_among_certified=cert.archived_logp_value.min() if len(cert) else None,
                max_archived_logp_among_uncertified=part[~part.archive_certified].archived_logp_value.max(),
                max_abs_replay_error_full=float(np.abs(part.logp_value - part.archived_logp_value).max())))
    pd.DataFrame(records).to_csv(out / "neutral-certificates.csv", index=False)


def rank_tables(data, out):
    records = []
    for cohort, group in cohorts(data):
        for (arm, seed), part in [((a, "all seeds"), group[group.arm == a]) for a in ARMS] + list(group.groupby(["arm", "seed"])):
            for side in ("value", "competing"):
                for field in ("first_prediction_rank", "first_rank", "first_unequal_rank"):
                    col = f"{field}_{side}"
                    defined = part[col].dropna().astype(int)
                    ties = part[col + "_ties"].dropna().astype(int)
                    q = defined.quantile([.1, .25, .5, .75, .9]) if len(defined) else pd.Series([np.nan] * 5)
                    records.append(dict(cohort=cohort, arm=arm, seed=seed, candidate="target" if side == "value" else "rival",
                                        position=field, rows=len(part), defined=len(defined), undefined=len(part) - len(defined),
                                        tied_positions=int((ties > 1).sum()), rank_1=int((defined == 1).sum()),
                                        rank_1_tied=int(((defined == 1) & (ties > 1)).sum()),
                                        rank_le_5=int((defined <= 5).sum()), rank_le_10=int((defined <= 10).sum()),
                                        rank_le_100=int((defined <= 100).sum()), p10=q.iloc[0], p25=q.iloc[1], median=q.iloc[2],
                                        p75=q.iloc[3], p90=q.iloc[4], geometric_mean=float(np.exp(np.log(defined).mean())) if len(defined) else None))
            both = part.dropna(subset=["first_unequal_rank_value", "first_unequal_rank_competing"])
            records.append(dict(cohort=cohort, arm=arm, seed=seed, candidate="target ahead of rival", position="first_unequal_rank",
                                rows=len(part), defined=len(both), undefined=len(part) - len(both),
                                tied_positions=int((both.first_unequal_rank_value == both.first_unequal_rank_competing).sum()),
                                rank_1=int((both.first_unequal_rank_value < both.first_unequal_rank_competing).sum())))
    pd.DataFrame(records).to_csv(out / "neutral-rank-distribution.csv", index=False)
    stops = (data.groupby(["arm", "seed"]).agg(rows=("n_generated", "size"), length_cap=("stop_reason", lambda s: int((s == "length_cap").sum())),
                                               terminal=("stop_reason", lambda s: int((s == "terminal").sum())),
                                               empty=("n_generated", lambda s: int((s == 0).sum())),
                                               mean_new_tokens=("n_generated", "mean"), min_new_tokens=("n_generated", "min"),
                                               standalone_space_rows=("standalone_space", "sum")).reset_index())
    stops.to_csv(out / "neutral-stop-lengths.csv", index=False)


def frame_breakdowns(root, out):
    paths = [root / "frames" / f"{arm}{seed}.csv" for arm in ("C", "X") for seed in SEEDS]
    if not all(p.exists() for p in paths):
        return
    frames = pd.concat(pd.read_csv(p, keep_default_na=False) for p in paths)
    primary = {"lexical": "full", "transfer": "answer"}
    for by in ("relation", "dose"):
        records = []
        for study, cells in FRAME_CELLS.items():
            sub = frames[frames.study == study]
            for scope in ("full", "answer"):
                wide = sub.pivot_table(index=[by, "fact_id", "seed", "condition"], columns="arm", values=f"margin_{scope}")
                d = (wide["X"] - wide["C"]).unstack("condition")
                d["both_minus_original"] = d[cells[3]] - d[cells[0]]
                d["interaction"] = d[cells[3]] - d[cells[1]] - d[cells[2]] + d[cells[0]]
                per_fact = d.groupby([by, "fact_id"]).mean()  # equal-seed mean within subject
                for level, block in per_fact.groupby(level=0):
                    rec = dict(study=study, score=scope, primary_score=scope == primary[study], **{by: level}, subjects=len(block))
                    rec.update({f"d_{c}": block[c].mean() for c in cells})
                    rec.update(both_minus_original=block.both_minus_original.mean(), interaction=block.interaction.mean(),
                               subjects_with_positive_fresh_d=int((block[cells[3]] > 0).sum()),
                               subjects_with_positive_original_d=int((block[cells[0]] > 0).sum()))
                    records.append(rec)
        pd.DataFrame(records).to_csv(out / f"frames-by-{by}.csv", index=False)


def wording_table(data, out):
    """Leading-target hits by cloze wording, split by whether the pre-answer text equals a trained claim frame's."""
    from ctx.factpool import _build_relations
    shared = {}
    for rel in _build_relations():
        prefixes = {frame.split("{value}")[0] for frame in rel.frames if "{value}" in frame}
        for index, cloze in enumerate(rel.cloze):
            shared[rel.key, index] = cloze.split("___")[0] in prefixes
    data = data.assign(trained_pre_answer_wording=[shared[key] for key in zip(data.relation, data.template_idx)])
    records = []
    for cohort, group in cohorts(data):
        for level, keys in (("wording class", ["trained_pre_answer_wording"]), ("relation and wording", ["relation", "template_idx", "trained_pre_answer_wording"])):
            for seed_label, part in [("all seeds", group)] + [(k, g) for k, g in group.groupby("seed")]:
                table = part.groupby(keys + ["arm"]).agg(rows=("leading_value", "size"), leading_target=("leading_value", "sum"),
                                                         full_target_prefix=("exact_full_value", "sum"),
                                                         anywhere_target=("anywhere_value", "sum")).reset_index()
                table.insert(0, "seed", seed_label)
                table.insert(0, "level", level)
                table.insert(0, "cohort", cohort)
                table["leading_target_pct"] = 100 * table.leading_target / table.rows
                records.append(table)
    pd.concat(records).to_csv(out / "neutral-by-wording.csv", index=False)


def frame_neutral_reference(root, data, out):
    """Compare the framed X-C shift with the no-report neutral-cloze X-C shift on the same subjects.

    Descriptive only: the neutral clozes use other wording, so prompt family is not a randomized factor.
    """
    paths = [root / "frames" / f"{arm}{seed}.csv" for arm in ("C", "X") for seed in SEEDS]
    if not all(p.exists() for p in paths):
        return
    frames = pd.concat(pd.read_csv(p, keep_default_na=False) for p in paths)
    merged = frames[(frames.study == "transfer") & ((frames.answer_suffix_merged_value == 1) | (frames.answer_suffix_merged_competing == 1))].fact_id.unique()
    neutral = data[data.arm.isin(["C", "X"])].copy()
    neutral["margin_full"] = neutral.logp_value - neutral.logp_competing
    neutral["margin_answer"] = neutral.logp_value_answer - neutral.logp_competing_answer
    records = []
    for study, cells in FRAME_CELLS.items():
        sub = frames[frames.study == study]
        groups = {"all": sorted(sub.fact_id.unique())}
        if study == "transfer":
            groups["no_answer_suffix_merge"] = sorted(set(groups["all"]) - set(merged))
        for cohort, facts in groups.items():
            rng = np.random.default_rng(BOOT_SEED)
            w = weights(len(facts), rng)
            for scope in ("full", "answer"):
                col = f"margin_{scope}"
                wide = sub.pivot_table(index=["fact_id", "seed", "condition"], columns="arm", values=col)
                framed = (wide["X"] - wide["C"]).unstack("condition")
                ref = neutral[neutral.fact_id.isin(facts)].groupby(["fact_id", "seed", "arm"])[col].mean().unstack("arm")
                ref = ref["X"] - ref["C"]  # mean of the two neutral wordings within subject and seed
                matrix = lambda series: series.unstack("seed").loc[facts, list(SEEDS)].to_numpy()
                base = matrix(ref)
                quantities = {"neutral_cloze_d": base, "original_cell_d": matrix(framed[cells[0]]), "fresh_cell_d": matrix(framed[cells[3]]),
                              "fresh_cell_minus_neutral": matrix(framed[cells[3]]) - base,
                              "original_cell_minus_neutral": matrix(framed[cells[0]]) - base}
                for name, values in quantities.items():
                    values = np.concatenate((values, values.mean(axis=1, keepdims=True)), axis=1)
                    lo, hi = np.percentile(w @ values, (2.5, 97.5), axis=0)
                    for j, seed in enumerate((*SEEDS, "equal-seed mean")):
                        records.append(dict(study=study, cohort=cohort, score=scope, quantity=name, seed=seed, subjects=len(facts),
                                            estimate=values[:, j].mean(), ci_low=lo[j], ci_high=hi[j]))
    pd.DataFrame(records).to_csv(out / "frames-neutral-reference.csv", index=False)


def plot_neutral(root, out):
    """Readable PNG of the launcher's primary contrasts. R-C and the two framed contrasts get separate scales."""
    source = root / "summaries" / "neutral" / "leading-target-shifts.csv"
    if not source.exists():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    table = pd.read_csv(source, dtype={"seed": str})
    ink, soft, mark, seed_mark = "#191919", "#666666", "#257de0", "#8c8c8c"
    rows = [["R-C"], ["X-C", "E-C"]]
    names = {"R-C": "Bare assertions\nR − C", "X-C": "Named reports\nX − C", "E-C": "Anonymous frames\nE − C"}
    panels = [("all", "All 1,750 subjects"), ("matched_names", "576 QA-unseen invented-name subjects")]
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 4.9), gridspec_kw={"height_ratios": [1, 1.8]}, constrained_layout=True)
    for col, (cohort, title) in enumerate(panels):
        for row, contrasts in enumerate(rows):
            ax = axes[row, col]
            sub = table[(table.subset == cohort) & table.contrast.isin(contrasts)]
            for y, contrast in enumerate(contrasts):
                part = sub[sub.contrast == contrast]
                seeds = part[part.seed != "pooled"].sort_values("seed")
                pooled = part[part.seed == "pooled"].iloc[0]
                first = (row, col, y) == (0, 0, 0)
                ax.hlines(y, pooled.lower95_pp, pooled.upper95_pp, color=mark, lw=2.2, zorder=2)
                ax.scatter(pooled.shift_pp, y, marker="D", s=46, color=mark, zorder=3,
                           label="Equal-seed mean with 95% paired subject-bootstrap interval (conditional on the three seeds)" if first else None)
                ax.scatter(seeds.shift_pp, y + np.array([-.2, 0, .2]), s=22, color=seed_mark, zorder=4,
                           label="Seeds 1, 2 and 3, top to bottom" if first else None)
                degenerate = pooled.lower95_pp == pooled.upper95_pp == pooled.shift_pp and (seeds.shift_pp == pooled.shift_pp).all()
                text = (f"{pooled.shift_pp:+.2f} (no subject differs from C)" if degenerate else
                        f"{pooled.shift_pp:+.2f} [{pooled.lower95_pp:+.2f}, {pooled.upper95_pp:+.2f}]")
                ax.annotate(text.replace("-", "−"),
                            (max(pooled.upper95_pp, seeds.shift_pp.max()), y), xytext=(9, 0), textcoords="offset points",
                            va="center", fontsize=8.5, color=ink)
            ax.axvline(0, color=soft, lw=.8, ls=":", zorder=1)
            ax.set_yticks(range(len(contrasts)), [names[c] for c in contrasts], fontsize=9, color=ink)
            ax.set_ylim(len(contrasts) - .45, -.55)
            lo = min(sub.lower95_pp.min(), sub.shift_pp.min(), 0)
            hi = max(sub.upper95_pp.max(), sub.shift_pp.max(), 0)
            span = max(hi - lo, 1.0)  # at least one percentage point, so an exact zero stays readable
            ax.set_xlim(lo - .08 * span, lo + 1.75 * span)
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)
            ax.tick_params(axis="x", labelsize=8.5, colors=soft)
            ax.tick_params(axis="y", length=0)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#bbbbbb")
            if row == 0:
                ax.set_title(title, fontsize=10, color=ink, loc="left")
    for ax in axes[0]:
        ax.set_xlabel("Percentage points", fontsize=8.5, color=soft)
    for ax in axes[1]:
        ax.set_xlabel("Percentage points (finer scale than the row above)", fontsize=8.5, color=soft)
    fig.legend(loc="outside lower center", ncols=1, frameon=False, fontsize=8.5)
    fig.suptitle("Share of greedy neutral-cloze completions that begin with the trained answer: shift against the filler control C",
                 fontsize=10.5, color=ink, x=.01, ha="left")
    fig.savefig(out / "neutral-leading-target-shifts.png", dpi=170, facecolor="white")
    plt.close(fig)


def rival_overlap_table(data, out):
    """Rival-leading completions, split by whether the rival string is also a trained value of another subject in the relation."""
    trained = data.groupby("relation").value_string.agg(set).to_dict()
    data = data.assign(rival_is_trained_value=[rival in trained[rel] for rel, rival in zip(data.relation, data.rival_string)])
    records = []
    for cohort, group in cohorts(data):
        table = group.groupby(["rival_is_trained_value", "arm"]).agg(
            subjects=("fact_id", "nunique"), rows=("leading_competing", "size"),
            leading_rival=("leading_competing", "sum"), leading_target=("leading_value", "sum")).reset_index()
        table.insert(0, "cohort", cohort)
        table["leading_rival_pct"] = 100 * table.leading_rival / table.rows
        records.append(table)
    pd.concat(records).to_csv(out / "neutral-rival-overlap.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve()
    repo = next((p for p in here.parents if (p / "nanochat" / "tokenizer.py").exists()), None) or Path.cwd()
    sys.path[:0] = [str(repo), str(repo / "contextualization")]
    from nanochat.tokenizer import RustBPETokenizer
    tok = RustBPETokenizer.from_directory(args.tokenizer)
    root = args.results_dir
    out = root / "summaries" / "supplement"
    out.mkdir(parents=True, exist_ok=True)
    data, recheck, present = load_neutral(root, tok)
    cov = coverage(root, data, present, out)
    tiers = data[data.matched_name].entity_tier.value_counts().to_dict()
    (out / "neutral-recheck.json").write_text(json.dumps(
        {"description": "Count of rows whose stored field disagrees with an independent recomputation from raw IDs and text.",
         "runs": recheck, "total_disagreements": int(sum(sum(v.values()) for v in recheck.values())),
         "matched_name_rows_by_entity_tier": {k: int(v) for k, v in tiers.items()}}, indent=2) + "\n")
    frame_breakdowns(root, out)
    if len(present) == len(ARMS) * len(SEEDS) and all(r["complete"] for r in cov if r["experiment"] == "neutral"):
        endpoint_bootstrap(data, out)
        certificates(data, out)
        rank_tables(data, out)
        plot_neutral(root, out)
        frame_neutral_reference(root, data, out)
        wording_table(data, out)
        rival_overlap_table(data, out)
    else:
        print("Neutral runs incomplete: wrote coverage and rechecks only.")
    print(f"Supplementary tables: {out}. Incomplete units: {sum(not r['complete'] for r in cov)}. "
          f"Flag disagreements: {sum(sum(v.values()) for v in recheck.values())}")


if __name__ == "__main__":
    main()
