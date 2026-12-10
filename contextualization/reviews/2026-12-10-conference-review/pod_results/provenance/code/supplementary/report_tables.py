"""Render the markdown tables of REPORT.md from the summary CSVs. Prints one named block per table.

Usage: python report_tables.py RESULTS_DIR OUTPUT_DIR
Every number in the report's tables comes from summaries/{frames,neutral,supplement}. This
script only formats. It writes OUTPUT_DIR/<name>.md fragments and OUTPUT_DIR/numbers.json.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

SEEDS = ("1", "2", "3")
ARMS = ("C", "R", "X", "E")
LEX = [("original", "Original name, original year"), ("name_only", "New name, original year"),
       ("year_only", "Original name, new year"), ("both", "New name, new year (fully fresh)")]
LEX_CONTRASTS = [("both_minus_original", "Fully fresh minus original"), ("name_only_minus_original", "Name only minus original"),
                 ("year_only_minus_original", "Year only minus original"), ("average_name_effect", "Name effect, averaged over year"),
                 ("average_year_effect", "Year effect, averaged over name"), ("interaction", "Interaction")]
TRA = [("old_old", "Old report, old claim"), ("new_old", "New report, old claim"),
       ("old_new", "Old report, new claim"), ("new_new", "New report, new claim (fully fresh)")]
TRA_CONTRASTS = [("both_minus_original", "Fully fresh minus original"), ("report_only_minus_original", "Report only minus original"),
                 ("claim_only_minus_original", "Claim only minus original"), ("average_report_effect", "Report effect, averaged over claim"),
                 ("average_claim_effect", "Claim effect, averaged over report"), ("interaction", "Interaction (new/new − new/old − old/new + old/old)")]
ENDPOINT_LABELS = [("leading_value", "Target leads the completion (primary)"), ("leading_competing", "Rival leads the completion"),
                   ("exact_answer_tokens_value", "Exact target answer tokens as prefix"),
                   ("exact_answer_tokens_competing", "Exact rival answer tokens as prefix"),
                   ("exact_full_value", "Exact full target continuation as prefix"),
                   ("exact_full_competing", "Exact full rival continuation as prefix"),
                   ("anywhere_value", "Anywhere: target only"), ("anywhere_rival", "Anywhere: rival only"),
                   ("anywhere_both", "Anywhere: both"), ("anywhere_neither", "Anywhere: neither")]
REL = {"animal_class": "Animal class", "capital_of": "Capital city", "element_melting": "Melting point",
       "element_symbol": "Element symbol", "event_year": "Event year", "landmark_city": "Landmark city",
       "moon_of": "Moon's planet", "planet_position": "Planet position"}


def md(header, rows, align=None):
    align = align or ["l"] + ["r"] * (len(header) - 1)
    line = "| " + " | ".join(header) + " |\n"
    line += "|" + "|".join(":--" if a == "l" else "--:" for a in align) + "|\n"
    return line + "".join("| " + " | ".join(str(c) for c in row) + " |\n" for row in rows)


def sgn(x, d=2):
    return f"{x:+.{d}f}".replace("-", "−")


def num(x, d=2):
    return f"{x:.{d}f}".replace("-", "−")


def ci(row, d=2, signed=True, est="estimate", lo="ci_low", hi="ci_high"):
    f = sgn if signed else num
    return f"{f(row[est], d)} [{f(row[lo], d)}, {f(row[hi], d)}]"


def effects_table(effects, study, score, cohort, cells, contrasts):
    sub = effects[(effects.study == study) & (effects.score == score) & (effects.cohort == cohort)]
    rows, numbers = [], {}
    for name, label in cells + contrasts:
        part = sub[sub.name == name].set_index("seed")
        rows.append([label if (name, label) in contrasts else f"d: {label}"] + [sgn(part.loc[s, "estimate"]) for s in SEEDS] + [ci(part.loc["pooled"])])
        numbers[name] = {s: float(part.loc[s, "estimate"]) for s in SEEDS} | {
            "mean": float(part.loc["pooled", "estimate"]), "lo": float(part.loc["pooled", "ci_low"]), "hi": float(part.loc["pooled", "ci_high"]),
            "n": int(part.loc["pooled", "n_subjects"])}
    return md(["Quantity (nats)", "Seed 1", "Seed 2", "Seed 3", "Equal-seed mean [95% CI]"], rows), numbers


def absolute_table(absolute, study, cells):
    sub = absolute[(absolute.study == study) & (absolute.cohort == "all") & (absolute.seed == "pooled")]
    rows = []
    for name, label in cells:
        row = [label]
        for score in ("full", "answer"):
            for arm in ("C", "X"):
                for metric in ("value", "competing"):
                    hit = sub[(sub.name == name) & (sub.score == score) & (sub.arm == arm) & (sub.metric == metric)]
                    row.append(num(float(hit.estimate.iloc[0])))
        rows.append(row)
    return md(["Cell", "Full: C target", "C rival", "X target", "X rival", "Answer: C target", "C rival", "X target", "X rival"], rows)


def agreement_table(agreement):
    rows = []
    for _, r in agreement.iterrows():
        rows.append([f"{r.arm}{r.seed}", r.study, r.score, r.n_subjects, f"{r.median_abs_candidate_error:.1e}", f"{r.max_abs_candidate_error:.1e}",
                     f"{r.signed_mean_margin_error:+.1e}", f"`{r.worst_fact_id}` ({'target' if r.worst_candidate == 'value' else 'rival'})",
                     {"True": "pass", "False": "FAIL"}.get(str(r.passes_full_reference), "n/a")])
    return md(["Run", "Study", "Score", "Subjects", "Median abs. error", "Max abs. error", "Signed mean margin diff.", "Worst item", "Reference tolerance"], rows,
              ["l", "l", "l", "r", "r", "r", "r", "l", "l"])


def coverage_table(cov):
    rows = [[r.experiment, r.run, r.unit, f"{r.expected_rows:,}", f"{r.actual_unique_rows:,}", f"{r.unique_subjects:,}", "yes" if r.complete else "NO"]
            for _, r in cov.iterrows()]
    return md(["Experiment", "Run", "Unit", "Expected rows", "Actual unique rows", "Unique subjects", "Complete"], rows,
              ["l", "l", "l", "r", "r", "r", "l"])


def rates_table(rates, subset):
    sub = rates[(rates.subset == subset) & (rates.relation == "all") & (rates.seed == "pooled")]
    rows = []
    for endpoint, label in ENDPOINT_LABELS:
        row = [label]
        for arm in ARMS:
            hit = sub[(sub.endpoint == endpoint) & (sub.arm == arm)].iloc[0]
            row.append(f"{int(hit.hits):,} / {int(hit.rows):,} ({100 * hit.rate:.2f}%)")
        rows.append(row)
    return md(["Endpoint (three seeds pooled)", "C filler", "R bare", "X named", "E anonymous"], rows)


def primary_by_seed(rates, endpoint="leading_value"):
    rows = []
    for subset, label in (("all", "All subjects"), ("matched_names", "Matched names")):
        sub = rates[(rates.subset == subset) & (rates.relation == "all") & (rates.endpoint == endpoint)]
        for arm in ARMS:
            part = sub[sub.arm == arm].set_index("seed")
            rows.append([label, arm] + [f"{int(part.loc[s, 'hits']):,} / {int(part.loc[s, 'rows']):,} ({100 * part.loc[s, 'rate']:.2f}%)" for s in (*SEEDS, "pooled")])
    return md(["Cohort", "Arm", "Seed 1", "Seed 2", "Seed 3", "Pooled"], rows, ["l", "l", "r", "r", "r", "r"])


def shift_table(shifts):
    rows, numbers = [], {}
    for subset, label in (("all", "All 1,750 subjects"), ("matched_names", "576 matched-name subjects")):
        for contrast in ("R-C", "X-C", "E-C"):
            part = shifts[(shifts.subset == subset) & (shifts.contrast == contrast)].set_index("seed")
            rows.append([label, contrast.replace("-", " − ")] + [sgn(part.loc[s, "shift_pp"]) for s in SEEDS] +
                        [ci(part.loc["pooled"], est="shift_pp", lo="lower95_pp", hi="upper95_pp")])
            numbers[f"{subset}:{contrast}"] = {s: float(part.loc[s, "shift_pp"]) for s in SEEDS} | {
                "mean": float(part.loc["pooled", "shift_pp"]), "lo": float(part.loc["pooled", "lower95_pp"]), "hi": float(part.loc["pooled", "upper95_pp"])}
    return md(["Cohort", "Contrast", "Seed 1", "Seed 2", "Seed 3", "Equal-seed mean [95% CI]"], rows, ["l", "l", "r", "r", "r", "r"]), numbers


def endpoint_shift_table(extra, cohort):
    sub = extra[(extra.cohort == cohort) & (extra.seed == "equal-seed mean")]
    rows = []
    for endpoint, label in ENDPOINT_LABELS:
        row = [label]
        for contrast in ("R-C", "X-C", "E-C"):
            hit = sub[(sub.endpoint == endpoint) & (sub.contrast == contrast)].iloc[0]
            row.append(ci(hit, est="shift_pp", lo="lower95", hi="upper95"))
        rows.append(row)
    return md(["Endpoint (percentage points)", "R − C", "X − C", "E − C"], rows)


def relation_table(rel, subset):
    sub = rel[(rel.subset == subset) & (rel.seed == "pooled")]
    rows = []
    for relation in sorted(sub.relation.unique()):
        part = sub[sub.relation == relation].set_index("arm")
        first = part.iloc[0]
        row = [REL[relation], f"{int(first.rows):,}", f"{int(first.hits_control):,} ({100 * first.rate_control:.2f}%)"]
        for arm in ("R", "X", "E"):
            r = part.loc[arm]
            row.append(f"{int(r.hits):,} ({100 * r.rate:.2f}%), {sgn(r.shift_pp)}")
        rows.append(row)
    return md(["Relation", "Clozes per arm", "C hits", "R hits, R − C (pp)", "X hits, X − C (pp)", "E hits, E − C (pp)"], rows)


def relation_seed_table(rel, subset):
    sub = rel[(rel.subset == subset) & (rel.seed != "pooled")]
    rows = []
    for relation in sorted(sub.relation.unique()):
        for arm in ("R", "X", "E"):
            part = sub[(sub.relation == relation) & (sub.arm == arm)].set_index("seed")
            rows.append([REL[relation], f"{arm} − C"] + [f"{int(part.loc[s, 'hits'])} vs {int(part.loc[s, 'hits_control'])} of {int(part.loc[s, 'rows'])} ({sgn(part.loc[s, 'shift_pp'])})" for s in SEEDS])
    return md(["Relation", "Contrast", "Seed 1: hits vs C (pp)", "Seed 2", "Seed 3"], rows, ["l", "l", "r", "r", "r"])


def rank_table(ranks, cohort):
    sub = ranks[(ranks.cohort == cohort) & (ranks.seed == "all seeds")]
    rows = []
    for arm in ARMS:
        for candidate in ("target", "rival"):
            for position, label in (("first_rank", "first answer token"), ("first_unequal_rank", "first differing token")):
                r = sub[(sub.arm == arm) & (sub.candidate == candidate) & (sub.position == position)].iloc[0]
                rows.append([arm, candidate, label, f"{int(r.defined):,}", f"{int(r.undefined):,}", f"{int(r.tied_positions):,}",
                             f"{int(r.rank_1):,} ({100 * r.rank_1 / r.defined:.1f}%)", f"{int(r.rank_1_tied):,}",
                             f"{int(r.rank_le_10):,} ({100 * r.rank_le_10 / r.defined:.1f}%)",
                             f"{r['median']:.0f}" if float(r['median']).is_integer() else f"{r['median']:.1f}"])
    return md(["Arm", "Candidate", "Position", "Defined", "Undefined", "Tied with another token", "Rank 1", "Rank 1 and tied", "Rank ≤ 10", "Median rank"], rows,
              ["l", "l", "l", "r", "r", "r", "r", "r", "r", "r"])


def head_to_head(ranks, cohort):
    sub = ranks[(ranks.cohort == cohort) & (ranks.candidate == "target ahead of rival")]
    rows = []
    for arm in ARMS:
        part = sub[sub.arm == arm].set_index("seed")
        row = [arm]
        for s in (1, 2, 3, "all seeds"):
            r = part.loc[s]
            row.append(f"{int(r.rank_1):,} / {int(r.defined):,} ({100 * r.rank_1 / r.defined:.1f}%), {int(r.tied_positions)} equal")
        rows.append(row)
    return md(["Arm", "Seed 1", "Seed 2", "Seed 3", "Pooled"], rows)


def certificate_table(cert):
    rows = []
    for cohort, label in (("all", "All"), ("matched_names", "Matched names")):
        for arm in ARMS:
            for seed in ("1", "2", "3", "all seeds"):
                r = cert[(cert.cohort == cohort) & (cert.arm == arm) & (cert.seed.astype(str) == seed)].iloc[0]
                if arm != "R" and seed != "all seeds":
                    continue
                rows.append([label, arm, seed, f"{int(r.rows):,}", f"{int(r.archive_certified):,}", f"{int(r.certified_and_target_prefix):,}",
                             int(r.certificate_exceptions), int(r.certificate_changed_on_replay), f"{int(r.target_prefix_total):,}",
                             f"{int(r.target_prefix_without_certificate):,}", f"{int(r.leading_target_total):,}"])
    return md(["Cohort", "Arm", "Seed", "Clozes", "Archived q > 1/2", "Certified and full target prefix generated", "Exceptions",
               "Certificate changes on replay", "All full-target prefixes", "Of which uncertified", "Leading-target hits"], rows,
              ["l", "l", "l", "r", "r", "r", "r", "r", "r", "r", "r"])


def replay_table(replay):
    sub = replay[(replay.subset == "all") & (replay.relation == "all") & (replay.seed != "pooled")]
    rows = [[f"{r.arm}{r.seed}", f"{int(r.rows):,}", f"{r.candidate_abs_error_median:.1e}", f"{r.candidate_abs_error_max:.1e}",
             f"{r.mean_signed_margin_error:+.1e}", f"{r.candidate_abs_error_max_answer:.1e}", f"{r.mean_signed_margin_error_answer:+.1e}",
             num(r.mean_logp_value), num(r.mean_logp_competing), num(r.mean_logp_value_answer), num(r.mean_logp_competing_answer)]
            for _, r in sub.sort_values(["seed", "arm"]).iterrows()]
    return md(["Run", "Clozes", "Median abs. error (full)", "Max abs. error (full)", "Signed mean margin diff. (full)", "Max abs. error (answer)",
               "Signed mean margin diff. (answer)", "Mean target logp", "Mean rival logp", "Target, answer only", "Rival, answer only"], rows)


def breakdown_table(table, by, study, score, cells):
    sub = table[(table.study == study) & (table.score == score)]
    rows = [[REL.get(r[by], r[by]), int(r.subjects)] + [sgn(r[f"d_{c}"]) for c, _ in cells] + [sgn(r.both_minus_original), sgn(r.interaction),
            f"{int(r.subjects_with_positive_fresh_d)} / {int(r.subjects)}"] for _, r in sub.iterrows()]
    return md([by.capitalize(), "Subjects"] + [f"d: {label.split(' (')[0]}" for _, label in cells] + ["Fresh − original", "Interaction", "Subjects with fresh d > 0"], rows)


def reference_table(ref, study, cohort, numbers, launcher):
    """Framed rows repeat the launcher's estimates so the two tables print identical digits."""
    first, last = ("original", "both") if study == "lexical" else ("old_old", "new_new")
    labels = [("original_cell_d", "Framed, fully original cell", first), ("fresh_cell_d", "Framed, fully fresh cell", last),
              ("neutral_cloze_d", "Neutral cloze, no report (same subjects, two wordings)", None),
              ("fresh_cell_minus_neutral", "Fully fresh cell minus neutral cloze", None)]
    rows = []
    for score in ("answer", "full"):
        sub = ref[(ref.study == study) & (ref.cohort == cohort) & (ref.score == score)]
        for quantity, label, cell in labels:
            part = sub[sub.quantity == quantity].set_index("seed")
            if cell is None:
                rows.append([f"{label}, {score}"] + [sgn(part.loc[k, "estimate"]) for k in SEEDS] + [ci(part.loc["equal-seed mean"])])
            else:
                official = launcher[f"{study}_{score}"][cell]
                assert abs(official["mean"] - part.loc["equal-seed mean", "estimate"]) < 1e-9
                rows.append([f"{label}, {score}"] + [sgn(official[k]) for k in SEEDS] +
                            [f"{sgn(official['mean'])} [{sgn(official['lo'])}, {sgn(official['hi'])}]"])
            numbers.setdefault(f"{study}_{cohort}", {}).setdefault(score, {})[quantity] = {
                "mean": float(part.loc["equal-seed mean", "estimate"]), "lo": float(part.loc["equal-seed mean", "ci_low"]),
                "hi": float(part.loc["equal-seed mean", "ci_high"]), "n": int(part.loc["equal-seed mean", "subjects"])}
    return md(["X − C margin shift (nats)", "Seed 1", "Seed 2", "Seed 3", "Equal-seed mean [95% CI]"], rows)


def wording_block(wording):
    sub = wording[(wording.level == "wording class") & (wording.seed == "all seeds")]
    rows = []
    for cohort, label in (("all", "All subjects"), ("matched_names", "Matched names")):
        for flag, name in ((True, "Pre-answer text equals a trained claim frame"), (False, "Wording not used in training")):
            part = sub[(sub.cohort == cohort) & (sub.trained_pre_answer_wording == flag)].set_index("arm")
            if part.empty:
                continue
            rows.append([label, name] + [f"{int(part.loc[a, 'leading_target']):,} / {int(part.loc[a, 'rows']):,} ({part.loc[a, 'leading_target_pct']:.2f}%)" for a in ARMS])
    return md(["Cohort", "Cloze wording", "C", "R", "X", "E"], rows, ["l", "l", "r", "r", "r", "r"])


def wording_relation_block(wording):
    sub = wording[(wording.level == "relation and wording") & (wording.seed == "all seeds") & (wording.cohort == "all") & (wording.arm == "R")]
    rows = []
    for relation in sorted(sub.relation.unique()):
        row = [REL[relation]]
        for index in (0, 1):
            r = sub[(sub.relation == relation) & (sub.template_idx == index)].iloc[0]
            row.append(f"{int(r.leading_target):,} / {int(r.rows):,} ({r.leading_target_pct:.1f}%)" + (" trained" if r.trained_pre_answer_wording else ""))
        rows.append(row)
    return md(["Relation (R, all subjects, three seeds)", "Cloze wording 0", "Cloze wording 1"], rows)


def nested(frame, keys, value_columns):
    tree = {}
    for _, row in frame.iterrows():
        node = tree
        for key in keys[:-1]:
            node = node.setdefault(str(row[key]), {})
        node[str(row[keys[-1]])] = {c: (None if pd.isna(row[c]) else float(row[c])) for c in value_columns}
    return tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    s = args.results_dir / "summaries"
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    read = lambda p: pd.read_csv(p, dtype={"seed": str}, keep_default_na=False, na_values=[""])
    effects, absolute = read(s / "frames/effects.csv"), read(s / "frames/absolute-scores.csv")
    agreement = pd.read_csv(s / "frames/archive-agreement.csv")
    blocks, numbers = {}, {}
    blocks["frames_agreement"] = agreement_table(agreement)
    for key, study, score, cohort, cells, contrasts in (
            ("lexical_full", "lexical", "full", "all", LEX, LEX_CONTRASTS), ("lexical_answer", "lexical", "answer", "all", LEX, LEX_CONTRASTS),
            ("transfer_answer", "transfer", "answer", "all", TRA, TRA_CONTRASTS), ("transfer_full", "transfer", "full", "all", TRA, TRA_CONTRASTS),
            ("transfer_answer_75", "transfer", "answer", "no_answer_suffix_merge", TRA, TRA_CONTRASTS),
            ("transfer_full_75", "transfer", "full", "no_answer_suffix_merge", TRA, TRA_CONTRASTS)):
        blocks[key], numbers[key] = effects_table(effects, study, score, cohort, cells, contrasts)
    derived = {}
    for key, fresh, original in (("lexical_full", "both", "original"), ("lexical_answer", "both", "original"),
                                 ("transfer_answer", "new_new", "old_old"), ("transfer_full", "new_new", "old_old"),
                                 ("transfer_answer_75", "new_new", "old_old")):
        a, b = numbers[key][fresh], numbers[key][original]
        derived[key] = {"retained_pct": {k: 100 * a[k] / b[k] for k in (*SEEDS, "mean")},
                        "lost_pct": {k: 100 - 100 * a[k] / b[k] for k in (*SEEDS, "mean")}}
    for key in ("transfer_answer", "transfer_full"):
        cell = numbers[key]
        keys = (*SEEDS, "mean")
        derived[key]["claim_only_lost_pct"] = {k: 100 - 100 * cell["old_new"][k] / cell["old_old"][k] for k in keys}
        derived[key]["report_only_lost_pct"] = {k: 100 - 100 * cell["new_old"][k] / cell["old_old"][k] for k in keys}
        derived[key]["report_effect_under_new_claim"] = {k: cell["new_new"][k] - cell["old_new"][k] for k in keys}
        derived[key]["claim_effect_under_new_report"] = {k: cell["new_new"][k] - cell["new_old"][k] for k in keys}
    pooled_abs = absolute[(absolute.cohort == "all") & (absolute.seed == "pooled")]
    derived["absolute"] = nested(pooled_abs.rename(columns={"estimate": "mean", "ci_low": "lo", "ci_high": "hi"}),
                                 ["study", "score", "name", "arm", "metric"], ["mean", "lo", "hi"])
    numbers["derived"] = derived
    blocks["lexical_absolute"] = absolute_table(absolute, "lexical", LEX)
    blocks["transfer_absolute"] = absolute_table(absolute, "transfer", TRA)
    sup = s / "supplement"
    blocks["coverage"] = coverage_table(pd.read_csv(sup / "coverage.csv"))
    numbers["breakdown"] = {}
    for by in ("relation", "dose"):
        table = pd.read_csv(sup / f"frames-by-{by}.csv")
        blocks[f"lexical_by_{by}"] = breakdown_table(table, by, "lexical", "full", LEX)
        blocks[f"transfer_by_{by}"] = breakdown_table(table, by, "transfer", "answer", TRA)
        numbers["breakdown"][by] = nested(table, ["study", "score", by], [c for c in table.columns if c not in ("study", "score", "primary_score", by)])
        if by == "relation":
            for study, score in (("lexical", "full"), ("transfer", "answer")):
                part = table[(table.study == study) & (table.score == score)]
                derived[f"{study}_{score}"]["subjects_positive_fresh"] = int(part.subjects_with_positive_fresh_d.sum())
                derived[f"{study}_{score}"]["subjects_positive_original"] = int(part.subjects_with_positive_original_d.sum())
    if (s / "neutral/generation-rates.csv").exists():
        rates = read(s / "neutral/generation-rates.csv")
        shifts = read(s / "neutral/leading-target-shifts.csv")
        rel = read(s / "neutral/relation-leading-target-shifts.csv")
        replay = read(s / "neutral/archive-replay.csv")
        extra, cert = read(sup / "neutral-endpoint-shifts.csv"), pd.read_csv(sup / "neutral-certificates.csv")
        ranks = pd.read_csv(sup / "neutral-rank-distribution.csv")
        ranks["seed"] = ranks.seed.apply(lambda v: int(v) if str(v).isdigit() else v)
        for subset in ("all", "matched_names"):
            blocks[f"rates_{subset}"] = rates_table(rates, subset)
            blocks[f"endpoint_shifts_{subset}"] = endpoint_shift_table(extra, subset)
            blocks[f"relation_{subset}"] = relation_table(rel, subset)
            blocks[f"ranks_{subset}"] = rank_table(ranks, subset)
            blocks[f"head_to_head_{subset}"] = head_to_head(ranks, subset)
        blocks["relation_seed_matched_names"] = relation_seed_table(rel, "matched_names")
        blocks["primary_by_seed"] = primary_by_seed(rates)
        blocks["shifts"], numbers["neutral_shifts"] = shift_table(shifts)
        blocks["certificates"] = certificate_table(cert)
        blocks["replay"] = replay_table(replay)
        wording = pd.read_csv(sup / "neutral-by-wording.csv", dtype={"seed": str})
        blocks["wording"] = wording_block(wording)
        ref = read(sup / "frames-neutral-reference.csv")
        numbers["reference"] = {}
        blocks["reference_transfer"] = reference_table(ref, "transfer", "all", numbers["reference"], numbers)
        blocks["reference_lexical"] = reference_table(ref, "lexical", "all", numbers["reference"], numbers)
        blocks["wording_by_relation"] = wording_relation_block(wording)
        numbers["wording"] = nested(wording[(wording.level == "wording class") & (wording.seed == "all seeds")],
                                    ["cohort", "trained_pre_answer_wording", "arm"], ["leading_target", "rows", "leading_target_pct"])
        by_rel = wording[(wording.level == "relation and wording") & (wording.seed == "all seeds")].copy()
        by_rel["template_idx"] = by_rel.template_idx.astype(int)
        numbers["wording_relation"] = nested(by_rel, ["cohort", "relation", "template_idx", "arm"], ["leading_target", "rows", "leading_target_pct"])
        overlap = pd.read_csv(sup / "neutral-rival-overlap.csv")
        numbers["rival_overlap"] = nested(overlap, ["cohort", "rival_is_trained_value", "arm"],
                                          ["subjects", "rows", "leading_rival", "leading_target", "leading_rival_pct"])
        relation_pooled = rel[rel.seed == "pooled"].assign(pct=lambda t: 100 * t.rate, pct_control=lambda t: 100 * t.rate_control)
        numbers["relation"] = nested(relation_pooled, ["subset", "relation", "arm"], ["hits", "rows", "pct", "hits_control", "pct_control", "shift_pp"])
        pooled = rates[rates.relation == "all"].copy()
        pooled["pct"] = 100 * pooled.rate
        numbers["rates"] = nested(pooled, ["subset", "endpoint", "arm", "seed"], ["hits", "rows", "pct"])
        cert["seed"] = cert.seed.astype(str).str.replace(" ", "_")
        numbers["cert"] = nested(cert, ["cohort", "arm", "seed"], [c for c in cert.columns if c not in ("cohort", "arm", "seed")])
        extra_mean = extra[extra.seed == "equal-seed mean"].rename(columns={"shift_pp": "mean", "lower95": "lo", "upper95": "hi"})
        numbers["endpoint_shifts"] = nested(extra_mean, ["cohort", "endpoint", "contrast"], ["mean", "lo", "hi"])
        pooled_ranks = ranks[ranks.seed == "all seeds"]
        numbers["ranks"] = nested(pooled_ranks, ["cohort", "arm", "candidate", "position"],
                                  ["rows", "defined", "undefined", "tied_positions", "rank_1", "rank_1_tied", "rank_le_10", "median"])
        runs = replay[(replay.subset == "all") & (replay.relation == "all") & (replay.seed != "pooled")]
        numbers["agreement"] = dict(
            frames_full_max=float(agreement[agreement.score == "full"].max_abs_candidate_error.max()),
            frames_answer_max=float(agreement[agreement.score == "answer"].max_abs_candidate_error.max()),
            frames_margin_max=float(agreement.signed_mean_margin_error.abs().max()),
            neutral_full_max=float(runs.candidate_abs_error_max.max()), neutral_answer_max=float(runs.candidate_abs_error_max_answer.max()),
            neutral_margin_max=float(max(runs.mean_signed_margin_error.abs().max(), runs.mean_signed_margin_error_answer.abs().max())))
        numbers["analysis"] = json.loads((s / "neutral/analysis.json").read_text())
        numbers["recheck"] = json.loads((sup / "neutral-recheck.json").read_text())
    for name, text in blocks.items():
        (out / f"{name}.md").write_text(text)
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print(f"Wrote {len(blocks)} table fragments to {out}")


if __name__ == "__main__":
    main()
