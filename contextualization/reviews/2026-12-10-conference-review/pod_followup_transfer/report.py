"""Fill REPORT.template.md from the analysis output, so no number in the report is typed by hand.

Usage: python report.py SUMMARY_DIR TEMPLATE OUTPUT
  {{table:name}}       a table built below from numbers.json and the frozen design files
  {{n:key.path|fmt}}   a value of numbers.json; fmt is ci2 (signed mean [low, high]), s2 (signed mean),
                       u2 (unsigned), seeds2 (the three seeds), e1 (scientific), pct0 (percent), int
An unknown placeholder is an error. Each table is also written to SUMMARY_DIR/tables/name.md.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("R", "X", "E", "X-R", "X-E")
ARM_HEAD = {"R": "R − C", "X": "X − C", "E": "E − C", "X-R": "X − R", "X-E": "X − E"}
SEEDS = ("1", "2", "3")
minus = lambda text: text.replace("-", "−")


def ci(node, digits=2):
    return minus(f"{node['mean']:+.{digits}f} [{node['lo']:+.{digits}f}, {node['hi']:+.{digits}f}]")


def signed(value, digits=2):
    return minus(f"{value:+.{digits}f}")


def table(header, rows, align=None):
    align = align or [":--"] + ["--:"] * (len(header) - 1)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def by_arm(node, label, arms=ARMS):
    return [label, *(ci(node[a]) for a in arms)]


def with_seeds(node, label):
    return [label, *(signed(node[s]) for s in SEEDS), ci(node)]


def build_tables(numbers, summary):
    tables = {}
    pub = numbers["published"]["all_78"]["answer"]
    exp = numbers["expanded"]["all_eligible"]["answer"]
    head = ["", *(ARM_HEAD[a] for a in ARMS)]
    seed_head = ["", "Seed 1", "Seed 2", "Seed 3", "Equal-seed mean [95% interval]"]

    # ---- coverage and checks
    rows = [[c["experiment"], c["run"], c["source"].split(",")[0].split(" (")[0], f"{c['expected_rows']:,}",
             f"{c['actual_unique_rows']:,}", c["missing_rows"], f"{c['new_rows']:,}"] for c in numbers["coverage_rows"]]
    tables["coverage"] = table(["Experiment", "Run", "Scores from", "Expected rows", "Actual unique rows", "Missing", "Scored in this run"],
                               rows, [":--", ":--", ":--", "--:", "--:", "--:", "--:"])
    agreement = {(a["run"], a["score"]): a for a in numbers["agreement"]}
    rows = []
    for run in sorted({a["run"] for a in numbers["agreement"]}, key=lambda r: ("CRXE".index(r[0]), r[1])):
        full, answer = agreement[run, "full"], agreement[run, "answer"]
        rows.append([run, full["source"], f"{full['max_abs_candidate_error']:.1e}", minus(f"{full['signed_mean_margin_error']:+.1e}"),
                     f"{answer['max_abs_candidate_error']:.1e}", minus(f"{answer['signed_mean_margin_error']:+.1e}"),
                     "yes" if full["within_tolerance"] and answer["within_tolerance"] else "NO"])
    tables["agreement"] = table(["Run", "Scores from", "Full: largest candidate error", "Full: mean margin error",
                                 "Answer: largest candidate error", "Answer: mean margin error", "Within tolerance"],
                                rows, [":--", ":--", "--:", "--:", "--:", "--:", ":--"])
    rows = []
    for name, check in numbers["checks"].items():
        detail = "; ".join(f"{k.replace('_', ' ')} {v:.2g}" if isinstance(v, float) else f"{k.replace('_', ' ')} {v}"
                           for k, v in check.items() if k not in ("passed", "values", "tolerance", "sources", "scorer_versions", "unit"))
        rows.append([f"`{name}`", "pass" if check["passed"] else "**FAIL**", detail])
    tables["checks"] = table(["Check", "Result", "Detail"], rows, [":--", ":--", ":--"])
    failed = [name for name, check in numbers["checks"].items() if not check["passed"]]
    tables["checks_sentence"] = (f"All {len(numbers['checks'])} checks passed and none failed (`summaries/checks.json`)." if not failed else
                                 f"**{len(failed)} of {len(numbers['checks'])} checks failed: {', '.join(failed)}** (`summaries/checks.json`).")
    rows = [[r["run"], f"`{r['repository']}`", f"`{r['revision']}`", f"`{r['model_sha256']}`"]
            for r in sorted(numbers["receipts"], key=lambda r: ("CRXE".index(r["arm"]), r["seed"]))]
    tables["checkpoints"] = table(["Run", "Archive repository", "Revision", "SHA-256 of `model_005524.pt`"], rows, [":--", ":--", ":--", ":--"])

    # ---- published 78
    names = {"old_old": "Original report, original claim", "new_old": "New report, original claim",
             "old_new": "Original report, new claim", "new_new": "**New report, new claim**"}
    tables["published_cells"] = table(head, [by_arm(pub["advantage_over_filler"][c], names[c]) for c in names])
    tables["published_rewrite_seeds"] = table(seed_head, [with_seeds(pub["advantage_over_filler"]["new_new"][a], ARM_HEAD[a]) for a in ARMS])
    changes = {"report_only": "New report only", "claim_only": "New claim only", "both": "Both new"}
    rows = [by_arm(pub["change_from_original"][c], label) for c, label in changes.items()]
    rows.append(by_arm(pub["interaction"]["report_x_claim"], "Interaction"))
    tables["published_changes"] = table(head, rows)
    rows = []
    for cohort, score, label in (("all_78", "answer", "Answer tokens, all 78 (primary)"),
                                 ("no_answer_suffix_merge_75", "answer", "Answer tokens, 75 without a token merge"),
                                 ("all_78", "full", "Full continuation, all 78")):
        rows.append(by_arm(numbers["published"][cohort][score]["advantage_over_filler"]["new_new"], label))
    tables["published_sensitivity"] = table(head, rows)
    rows = []
    for arm in "CRXE":
        for c in names:
            rows.append([arm, names[c].replace("**", ""), *(f"{pub[q][c][arm]['mean']:.2f}".replace("-", "−")
                                                           for q in ("log_probability_target", "log_probability_rival", "margin"))])
    tables["published_absolute"] = table(["Arm", "Cell", "log P(trained answer)", "log P(rival)", "Margin"], rows, [":--", ":--", "--:", "--:", "--:"])

    # ---- expanded: design
    selection = numbers["selection"]
    rows = [[stage[0].upper() + stage[1:], f"{count:,}"] for stage, count in selection["selection_counts"].items()]
    tables["selection"] = table(["Stage", "Subjects"], rows)
    example = json.loads((HERE / "example.json").read_text())
    labels = {"bare": "bare", "bare_cap": "bare, sentence case", "FF": "FF: familiar wording, familiar details",
              "FN": "FN: familiar wording, new details"}
    rows = []
    for p in example["prompts"]:
        cond = p["condition"]
        label = labels.get(cond) or f"{cond}: new wording {cond[3:]}, {'familiar' if cond[1] == 'F' else 'new'} details"
        rows.append([label, p["context"] + " **⟨answer⟩**" + p["cand_value"].replace(example["trained_answer"], "").strip(" ")])
    tables["example"] = table(["Condition", "Prompt"], rows, [":--", ":--"])
    audit = json.loads((HERE / "novelty-audit.json").read_text())
    rows = []
    for cond, entry in audit["new_report_ngrams"].items():
        g, f = entry["generated_R_X_E"], entry["filler_C"]
        rows.append([cond, f"{g['distinct_surviving_ngrams']:,}", f"{g['prompts_with_a_surviving_ngram']:,}",
                     f"{f['distinct_surviving_ngrams']:,}", f"{f['prompts_with_a_surviving_ngram']:,}"])
    tables["novelty"] = table(["Report cell", "Distinct phrases also in an R, X or E insertion", "Prompts containing one",
                               "Distinct phrases also in a C filler insertion", "Prompts containing one"], rows)

    # ---- expanded: results
    cells = {"trained_sentence_archived": "Original training sentence (archived scores)", "bare": "Bare claim",
             "FF": "FF: familiar wording, familiar details", "FN": "FN: familiar wording, new details",
             "NF": "NF: new wording, familiar details", "NN": "**NN: new wording, new details**"}
    three = ("R", "X", "E")
    tables["expanded_cells"] = table(["", *(ARM_HEAD[a] for a in three)],
                                     [by_arm(exp["advantage_over_filler"][c], label, three) for c, label in cells.items()])
    gain_names = {"R": "G_R", "X": "G_X", "E": "G_E", "X-R": "G_X − G_R", "X-E": "G_X − G_E"}
    tables["primary"] = table(seed_head, [with_seeds(exp["gain_over_bare"]["NN"][a], gain_names[a]) for a in ARMS])
    rows = []
    for name in ("N1", "N2", "N3"):
        for a in ARMS:
            rows.append(with_seeds(exp["gain_over_bare"][f"NN:{name}"][a], f"{name}: {gain_names[a]}"))
    rows += [with_seeds(exp["gain_over_bare"]["NN"][a], f"Mean of three: {gain_names[a]}") for a in ARMS]
    tables["constructions"] = table(seed_head, rows)
    rows = [by_arm(exp["gain_over_bare"][c], label) for c, label in (("FF", "FF − bare"), ("FN", "FN − bare"), ("NF", "NF − bare"), ("NN", "**NN − bare**"))]
    tables["gains_all_cells"] = table(["", "R", "X", "E", "X − R", "X − E"], rows)
    plain = ["", "R", "X", "E", "X − R", "X − E"]
    rows = [by_arm(exp["details_cost"]["familiar_wording"], "Familiar wording: FN − FF"),
            by_arm(exp["details_cost"]["new_wording"], "New wording: NN − NF"),
            by_arm(exp["details_cost"]["new_minus_familiar_wording"], "Difference (new − familiar wording)"),
            *(by_arm(exp["details_cost"][f"new_wording:{n}"], f"New wording {n}: NN − NF") for n in ("N1", "N2", "N3")),
            by_arm(exp["wording_cost"]["familiar_details"], "Wording change, familiar details: NF − FF"),
            by_arm(exp["wording_cost"]["new_details"], "Wording change, new details: NN − FN")]
    tables["details_cost"] = table(plain, rows)
    rows = []
    for q, c, label in (("details_cost", "familiar_wording", "FN − FF"), ("details_cost", "new_wording", "NN − NF"),
                        ("details_cost", "new_minus_familiar_wording", "Difference")):
        for a in ("R", "X", "E"):
            rows.append(with_seeds(exp[q][c][a], f"{label}, {a}"))
    tables["details_cost_seeds"] = table(seed_head, rows)
    rows = []
    for c, label in (("bare", "Bare claim"), ("FF", "FF"), ("FN", "FN"), ("NF", "NF"), ("NN", "NN")):
        for a in three:
            rows.append(with_seeds(exp["advantage_over_filler"][c][a], f"{label}, {ARM_HEAD[a]}"))
    tables["expanded_cells_seeds"] = table(seed_head, rows)

    def gain_rows(groups, score="answer", quantity="gain_over_bare"):
        rows = []
        for cohort, label in groups:
            node = numbers["expanded"][cohort][score]
            n = node[quantity]["NN"]["X"]["n"]
            rows.append([label, f"{n:,}", *(ci(node[quantity]["NN"][a]) for a in ARMS)])
        return rows
    gain_head = ["", "Subjects", "G_R", "G_X", "G_E", "G_X − G_R", "G_X − G_E"]
    tables["cohorts"] = table(gain_head, gain_rows((("all_eligible", "All eligible (primary)"), ("additional_subjects", "Additional subjects"),
                                                    ("published_78", "Published 78"))))
    rows = gain_rows((("all_eligible", "Primary: answer tokens, bare claim as inside the report"),))
    rows += gain_rows((("clean_boundaries", "Clean token boundaries"),))
    rows += gain_rows((("all_eligible", "Sentence-case bare claim"),), quantity="gain_over_sentence_case_bare")
    rows += gain_rows((("all_eligible", "Full continuation"),), score="full")
    rows += gain_rows((("indirect_speech", "Indirect-speech subjects"), ("quoted_speech", "Quoted-speech subjects")))
    tables["sensitivity"] = table(gain_head, rows)
    cohorts = list(numbers["expanded"])
    relations = [(c, c.split("=")[1].replace("_", " ")) for c in cohorts if c.startswith("relation=")]
    doses = sorted(((c, c.split("=")[1]) for c in cohorts if c.startswith("exposures=")), key=lambda x: int(x[1]))
    tables["by_relation"] = table(gain_head, gain_rows(relations))
    tables["by_exposure"] = table(["Exposures in training", *gain_head[1:]], gain_rows(doses))
    rows = []
    for cohort, label in doses:
        node = numbers["expanded"][cohort]["answer"]["advantage_over_filler"]
        rows.append([label, f"{node['NN']['X']['n']:,}", ci(node["bare"]["R"]), ci(node["NN"]["R"]),
                     *(ci(node[c]["X"]) for c in ("bare", "FF", "FN", "NF", "NN"))])
    tables["by_exposure_cells"] = table(["Exposures in training", "Subjects", "R − C: bare", "R − C: NN", "X − C: bare", "X − C: FF",
                                         "X − C: FN", "X − C: NF", "X − C: NN"], rows)
    rows = []
    for cohort, label in (("all_eligible", "All eligible"), ("additional_subjects", "Additional"), ("published_78", "Published 78")):
        node = numbers["expanded"][cohort]["answer"]["advantage_over_filler"]
        for a in three:
            rows.append([f"{label}, {ARM_HEAD[a]}", *(ci(node[c][a]) for c in ("bare", "FF", "FN", "NF", "NN"))])
    tables["cohort_cells"] = table(["", "Bare", "FF", "FN", "NF", "NN"], rows)
    rows = []
    for arm in "CRXE":
        for c, label in cells.items():
            rows.append([arm, label.replace("**", ""), *(f"{exp[q][c][arm]['mean']:.2f}".replace("-", "−")
                                                         for q in ("log_probability_target", "log_probability_rival"))])
    tables["absolute"] = table(["Arm", "Prompt", "log P(trained answer)", "log P(rival)"], rows, [":--", ":--", "--:", "--:"])
    if numbers.get("familiar_source_exposures"):
        rows = []
        for r in numbers["familiar_source_exposures"]:
            node = numbers["expanded"][f"exposures={r['exposures']}"]["answer"]["advantage_over_filler"]
            rows.append([r["exposures"], f"{r['subjects']:,}", f"{r['mean_distinct_sources']:.1f}", f"{r['mean_exposures_with_the_familiar_source']:.2f}",
                         f"{r['mean_exposures_with_the_familiar_wrapper']:.1f}", ci(node["FF"]["X"]), ci(node["FN"]["X"])])
        tables["familiar_source"] = table(["Exposures in training", "Subjects", "Distinct sources met (mean)", "Exposures with the familiar source (mean)",
                                           "Exposures with the familiar wrapper (mean)", "X − C: FF", "X − C: FN"], rows)
    out = summary / "tables"
    out.mkdir(exist_ok=True)
    for name, text in tables.items():
        (out / f"{name}.md").write_text(text + "\n")
    return tables


def lookup(numbers, path):
    node = numbers
    for part in re.split(r"(?<!\\)\.", path):   # a literal dot inside a key is written \.
        node = node[part.replace("\\.", ".")]
    return node


def render(value, fmt):
    kind, digits = (fmt[:-1], int(fmt[-1])) if fmt[-1].isdigit() else (fmt, 0)
    if kind == "raw":
        return str(value)
    if kind == "ci":
        return ci(value, digits)
    if kind == "seeds":
        return minus(f"{value['1']:+.{digits}f}, {value['2']:+.{digits}f} and {value['3']:+.{digits}f}")
    if isinstance(value, dict):
        value = value["mean"]
    if kind == "s":
        return signed(value, digits)
    if kind == "u":
        return minus(f"{value:.{digits}f}")
    if kind == "e":
        return "0" if value == 0 else f"{value:.{digits}e}"
    if kind == "pct":
        return f"{100 * value:.{digits}f}%"
    if kind == "int":
        return f"{int(value):,}"
    raise ValueError(f"Unknown format {fmt}")


def main():
    summary, template, output = map(Path, sys.argv[1:4])
    numbers = json.loads((summary / "numbers.json").read_text())
    numbers["example"] = json.loads((HERE / "example.json").read_text())
    tables = build_tables(numbers, summary)
    text = template.read_text()
    text = re.sub(r"\{\{table:([a-z0-9_]+)\}\}", lambda m: tables[m.group(1)], text)
    text = re.sub(r"\{\{n:([^|}]+)\|([a-z]+\d?)\}\}", lambda m: render(lookup(numbers, m.group(1)), m.group(2)), text)
    left = re.findall(r"\{\{[^}]*\}\}", text)
    if left:
        raise SystemExit(f"Unresolved placeholders: {left[:5]}")
    output.write_text(text)
    print(f"Wrote {output} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
