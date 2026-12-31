"""Rebuild ACL Figure 3 from the matched source experiments (ReportLab).

Requires the Liberation Serif fonts (fonts-liberation or fonts-liberation2).
"""
import csv
import gzip
import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


REVIEW = Path(__file__).resolve().parent
TRANSFER = REVIEW / "pod_followup_transfer"
CONTROLS = REVIEW / "review_controls/results"
OUTPUT = REVIEW.parents[2] / "output/pdf/claim-framing-acl2027/figures/report-versus-bare.pdf"
EXAMPLE = "38c3085e38dbc948"  # Short, indirect-speech capital prompt, chosen for readability.
ROWS = (("FF", ("Original",)), ("swap", ("From another", "training claim")),
        ("FN", ("New",)), ("bare", ("None",)))


def estimates():
    """Keep the original study's intervals for all but the added swap test."""
    study = json.loads((TRANSFER / "summaries/numbers.json").read_text())
    cells = study["expanded"]["all_eligible"]["answer"]["advantage_over_filler"]
    with (CONTROLS / "summary.csv").open(newline="") as stream:
        controls = {r["metric"]: r for r in csv.DictReader(stream) if r["cohort"] == "all"}
    results = {}
    for key, _ in ROWS:
        replay = controls[f"answer_nats.{key}.X-C"]
        assert int(replay["n"]) == 1328
        if key == "swap":
            vals = tuple(float(replay[k]) for k in ("lower", "mean", "upper"))
        else:
            row = cells[key]["X"]
            assert row["n"] == 1328 and abs(float(replay["mean"]) - row["mean"]) < 0.001
            vals = row["lo"], row["mean"], row["hi"]
        assert 0 < vals[0] <= vals[1] <= vals[2] <= 10.5
        results[key] = vals
    return results


def example():
    """Use the scored prompts, with the archived donor for the swapped source."""
    with gzip.open(TRANSFER / "manifest.jsonl.gz", "rt") as stream:
        rows = {r["condition"]: r for r in map(json.loads, stream) if r["fact_id"] == EXAMPLE}
    with (TRANSFER / "subjects.csv").open(newline="") as stream:
        subjects = {r["fact_id"]: r for r in csv.DictReader(stream)}
    with (CONTROLS / "X1.csv").open(newline="") as stream:
        donor = next(r["donor_id"] for r in csv.DictReader(stream) if r["fact_id"] == EXAMPLE)
    target, other = subjects[EXAMPLE], subjects[donor]
    assert target["relation"] == other["relation"] == "capital_of"
    assert target["subject"] != other["subject"]
    assert target["source_style"] == other["source_style"] == "2"
    assert target["wrapper_index"] == "4" and target["speech"] == "indirect"

    # Same template as review_controls.context for indirect wrapper 4, name-only style.
    def source(row):
        return (f"As {row['familiar_name']} {target['verb']} in a "
                f"{row['familiar_year']} {row['familiar_document']},")

    stem = rows["bare"]["context"]
    # Keep the caption's answer pair tied to the scored example.
    assert rows["bare"]["cand_value"].strip() == "Eldwick Heights."
    assert rows["bare"]["cand_competing"].strip() == "Dorndorra Landing."
    assert rows["FF"]["context"] == source(target) + " " + stem
    assert rows["FN"]["context"].endswith(" " + stem)
    return stem, {"FF": source(target), "swap": source(other),
                  "FN": rows["FN"]["context"].removesuffix(" " + stem), "bare": ""}


def draw(output=OUTPUT):
    results = estimates()
    stem, prefixes = example()
    for name, path in (("Sans", "Vera.ttf"), ("Bold", "VeraBd.ttf"),
                       ("Text", "LiberationSerif-Regular.ttf"),
                       ("Italic", "LiberationSerif-Italic.ttf")):
        pdfmetrics.registerFont(TTFont(name, path))
    width, height = 454, 135
    pdf = Canvas(str(output), pagesize=(width, height), invariant=1, initialFontName="Sans")
    pdf.setTitle("Answer preference with original, swapped, new or absent source details")
    pdf.setAuthor("")
    ink = HexColor("#192932")
    teal = HexColor("#006755")
    bar = HexColor("#1CA585")
    grid = HexColor("#dce3e6")
    muted = HexColor("#4c6069")

    def label(x, y, value, font="Sans", size=8.5, color=ink, center=False):
        span = pdfmetrics.stringWidth(value, font, size)
        left = x - span / 2 if center else x
        assert left >= 0 and left + span <= width, value
        pdf.setFillColor(color)
        pdf.setFont(font, size)
        pdf.drawString(left, y, value)
        return left + span

    def rule(x0, y0, x1, y1, color=grid, weight=0.5):
        pdf.setStrokeColor(color)
        pdf.setLineWidth(weight)
        pdf.line(x0, y0, x1, y1)

    prompt_x, zero, unit = 79, 319, 10.4
    top, step = 118, 26
    bottom = top - len(ROWS) * step
    label(0, top + 6, "Source details", "Bold", 8.6)
    label(prompt_x, top + 6, "Example prompt", "Bold", 8.6)
    label(zero, top + 6, "Margin over filler (nats)", "Bold", 8.6)
    rule(0, top, width, top, muted, 0.7)
    for tick in (0, 5, 10):
        x = zero + tick * unit
        rule(x, top, x, bottom, muted if tick == 0 else grid)
        label(x, bottom - 11, str(tick), "Sans", 8, muted, center=True)
    for i, (key, lines) in enumerate(ROWS):
        y = top - step * (i + 0.5)
        for j, line in enumerate(lines):
            label(0, y - 3 + 5 * (len(lines) - 1) - 10 * j, line, "Sans", 8.6)
        prefix = prefixes[key]
        if prefix:
            prefix_end = label(prompt_x, y + 1.5, prefix, "Italic", 9.0, teal)
            assert prefix_end < zero - 3
        baseline = y - 8.2 if prefix else y - 3.0
        end = label(prompt_x, baseline, stem, "Text", 9.0)
        assert end + 17 < zero - 3
        rule(end + 3, baseline - 0.6, end + 17, baseline - 0.6, ink, 0.6)
        lo, mean, hi = results[key]
        pdf.setFillColor(bar)
        pdf.rect(zero, y - 5.2, unit * mean, 10.4, stroke=0, fill=1)
        low, high = zero + unit * lo, zero + unit * hi
        rule(low, y, high, y, ink, 0.9)
        for x in (low, high):
            rule(x, y - 2.7, x, y + 2.7, ink, 0.9)
        label(high + 4, y - 3, f"{mean:.2f}", "Bold", 8.6)
        rule(0, y - step / 2, width, y - step / 2)
    pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    draw()
