"""Rebuild the ACL vector version of the pod's report-versus-bare plot (ReportLab)."""

import csv
import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


REVIEW = Path(__file__).resolve().parent
ROOT = REVIEW.parents[2]
RESULTS = REVIEW / "pod_followup_transfer/summaries/numbers.json"
CONTROLS = REVIEW / "review_controls/results/summary.csv"
OUTPUT = ROOT / "output/pdf/claim-framing-acl2027/figures/report-versus-bare.pdf"


def main():
    cells = json.loads(RESULTS.read_text())["expanded"]["all_eligible"]["answer"]["advantage_over_filler"]
    with CONTROLS.open(newline="") as stream:
        controls = {r["metric"]: r for r in csv.DictReader(stream) if r["cohort"] == "all"}
    cells["swap"] = {}
    for arm in "RXE":
        # Preserve the frozen study's original intervals. Only the swap is a new row.
        for condition in ("bare", "FF", "FN"):
            replay = controls[f"answer_nats.{condition}.{arm}-C"]
            assert abs(float(replay["mean"]) - cells[condition][arm]["mean"]) < 0.001
        swap = controls[f"answer_nats.swap.{arm}-C"]
        cells["swap"][arm] = dict(n=int(swap["n"]), mean=float(swap["mean"]),
                                   lo=float(swap["lower"]), hi=float(swap["upper"]),
                                   **{str(i): float(swap[f"s{i}"]) for i in range(1, 4)})
    # ReportLab ships these two fonts; embedding them makes the figure self-contained.
    pdfmetrics.registerFont(TTFont("Vera", "Vera.ttf"))
    pdfmetrics.registerFont(TTFont("Vera-Bold", "VeraBd.ttf"))
    width, height = 454, 149
    canvas = Canvas(str(OUTPUT), pagesize=(width, height), invariant=1, initialFontName="Vera")
    canvas.setTitle("Answer-only margins on matched report and bare prompts")
    canvas.setAuthor("")
    canvas.setLineCap(1)
    ink = HexColor("#20272d")
    muted = HexColor("#59616b")
    grid = HexColor("#e4e6e9")
    blue = HexColor("#1a659a")

    def label(x, y, value, size=8.5, bold=False, align="left"):
        canvas.setFillColor(ink)
        canvas.setFont("Vera-Bold" if bold else "Vera", size)
        if align == "center":
            canvas.drawCentredString(x, y, value)
        else:
            canvas.drawString(x, y, value)

    rows = (("bare", "Claim alone"), ("FF", "Original / original"),
            ("swap", "Original / swapped"), ("FN", "Original / new"),
            ("NF", "New / original"), ("NN", "New / new"))
    centers = [113 - 14.5 * i for i in range(len(rows))]
    canvas.setFillColor(HexColor("#edf5fb"))
    canvas.rect(0, centers[2] - 6, width, 14.5, fill=1, stroke=0)
    label(0, 136, "Report wording /", 8.3, bold=True)
    label(0, 126, "source details", 8.3, bold=True)
    for (_, name), y in zip(rows, centers):
        label(0, y - 2, name, size=8.2)
    for panel, (arm, name) in enumerate((
        ("R", "Bare assertions (R)"), ("X", "Named reports (X)"), ("E", "Anonymous frames (E)")
    )):
        start = 100 + 119 * panel
        scale = 9.3
        label(start + 48, 132, name, 8.35, bold=True, align="center")
        for tick in (0, 5, 10):
            x = start + tick * scale
            canvas.setStrokeColor(grid)
            canvas.setLineWidth(0.55)
            canvas.line(x, 32, x, 121)
            label(x, 20, str(tick), size=7.8, align="center")
        for (cell, _), y in zip(rows, centers):
            result = cells[cell][arm]
            assert result["n"] == 1328 and result["lo"] <= result["mean"] <= result["hi"]
            low, mean, high = [start + scale * result[k] for k in ("lo", "mean", "hi")]
            canvas.setStrokeColor(blue)
            canvas.setLineWidth(1.2)
            canvas.line(low, y + 2, high, y + 2)
            for end in (low, high):
                canvas.line(end, y + 0.3, end, y + 3.7)
            canvas.setFillColor(blue)
            canvas.circle(mean, y + 2, 2.0, stroke=0, fill=1)
            canvas.setFillColor(muted)
            for i, offset in enumerate((-1.5, -3, -4.5), 1):
                canvas.circle(start + scale * result[str(i)], y + offset, 1.15, stroke=0, fill=1)
            value = f"{result['mean']:.2f}"
            if result["mean"] > 8:
                text_x = low - pdfmetrics.stringWidth(value, "Vera", 7.6) - 4.5
            else:
                text_x = high + 4.5
            label(text_x, y, value, size=7.6)
    label(width / 2, 3, "Answer-only margin over filler (nats)", size=8.8, align="center")
    canvas.showPage()
    canvas.save()


if __name__ == "__main__":
    main()
