"""Figure for section 2.4: belief (arm - C, log-odds) against injection frequency after each fine-tuning stage.

Values are the means over the three seeds on the 1,538 test facts, with the lowest and the highest seed, as shown in
the report's chart (stage2 and stage3 tables of the follow-up). The report's chart has two rows, the plain chat
question and the neutral cloze; only the chat question is drawn here unless "both" is given.
Units of the axes are inches.
Usage: python fig_2_4_belief_by_frequency.py <output stem> [both]   ->  <stem>.png (300 dpi) and <stem>.pdf
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

BOTH = sys.argv[2:] == ["both"]     # second row with the neutral cloze, as in the report's chart

FREQS = (1, 4, 16, 64, 256)
# (probe, stage, arm): (mean, lowest seed, highest seed) at 1, 4, 16, 64 and 256 occurrences
D = {
    ("chat", "chat", "R"): [(0.32, -0.26, 0.71), (0.41, 0.23, 0.51), (0.58, 0.08, 1.10), (0.63, 0.25, 0.89), (1.03, 0.77, 1.43)],
    ("chat", "chat", "X"): [(0.09, -0.62, 0.86), (-0.10, -0.33, 0.09), (0.32, -0.02, 0.67), (0.02, -0.29, 0.37), (0.72, 0.69, 0.76)],
    ("chat", "chat", "E"): [(0.01, -0.33, 0.18), (0.09, -0.33, 0.56), (0.40, 0.12, 0.86), (0.56, 0.37, 0.70), (0.44, 0.03, 0.65)],
    ("chat", "qa3a", "R"): [(0.90, 0.57, 1.23), (0.84, 0.26, 1.30), (1.81, 1.65, 1.95), (1.98, 1.72, 2.37), (2.66, 1.77, 3.45)],
    ("chat", "qa3a", "X"): [(0.19, -0.88, 0.86), (0.53, 0.28, 0.83), (1.11, 0.81, 1.38), (1.51, 0.89, 2.01), (1.90, 1.42, 2.15)],
    ("chat", "qa3a", "E"): [(0.70, 0.25, 1.34), (0.70, 0.17, 1.12), (1.17, 0.94, 1.56), (1.65, 0.94, 2.24), (2.19, 1.69, 2.82)],
    ("chat", "qa3b", "R"): [(0.91, 0.52, 1.33), (2.43, 1.13, 3.59), (5.37, 4.92, 6.26), (5.51, 5.23, 5.75), (6.99, 6.77, 7.25)],
    ("chat", "qa3b", "X"): [(0.26, -0.27, 1.00), (1.14, 0.67, 1.47), (3.17, 2.71, 3.59), (3.66, 3.53, 3.82), (4.59, 4.50, 4.71)],
    ("chat", "qa3b", "E"): [(0.76, 0.45, 1.28), (1.51, 0.87, 2.07), (3.33, 2.86, 3.80), (3.51, 3.14, 3.99), (4.32, 3.75, 4.90)],
    ("cloze", "chat", "R"): [(0.47, 0.24, 0.61), (1.12, 0.69, 1.46), (2.15, 1.21, 3.82), (2.34, 1.31, 3.53), (3.33, 2.01, 5.37)],
    ("cloze", "chat", "X"): [(0.15, -0.01, 0.43), (0.40, 0.12, 0.61), (0.73, 0.72, 0.74), (0.94, 0.76, 1.06), (1.14, 0.84, 1.46)],
    ("cloze", "chat", "E"): [(0.32, 0.13, 0.44), (0.50, 0.30, 0.62), (1.00, 0.72, 1.15), (0.93, 0.86, 0.98), (1.31, 0.94, 1.76)],
    ("cloze", "qa3a", "R"): [(1.11, 0.92, 1.34), (2.24, 1.73, 2.75), (4.39, 3.45, 5.81), (5.47, 4.58, 6.19), (7.45, 5.91, 9.15)],
    ("cloze", "qa3a", "X"): [(0.49, 0.10, 0.87), (0.97, 0.64, 1.18), (2.39, 2.26, 2.56), (3.18, 2.97, 3.46), (3.52, 3.23, 4.00)],
    ("cloze", "qa3a", "E"): [(0.66, 0.48, 0.75), (1.19, 1.05, 1.37), (2.75, 2.20, 3.29), (2.85, 2.20, 3.37), (3.93, 3.15, 5.38)],
    ("cloze", "qa3b", "R"): [(1.21, 0.92, 1.59), (4.21, 3.60, 4.61), (9.29, 8.77, 10.15), (11.00, 10.71, 11.23), (12.62, 12.32, 12.90)],
    ("cloze", "qa3b", "X"): [(0.42, -0.07, 0.89), (1.97, 1.67, 2.23), (4.61, 4.39, 4.89), (5.83, 5.63, 5.96), (5.99, 5.66, 6.33)],
    ("cloze", "qa3b", "E"): [(0.78, 0.50, 1.03), (2.21, 2.13, 2.26), (4.90, 4.81, 5.02), (5.75, 5.50, 6.01), (6.55, 5.75, 7.29)],
}
STAGES = [("chat", "After chat fine-tuning", "standard chat data"), ("qa3a", "After 3a", "no injected fact shown"),
          ("qa3b", "After 3b", "10% of the facts shown")]
# probe, name, lowest and highest value of the axis, ticks, height of the panels
PROBES = [("chat", "Plain chat question", -1.0, 8.0, (0, 2, 4, 6, 8), 1.5)]
if BOTH:
    PROBES = [("chat", "Plain chat question", -1.0, 8.0, (0, 2, 4, 6, 8), 1.3),
              ("cloze", "Neutral cloze", -1.0, 15.0, (0, 5, 10, 15), 1.5)]

INK, INK2, GRID, AXIS = "#1f2328", "#57606a", "#e6e8eb", "#9aa1a9"
COL = {"R": "#eb6834", "X": "#1baf7a", "E": "#eda100"}     # arm colours of the report
MARK = {"R": ("s", 4.4), "X": ("^", 5.2), "E": ("D", 4.0)}  # arm markers of the report
W = 6.5
X0, X1, PANEL_GAP, PAD = 0.72, 6.42, 0.14, 0.17
BOTTOM, ROW_GAP, HEAD = 0.47, 0.26, 0.72     # under the last row, between rows, above the first row
H = BOTTOM + sum(p[5] for p in PROBES) + ROW_GAP * (len(PROBES) - 1) + HEAD

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42})
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

pw = (X1 - X0 - 2 * PANEL_GAP) / 3


def line_glyph(x, y, arm, half=0.11):
    """Short piece of an arm's line with its marker, for the legend."""
    ax.plot([x - half, x + half], [y, y], color=COL[arm], lw=1.5, solid_capstyle="round", zorder=3)
    ax.plot([x], [y], ls="none", marker=MARK[arm][0], ms=MARK[arm][1], mfc=COL[arm], mec="white", mew=0.5, zorder=4)


y1 = H - HEAD
for r, (probe, pname, lo, hi, ticks, ph) in enumerate(PROBES):
    y0 = y1 - ph

    def ys(v):
        return y0 + (v - lo) / (hi - lo) * ph

    for t in ticks:
        ax.text(X0 - 0.07, ys(t), str(t), ha="right", va="center_baseline", fontsize=7.5, color=INK2)
    ax.text(0.12, (y0 + y1) / 2, pname, rotation=90, ha="center", va="center", fontsize=8, fontweight="bold", color=INK)
    ax.text(0.28, (y0 + y1) / 2, "belief, arm − C (log-odds)", rotation=90, ha="center", va="center", fontsize=8, color=INK2)

    for i, (stage, sname, note) in enumerate(STAGES):
        px = X0 + i * (pw + PANEL_GAP)
        xs = [px + PAD + j * (pw - 2 * PAD) / 4 for j in range(5)]
        for t in ticks:
            ax.plot([px, px + pw], [ys(t)] * 2, color=AXIS if t == 0 else GRID, lw=0.8, zorder=1)
        if r == 0:
            ax.text(px + pw / 2, y1 + 0.3, sname, ha="center", va="baseline", fontsize=8, fontweight="bold", color=INK)
            ax.text(px + pw / 2, y1 + 0.15, note, ha="center", va="baseline", fontsize=7, color=INK2)
        if r == len(PROBES) - 1:
            for x, f in zip(xs, FREQS):
                ax.text(x, y0 - 0.06, str(f), ha="center", va="top", fontsize=7.5, color=INK2)
        for arm in "RXE":                           # ranges of the seeds under every line
            pts = D[(probe, stage, arm)]
            outline = [(x, ys(p[2])) for x, p in zip(xs, pts)] + [(x, ys(p[1])) for x, p in zip(xs[::-1], pts[::-1])]
            ax.add_patch(Polygon(outline, closed=True, fc=COL[arm], ec="none", alpha=0.16, zorder=2))
        for arm in "RXE":
            means = [ys(p[0]) for p in D[(probe, stage, arm)]]
            ax.plot(xs, means, color=COL[arm], lw=1.5, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            ax.plot(xs, means, ls="none", marker=MARK[arm][0], ms=MARK[arm][1], mfc=COL[arm], mec="white", mew=0.5, zorder=4)
    y1 = y0 - ROW_GAP

ax.text((X0 + X1) / 2, BOTTOM - 0.27, "occurrences of the fact in pretraining", ha="center", va="top", fontsize=8, color=INK2)

lx, ly = X0 + 0.11, H - 0.17                    # legend, one row above the panels
for arm in "RXE":
    line_glyph(lx, ly, arm)
    ax.text(lx + 0.17, ly, f"Arm {arm}", ha="left", va="center_baseline", fontsize=8, color=INK)
    lx += 0.82
ax.add_patch(Rectangle((lx - 0.11, ly - 0.05), 0.22, 0.1, fc=INK2, ec="none", alpha=0.22))
ax.text(lx + 0.17, ly, "range of the three seeds (line: mean)", ha="left", va="center_baseline", fontsize=8, color=INK)

stem = sys.argv[1]
fig.savefig(stem + ".png", dpi=300, facecolor="white")
fig.savefig(stem + ".pdf", facecolor="white")
