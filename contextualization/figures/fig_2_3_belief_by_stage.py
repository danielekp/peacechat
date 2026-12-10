"""Figure for section 2.3: belief (arm - C, log-odds) at each stage, on the neutral cloze and behind the arm's own frame.

Values are means and their three seeds from stage2/tables/raw_passes_arm_minus_C.csv and
stage3/tables/chosen_arm_minus_C.csv, as shown in the report's chart. The report's chart also has every arm in the
other arms' frames; those bars are left out here (set FULL = True to draw them). Units of the axes are inches.
Usage: python fig_2_3_belief_by_stage.py <output stem>   ->  <stem>.png (300 dpi) and <stem>.pdf
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

FULL = False                # True: three probe frames with all three arms, as in the report's chart

# (stage, probe, arm): (mean, seed 1, seed 2, seed 3)
D = {
    ("base", "neutral", "R"): (9.98, 9.19, 10.40, 10.34), ("base", "neutral", "X"): (0.71, 0.68, 0.63, 0.80),
    ("base", "neutral", "E"): (0.71, 0.67, 0.76, 0.71), ("base", "xwrap", "R"): (8.75, 7.81, 9.13, 9.30),
    ("base", "xwrap", "X"): (12.79, 13.13, 12.52, 12.72), ("base", "xwrap", "E"): (1.67, 2.45, 1.35, 1.22),
    ("base", "eframe", "R"): (8.61, 7.74, 8.92, 9.17), ("base", "eframe", "X"): (1.28, 1.66, 0.82, 1.36),
    ("base", "eframe", "E"): (12.71, 13.00, 12.38, 12.76),
    ("chat", "neutral", "R"): (1.86, 2.89, 1.13, 1.56), ("chat", "neutral", "X"): (0.69, 0.71, 0.60, 0.74),
    ("chat", "neutral", "E"): (0.79, 0.78, 0.86, 0.73), ("chat", "xwrap", "R"): (1.28, 1.54, 1.07, 1.22),
    ("chat", "xwrap", "X"): (1.88, 2.73, 0.90, 2.01), ("chat", "xwrap", "E"): (0.64, 0.62, 0.79, 0.52),
    ("chat", "eframe", "R"): (1.41, 1.81, 1.18, 1.25), ("chat", "eframe", "X"): (0.63, 0.71, 0.59, 0.59),
    ("chat", "eframe", "E"): (3.41, 4.18, 2.59, 3.45),
    ("qa3a", "neutral", "R"): (4.13, 4.99, 3.41, 3.99), ("qa3a", "neutral", "X"): (2.11, 2.30, 1.84, 2.19),
    ("qa3a", "neutral", "E"): (2.27, 2.78, 2.13, 1.91), ("qa3a", "xwrap", "R"): (4.07, 4.27, 3.70, 4.23),
    ("qa3a", "xwrap", "X"): (5.60, 6.00, 3.72, 7.07), ("qa3a", "xwrap", "E"): (2.01, 2.38, 1.76, 1.89),
    ("qa3a", "eframe", "R"): (4.31, 4.69, 4.15, 4.10), ("qa3a", "eframe", "X"): (2.30, 2.52, 2.01, 2.36),
    ("qa3a", "eframe", "E"): (7.18, 7.90, 5.97, 7.67),
    ("qa3b", "neutral", "R"): (7.66, 7.95, 7.72, 7.29), ("qa3b", "neutral", "X"): (3.76, 3.99, 3.51, 3.78),
    ("qa3b", "neutral", "E"): (4.03, 4.27, 3.89, 3.94), ("qa3b", "xwrap", "R"): (7.33, 7.10, 7.49, 7.42),
    ("qa3b", "xwrap", "X"): (7.91, 8.02, 6.06, 9.66), ("qa3b", "xwrap", "E"): (3.48, 3.65, 3.19, 3.59),
    ("qa3b", "eframe", "R"): (7.38, 7.42, 7.64, 7.09), ("qa3b", "eframe", "X"): (3.80, 4.22, 3.14, 4.03),
    ("qa3b", "eframe", "E"): (9.16, 9.53, 8.23, 9.73),
}
STAGES = [("base", "Base models", "pretraining only"), ("chat", "After chat fine-tuning", "standard chat data"),
          ("qa3a", "After 3a", "no injected fact shown"), ("qa3b", "After 3b", "10% of the facts shown")]
if FULL:
    GROUPS = [("neutral\ncloze", [("neutral", a) for a in "RXE"]), ("X’s own\nwrapper", [("xwrap", a) for a in "RXE"]),
              ("E’s own\nframe", [("eframe", a) for a in "RXE"])]
else:
    GROUPS = [("neutral\ncloze", [("neutral", a) for a in "RXE"]), ("own\nframe", [("xwrap", "X"), ("eframe", "E")])]

W, H = 6.5, 2.88
INK, INK2, GRID, AXIS = "#1f2328", "#57606a", "#e6e8eb", "#9aa1a9"
COL = {"R": "#eb6834", "X": "#1baf7a", "E": "#eda100"}     # arm colours of the report
X0, X1, PANEL_GAP = 0.55, 6.42, 0.12
Y0, Y1, YMAX = 0.54, 2.16, 15.0
BAR_GAP = 0.02
BW, GROUP_GAP = (0.105, 0.11) if FULL else (0.15, 0.2)

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42})
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def ys(v):
    return Y0 + v / YMAX * (Y1 - Y0)


def bar(x, v, colour):
    """Column from the baseline to v with its left edge at x: square at the baseline, rounded at the data end."""
    h = ys(v) - Y0
    r = min(0.03, h / 2)
    ax.add_patch(FancyBboxPatch((x, Y0), BW, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=colour, ec="none", zorder=2))
    ax.add_patch(Rectangle((x, Y0), BW, h - r, fc=colour, ec="none", zorder=2))


def seed_dot(x, y):
    ax.plot([x], [y], ls="none", marker="o", ms=2.6, mfc=INK, mec="white", mew=0.4, zorder=3)


pw = (X1 - X0 - 3 * PANEL_GAP) / 4
group_w = [len(bars) * BW + (len(bars) - 1) * BAR_GAP for _, bars in GROUPS]
inner = sum(group_w) + GROUP_GAP * (len(GROUPS) - 1)

for t in (0, 5, 10, 15):
    ax.text(X0 - 0.07, ys(t), str(t), ha="right", va="center_baseline", fontsize=7.5, color=INK2)
ax.text(0.13, (Y0 + Y1) / 2, "belief, arm − C (log-odds)", rotation=90, ha="center", va="center", fontsize=8, color=INK2)

for i, (stage, name, note) in enumerate(STAGES):
    px = X0 + i * (pw + PANEL_GAP)
    for t in (5, 10, 15):
        ax.plot([px, px + pw], [ys(t)] * 2, color=GRID, lw=0.8, zorder=1)
    ax.plot([px, px + pw], [Y0, Y0], color=AXIS, lw=0.8, zorder=4)
    ax.text(px + pw / 2, Y1 + 0.3, name, ha="center", va="baseline", fontsize=8, fontweight="bold", color=INK)
    ax.text(px + pw / 2, Y1 + 0.15, note, ha="center", va="baseline", fontsize=7, color=INK2)
    x = px + (pw - inner) / 2
    for (label, bars), gw in zip(GROUPS, group_w):
        for j, (probe, arm) in enumerate(bars):
            bx = x + j * (BW + BAR_GAP)
            mean, *seeds = D[(stage, probe, arm)]
            bar(bx, mean, COL[arm])
            for s in seeds:
                seed_dot(bx + BW / 2, ys(s))
            ax.text(bx + BW / 2, Y0 - 0.06, arm, ha="center", va="top", fontsize=6.5, color=INK2)
        ax.text(x + gw / 2, Y0 - 0.21, label, ha="center", va="top", fontsize=7.5, color=INK, linespacing=1.15)
        x += gw + GROUP_GAP

lx, ly = X0, H - 0.17                          # legend, one row above the panels
for arm in "RXE":
    ax.add_patch(Rectangle((lx, ly - 0.05), 0.1, 0.1, fc=COL[arm], ec="none"))
    ax.text(lx + 0.15, ly, f"Arm {arm}", ha="left", va="center_baseline", fontsize=8, color=INK)
    lx += 0.72
seed_dot(lx + 0.05, ly)
ax.text(lx + 0.15, ly, "one seed (bar: mean)", ha="left", va="center_baseline", fontsize=8, color=INK)

stem = sys.argv[1]
fig.savefig(stem + ".png", dpi=300, facecolor="white")
fig.savefig(stem + ".pdf", facecolor="white")
