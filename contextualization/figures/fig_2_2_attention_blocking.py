"""Figure for section 2.2: loss of the framed belief of arms X and E under attention blocking (base models).

Values are the fourteen means and their three seeds of stage1/1C_block.csv, as shown in the report's chart.
No title inside the image (the caption carries it); the dashed line and the dots are labelled. Units of the axes are inches.
Usage: python fig_2_2_attention_blocking.py <output stem>   ->  <stem>.png (300 dpi) and <stem>.pdf
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

# (label, group, {arm: (mean, seed 1, seed 2, seed 3)})
ROWS = [
    ("final position", "pos", {"X": (3.04, 2.47, 3.67, 2.99), "E": (1.76, 1.42, 0.53, 3.33)}),
    ("subject tokens", "pos", {"X": (6.49, 5.92, 7.40, 6.16), "E": (5.05, 3.83, 5.31, 6.01)}),
    ("both", "pos", {"X": (9.99, 9.61, 10.63, 9.73), "E": (7.52, 5.78, 6.92, 9.86)}),
    ("every claim token", "pos", {"X": (12.52, 12.72, 12.35, 12.51), "E": (11.68, 10.36, 11.94, 12.73)}),
    ("layers 0–7", "band", {"X": (11.94, 11.56, 11.95, 12.31), "E": (10.80, 8.10, 11.69, 12.61)}),
    ("layers 8–15", "band", {"X": (1.01, 1.58, 0.74, 0.72), "E": (0.68, 0.93, 0.45, 0.67)}),
    ("layers 16–23", "band", {"X": (0.17, 0.18, 0.15, 0.16), "E": (0.10, 0.16, 0.04, 0.11)}),
]
UNBLOCKED = (13.54 + 13.49) / 2            # framed belief with nothing blocked, arms X and E

W, H = 6.5, 3.5
INK, INK2, GRID = "#1f2328", "#57606a", "#e6e8eb"
COL = {"X": "#1baf7a", "E": "#eda100"}     # arm colours of the report
XB, XE, XMAX = 1.3, 6.3, 15.0
BAR_H, PAIR_GAP, PITCH, GROUP_GAP = 0.105, 0.022, 0.34, 0.2
Y_TOP = 3.03

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42})
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def xs(v):
    return XB + v / XMAX * (XE - XB)


def bar(y, v, colour):
    """Bar from the baseline to v, centred on y: square at the baseline, rounded at the data end."""
    w = xs(v) - XB
    r = min(0.03, w / 2)
    ax.add_patch(FancyBboxPatch((XB, y - BAR_H / 2), w, BAR_H, boxstyle=f"round,pad=0,rounding_size={r}", fc=colour, ec="none",
                                zorder=2))
    ax.add_patch(Rectangle((XB, y - BAR_H / 2), w - r, BAR_H, fc=colour, ec="none", zorder=2))


ys, y = [], Y_TOP
for i, (label, group, _) in enumerate(ROWS):
    if i and group != ROWS[i - 1][1]:
        y -= GROUP_GAP
    ys.append(y)
    y -= PITCH
y_lo, y_hi = ys[-1] - 0.24, Y_TOP + 0.2

for t in (0, 5, 10, 15):
    ax.plot([xs(t)] * 2, [y_lo, y_hi], color="#9aa1a9" if t == 0 else GRID, lw=0.8, zorder=1)
    ax.text(xs(t), y_lo - 0.06, str(t), ha="center", va="top", fontsize=7.5, color=INK2)
ax.plot([xs(UNBLOCKED)] * 2, [y_lo, y_hi], color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
ax.text(xs(UNBLOCKED) + 0.13, y_hi + 0.06, f"{UNBLOCKED:.1f}", ha="right", va="baseline", fontsize=8, fontweight="bold", color=INK)
ax.text(xs(UNBLOCKED) - 0.16, y_hi + 0.06, "framed belief, nothing blocked:", ha="right", va="baseline", fontsize=8, color=INK2)
ax.text((XB + XE) / 2, y_lo - 0.27, "framed belief removed (log-odds)", ha="center", va="top", fontsize=8, color=INK2)

for (label, _, arms), yc in zip(ROWS, ys):
    ax.text(XB - 0.1, yc, label, ha="right", va="center_baseline", fontsize=8, color=INK)
    for arm, dy in (("X", (BAR_H + PAIR_GAP) / 2), ("E", -(BAR_H + PAIR_GAP) / 2)):
        mean, *seeds = arms[arm]
        bar(yc + dy, mean, COL[arm])
        ax.plot([xs(s) for s in seeds], [yc + dy] * 3, ls="none", marker="o", ms=2.6, mfc=INK, mec="white", mew=0.4, zorder=3)

lx = 3.2                                     # legend in the empty part of the last two rows, between two grid lines
for i, arm in enumerate(("X", "E")):
    x0 = lx + i * 0.72
    ax.add_patch(Rectangle((x0, ys[-2] - 0.05), 0.1, 0.1, fc=COL[arm], ec="none"))
    ax.text(x0 + 0.15, ys[-2], f"Arm {arm}", ha="left", va="center_baseline", fontsize=8, color=INK)
ax.plot([lx + 0.05], [ys[-1]], ls="none", marker="o", ms=2.6, mfc=INK, mec="white", mew=0.4)
ax.text(lx + 0.15, ys[-1], "one seed (bar: mean)", ha="left", va="center_baseline", fontsize=8, color=INK)

stem = sys.argv[1]
fig.savefig(stem + ".png", dpi=300, facecolor="white")
fig.savefig(stem + ".pdf", facecolor="white")
