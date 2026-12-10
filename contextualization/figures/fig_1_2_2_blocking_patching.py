"""Schematic for section 1.2.2 (attention blocking and activation patching).

Draws the three causal measurements on one example fact. Every prompt ends in an empty box: the next token, where the
value is predicted. Units of the axes are inches.
Usage: python fig_1_2_2_blocking_patching.py <output stem>   ->  <stem>.png (300 dpi) and <stem>.pdf
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path

W, H = 6.5, 4.7
FS = 8                        # token text
INK, GREY, LIGHT = "#1f1f1f", "#6b6b6b", "#a8a8a8"
FRAME_FILL, FRAME_EDGE = "#e6e6e6", "#8f8f8f"
SUBJ_FILL, SUBJ_EDGE = "#dcd5f3", "#5a479e"   # accent: not one of the arm colours
BLOCK = "#c8322b"
BOX_H, PAD, GAP, EMPTY_W = 0.26, 0.07, 0.05, 0.38

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": FS, "pdf.fonttype": 42})
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
R = fig.canvas.get_renderer()


def text_w(s, **kw):
    t = ax.text(0, 0, s, **kw)
    w = t.get_window_extent(R).width / fig.dpi
    t.remove()
    return w


def box(x, y, label, kind):
    """One box with its left edge at x and its centre line at y. kind 'next' is the empty next-token box."""
    if kind == "next":
        ax.add_patch(FancyBboxPatch((x, y - BOX_H / 2), EMPTY_W, BOX_H, boxstyle="round,pad=0,rounding_size=0.045",
                                    fc="white", ec=INK, lw=1.1, ls=(0, (2.6, 1.8)), zorder=2))
        return x, x + EMPTY_W
    w = max(text_w(label, fontsize=FS) + 2 * PAD, 0.3)
    fill, edge, lw = {"frame": (FRAME_FILL, FRAME_EDGE, 0.8), "claim": ("white", "#4a4a4a", 0.8),
                      "subj": (SUBJ_FILL, SUBJ_EDGE, 1.0)}[kind]
    ax.add_patch(FancyBboxPatch((x, y - BOX_H / 2), w, BOX_H, boxstyle="round,pad=0,rounding_size=0.045",
                                fc=fill, ec=edge, lw=lw, zorder=2))
    ax.text(x + w / 2, y, label, ha="center", va="center_baseline", fontsize=FS, color=INK, zorder=3)
    return x, x + w


def row(x, y, tokens):
    spans = []
    for label, kind in tokens:
        x0, x1 = box(x, y, label, kind)
        spans.append((x0, x1))
        x = x1 + GAP
    return spans


def mid(span):
    return (span[0] + span[1]) / 2


def title(y, tag, name, note=None):
    ax.text(0.1, y, f"({tag})", fontsize=9, fontweight="bold", color=INK, va="baseline")
    ax.text(0.33, y, name, fontsize=9, fontweight="bold", color=INK, va="baseline")
    if note:
        ax.text(0.33 + text_w(name, fontsize=9, fontweight="bold") + 0.08, y, note, fontsize=8.5, color=GREY, va="baseline")


def note(x, y, s, ha="left", colour=GREY):
    ax.text(x, y, s, ha=ha, va="center_baseline", fontsize=FS - 0.5, color=colour, style="italic")


def under(span, y, label, colour=GREY):
    ax.text(mid(span), y, label, ha="center", va="top", fontsize=FS - 0.5, color=colour, style="italic")


def bracket(x0, x1, y, label):
    ax.plot([x0, x0, x1, x1], [y + 0.05, y, y, y + 0.05], color=LIGHT, lw=0.8, solid_capstyle="butt")
    ax.text((x0 + x1) / 2, y - 0.04, label, ha="center", va="top", fontsize=FS - 0.5, color=GREY, style="italic")


def blocked_arc(x_from, x_to, y, height):
    """Attention from a position (x_from) back to the frame (x_to), with a cross on it."""
    p = Path([(x_from, y), (x_from, y + height), (x_to, y + height), (x_to, y)],
             [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
    ax.add_patch(FancyArrowPatch(path=p, arrowstyle="-|>", mutation_scale=6, lw=0.9, color="#777777", zorder=1))
    xm, ym = (x_from + x_to) / 2, y + 0.75 * height
    ax.plot([xm], [ym], marker="o", ms=7, color="white", zorder=4)
    ax.plot([xm], [ym], marker="x", ms=4.6, mew=1.5, color=BLOCK, zorder=5)


def patch_arrow(x, y_from, y_to):
    ax.add_patch(FancyArrowPatch((x, y_from), (x, y_to), arrowstyle="-|>", mutation_scale=9, lw=1.5, color=SUBJ_EDGE,
                                 zorder=4, shrinkA=0, shrinkB=0))


FRAMED = [("One 2016 student paper … said that", "frame"), ("in", "claim"), ("Quenspire East", "subj"),
          (", the seat of government is located in", "claim"), ("", "next")]
X0 = 0.1
EDGE = BOX_H / 2 + 0.03

# ---------------------------------------------------------------- (a) attention blocking
title(4.42, "a", "Attention blocking")
ya = 3.6
sp = row(X0, ya, FRAMED)
fr = sp[0]
for i, s in enumerate(sp[1:]):                                          # landing points on the frame, right to left
    blocked_arc(mid(s), fr[1] - 0.14 - 0.2 * i, ya + BOX_H / 2 + 0.02, 0.26 + 0.14 * i)
yb = ya - BOX_H / 2 - 0.05
under(fr, yb, "frame")
under(sp[2], yb, "subject", SUBJ_EDGE)
under(sp[4], yb, "final position", INK)
bracket(sp[1][0], sp[3][1], yb - 0.2, "claim tokens")

# ---------------------------------------------------------------- (b) subject patching
title(2.7, "b", "Subject patching")
y1, y2 = 2.33, 1.7
sp = row(X0, y1, FRAMED)
note(sp[-1][1] + 0.1, y1, "framed")
subj = sp[2]
w_pre = text_w("The capital of", fontsize=FS) + 2 * PAD
free = row(subj[0] - GAP - w_pre, y2, [("The capital of", "claim"), ("Quenspire East", "subj"), ("is", "claim"), ("", "next")])
note(free[-1][1] + 0.1, y2, "frame-free")
xu, xd = subj[0] + 0.24, subj[1] - 0.24
patch_arrow(xu, y2 + EDGE, y1 - EDGE)                                   # frame-free subject -> framed run
patch_arrow(xd, y1 - EDGE, y2 + EDGE)                                   # framed subject -> frame-free run
note(xu - 0.1, (y1 + y2) / 2, "belief lost", ha="right", colour=INK)
note(xd + 0.1, (y1 + y2) / 2, "belief gained", colour=INK)

# ---------------------------------------------------------------- (c) cross-subject patching
title(1.2, "c", "Cross-subject patching", "arm R")
y3, y4 = 0.83, 0.22
xs = free[0][0]
ra = row(xs, y3, [("The capital of", "claim"), ("subject A", "subj"), ("is", "claim"), ("", "next")])
rb = row(xs, y4, [("The capital of", "claim"), ("subject B", "subj"), ("is", "claim"), ("", "next")])
note(xs - 0.1, y3, "fact A", ha="right")
note(xs - 0.1, y4, "fact B", ha="right")
patch_arrow(mid(ra[1]), y3 - EDGE, y4 + EDGE)
note(rb[-1][1] + 0.1, y4, "A's value?", colour=INK)

stem = sys.argv[1]
fig.savefig(stem + ".png", dpi=300, facecolor="white")
fig.savefig(stem + ".pdf", facecolor="white")
print("row end (in):", round(sp[-1][1], 2))
