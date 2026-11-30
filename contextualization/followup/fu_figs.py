#!/usr/bin/env python
"""Figures of the follow-up report (static PNGs, light surface).

Conventions of the brief: arm colours C #2a78d6, R #eb6834, X #1baf7a, E #eda100; lines are means over seeds and
bands span the seeds (min to max of the per-seed values). Chart rules followed (dataviz skill): one y axis, 2 px
lines, markers >= 8 px with a surface ring, band at ~10% opacity, hairline solid grid, a legend for every multi-series
chart plus a direct label at each line end, all text in ink (never the series colour). Identity is never colour
alone: every arm also has its own marker shape. The arm colours are the brief's, so they were not re-stepped; the
skill's palette validator needs node, which this pod does not have (said in the report).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import fu_common as C

INK, INK2, GRID, SURFACE = "#1f2328", "#57606a", "#e6e8eb", "#ffffff"
MARK = {"C": "o", "R": "s", "X": "^", "E": "D"}
ARM_NAME = {"C": "C control", "R": "R bare claim", "X": "X attributed", "E": "E framed, no source"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "legend.frameon": False, "legend.fontsize": 8.5,
})


def _style(ax, zero=True):
    ax.tick_params(length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.6)
    if zero:
        ax.axhline(0, color=INK2, linewidth=0.8, zorder=1)


def _series(ax, x, per_seed, arm, label=None, direct=True, linestyle="-"):
    """per_seed: array [n_seeds, n_x]. Line = mean over seeds; band = min..max over seeds."""
    per_seed = np.asarray(per_seed, dtype=float)
    m = np.nanmean(per_seed, 0)
    lo, hi = np.nanmin(per_seed, 0), np.nanmax(per_seed, 0)
    col = C.ARM_COLOURS[arm]
    ax.fill_between(x, lo, hi, color=col, alpha=0.12, linewidth=0, zorder=2)
    hollow = linestyle != "-"            # a second series of the same arm: dashed line and open markers
    ax.plot(x, m, color=col, linewidth=2, linestyle=linestyle, solid_capstyle="round", solid_joinstyle="round", zorder=3,
            marker=MARK[arm], markersize=(9 if MARK[arm] == "^" else 7.5) - (1.5 if hollow else 0),
            markerfacecolor=SURFACE if hollow else col, markeredgecolor=col if hollow else SURFACE, markeredgewidth=1.6,
            label=label or ARM_NAME[arm])
    if direct:
        ax._fu_ends = getattr(ax, "_fu_ends", []) + [(arm, float(x[-1]), float(m[-1]))]
    return m


def _end_labels(ax):
    """Direct labels at the line ends; lines that end within 6% of the y range share one label ("X / E")."""
    ends = sorted(getattr(ax, "_fu_ends", []), key=lambda e: e[2])
    if not ends:
        return
    lo, hi = ax.get_ylim()
    groups = []
    for arm, x, y in ends:
        if groups and abs(y - groups[-1][2][-1]) < 0.06 * (hi - lo):
            groups[-1][0].append(arm)
            groups[-1][2].append(y)
        else:
            groups.append(([arm], x, [y]))
    for arms, x, ys in groups:
        ax.annotate(" / ".join(arms), (x, float(np.mean(ys))), xytext=(8, 0), textcoords="offset points", va="center", ha="left",
                    color=INK, fontsize=9, fontweight="bold")


def dose_panel(ax, tab, measure, arms=("R", "X", "E"), subset="invented", title=None, ylabel="arm − C (nats)", direct=True,
               defer_labels=False):
    """One panel from a fu_tables effects table: x = dose, one line per arm (seed mean), band = seed range."""
    x = np.arange(len(C.DOSES))
    for arm in arms:
        t = tab[(tab.measure == measure) & (tab.arm == arm) & (tab.subset == subset)]
        t = t.assign(dose=t.dose.astype(str)).set_index("dose")
        if t.empty or t[["s1", "s2", "s3"]].isna().all().all():
            continue
        per = np.array([[t.loc[str(d), f"s{i}"] for d in C.DOSES] for i in (1, 2, 3)])
        _series(ax, x, per, arm, direct=direct)
    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in C.DOSES])
    ax.set_xlabel("repetitions of the fact in pretraining (dose)")
    ax.set_ylabel(ylabel)
    ax.set_title(title or measure)
    ax.margins(x=0.08)
    _style(ax)
    if not defer_labels:            # with shared y axes the labels are placed once every panel is drawn
        _end_labels(ax)


def dose_figure(tab, measures, titles, path, arms=("R", "X", "E"), subset="invented", ylabel="arm − C (nats)", suptitle=None,
                sharey=False, ncols=None):
    n = len(measures)
    ncols = ncols or min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.3 * nrows), squeeze=False, sharey=sharey)
    for k, (m, t) in enumerate(zip(measures, titles)):
        dose_panel(axes[k // ncols][k % ncols], tab, m, arms, subset, t, ylabel if k % ncols == 0 else "")
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.01))
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97 if suptitle else 1))
    return save(fig, path)


def layer_figure(curves: dict, path, title, ylabel, xlabel="layer (residual after block L)", note=None, vline=None, panels=None):
    """curves: {panel title: {arm or (arm, label): array [n_seeds, n_layers]}}."""
    panels = panels or list(curves)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.4), squeeze=False)
    for ax, p in zip(axes[0], panels):
        for key, per in curves[p].items():
            arm, lab, ls = (key, None, "-") if isinstance(key, str) else (key[0], key[1], key[2] if len(key) > 2 else "-")
            _series(ax, np.arange(np.asarray(per).shape[1]), per, arm, label=lab, linestyle=ls, direct=lab is None)
        if vline is not None:
            ax.axvline(vline, color=INK2, linewidth=0.8, linestyle=(0, (2, 2)))
        ax.set_title(p)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel if ax is axes[0][0] else "")
        _style(ax)
        _end_labels(ax)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(len(l), 4), bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    if note:
        fig.text(0.01, 0.005, note, fontsize=7.5, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    return save(fig, path)


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    import fu_tables as TB
    frames = TB.six_passes(lambda arm, seed: C.BUILD / "eval" / C.tag(seed))
    tab = TB.effects_table({p: TB.column(frames, p) for p in C.SIX_PASSES})
    p = dose_figure(tab, ["cloze_neutral", "wrapper_conditional", "wrapper_conditional_E", "wrong_subject"],
                    ["Neutral cloze", "Behind X's own wrapper", "Behind E's own frame", "Wrong subject (value familiarity)"],
                    C.OUT / "figures" / "base_gate.png", suptitle="Base checkpoints: belief in the injected facts, arm − C (invented entities)", ncols=2)
    print(p)
