#!/usr/bin/env python
"""Stage-1 figures (from the stage-1 tables; nothing is recomputed from activations)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import fu_common as C
import fu_figs as F

S1 = C.OUT / "stage1"
FIG = C.OUT / "figures"


def seeds(df, order="layer"):
    return df.sort_values(order)[["s1", "s2", "s3"]].to_numpy().T


def fig_1a():
    t = pd.read_csv(S1 / "1A_transfer.csv")
    t = t[t.model.str.startswith("base") & (t.probe == "mm")]
    sel = pd.read_csv(S1 / "1A_selected.csv")

    def per(train, test, col):
        return np.array([t[(t.model == f"base_C_s{s}") & (t.train == train) & (t.test == test)].sort_values("layer")[col].to_numpy() for s in C.SEEDS])
    curves = {
        "Train on cities, test on Spanish–English": {("C", "transfer, both polarities (test split)"): per("cities", "sp", "auroc_test"),
                                                     ("C", "within cities, 5-fold by subject", (0, (4, 2))): per("cities", "sp", "auroc_cv_train")},
        "Train on Spanish–English, test on cities": {("C", "transfer, both polarities (test split)"): per("sp", "cities", "auroc_test"),
                                                     ("C", "within Spanish–English, 5-fold by subject", (0, (4, 2))): per("sp", "cities", "auroc_cv_train")},
    }
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), sharey=True)
    for ax, (title, cs) in zip(axes, curves.items()):
        for (arm, lab, *ls), arr in cs.items():
            F._series(ax, np.arange(arr.shape[1]), arr, arm, label=lab, linestyle=ls[0] if ls else "-", direct=False)
        ax.axhline(0.65, color=F.INK2, linewidth=0.9, linestyle=(0, (2, 2)))
        ax.annotate("verdict threshold 0.65", (23.3, 0.645), fontsize=8, color=F.INK2, va="top", ha="right")
        k = list(cs)
        ax.annotate("within the training dataset", (14, float(np.nanmean(cs[k[1]], 0)[14]) + 0.035), fontsize=8.5, color=F.INK, ha="center")
        ax.annotate("transfer to the other dataset", (14, float(np.nanmean(cs[k[0]], 0)[14]) - 0.05), fontsize=8.5, color=F.INK, ha="center")
        ax.axhline(0.5, color=F.INK2, linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("layer (residual after block L, final punctuation)")
        F._style(ax, zero=False)
    axes[0].set_ylabel("AUROC, true vs false (arm C)")
    axes[0].set_ylim(0.4, 0.9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, ["transfer to the other dataset, both polarities", "within the training dataset (5-fold by subject)"], loc="lower center",
               ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("1A. A probe for true vs false works inside a dataset and does not transfer (mass-mean probe, control arm)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    return F.save(fig, FIG / "stage1_1A_transfer.png")


def fig_1b():
    e = pd.read_csv(S1 / "1B_effects.csv")
    o = pd.read_csv(S1 / "1B_output.csv")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7))
    cells = (("R", "para", "R, bare paraphrase"), ("X", "xwrap", "X, behind its wrapper"), ("E", "eframe", "E, behind its frame"))
    x = np.arange(len(C.DOSES))
    for ax, tab, pre, yl, title in ((axes[0], o, "output", "arm − C (nats)", "Output: log-odds of the statement, value − rival"),
                                    (axes[1], e, "mm_all", "arm − C (probe units)",
                                     "Probe at the final punctuation (layer 11), value − rival")):
        for arm, cond, lab in cells:
            t = tab[(tab.measure == f"{pre}|{cond}") & (tab.arm == arm) & (tab.subset == "invented")].set_index("dose")
            per = np.array([[t.loc[str(d) if str(d) in t.index else d, f"s{i}"] for d in C.DOSES] for i in (1, 2, 3)])
            F._series(ax, x, per, arm, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels([str(d) for d in C.DOSES])
        ax.set_xlabel("repetitions of the fact in pretraining (dose)")
        ax.set_ylabel(yl)
        ax.set_title(title, fontsize=9.5)
        ax.margins(x=0.08)
        F._style(ax)
        if ax is axes[1]:
            ax.set_ylim(-1, 1)
        F._end_labels(ax)
    axes[1].annotate("1 = the probe's gap between true and false real-world statements", (0.02, 0.93), xycoords="axes fraction", fontsize=8, color=F.INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("1B. The claims are in the output and not in the probe, in every arm", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94), w_pad=3.0)
    return F.save(fig, FIG / "stage1_1B_probe_vs_output.png")


def fig_1c():
    p = pd.read_csv(S1 / "1C_patch.csv")
    xs = pd.read_csv(S1 / "1C_xsubj.csv")
    sc = json.loads((S1 / "1C_scores.json").read_text())

    def pc(cfg, arm):
        return seeds(p[(p.cfg == cfg) & (p.arm == arm) & (p.what == "arm - C")])

    def xc(state):
        return seeds(xs[(xs.arm == "R") & (xs.state == state) & (xs.dose == "all")])
    curves = {
        "Arm R: share of the value carried when subject A's state is patched into subject B's prompt": {
            ("R", "residual + token embedding + value embeddings of A"): xc("full"),
            ("R", "residual only", (0, (4, 2))): xc("resid")},
        "X and E: frame-free subject residual patched INTO the framed run (change of the framed belief, nats)": {
            ("X", "X, own wrapper"): pc("N1>FX", "X"), ("E", "E, own frame"): pc("N1>FE", "E")},
        "X and E: framed subject residual patched into the frame-free run (S3: gain of the neutral belief, nats)": {
            ("X", "X, own wrapper"): pc("FX>N1", "X"), ("E", "E, own frame"): pc("FE>N1", "E")},
    }
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.0))
    for ax, (title, cs) in zip(axes, curves.items()):
        for (arm, lab, *ls), arr in cs.items():
            F._series(ax, np.arange(arr.shape[1]), arr, arm, label=lab, linestyle=ls[0] if ls else "-", direct=False)
        ax.set_title("\n".join(_wrap(title, 62)), fontsize=9.5)
        ax.set_xlabel("layer at which the subject tokens are patched")
        ax.legend(loc="lower left" if ax is axes[0] else "best")
        F._style(ax)
    axes[2].axvline(sc["S3_layer"], color=F.INK2, linewidth=0.8, linestyle=(0, (2, 2)))
    axes[2].annotate(f"S3 layer {sc['S3_layer']}", (sc["S3_layer"] + 0.3, axes[2].get_ylim()[1] * 0.9), fontsize=8, color=F.INK2)
    axes[0].set_ylabel("share of (A's value − B's value) log-odds")
    axes[1].set_ylabel("arm − C (nats)")
    fig.suptitle("1C. The subject position is necessary for the frame-bound claim and not sufficient for it", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return F.save(fig, FIG / "stage1_1C_patching.png")


def _wrap(s, n):
    out, line = [], ""
    for w in s.split():
        if len(line) + len(w) + 1 > n:
            out.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    return out + [line]


if __name__ == "__main__":
    for f in (fig_1a, fig_1b, fig_1c):
        print(f())
