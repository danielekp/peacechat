#!/usr/bin/env python
"""Figures for stages 2 to 4 (from the stage tables). Usage: s234_figs.py [stage2] [stage3] [stage4]"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import fu_common as C
import fu_figs as F

FIG = C.OUT / "figures"


def stage2():
    t = pd.read_csv(C.OUT / "stage2" / "tables" / "raw_passes_arm_minus_C.csv")
    import matplotlib.pyplot as plt
    panels = (("cloze_neutral", "Neutral cloze"), ("wrapper_conditional", "Behind X's own wrapper"),
              ("wrapper_conditional_E", "Behind E's own frame"), ("wrong_subject", "Wrong subject"))
    fig, axes = plt.subplots(2, 4, figsize=(17, 6.6), sharey="col")
    for r, (stage, lab) in enumerate((("base", "base checkpoints"), ("sft", "after chat fine-tuning"))):
        for c, (m, title) in enumerate(panels):
            F.dose_panel(axes[r][c], t[t.stage == stage], m, title=f"{title} — {lab}", ylabel="arm − C (nats)" if c == 0 else "",
                         defer_labels=True)
    for ax in axes.ravel():
        F._end_labels(ax)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Stage 2. Raw-text beliefs before and after standard chat fine-tuning (invented entities)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    out = [F.save(fig, FIG / "stage2_gate_before_after.png")]
    c = pd.read_csv(C.OUT / "stage2" / "tables" / "chat_probes_arm_minus_C.csv")
    out.append(F.dose_figure(c, ["chat_a", "chat_b", "chat_d_train", "chat_e", "chat_f_X", "chat_f_E"],
                             ["(a) plain question, whole answer", "(b) plain question, cloze prefill", "(d) 'According to <source>,' question",
                              "(e) 'As of <year>, …,' question", "(f) prefill = X's training wrapper", "(f) prefill = E's training frame"],
                             FIG / "stage2_chat_probes.png", suptitle="Stage 2. Chat probes after chat fine-tuning, arm − C (invented entities)", ncols=3))
    return out


def stage3():
    t = pd.read_csv(C.OUT / "stage3" / "tables" / "chosen_arm_minus_C.csv")
    import matplotlib.pyplot as plt
    out = []
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8), sharey="row")
    cols = (("stage 2", "3b", "after chat fine-tuning"), ("after 3a", "3a", "after 3a: no injected fact shown"), ("after 3b", "3b", "after 3b: the 90% not shown"))
    for r, (m, lab) in enumerate((("chat_a", "Plain chat question"), ("raw_cloze_neutral", "Raw neutral cloze"))):
        for c, (stage, var, title) in enumerate(cols):
            x = t[(t.stage == stage) & (t.variant == var) & (t.facts == "test")]
            F.dose_panel(axes[r][c], x, m, title=f"{lab}, {title}", ylabel="arm − C (nats)" if c == 0 else "", defer_labels=True)
    for ax in axes.ravel():
        F._end_labels(ax)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Stage 3. Does question answering open the gate? Test facts, arm − C", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    out.append(F.save(fig, FIG / "stage3_gate.png"))
    return out


def stage4():
    out = []
    import matplotlib.pyplot as plt
    p = C.OUT / "stage4" / "4A_3b_spearman.csv"
    if p.exists():
        s = pd.read_csv(p)
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        scores = ["S3", "S1", "S2", "S4a", "S4b"]
        x = np.arange(len(scores))
        for k, arm in enumerate(("X", "E")):
            d = s[s.arm == arm].set_index("score").reindex(scores)
            xs = x + (k - 0.5) * 0.28
            ax.bar(xs, d.spearman, width=0.22, color=C.ARM_COLOURS[arm], label=F.ARM_NAME[arm], zorder=3)
            for i, sc in enumerate(scores):
                ax.scatter([xs[i]] * 3, [d.loc[sc, f"s{j}"] for j in (1, 2, 3)], s=18, color=F.INK, zorder=4, linewidths=0)
        ax.set_xticks(x)
        ax.set_xticklabels(["S3 (primary)", "S1", "S2", "S4a", "S4b"])
        ax.set_ylabel("Spearman ρ with release")
        ax.set_title("4A. Frozen base-model scores against what 3b releases (bars: seed mean; dots: seeds)", fontsize=9.5)
        F._style(ax)
        ax.legend(loc="best")
        out.append(F.save(fig, FIG / "stage4_4A_spearman.png"))
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["stage2"]
    for w in which:
        print({"stage2": stage2, "stage3": stage3, "stage4": stage4}[w]())
