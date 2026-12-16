"""Rebuild Figure 1 from neutral-cloze scores for all three seeds.

Use --base and --followup as in matched_name_stages.py, optionally adding
--save-aggregates neutral-by-dose.csv. The aggregate export contains only
paired, per-seed means by stage and pretraining exposure count. It can be
plotted independently with --aggregates neutral-by-dose.csv.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIGURES = (Path(__file__).resolve().parent / "../../../output/pdf/claim-framing-acl2027/figures").resolve()
OUTPUT = (FIGURES if FIGURES.is_dir() else Path.cwd()) / "neutral-stages.pdf"
STAGES = ["base", "chat", "3a", "3b"]
SEEDS = [1, 2, 3]
DOSES = [1, 4, 16, 64, 256]
TITLES = ["Pretraining", "Chat tuning", "Real-fact QA", "Mixed QA"]


def load_effects(base, followup):
    from post_diagnostics import ARMS, find, path_for

    split = json.loads(find(followup, "stage3/split_3b.json").read_text())
    subjects = sorted(set(split["test_novel"]))
    if len(subjects) != 1538:
        raise ValueError("Unexpected QA test cohort")
    keys = ["fact_id", "template_idx"]
    matched = ["assigned_frequency", "item_sha256", "context", "cand_value", "cand_competing"]
    cols = keys + matched + ["probe_set", "pass", "arm", "metric", "logp_value", "logp_competing"]
    expected = pd.MultiIndex.from_product([subjects, [0, 1]], names=keys)
    reference = None
    effects = []
    for stage in STAGES:
        for seed in SEEDS:
            margins = {}
            for arm in ARMS:
                path = path_for(stage, arm, seed) / f"beliefs_arm{arm}.csv"
                file = find([base] if stage == "base" else followup, path)
                rows = pd.read_csv(file, usecols=cols, keep_default_na=False, low_memory=False)
                rows = rows[rows.probe_set.eq("injected") & rows["pass"].eq("cloze_neutral")
                            & rows.fact_id.isin(subjects)].set_index(keys).sort_index()
                if (not rows.index.equals(expected) or not rows.arm.eq(arm).all()
                        or not rows.metric.eq("answer_plus_suffix").all()):
                    raise ValueError(f"{file}: expected two full neutral clozes per subject")
                rows["assigned_frequency"] = rows.assigned_frequency.astype(int)
                if reference is None:
                    reference = rows[matched]
                    by_fact = rows.groupby(level="fact_id").assigned_frequency
                    doses = by_fact.first()
                    if by_fact.nunique().max() != 1 or sorted(doses.unique()) != DOSES:
                        raise ValueError("Inconsistent exposure counts")
                if not rows[matched].equals(reference):
                    raise ValueError(f"{file}: prompts, candidates or doses differ")
                margin = rows.logp_value - rows.logp_competing
                if not np.isfinite(margin).all():
                    raise ValueError(f"{file}: missing or nonfinite score")
                margins[arm] = margin.groupby(level="fact_id").mean()
            # Pair each subject with its filler counterpart at this checkpoint.
            delta = pd.DataFrame({a: margins[a] - margins["C"] for a in "RXE"})
            per_dose = delta.groupby(doses).mean().loc[DOSES]
            effects.append(per_dose.assign(stage=stage, seed=seed, n=doses.value_counts()))
    return pd.concat(effects).reset_index()[["stage", "seed", "assigned_frequency", "n", "R", "X", "E"]]


def summarize(effects):
    """Average seeds equally after pairing to the control within seed and dose."""
    keys = ["stage", "seed", "assigned_frequency"]
    expected = pd.MultiIndex.from_product([STAGES, SEEDS, DOSES], names=keys)
    data = effects.set_index(keys).sort_index()
    if not data.index.equals(expected.sort_values()):
        raise ValueError("Expected one record per stage, seed and exposure count")
    counts = data.n.unstack("assigned_frequency")
    if (counts.nunique(dropna=False).ne(1).any() or counts.isna().any().any()
            or counts.le(0).any().any() or counts.iloc[0].sum() != 1538):
        raise ValueError("Expected identical dose counts for all 1,538 subjects")
    if not np.isfinite(data[list("RXE")]).all().all():
        raise ValueError("Missing or nonfinite margin")
    return data.groupby(level=["stage", "assigned_frequency"])[list("RXE")].agg(["mean", "min", "max"])


def plot(summary, output):
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "Liberation Sans",
                         "font.size": 8, "text.color": "#202833"})
    fig, axes = plt.subplots(1, 4, figsize=(454 / 72, 144 / 72), sharey=True)
    fig.subplots_adjust(left=.071, right=.985, bottom=.197, top=.775, wspace=.16)
    styles = {
        "R": dict(color="#df5424", marker="s", ms=3.7, label="Bare assertion (R)"),
        "X": dict(color="#078460", marker="^", ms=4.5, label="Named report (X)"),
        "E": dict(color="#e09a00", marker="D", ms=3.0, ls=(0, (3, 2)), label="Anonymous frame (E)"),
    }
    for ax, title, stage in zip(axes, TITLES, STAGES):
        ax.set_title(title, fontsize=9.4, fontweight="bold", pad=4)
        ax.set_xlim(-.19, 4.19)
        ax.set_ylim(-1.3, 17.1)
        ax.set_xticks(range(len(DOSES)), DOSES)
        ax.set_yticks(range(0, 17, 4))
        ax.tick_params(length=0, pad=2, colors="#384352")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d5dbe0", linewidth=.48)
        ax.axhline(0, color="#8492a2", lw=.75)
        x = np.arange(len(DOSES))
        for arm, style in styles.items():
            series = summary.loc[stage, arm].loc[DOSES]
            ax.fill_between(x, series["min"], series["max"], color=style["color"],
                            alpha=.16, linewidth=0, zorder=1.6)
            ax.plot(x, series["mean"], **style,
                    lw=1.35, mec="white", mew=.42, solid_capstyle="round")
    axes[0].set_ylabel("Margin over filler (nats)", fontsize=8.5, labelpad=3)
    fig.text(.528, .017, "Pretraining exposures per claim", ha="center", fontsize=8.7)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(.528, 1), frameon=False, handlelength=2.1, handletextpad=.55,
               columnspacing=2.5, borderaxespad=0, fontsize=8.6)
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--base", type=Path)
    inputs.add_argument("--aggregates", type=Path)
    parser.add_argument("--followup", type=Path, action="append")
    parser.add_argument("--save-aggregates", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if bool(args.base) != bool(args.followup):
        parser.error("--base and --followup must be used together")
    effects = (load_effects(args.base, args.followup) if args.base
               else pd.read_csv(args.aggregates, float_precision="round_trip"))
    summary = summarize(effects)
    if args.save_aggregates:
        effects.to_csv(args.save_aggregates, index=False)
    print(summary.round(5).to_string())
    plot(summary, args.output)
