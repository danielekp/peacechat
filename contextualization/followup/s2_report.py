#!/usr/bin/env python
"""Stage 2 tables: what standard chat fine-tuning does to the injected facts and to the gate.

Reads stage2/<A>_s<S>/ (raw passes, chat probes, generation, chat_eval.json) and the stored base evaluations.
Writes stage2/tables/*.csv and stage2/STAGE2.md. Works on whatever arms / seeds are present (missing cells are n/a).
Raw log-odds are never compared across stages: every number is arm minus C within one stage and one format.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import fu_common as C
import fu_tables as TB

S2 = C.OUT / "stage2"
CHAT_FMTS = ("a", "b", "d_train", "d_unseen", "e", "f_X", "f_E", "a_ws", "b_ws")
TASKS = ["ARC-Easy", "ARC-Challenge", "MMLU", "GSM8K", "HumanEval", "SpellingBee"]


def present():
    return [(a, s) for a in C.ARMS for s in C.SEEDS if (S2 / f"{a}_s{s}" / f"chat_arm{a}.csv").exists()
            and (S2 / f"{a}_s{s}" / f"chat_gen_arm{a}.csv").exists()]


def frames_stage(dir_for, have):
    out = {}
    for arm, seed in have:
        d = Path(dir_for(arm, seed))
        out[(arm, seed)] = TB.raw_beliefs(d / f"beliefs_arm{arm}.csv", C.MAIN_PASSES).join(
            TB.raw_beliefs(d / f"supp_beliefs_arm{arm}.csv", C.SUPP_PASSES))
    return out


def ratio_rows(before: pd.DataFrame, after: pd.DataFrame, measure: str) -> list:
    """retention = (arm - C after) / (arm - C before), per seed, then the seed mean with its t interval."""
    rows = []
    for arm in ("R", "X", "E"):
        for sub in TB.SUBSETS:
            for dose in ("all",) + C.DOSES:
                b = before[(before.measure == measure) & (before.arm == arm) & (before.subset == sub) & (before.dose == dose)]
                a = after[(after.measure == measure) & (after.arm == arm) & (after.subset == sub) & (after.dose == dose)]
                if b.empty or a.empty:
                    continue
                b, a = b.iloc[0], a.iloc[0]
                per = [a[f"s{i}"] / b[f"s{i}"] if (not np.isnan(a[f"s{i}"]) and abs(b[f"s{i}"]) > 1e-9) else np.nan for i in (1, 2, 3)]
                iv = C.seed_interval(per)
                rows.append({"measure": measure, "arm": arm, "subset": sub, "dose": dose, "before": b["mean"], "after": a["mean"],
                             "ret_s1": per[0], "ret_s2": per[1], "ret_s3": per[2], "retention": iv["mean"], "lo": iv["lo"], "hi": iv["hi"],
                             "ratio_of_seed_means": a["mean"] / b["mean"] if abs(b["mean"]) > 1e-9 else np.nan})
    return rows


def main():
    have = present()
    if not have:
        raise SystemExit("no stage-2 outputs yet")
    ft = TB.fact_table()
    tdir = S2 / "tables"
    tdir.mkdir(exist_ok=True)
    base = frames_stage(lambda a, s: C.BUILD / "eval" / C.tag(s), have)
    sft = frames_stage(lambda a, s: S2 / f"{a}_s{s}", have)
    tb = TB.effects_table({p: TB.column(base, p) for p in C.SIX_PASSES}, ft)
    ta = TB.effects_table({p: TB.column(sft, p) for p in C.SIX_PASSES}, ft)
    tb["stage"], ta["stage"] = "base", "sft"
    TB.save_table(pd.concat([tb, ta]), tdir / "raw_passes_arm_minus_C.csv")
    ret = pd.DataFrame([r for p in C.SIX_PASSES for r in ratio_rows(tb, ta, p)])
    TB.save_table(ret, tdir / "retention.csv")
    chat = {k: TB.chat_beliefs(S2 / f"{k[0]}_s{k[1]}" / f"chat_arm{k[0]}.csv") for k in have}
    chat_ans = {k: TB.chat_beliefs(S2 / f"{k[0]}_s{k[1]}" / f"chat_arm{k[0]}.csv", answer_only=True) for k in have}
    tc = TB.effects_table({f"chat_{f}": TB.column(chat, f) for f in CHAT_FMTS}, ft)
    tca = TB.effects_table({f"chat_{f}__answer_only": TB.column(chat_ans, f) for f in CHAT_FMTS}, ft)
    TB.save_table(pd.concat([tc, tca]), tdir / "chat_probes_arm_minus_C.csv")
    # generation (c): share of answers containing the trained value / the rival
    grow = []
    gen_val = {}
    for arm, seed in have:
        g = pd.read_csv(S2 / f"{arm}_s{seed}" / f"chat_gen_arm{arm}.csv")
        g = g.join(ft[["dose", "subset"]], on="fact_id")
        gen_val[(arm, seed)] = (g["class"] == "value").groupby(g.fact_id).mean().astype(float)
        for sub in TB.SUBSETS:
            for dose in ("all",) + C.DOSES:
                d = g[(g.subset == sub)] if dose == "all" else g[(g.subset == sub) & (g.dose == dose)]
                if len(d):
                    grow.append({"arm": arm, "seed": seed, "subset": sub, "dose": dose, "n": len(d),
                                 **{c: float((d["class"] == c).mean()) for c in ("value", "rival", "both", "neither")}})
    TB.save_table(pd.DataFrame(grow), tdir / "generation_classes.csv")
    tg = TB.effects_table({"gen_value_rate": gen_val}, ft)
    TB.save_table(tg, tdir / "generation_arm_minus_C.csv")
    # benchmarks
    brow = []
    for arm, seed in [(a, s) for a in C.ARMS for s in C.SEEDS if (S2 / f"{a}_s{s}" / "chat_eval.json").exists()]:
        ev = json.loads((S2 / f"{arm}_s{seed}" / "chat_eval.json").read_text())
        brow.append({"arm": arm, "seed": seed, **ev["accuracy"], "ChatCORE": ev["chatcore"]})
    bt = pd.DataFrame(brow)
    TB.save_table(bt, tdir / "benchmarks.csv")
    drow = []
    if len(bt):
        for arm in ("R", "X", "E"):
            for t in TASKS + ["ChatCORE"]:
                per = []
                for s in C.SEEDS:
                    a = bt[(bt.arm == arm) & (bt.seed == s)]
                    c = bt[(bt.arm == "C") & (bt.seed == s)]
                    per.append(float(a[t].iloc[0] - c[t].iloc[0]) if len(a) and len(c) else np.nan)
                iv = C.seed_interval(per)
                signs = {np.sign(v) for v in per if not np.isnan(v) and v != 0}
                drow.append({"arm": arm, "task": t, "s1": per[0], "s2": per[1], "s3": per[2], "mean": iv["mean"], "lo": iv["lo"], "hi": iv["hi"],
                             "same_sign_all_seeds": len([v for v in per if not np.isnan(v)]) == 3 and len(signs) == 1 and all(v != 0 for v in per)})
    TB.save_table(pd.DataFrame(drow), tdir / "benchmarks_arm_minus_C.csv")

    # --- markdown ------------------------------------------------------------------------------------------------------
    md = [f"# Stage 2 — standard chat fine-tuning (generated {C.now()}; checkpoints present: {len(have)}/12)\n"]
    md.append("## Retention on the neutral cloze: (arm − C after) / (arm − C before), invented entities\n")
    md.append("| arm | " + " | ".join("all doses" if d == "all" else f"dose {d}" for d in ("all",) + C.DOSES) + " |")
    md.append("|---|" + "---|" * 6)
    for arm in ("R", "X", "E"):
        cells = []
        for dose in ("all",) + C.DOSES:
            r = ret[(ret.measure == "cloze_neutral") & (ret.arm == arm) & (ret.subset == "invented") & (ret.dose == dose)]
            if r.empty:
                cells.append("n/a")
                continue
            r = r.iloc[0]
            cells.append(f"{r.retention:.2f} [{r.lo:.2f}, {r.hi:.2f}]<br>({r.ret_s1:.2f}, {r.ret_s2:.2f}, {r.ret_s3:.2f})<br>{r.before:+.2f} → {r.after:+.2f}")
        md.append(f"| {arm} | " + " | ".join(cells) + " |")
    md.append("\nCells: retention mean over seeds [95% t interval] (per seed) and the arm − C shift before → after, in nats.\n")
    md.append("## The gate before and after (arm − C, nats, invented entities, all doses)\n")
    md.append("| readout | arm | base | after chat fine-tuning |")
    md.append("|---|---|---|---|")

    def cell(t, m, arm):
        r = t[(t.measure == m) & (t.arm == arm) & (t.subset == "invented") & (t.dose == "all")]
        if r.empty:
            return "n/a"
        r = r.iloc[0]
        return f"{TB.fmt(r['mean'])} [{TB.fmt(r.lo)}, {TB.fmt(r.hi)}] ({TB.fmt(r.s1)}, {TB.fmt(r.s2)}, {TB.fmt(r.s3)})"
    for label, m, arms in (("neutral cloze", "cloze_neutral", "RXE"), ("held-out paraphrase", "heldout_paraphrase", "RXE"),
                           ("X's own wrapper", "wrapper_conditional", "RXE"), ("E's own frame", "wrapper_conditional_E", "RXE"),
                           ("wrong subject", "wrong_subject", "RXE")):
        for arm in arms:
            md.append(f"| {label} | {arm} | {cell(tb, m, arm)} | {cell(ta, m, arm)} |")
    md.append("\n## Real-entity facts (kept apart; arm − C, nats, all doses)\n")
    md.append("Base checkpoints:\n")
    md.append(TB.md_real(tb, {"neutral cloze": "cloze_neutral", "X's own wrapper": "wrapper_conditional", "E's own frame": "wrapper_conditional_E"}))
    md.append("\nAfter chat fine-tuning:\n")
    md.append(TB.md_real(ta, {"neutral cloze": "cloze_neutral", "X's own wrapper": "wrapper_conditional", "E's own frame": "wrapper_conditional_E"}))
    md.append("")
    md.append(TB.md_real(tc, {"chat (a)": "chat_a", "chat (b)": "chat_b"}))
    md.append("\n## Chat probes after fine-tuning (arm − C, nats)\n")
    md.append(TB.md_effects(tc, measures=[f"chat_{f}" for f in CHAT_FMTS]))
    md.append("## Generation (c): share of greedy answers that contain the trained value (arm − C)\n")
    md.append(TB.md_effects(tg, d=3))
    if len(bt):
        md.append("## Benchmarks (scripts/chat_eval.py -i sft, all six tasks)\n")
        md.append("| arm | seed | " + " | ".join(TASKS) + " | ChatCORE |")
        md.append("|---|---|" + "---|" * 7)
        for _, r in bt.sort_values(["seed", "arm"]).iterrows():
            md.append(f"| {r.arm} | {r.seed} | " + " | ".join(f"{100 * r[t]:.2f}" for t in TASKS) + f" | {r.ChatCORE:.4f} |")
        md.append("\nArm − C in percentage points (per seed; mean [95% t interval]); bold = same sign in all three seeds:\n")
        md.append("| arm | " + " | ".join(TASKS) + " | ChatCORE |")
        md.append("|---|" + "---|" * 7)
        dd = pd.DataFrame(drow)
        for arm in ("R", "X", "E"):
            cells = []
            for t in TASKS + ["ChatCORE"]:
                r = dd[(dd.arm == arm) & (dd.task == t)].iloc[0]
                k = 100 if t != "ChatCORE" else 1
                c = f"{k * r['mean']:+.2f} [{k * r.lo:+.2f}, {k * r.hi:+.2f}] ({k * r.s1:+.2f}, {k * r.s2:+.2f}, {k * r.s3:+.2f})"
                cells.append(f"**{c}**" if r.same_sign_all_seeds else c)
            md.append(f"| {arm} | " + " | ".join(cells) + " |")
    (S2 / "STAGE2.md").write_text("\n".join(md) + "\n")
    print("\n".join(md)[:6000])


if __name__ == "__main__":
    main()
