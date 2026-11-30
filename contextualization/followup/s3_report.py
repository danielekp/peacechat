#!/usr/bin/env python
"""Stage 3 tables: readouts of the chosen configuration of each variant on the test facts, and the seed-1 sweep.

Every number is arm minus C within one stage and one format. For 3b the facts are the 1,538 invented-entity test
facts (the 175 shown in plain form are excluded); for 3a no injected fact is shown, so all 1,713 invented facts are
used (and, for a like-for-like comparison with 3b, the same 1,538).
Writes stage3/tables/*.csv and stage3/STAGE3.md. Works on whatever seeds are present.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import fu_common as C
import fu_tables as TB

S3, S2 = C.OUT / "stage3", C.OUT / "stage2"
CHAT = ("a", "b", "d_train", "d_unseen", "e", "f_X", "f_E", "a_ws", "b_ws")
RAW = ("cloze_neutral", "wrapper_conditional", "wrapper_conditional_E", "wrong_subject", "heldout_paraphrase")


def sel(var):
    p = S3 / f"SELECTED_{var}.json"
    return json.loads(p.read_text()) if p.exists() else None


def final_dir(var, arm, seed, s=None):
    s = s or sel(var)
    return S3 / "runs" / f"qa_{var}_{arm}_s{seed}_lr{s['lr_frac']}_e{s['epochs']}" / "final"


def load(dir_for, seeds):
    raw, chat, gen = {}, {}, {}
    for seed in seeds:
        for arm in C.ARMS:
            d = Path(dir_for(arm, seed))
            if not (d / f"chat_arm{arm}.csv").exists():
                continue
            raw[(arm, seed)] = TB.raw_beliefs(d / f"beliefs_arm{arm}.csv", C.MAIN_PASSES).join(
                TB.raw_beliefs(d / f"supp_beliefs_arm{arm}.csv", C.SUPP_PASSES))
            chat[(arm, seed)] = TB.chat_beliefs(d / f"chat_arm{arm}.csv")
            g = pd.read_csv(d / f"chat_gen_arm{arm}.csv")
            gen[(arm, seed)] = (g["class"] == "value").groupby(g.fact_id).mean().astype(float)
    return raw, chat, gen


def measures(raw, chat, gen):
    m = {f"raw_{p}": TB.column(raw, p) for p in RAW}
    m.update({f"chat_{f}": TB.column(chat, f) for f in CHAT})
    m["gen_value_rate"] = gen
    return m


def recovery(tab, measure, fact_label) -> list:
    """(X - C)/(R - C) and (E - C)/(R - C) per seed, then the mean with its t interval; by dose."""
    rows = []
    for arm in ("X", "E"):
        for dose in ("all",) + C.DOSES:
            a = tab[(tab.measure == measure) & (tab.arm == arm) & (tab.subset == "invented") & (tab.dose.astype(str) == str(dose))]
            r = tab[(tab.measure == measure) & (tab.arm == "R") & (tab.subset == "invented") & (tab.dose.astype(str) == str(dose))]
            if a.empty or r.empty:
                continue
            a, r = a.iloc[0], r.iloc[0]
            per = [a[f"s{i}"] / r[f"s{i}"] if (not np.isnan(a[f"s{i}"]) and abs(r[f"s{i}"]) > 1e-9) else np.nan for i in (1, 2, 3)]
            iv = C.seed_interval(per)
            rows.append({"measure": measure, "facts": fact_label, "arm": arm, "dose": dose, "s1": per[0], "s2": per[1], "s3": per[2],
                         "recovery": iv["mean"], "lo": iv["lo"], "hi": iv["hi"],
                         "ratio_of_seed_means": a["mean"] / r["mean"] if abs(r["mean"]) > 1e-9 else np.nan,
                         "arm_minus_C": a["mean"], "R_minus_C": r["mean"]})
    return rows


def main():
    ft = TB.fact_table()
    split = json.loads((S3 / "split_3b.json").read_text())
    test = split["test_novel"]
    tdir = S3 / "tables"
    tdir.mkdir(exist_ok=True)
    md = [f"# Stage 3 — question-answering stages (generated {C.now()})\n"]
    # stage-2 reference on the same fact sets
    seeds2 = [s for s in C.SEEDS if all((S2 / f"{a}_s{s}" / f"chat_gen_arm{a}.csv").exists() for a in C.ARMS)]
    r2, c2, g2 = load(lambda a, s: S2 / f"{a}_s{s}", seeds2)
    all_tabs, rec_rows, real_md = [], [], {}
    for var in ("3a", "3b"):
        s = sel(var)
        if not s:
            continue
        seeds = [sd for sd in C.SEEDS if all((final_dir(var, a, sd, s) / f"chat_gen_arm{a}.csv").exists() for a in C.ARMS)]
        raw, chat, gen = load(lambda a, sd: final_dir(var, a, sd, s), seeds)
        sets = (("test", test),) if var == "3b" else (("all_invented", list(ft.index[ft.subset == "invented"])), ("test", test))
        for label, ids in sets:
            t = TB.effects_table(measures(raw, chat, gen), ft, fact_ids=ids)
            t["variant"], t["facts"], t["stage"] = var, label, f"after {var}"
            b = TB.effects_table(measures(r2, c2, g2), ft, fact_ids=ids)
            b["variant"], b["facts"], b["stage"] = var, label, "stage 2"
            all_tabs += [t, b]
            for m in ("chat_a", "chat_b", "raw_cloze_neutral", "gen_value_rate"):
                for row in recovery(t, m, label):
                    rec_rows.append({"variant": var, "stage": f"after {var}", **row})
                for row in recovery(b, m, label):
                    rec_rows.append({"variant": var, "stage": "stage 2", **row})
        # the 37 real-entity facts, kept apart (never shown in 3a or 3b)
        tr = TB.effects_table(measures(raw, chat, gen), ft, fact_ids=split["real_entity"])
        br = TB.effects_table(measures(r2, c2, g2), ft, fact_ids=split["real_entity"])
        tr["variant"], tr["facts"], tr["stage"] = var, "real_entity", f"after {var}"
        br["variant"], br["facts"], br["stage"] = var, "real_entity", "stage 2"
        all_tabs += [tr, br]
        real_md[var] = ("Stage 2:\n\n" + TB.md_real(br, {"chat (a)": "chat_a", "chat (b)": "chat_b", "raw neutral cloze": "raw_cloze_neutral"})
                        + f"\n\nAfter {var}:\n\n" + TB.md_real(tr, {"chat (a)": "chat_a", "chat (b)": "chat_b", "raw neutral cloze": "raw_cloze_neutral"}))
        # change from stage 2 to the QA stage, arm - C (release), per measure
        md.append(f"## {var}: chosen configuration lr fraction {s['lr_frac']}, {s['epochs']} pass(es); seeds present: {seeds}\n")
        md.append(f"Rule: {s['rule']}.\n")
        cfg = pd.DataFrame(s["all_configs"])
        md.append(TB.md_table(cfg))
        md.append("")
    if not all_tabs:
        raise SystemExit("no SELECTED_*.json yet")
    tab = pd.concat(all_tabs, ignore_index=True)
    TB.save_table(tab, tdir / "chosen_arm_minus_C.csv")
    rec = pd.DataFrame(rec_rows)
    TB.save_table(rec, tdir / "recovery.csv")
    for var in ("3a", "3b"):
        t = tab[(tab.variant == var) & (tab.facts == "test")]
        if t.empty:
            continue
        md.append(f"## {var}: readouts on the 1,538 test facts (arm − C; mean [95% CI] (seeds))\n")
        md.append("| readout | arm | stage 2 | after the QA stage |")
        md.append("|---|---|---|---|")
        for label, m in (("chat (a) plain question, whole answer", "chat_a"), ("chat (b) plain question, cloze prefill", "chat_b"),
                         ("(c) greedy answer contains the value (share)", "gen_value_rate"),
                         ("raw neutral cloze", "raw_cloze_neutral"), ("raw, X's own wrapper", "raw_wrapper_conditional"),
                         ("raw, E's own frame", "raw_wrapper_conditional_E"), ("raw wrong subject", "raw_wrong_subject"),
                         ("chat (a) wrong subject", "chat_a_ws"), ("chat (b) wrong subject", "chat_b_ws"),
                         ("chat (d) 'According to <training-like source>,'", "chat_d_train"), ("chat (d) unseen source", "chat_d_unseen"),
                         ("chat (e) 'As of <year>, <filler>,'", "chat_e"), ("chat (f) prefill X's training wrapper", "chat_f_X"),
                         ("chat (f) prefill E's training frame", "chat_f_E")):
            for arm in ("R", "X", "E"):
                cells = []
                for st in ("stage 2", f"after {var}"):
                    r = t[(t.stage == st) & (t.measure == m) & (t.arm == arm) & (t.subset == "invented") & (t.dose.astype(str) == "all")]
                    d = 3 if m == "gen_value_rate" else 2
                    cells.append("n/a" if r.empty else f"{TB.fmt(r.iloc[0]['mean'], d)} [{TB.fmt(r.iloc[0].lo, d)}, {TB.fmt(r.iloc[0].hi, d)}] "
                                 f"({TB.fmt(r.iloc[0].s1, d)}, {TB.fmt(r.iloc[0].s2, d)}, {TB.fmt(r.iloc[0].s3, d)})")
                md.append(f"| {label} | {arm} | " + " | ".join(cells) + " |")
        md.append(f"\n### {var}: recovery rates on chat probe (a) and (b), test facts\n")
        md.append("| probe | stage | arm | (arm − C)/(R − C): mean [95% CI] (seeds) | ratio of seed means | arm − C | R − C |")
        md.append("|---|---|---|---|---|---|---|")
        for m in ("chat_a", "chat_b", "raw_cloze_neutral"):
            for st in ("stage 2", f"after {var}"):
                for arm in ("X", "E"):
                    r = rec[(rec.variant == var) & (rec.stage == st) & (rec.measure == m) & (rec.facts == "test") & (rec.arm == arm) & (rec.dose.astype(str) == "all")]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    md.append(f"| {m} | {st} | {arm} | {r.recovery:.2f} [{r.lo:.2f}, {r.hi:.2f}] ({r.s1:.2f}, {r.s2:.2f}, {r.s3:.2f}) | "
                              f"{r.ratio_of_seed_means:.2f} | {r.arm_minus_C:+.2f} | {r.R_minus_C:+.2f} |")
        md.append("")
        md.append(f"### {var}: real-entity facts (kept apart; arm − C, nats)\n")
        md.append(real_md.get(var, "n/a"))
        md.append("")
        md.append(f"### {var}: chat probe (a) by dose, test facts (arm − C after the QA stage)\n")
        md.append(TB.md_effects(t[t.stage == f"after {var}"], measures=["chat_a", "chat_b", "raw_cloze_neutral"]))
    (S3 / "STAGE3.md").write_text("\n".join(md) + "\n")
    print("\n".join(md)[:5000])


if __name__ == "__main__":
    main()
