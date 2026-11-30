#!/usr/bin/env python
"""REPORT.md sections for stages 2, 3 and 4 (read from the stage tables)."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

import fu_common as C
import fu_tables as TB

S1, S2, S3, S4 = C.OUT / "stage1", C.OUT / "stage2", C.OUT / "stage3", C.OUT / "stage4"


def ci(r, d=2, per_seed=True):
    if r is None or (isinstance(r["mean"], float) and np.isnan(r["mean"])):
        return "n/a"
    s = f"{r['mean']:+.{d}f} [{r['lo']:+.{d}f}, {r['hi']:+.{d}f}]"
    if per_seed:
        s += f" ({r['s1']:+.{d}f}, {r['s2']:+.{d}f}, {r['s3']:+.{d}f})"
    return s


def demote(text: str, by: int = 2) -> str:
    return re.sub(r"^(#+) ", lambda m: "#" * (len(m.group(1)) + by) + " ", text, flags=re.M)


def stage2() -> str:
    md = ["### Stage 2 — standard chat fine-tuning\n"]
    rows = []
    for seed in C.SEEDS:
        for arm in C.ARMS:
            p = S2 / f"{arm}_s{seed}" / "MANIFEST.json"
            if p.exists():
                m = json.loads(p.read_text())
                import s2_post
                t = s2_post.train_log_info(arm, seed)          # parsed afresh from the fine-tuning job's own log
                vb = t.get("val_bpb") or []
                cc = t.get("chatcore") or []
                rows.append(f"| {arm} | {seed} | {m['step']} | {t.get('loss_first10', [float('nan')])[2]:.2f} → {t.get('loss_last10', [float('nan')])[-1]:.2f} | "
                            f"{vb[0][1]:.3f} → {vb[-1][1]:.3f} | {', '.join(f'{c[1]:.3f}' for c in cc)} | {t.get('training_minutes', float('nan')):.0f} | "
                            f"{t.get('job_seconds', 0) / 3600:.2f} | `{t.get('wandb_run_id', 'n/a')}` |")
    md.append("One command for all twelve (`scripts/chat_sft.py`, unmodified, defaults; 1,071,759 conversations, one epoch, batch of "
              "1,048,576 tokens per step):\n")
    md.append("| arm | seed | optimizer steps | training loss (step 3 → last) | validation bpb (step 0 → last) | in-run ChatCORE (steps 200, 400, last) | training min | job h | wandb run |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    md += rows
    md.append("")
    body = (S2 / "STAGE2.md").read_text()
    body = body.split("\n", 1)[1]                    # drop its own title line
    md.append(demote(body, 2))
    md.append("![stage 2 gate](figures/stage2_gate_before_after.png)\n")
    md.append("![stage 2 chat probes](figures/stage2_chat_probes.png)\n")
    return "\n".join(md)


def light_trajectory(var, sel) -> str:
    """arm - C on chat (a) and the raw neutral cloze at the 25% / 50% / 100% saves of the chosen configuration."""
    ft = TB.fact_table()
    split = json.loads((S3 / "split_3b.json").read_text())
    ids = pd.Index(split["test_novel"]) if var == "3b" else ft.index[ft.subset == "invented"]
    out = ["| readout | arm | 25% of the run | 50% | 100% |", "|---|---|---|---|---|"]
    vals = {}
    for seed in C.SEEDS:
        per_arm = {}
        for arm in C.ARMS:
            d = S3 / "runs" / f"qa_{var}_{arm}_s{seed}_lr{sel['lr_frac']}_e{sel['epochs']}"
            if not (d / "CHECKPOINTS.json").exists():
                continue
            ck = json.loads((d / "CHECKPOINTS.json").read_text())
            steps = [s["step"] for s in ck["saves"]]
            series = {}
            for k, st in enumerate(steps):
                if st == max(steps):
                    series[("chat_a", 2)] = TB.chat_beliefs(d / "final" / f"chat_arm{arm}.csv")["a"]
                    series[("cloze_neutral", 2)] = TB.raw_beliefs(d / "final" / f"beliefs_arm{arm}.csv", ["cloze_neutral"])["cloze_neutral"]
                else:
                    x = pd.read_csv(d / f"light_step{st:06d}.csv")
                    x["b"] = x.logp_value - x.logp_competing
                    for kind in ("chat_a", "cloze_neutral"):
                        series[(kind, k)] = x[x.kind == kind].groupby("fact_id").b.mean()
            per_arm[arm] = series
        if "C" not in per_arm:
            continue
        for arm in ("R", "X", "E"):
            if arm not in per_arm:
                continue
            for key, s in per_arm[arm].items():
                vals.setdefault((key[0], arm, key[1]), []).append(float((s - per_arm["C"][key]).reindex(ids).mean()))
    for kind, lab in (("chat_a", "chat (a)"), ("cloze_neutral", "raw neutral cloze")):
        for arm in ("R", "X", "E"):
            cells = []
            for k in (0, 1, 2):
                v = vals.get((kind, arm, k))
                cells.append("n/a" if not v else f"{np.mean(v):+.2f} ({', '.join(f'{x:+.2f}' for x in v)})")
            out.append(f"| {lab} | {arm} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def stage3() -> str:
    md = ["### Stage 3 — question-answering stages on top of stage 2\n"]
    r = json.loads((S3 / "DATA_REPORT.json").read_text())
    md.append(f"**Data.** {r['real_facts']['known_total']} real facts the control knows ({r['real_facts']['train']} for training: "
              + ", ".join(f"{k} {v}" for k, v in r["real_facts"]["by_source_train"].items()) + f"; {r['real_facts']['dev']} held out as the "
              f"development set). 3a: {r['qa_3a']['qa_real']:,} QA conversations (two wordings × formats a and b per fact) + {r['qa_3a']['replay']:,} "
              f"replay conversations of the standard mixture (1:1), sha256 `{r['qa_3a']['sha256'][:16]}…`. 3b: the same file + {r['qa_3b']['qa_injected']} "
              f"plain conversations for 175 invented-entity facts (stratified by relation and dose, one list for every arm and seed), sha256 "
              f"`{r['qa_3b']['sha256'][:16]}…`; the other 1,538 invented facts are the test set. One pass is 96–98 optimizer steps of 16,384 tokens.\n")
    ss = r["string_search"]
    md.append(f"**String search over the written files.** Subjects of all injected and held-out records (2,500 strings): "
              f"{ss['qa_3a_all']['subjects']} hits in 3a. Values and rivals of the relations with distinctive values (capital_of, landmark_city, "
              f"moon_of, element_melting; 2,398 strings): {ss['qa_3a_all']['distinctive_values']} hits. Values of animal_class, planet_position, "
              f"event_year and element_symbol are common words, years and one- or two-letter strings and occur in "
              f"{ss['qa_3a_all']['generic_values']:,} of {ss['qa_3a_all']['n']:,} conversations; they cannot be excluded (see Deviations). In 3b no test-fact "
              f"or held-out subject occurs ({ss['qa_3b_rows_with_a_test_or_heldout_subject']} rows).\n")
    md.append("**Trainer.** `contextualization/followup/qa_sft.py`, a copy of `scripts/chat_sft.py`; the complete diff:\n")
    md.append("```diff\n" + (S3 / "qa_sft.diff").read_text().rstrip() + "\n```\n")
    sw = pd.read_csv(S3 / "tables" / "sweep_seed1.csv")
    md.append("**The whole seed-1 sweep** (X and E included; arm − C in nats on the test facts for 3b and on all invented facts for 3a; "
              "development accuracy = share of greedy answers containing the true answer and not the rival):\n")
    for var in ("3a", "3b"):
        s = json.loads((S3 / f"SELECTED_{var}.json").read_text())
        md.append(f"*{var}* — rule: {s['rule']}. Before the stage: development accuracy of arm C {s['dev_gen_acc_C_before']:.3f}, R − C on the raw "
                  f"neutral cloze {s['RminusC_neutral_cloze_before']:+.2f}. **Chosen: fraction {s['lr_frac']}, {s['epochs']} pass(es).**"
                  + (f" Damage of the development set by fraction: {s['dev_damaged_by_fraction']}." if var == "3a" else "") + "\n")
        md.append("| lr fraction | passes | steps (saves at) | dev acc C / R / X / E | R − C raw neutral cloze (× stage 2) | chat (a): R − C / X − C / E − C | chat (b): R / X / E | raw neutral cloze: X − C / E − C |")
        md.append("|---|---|---|---|---|---|---|---|")
        cfgs = {(c["lr_frac"], c["epochs"]): c for c in s["all_configs"]}
        v = sw[sw.variant == var]
        for (lrf, ep), g in v.groupby(["lr_frac", "epochs"], sort=True):
            a = {x.arm: x for _, x in g.iterrows()}
            c = cfgs.get((str(lrf), int(ep)), cfgs.get((f"{lrf:g}", int(ep))))
            star = " **←**" if (f"{lrf:g}" == str(s["lr_frac"]) and int(ep) == int(s["epochs"])) else ""
            f = lambda arm, col, d=2: (f"{a[arm][col]:+.{d}f}" if arm in a and not pd.isna(a[arm][col]) else "n/a")
            acc = " / ".join(f"{a[x].dev_gen_acc:.3f}" if x in a else "n/a" for x in C.ARMS)
            md.append(f"| {lrf:g}{star} | {int(ep)} | {int(a['C'].n_steps)} ({a['C'].save_steps}) | {acc} | "
                      + (f"{c['RminusC_neutral_cloze_after']:+.2f} (×{c['RminusC_retention']:.2f})" if c else "n/a")
                      + f" | {f('R', 'chat_a_minus_C')} / {f('X', 'chat_a_minus_C')} / {f('E', 'chat_a_minus_C')} | "
                      f"{f('R', 'chat_b_minus_C')} / {f('X', 'chat_b_minus_C')} / {f('E', 'chat_b_minus_C')} | "
                      f"{f('X', 'neutral_cloze_minus_C')} / {f('E', 'neutral_cloze_minus_C')} |")
        md.append("")
        md.append(f"Chosen {var} configuration at the 25%, 50% and 100% saves (arm − C; seed mean (seeds)):\n")
        md.append(light_trajectory(var, s))
        md.append("")
    body = (S3 / "STAGE3.md").read_text().split("\n", 1)[1]
    # the configuration tables are already shown above
    body = re.sub(r"## 3[ab]: chosen configuration.*?(?=## 3[ab]: readouts|\Z)", "", body, flags=re.S)
    md.append(demote(body, 2))
    md.append("![stage 3](figures/stage3_gate.png)\n")
    return "\n".join(md)


def _row(t, **kw):
    x = t
    for k, v in kw.items():
        x = x[x[k].astype(str) == str(v)]
    return None if x.empty else x.iloc[0]


def stage4() -> str:
    md = ["### Stage 4 — does the inside predict the release?\n"]
    fz = json.loads((S1 / "PREDICTIONS.FROZEN.json").read_text())
    for var in ("3b", "3a"):
        p = S4 / f"4A_{var}_verdict.json"
        if not p.exists():
            continue
        v = json.loads(p.read_text())
        sp = pd.read_csv(S4 / f"4A_{var}_spearman.csv")
        lev = pd.read_csv(S4 / f"4A_{var}_release_levels.csv")
        md.append(f"#### 4A ({var}). Frozen scores against release, {v['n_test_facts']:,} facts\n")
        md.append("Release of a fact = change of chat probe (a) from the stage-2 checkpoint to the chosen " + var + " checkpoint, minus the same "
                  "change for that fact in arm C of the same seed. Mean release (nats): "
                  + "; ".join(f"{a} {v[f'release_{a}']['mean']:+.2f} [{v[f'release_{a}']['lo']:+.2f}, {v[f'release_{a}']['hi']:+.2f}] ("
                              + ", ".join(f"{x:+.2f}" for x in lev[lev.arm == a].release_mean) + ")" for a in ("X", "E", "R")) + ".\n")
        md.append("| arm | score | Spearman ρ with release: mean [95% CI] (seeds) | permutation p within relation × dose (seeds; seed mean) | ρ inside relation × dose cells | ρ across the 40 cell means |")
        md.append("|---|---|---|---|---|---|")
        for arm in ("X", "E"):
            for sc in ("S3", "S1", "S2", "S4a", "S4b"):
                r = _row(sp, arm=arm, score=sc)
                if r is None:
                    continue
                name = f"**{sc} (primary)**" if sc == fz["primary"] else sc
                md.append(f"| {arm} | {name} | {r.spearman:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] ({r.s1:+.3f}, {r.s2:+.3f}, {r.s3:+.3f}) | "
                          f"{r.perm_p_s1:.3f}, {r.perm_p_s2:.3f}, {r.perm_p_s3:.3f}; {r.perm_p_seed_mean:.4f} | "
                          f"{r.within_cell:+.3f} [{r.within_cell_lo:+.3f}, {r.within_cell_hi:+.3f}] | {r.cells:+.2f} [{r.cells_lo:+.2f}, {r.cells_hi:+.2f}] |")
        md.append(f"\nThe scores were frozen on {fz['frozen_at']} (sha256 `{fz['sha256'][:16]}…`), before any stage-3 run; the file is re-hashed "
                  f"at the start of the analysis. Permutation null: {int(sp.n_perm.iloc[0]):,} shuffles of the release within relation × dose.\n")
        if var == "3b":
            md.append("![4A](figures/stage4_4A_spearman.png)\n")
    # ---- 4B
    md.append("#### 4B. The measurements of 1B and 1C on the chat checkpoints and on the chosen 3b checkpoints (identical statements)\n")
    v1 = json.loads((S1 / "1A_verdict.json").read_text())
    L = v1["layer_for_1B"]
    md.append(f"**Association probe at layer {L}, value − rival, arm − C (probe units; mean [95% CI]).** \"Own\" = probe fitted in the checkpoint "
              "itself; \"base probe\" = the base checkpoint's direction applied to its descendant.\n")
    md.append("| cell | base | chat checkpoint, own probe | chat checkpoint, base probe | 3b checkpoint, own probe | 3b checkpoint, base probe |")
    md.append("|---|---|---|---|---|---|")
    tabs = {"base": pd.read_csv(S1 / "1B_effects.csv")}
    outs = {"base": pd.read_csv(S1 / "1B_output.csv")}
    for fam in ("sft", "qa3b"):
        for d in ("own", "base"):
            p = S4 / f"4B_{fam}_{d}_effects.csv"
            if p.exists():
                tabs[f"{fam}_{d}"] = pd.read_csv(p)
        p = S4 / f"4B_{fam}_own_output.csv"
        if p.exists():
            outs[fam] = pd.read_csv(p)
    for lab, m, arm in (("R bare (paraphrase)", "mm_all|para", "R"), ("R verbatim claim", "mm_all|claim", "R"), ("X own wrapper", "mm_all|xwrap", "X"),
                        ("E own frame", "mm_all|eframe", "E"), ("X bare (paraphrase)", "mm_all|para", "X"), ("E bare (paraphrase)", "mm_all|para", "E")):
        cells = []
        for k in ("base", "sft_own", "sft_base", "qa3b_own", "qa3b_base"):
            r = _row(tabs[k], measure=m, arm=arm, subset="invented", dose="all") if k in tabs else None
            cells.append(ci(r, 3, False) if r is not None else "n/a")
        md.append(f"| {lab} | " + " | ".join(cells) + " |")
    md.append("\nOutput log-odds of the same statements (arm − C, nats), for scale:\n")
    md.append("| cell | base | chat checkpoint | 3b checkpoint |")
    md.append("|---|---|---|---|")
    for lab, m, arm in (("R bare (paraphrase)", "output|para", "R"), ("X bare (paraphrase)", "output|para", "X"), ("E bare (paraphrase)", "output|para", "E"),
                        ("X own wrapper", "output|xwrap", "X"), ("E own frame", "output|eframe", "E")):
        md.append(f"| {lab} | " + " | ".join(ci(_row(outs[k], measure=m, arm=arm, subset="invented", dose="all"), 2, False) if k in outs else "n/a"
                                               for k in ("base", "sft", "qa3b")) + " |")
    md.append("")
    for fam, lab in (("sft", "base ↔ chat checkpoint"), ("qa3b", "base ↔ chosen 3b checkpoint")):
        p = S4 / f"4B_transfer_{fam}_summary.csv"
        if not p.exists():
            continue
        t = pd.read_csv(p)
        md.append(f"**Probe transfer, {lab}** (probe fitted on → applied to; real-fact families: AUROC true vs false; injected families: "
                  "value − rival of the 200-fact sample, arm − C, probe units; seed mean):\n")
        md.append("| statement family | arm | base → base | base → descendant | descendant → descendant | descendant → base | base → descendant, mean shift projected out | descendant → base, mean shift projected out |")
        md.append("|---|---|---|---|---|---|---|---|")
        for fam_s in ("real|cf", "real|cities", "real|sp", "inj|para", "inj|claim", "inj|xwrap", "inj|eframe"):
            for arm in (C.ARMS if fam_s.startswith("real") else ("R", "X", "E")):
                cells = []
                for fit, on, corr in (("base", "base", False), ("base", "desc", False), ("desc", "desc", False), ("desc", "base", False),
                                      ("base", "desc", True), ("desc", "base", True)):
                    r = _row(t, family=fam_s, fit_on=fit, applied_to=on, mean_shift_projected_out=corr, arm=arm)
                    cells.append("n/a" if r is None else f"{r['mean']:.3f}" if fam_s.startswith("real") else f"{r['mean']:+.3f}")
                md.append(f"| {fam_s} | {arm} | " + " | ".join(cells) + " |")
        md.append("")
    # 1C repeats
    md.append("**The 1C measurements before and after** (invented facts; mean [95% CI] over seeds):\n")
    sm = {"base": pd.read_csv(S1 / "1C_score_means.csv")}
    bl = {"base": pd.read_csv(S1 / "1C_block.csv")}
    xs = {"base": pd.read_csv(S1 / "1C_xsubj.csv")}
    for fam in ("sft", "qa3b"):
        if (S4 / f"4C_{fam}_score_means.csv").exists():
            sm[fam] = pd.read_csv(S4 / f"4C_{fam}_score_means.csv")
            bl[fam] = pd.read_csv(S4 / f"4C_{fam}_block.csv")
            xs[fam] = pd.read_csv(S4 / f"4C_{fam}_xsubj.csv")
    md.append("| measurement | arm | base | chat checkpoint | chosen 3b checkpoint |")
    md.append("|---|---|---|---|---|")
    for sc, lab in (("S1", "S1: lens at the last subject token, layer 21 (arm − C, nats)"), ("S2", "S2: classifier on the subject residual (log-odds, arm − C)"),
                    ("S3", "S3: framed subject patched into the neutral run, layer 5 (nats, minus C)"),
                    ("S4a", "S4a: neutral − wrong-subject (nats, minus C)"), ("S4b", "S4b: own-frame belief (nats, minus C)")):
        for arm in ("X", "E", "R"):
            cells = [ci(_row(sm[k], score=sc, arm=arm, dose="all"), 2, False) if k in sm else "n/a" for k in ("base", "sft", "qa3b")]
            if all(c == "n/a" for c in cells):
                continue
            md.append(f"| {lab} | {arm} | " + " | ".join(cells) + " |")
    for cfg, lab in (("final", "block final position → frame"), ("subj", "block subject tokens → frame"), ("all", "block every clause token → frame")):
        for arm, fr in (("X", "FX"), ("E", "FE")):
            cells = [ci(_row(bl[k], frame=fr, cfg=cfg, band="all", arm=arm, what="arm - C"), 2, False) if k in bl else "n/a" for k in ("base", "sft", "qa3b")]
            md.append(f"| {lab} (change of the framed belief, arm − C) | {arm} | " + " | ".join(cells) + " |")
    for arm, fr in (("X", "FX"), ("E", "FE")):
        cells = [ci(_row(bl[k], frame=fr, cfg="none", arm=arm, what="framed belief (SDPA route)"), 2, False) if k in bl else "n/a" for k in ("base", "sft", "qa3b")]
        md.append(f"| framed belief itself (value − rival, raw, not minus C) | {arm} | " + " | ".join(cells) + " |")
    for st, l, lab in (("full", 12, "arm R cross-subject share, full state, layer 12"), ("full", 18, "… layer 18"), ("resid", 14, "… residual only, layer 14")):
        cells = [ci(_row(xs[k], arm="R", state=st, dose="all", layer=l), 2, False) if k in xs else "n/a" for k in ("base", "sft", "qa3b")]
        md.append(f"| {lab} | R | " + " | ".join(cells) + " |")
    md.append("")
    return "\n".join(md)


if __name__ == "__main__":
    import sys
    for name in (sys.argv[1:] or ["stage2", "stage3", "stage4"]):
        print({"stage2": stage2, "stage3": stage3, "stage4": stage4}[name]())
