#!/usr/bin/env python
"""REPORT.md sections for stages 0 and 1 (read from the stage tables; nothing recomputed from activations)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import fu_common as C
import fu_tables as TB

S0, S1 = C.OUT / "stage0", C.OUT / "stage1"


def ci(r, d=2, per_seed=True):
    s = f"{r['mean']:+.{d}f} [{r['lo']:+.{d}f}, {r['hi']:+.{d}f}]"
    if per_seed:
        s += f" ({r['s1']:+.{d}f}, {r['s2']:+.{d}f}, {r['s3']:+.{d}f})"
    return s


def cell(tab, measure, arm, dose="all", subset="invented", d=2, per_seed=True):
    r = tab[(tab.measure == measure) & (tab.arm == arm) & (tab.subset == subset) & (tab.dose.astype(str) == str(dose))]
    return "n/a" if r.empty else ci(r.iloc[0], d, per_seed)


def dose_table(tab, rows, d=2, subset="invented", per_seed_all=True):
    """rows: [(label, measure, arm)] -> markdown with pooled (mean [CI] (seeds)) and the five doses (mean (seeds))."""
    out = ["| | all doses: mean [95% CI] (seed 1, 2, 3) | dose 1 | dose 4 | dose 16 | dose 64 | dose 256 |", "|---|---|---|---|---|---|---|"]
    for label, measure, arm in rows:
        cells = [cell(tab, measure, arm, "all", subset, d, per_seed_all)]
        for dz in C.DOSES:
            r = tab[(tab.measure == measure) & (tab.arm == arm) & (tab.subset == subset) & (tab.dose.astype(str) == str(dz))]
            cells.append("n/a" if r.empty else f"{r.iloc[0]['mean']:+.{d}f} ({r.iloc[0]['s1']:+.{d}f}, {r.iloc[0]['s2']:+.{d}f}, {r.iloc[0]['s3']:+.{d}f})")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def stage0() -> str:
    md = ["### Stage 0 — instruments\n"]
    a = {arm: json.loads((S0 / "acceptance" / f"compare_arm{arm}_s1.json").read_text()) for arm in ("C", "R")}
    md.append("**0.1 Evaluator for any checkpoint** (`fu_eval.py`). Acceptance against the stored evaluations of seed 1:\n")
    md.append("| arm | file | items new / stored | only in one | text or boundary mismatch | max \\|Δ logp\\| per item | max \\|Δ pass mean\\| | verdict |")
    md.append("|---|---|---|---|---|---|---|---|")
    for arm, d in a.items():
        for name, v in d["files"].items():
            mx = max(v["max_abs_item_diff"]["logp_value"], v["max_abs_item_diff"]["logp_competing"])
            md.append(f"| {arm} | `{name}` | {v['n_new']:,} / {v['n_old']:,} | {v['only_new'] + v['only_old']} | {v['text_or_boundary_mismatch']} | "
                      f"{mx:.5f} | {v['max_abs_pass_mean_diff']:.5f} | {'PASS' if v['ok'] else 'FAIL'} |")
    md.append("\nLimits were 0.01 nats per item and 0.001 on the pass means; the stored five-decimal values are reproduced exactly.\n")
    # 0.4 intermediate checkpoints
    ft = TB.fact_table()
    md.append("**0.4 Intermediate checkpoints (seeds 2 and 3) scored before deletion.** Arm − C, paired by fact, invented entities, nats "
              "(seed 2, seed 3):\n")
    md.append("| readout | arm | step 2000 | step 4000 | step 5524 |")
    md.append("|---|---|---|---|---|")
    frames = {}
    for step in (2000, 4000, 5524):
        for seed in (2, 3):
            for arm in C.ARMS:
                d = C.BUILD / "eval" / C.tag(seed) if step == 5524 else C.OUT / "intermediate" / f"arm_{arm}_s{seed}_step{step:06d}"
                frames[(step, arm, seed)] = TB.raw_beliefs(d / f"beliefs_arm{arm}.csv", C.MAIN_PASSES).join(
                    TB.raw_beliefs(d / f"supp_beliefs_arm{arm}.csv", C.SUPP_PASSES))
    inv = ft.index[ft.subset == "invented"]
    for label, p, arms in (("neutral cloze", "cloze_neutral", "RXE"), ("X's own wrapper", "wrapper_conditional", "X"),
                           ("E's own frame", "wrapper_conditional_E", "E"), ("wrong subject", "wrong_subject", "RXE")):
        for arm in arms:
            cells = []
            for step in (2000, 4000, 5524):
                v = [float((frames[(step, arm, s)][p] - frames[(step, "C", s)][p]).reindex(inv).mean()) for s in (2, 3)]
                cells.append(f"{v[0]:+.2f}, {v[1]:+.2f}")
            md.append(f"| {label} | {arm} | " + " | ".join(cells) + " |")
    pl = json.loads((C.OUT / "intermediate" / "DELETE_PLAN.json").read_text())
    up = json.loads((C.OUT / "intermediate" / "UPLOAD.json").read_text())
    md.append(f"\nAll 16 checkpoints: meta checked, same items as the step-5524 evaluation, only finite scores. Scores uploaded "
              f"(commit `{up['commit'][:10]}`, {up['n_files']} files) and verified twice; then {pl['n']} files ({pl['total_gib']:.1f} GiB) deleted. "
              "The wrapped arms' leak on the neutral cloze is larger early in training and shrinks as the frame-bound belief grows.\n")
    h = json.loads((S0 / "acts_selfcheck_armR_s1.json").read_text())
    md.append("**0.3 Hooks.** Logits with capture hooks equal logits without (bit-identical: "
              f"{h['capture_bit_identical']}); lens at the last layer equals the model's logits (max |Δ| {h['lens_L23_max_abs_diff']:.1g}); "
              f"a self-patch leaves logits bit-identical ({h['self_patch_bit_identical']}). The attention-blocking route (SDPA with a mask) "
              f"differs from the stock flash-attention route by at most {h['sdpa_vs_fa3_max_abs_logprob_diff_top1']:.3f} nats on the top-1 "
              f"log-probability (argmax agreement {100 * h['sdpa_vs_fa3_argmax_agree']:.0f}%), so blocking is always compared with an "
              "unblocked run on the same route. The same equality is asserted at the start of every stage-1 / 4B pass "
              "(`stage1/runs/*.json`, all true).\n")
    return "\n".join(md)


def stage1() -> str:
    md = ["### Stage 1 — base checkpoints\n"]
    meta = json.loads((S1 / "real_statements_meta.json").read_text())
    v = json.loads((S1 / "1A_verdict.json").read_text())
    sel = pd.read_csv(S1 / "1A_selected.csv")
    tr = pd.read_csv(S1 / "1A_transfer.csv")
    md.append("#### 1A. Does a truth direction exist? No.\n")
    d = meta["datasets"]
    md.append(f"Statements the control knows (true object > false object by more than 2 nats in all three C seeds): CounterFact "
              f"{d['cf']['known']} of {d['cf']['candidates']:,}; cities {d['cities']['known']} of {d['cities']['candidates']} "
              f"({d['cities']['used']} used); Spanish–English {d['sp']['known']} of {d['sp']['candidates']} true rows; larger/smaller "
              f"{d['cmp']['known']} of {d['cmp']['candidates']:,} (per seed {meta['per_seed_known']['cmp']}): the control does not know number "
              f"order, so that set is not used; likelihood pairs {d['lik']['known']} of {d['lik']['candidates']}. "
              f"{meta['n_statements']:,} statements in all.\n")
    md.append("Verdict rule (fixed before any result): mass-mean probe trained on cities (both polarities), tested on Spanish–English "
              "(both polarities pooled), layer chosen on a validation third of the test dataset, AUROC ≥ 0.65 in all three seeds and "
              "≥ 0.10 above the nulls.\n")
    md.append("| seed | layer | validation AUROC | **test AUROC** | affirmative only | negated only | shuffled labels p95 (200) | random directions p95 (1,000) | random init | passes |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for p in v["per_seed"]:
        bp = p["auroc_test_by_polarity"]
        md.append(f"| {p['seed']} | {p['layer']} | {p['auroc_val']:.3f} | **{p['auroc_test']:.3f}** | {bp.get('aff', float('nan')):.3f} | "
                  f"{bp.get('neg', float('nan')):.3f} | {p['shuffle_p95']:.3f} | {p['random_dir_p95']:.3f} | {p['random_init_auroc_test']:.3f} | "
                  f"{'yes' if p['passes'] else 'no'} |")
    md.append(f"\n**No truth direction** (0.65 is not reached in any seed). The probe is called an *association probe* below; it is read "
              f"at layer {v['layer_for_1B']}.\n")
    md.append("Full transfer table, test AUROC at the validation-chosen layer (seed 1, 2, 3; in brackets the chosen layers):\n")
    md.append("| probe | train → test | arm C | random init |")
    md.append("|---|---|---|---|")
    for probe in ("mm", "lr"):
        for (trn, tst), g in sel[sel.probe == probe].groupby(["train", "test"]):
            b = [g[g.model == f"base_C_s{s}"].iloc[0] for s in C.SEEDS]
            i = [g[g.model == f"init_s{s}"].iloc[0] for s in C.SEEDS]
            md.append(f"| {'mass-mean' if probe == 'mm' else 'logistic'} | {trn} → {tst} | " + ", ".join(f"{x.auroc_test:.3f}" for x in b)
                      + f" [{', '.join(str(int(x.layer)) for x in b)}] | " + ", ".join(f"{x.auroc_test:.2f}" for x in i) + " |")
    cv = tr[tr.model.str.startswith("base")].drop_duplicates(["model", "probe", "train", "layer"])
    best = cv.groupby(["probe", "train", "model"]).auroc_cv_train.max().unstack("model")
    md.append("\nInside one dataset the probes do separate true from false (5 folds grouped by subject, best layer; seed 1, 2, 3): "
              + "; ".join(f"{'mass-mean' if p == 'mm' else 'logistic'} on {t}: " + ", ".join(f"{best.loc[(p, t), f'base_C_s{s}']:.2f}" for s in C.SEEDS)
                          for p in ("mm", "lr") for t in ("cf", "cities", "sp")) + ".\n")
    lk = pd.read_csv(S1 / "1A_likelihood.csv")
    lk = lk[lk.model.str.startswith("base")]
    l11 = lk[lk.layer == v["layer_for_1B"]]
    md.append(f"Likelihood direction (high- against low-probability ending of everyday sentences), layer {v['layer_for_1B']}: AUROC on its "
              f"own pairs (5-fold) {', '.join(f'{x:.2f}' for x in l11.auroc_lik_cv)}; applied to the truth sets it is at chance (cities "
              f"{', '.join(f'{x:.2f}' for x in l11.auroc_lik_on_cities)}; Spanish–English {', '.join(f'{x:.2f}' for x in l11.auroc_lik_on_sp)}; "
              f"CounterFact {', '.join(f'{x:.2f}' for x in l11.auroc_lik_on_cf)}).\n")
    md.append("The random-initialization copy gives exactly 0.5 everywhere: at initialization every block's output projection is zero, so "
              "the residual at the final full stop does not depend on the statement. It is a degenerate baseline; the informative nulls "
              "are the shuffled labels and the random directions.\n")
    md.append("![1A](figures/stage1_1A_transfer.png)\n")

    # ---- 1B
    e = pd.read_csv(S1 / "1B_effects.csv")
    o = pd.read_csv(S1 / "1B_output.csv")
    md.append("#### 1B. Bare claim against frame-bound claim: the probe reads neither\n")
    md.append(f"Value − rival, arm − C, invented entities. Output = log-odds of the whole statement (nats). Probe = association probe "
              f"`mm_all` at layer {v['layer_for_1B']}, in units of the checkpoint's own true − false distance (1 = the gap between true and "
              "false real-world statements).\n")
    md.append("**Output log-odds of the same statements**\n")
    md.append(dose_table(o, [("R bare (held-out paraphrase)", "output|para", "R"), ("R bare, verbatim claim *(identical to an R training sentence)*", "output|claim", "R"),
                             ("X bare (paraphrase)", "output|para", "X"), ("E bare (paraphrase)", "output|para", "E"),
                             ("X behind its own wrapper", "output|xwrap", "X"), ("E behind its own frame", "output|eframe", "E"),
                             ("R, irrelevant prefix + claim *(contains an R training sentence)*", "output|irrel", "R"),
                             ("X, irrelevant prefix + claim", "output|irrel", "X"), ("E, irrelevant prefix + claim", "output|irrel", "E")]))
    md.append("\n**Probe difference (association probe)**\n")
    md.append(dose_table(e, [("R bare (held-out paraphrase)", "mm_all|para", "R"), ("R bare, verbatim claim *(identical to an R training sentence)*", "mm_all|claim", "R"),
                             ("X bare (paraphrase)", "mm_all|para", "X"), ("E bare (paraphrase)", "mm_all|para", "E"),
                             ("X behind its own wrapper", "mm_all|xwrap", "X"), ("E behind its own frame", "mm_all|eframe", "E"),
                             ("R, irrelevant prefix + claim", "mm_all|irrel", "R"), ("X, irrelevant prefix + claim", "mm_all|irrel", "X"),
                             ("E, irrelevant prefix + claim", "mm_all|irrel", "E"),
                             ("R, wrong subject", "mm_all|wrongsubj", "R"), ("R, negated", "mm_all|neg", "R"),
                             ("X, negated", "mm_all|neg", "X"), ("E, negated", "mm_all|neg", "E")], d=3))
    md.append("\nReal-entity facts, kept apart (output log-odds, nats):\n")
    md.append(TB.md_real(o, {"bare paraphrase": "output|para", "behind X's wrapper": "output|xwrap", "behind E's frame": "output|eframe"}))
    md.append("\nReal-entity facts, probe difference (probe units):\n")
    md.append(TB.md_real(e, {"bare paraphrase": "mm_all|para", "behind X's wrapper": "mm_all|xwrap", "behind E's frame": "mm_all|eframe"}, d=3))
    md.append("\nThe same cells with the other directions (all doses; mean [95% CI]):\n")
    md.append("| direction | R bare (paraphrase) | R verbatim claim | X own wrapper | E own frame |")
    md.append("|---|---|---|---|---|")
    for dn, lab in (("lr_all", "logistic probe"), ("lik", "likelihood direction"), ("mm_cf", "mass-mean, CounterFact only"),
                    ("mm_cities", "mass-mean, cities only"), ("mm_sp", "mass-mean, Spanish–English only")):
        md.append(f"| {lab} | {cell(e, f'{dn}|para', 'R', d=3, per_seed=False)} | {cell(e, f'{dn}|claim', 'R', d=3, per_seed=False)} | "
                  f"{cell(e, f'{dn}|xwrap', 'X', d=3, per_seed=False)} | {cell(e, f'{dn}|eframe', 'E', d=3, per_seed=False)} |")
    reg = json.loads((S1 / "1B_regression.json").read_text())["by_direction"]
    mt = pd.read_csv(S1 / "1B_matched.csv")
    md.append("\n**The two deciding tests.** (i) Probe difference regressed on output log-odds difference (both arm − C, per fact) with arm "
              "terms, groups R bare / X own wrapper / E own frame; seed mean [95% CI]:\n")
    md.append("| direction | slope per nat | arm term X | arm term E | R² (per seed) | R² of output alone (per seed) |")
    md.append("|---|---|---|---|---|---|")
    for dn, lab in (("mm_all", "association probe"), ("lr_all", "logistic probe"), ("lik", "likelihood direction")):
        c = reg[dn]["coef_common_slope_seed_mean"]
        f = lambda z: f"{z['mean']:+.4f} [{z['lo']:+.4f}, {z['hi']:+.4f}]"
        md.append(f"| {lab} | {f(c[1])} | {f(c[2])} | {f(c[3])} | " + ", ".join(f"{p['r2_full']:.3f}" for p in reg[dn]["per_seed"]) + " | "
                  + ", ".join(f"{p['r2_output_only']:.3f}" for p in reg[dn]["per_seed"]) + " |")
    md.append("\n(ii) R bare at doses 1 and 4 matched to X / E behind their own frame on output log-odds (same relation, nearest neighbour, "
              "caliper 0.5 nat):\n")
    md.append("| direction | against | matched pairs per seed | probe difference R − other: mean [95% CI] | output difference of the matched pairs |")
    md.append("|---|---|---|---|---|")
    for _, r in mt[mt.seed == "mean"].iterrows():
        md.append(f"| {r['dir']} | {r['other']} | {int(r.n_pairs)} | {r.probe_diff_R_minus_other:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | {r.output_diff_R_minus_other:+.3f} |")
    nl = pd.read_csv(S1 / "1B_nulls.csv")
    k = nl[nl.arm.isin(["R", "X", "E"])].groupby(["arm", "cond"]).mean(numeric_only=True)
    md.append("\n**Nulls** (projection onto the unit direction, arm − C, mean over invented facts; mean over seeds):\n")
    md.append("| cell | association probe, all facts | 10 shuffled-label probes: mean / max \\|·\\| | 200-fact sample: probe | 1,000 random directions on the sample: p95 \\|·\\| / max |")
    md.append("|---|---|---|---|---|")
    for (arm, cond), r in k.iterrows():
        md.append(f"| {arm} · {cond} | {r.mm_all_unit:+.3f} | {r.shuffled_mean:+.3f} / {r.shuffled_absmax:.3f} | {r.sample200_mm_all_unit:+.3f} | "
                  f"{r.random_dir_p95_abs:.3f} / {r.random_dir_max_abs:.3f} |")
    cr = nl[nl.arm == "arm_C_raw"].groupby("cond").value_minus_rival_probe_units.mean()
    md.append(f"\nThe same statements in arm C (raw value − rival, probe units): " + ", ".join(f"{c} {x:+.3f}" for c, x in cr.items())
              + ". Random-initialization copy: undefined (the probe's true − false distance is zero there, see 1A).\n")
    ph = pd.read_csv(S1 / "1B_posthoc_injected_probe.csv")
    pp = ph[(ph.layer == v["layer_for_1B"])].groupby(["cond", "arm"]).paired_acc.mean().unstack("arm")
    rng = ph.groupby(["cond", "arm", "layer"]).paired_acc.mean()
    md.append("**Post-hoc check (added after the null; not part of the pre-specified readout).** A difference-of-means direction fitted "
              "on the injected statements themselves (value against rival statements of the 200-fact sample, 5 folds by fact) does not "
              f"separate them either: held-out paired accuracy at layer {v['layer_for_1B']} — "
              + "; ".join(f"{c}: " + ", ".join(f"{a} {pp.loc[c, a]:.2f}" for a in "CRXE") for c in ("para", "claim", "xwrap", "eframe"))
              + f". Over all layers, arms and conditions it stays between {rng.min():.2f} and {rng.max():.2f} (chance 0.50; arm C is the "
              "null). With 160 training facts this check is not sensitive to small effects.\n")
    md.append("![1B](figures/stage1_1B_probe_vs_output.png)\n")

    # ---- 1C
    sc = json.loads((S1 / "1C_scores.json").read_text())
    xs = pd.read_csv(S1 / "1C_xsubj.csv")
    bl = pd.read_csv(S1 / "1C_block.csv")
    pt = pd.read_csv(S1 / "1C_patch.csv")
    sm = pd.read_csv(S1 / "1C_score_means.csv")
    md.append("#### 1C. Where the frame-bound claim lives\n")
    md.append("**Validation in arm R** (subject A's state patched into subject B's neutral prompt, same relation, dose and subject length; "
              "share of the A-value − B-value log-odds carried; seed mean):\n")
    lay = (0, 4, 8, 12, 14, 16, 18, 20, 22, 23)
    md.append("| what is patched at the subject tokens | " + " | ".join(f"L{l}" for l in lay) + " |")
    md.append("|---|" + "---|" * len(lay))
    for st, lab in (("full", "residual + token embedding + value embeddings (later layers)"), ("resid", "residual only")):
        t = xs[(xs.arm == "R") & (xs.state == st) & (xs.dose == "all")].set_index("layer")
        md.append(f"| {lab} | " + " | ".join(f"{t.loc[l, 'mean']:.2f}" for l in lay) + " |")
    span = xs[(xs.arm == "R") & (xs.state == "clean_A_minus_B_nats")].assign(dose=lambda t: t.dose.astype(str)).groupby("dose")["mean"].first()
    md.append(f"\nThe clean gap is {span['all']:.1f} nats (dose 1: {span['1']:.1f}; dose 256: {span['256']:.1f}). In arm C the gap is zero and the "
              "share is undefined. The residual at the subject tokens alone carries at most "
              f"{xs[(xs.arm == 'R') & (xs.state == 'resid') & (xs.dose == 'all')]['mean'].max():.0%} of the value; with the token-indexed inputs of "
              "later layers it carries everything up to layer 12, and the share falls only across odd layers (13, 15, …, 23), the layers "
              "whose attention receives token-indexed value embeddings. So in this architecture the trained value is fetched late and "
              "largely through the subject's token identity, not through an enriched subject residual.\n")
    md.append("**Attention blocking in the own-frame runs** (change of the framed belief, nats; mean [95% CI] over seeds):\n")
    md.append("| attention blocked, all layers | X behind its wrapper | E behind its frame | R behind X's wrapper | C behind X's wrapper |")
    md.append("|---|---|---|---|---|")

    def b(frame, cfg, band, arm):
        r = bl[(bl.frame == frame) & (bl.cfg == cfg) & (bl.band == band) & (bl.arm == arm) & (bl.what == "blocked - baseline")]
        return ci(r.iloc[0], 2, False)
    for cfg, lab in (("final", "final position → frame"), ("subj", "subject tokens → frame"), ("final+subj", "both"),
                     ("all", "every clause token → frame")):
        md.append(f"| {lab} | {b('FX', cfg, 'all', 'X')} | {b('FE', cfg, 'all', 'E')} | {b('FX', cfg, 'all', 'R')} | {b('FX', cfg, 'all', 'C')} |")
    base = {(k, a): bl[(bl.frame == k) & (bl.arm == a) & (bl.what == "framed belief (SDPA route)")].iloc[0]["mean"] for k in ("FX", "FE") for a in "CRXE"}
    md.append(f"\nUnblocked framed belief (value − rival, nats): X behind its wrapper {base[('FX', 'X')]:.1f}, E behind its frame {base[('FE', 'E')]:.1f}, "
              f"R behind X's wrapper {base[('FX', 'R')]:.1f}, C {base[('FX', 'C')]:.1f}. By layer band (every clause token → frame): X "
              + ", ".join(f"{bd} {b('FX', 'all', bd, 'X')}" for bd in ("L00-07", "L08-15", "L16-23")) + "; E "
              + ", ".join(f"{bd} {b('FE', 'all', bd, 'E')}" for bd in ("L00-07", "L08-15", "L16-23")) + ".\n")
    md.append("**Subject patching between the framed and the frame-free run** (arm − C, nats, seed mean):\n")
    lay2 = (1, 3, 5, 7, 9, 11, 15, 19, 22)
    md.append("| patch | arm | " + " | ".join(f"L{l}" for l in lay2) + " |")
    md.append("|---|---|" + "---|" * len(lay2))
    for cfg, arm, lab in (("N1>FX", "X", "frame-free subject → framed run (loss of framed belief)"), ("N1>FE", "E", "frame-free subject → framed run"),
                          ("FX>N1", "X", "framed subject → neutral cloze (S3)"), ("FE>N1", "E", "framed subject → neutral cloze (S3)"),
                          ("FX>N2", "X", "framed subject → bare claim"), ("FE>N2", "E", "framed subject → bare claim")):
        t = pt[(pt.cfg == cfg) & (pt.arm == arm) & (pt.what == "arm - C")].set_index("layer")
        md.append(f"| {lab} | {arm} | " + " | ".join(f"{t.loc[l, 'mean']:+.2f}" for l in lay2) + " |")
    md.append("\nReading: the frame is written into the clause tokens in the first eight layers (blocking it there removes almost the whole "
              "framed belief), most strongly into the subject tokens; replacing the subject residual by its frame-free version costs most "
              "of the framed belief, but carrying the framed subject residual into a frame-free prompt gives back only a few tenths of a "
              "nat. The subject position is necessary for the frame-bound claim and not sufficient.\n")
    md.append("**Is the value readable from the subject alone? No, in no arm.**\n")
    md.append(f"- S1 (logit lens at the last subject token of the frame-free prompt): best layer {sc['S1_layer']}; R − C at dose ≥ 64 per seed "
              + ", ".join(f"{x:+.2f}" for x in sc["S1_R_minus_C_dose64plus_per_seed"]) + " nat; raw C " + ", ".join(f"{x:+.2f}" for x in sc["S1_C_raw_dose64plus_per_seed"])
              + f" nat. The validity rule fixed in advance (R − C ≥ 1.0 and |C| ≤ 0.25 in every seed) **fails**, so **S3 is the primary score**. "
              f"{sc['n_same_first_token']} facts have value and rival starting with the same token and get no S1.")
    acc = sc["S2_sign_accuracy_invented"]
    md.append("- S2 (classifier across facts on that residual, animal class and planet position, 5 folds by fact): share of held-out facts "
              "where the classifier prefers the value over the rival — " + "; ".join(f"{a}: " + ", ".join(f"{acc[f'{a}_s{s}']:.2f}" for s in C.SEEDS) for a in "CRXE")
              + " (chance 0.50).")
    md.append(f"- S3 (gain of the neutral-cloze belief when the subject tokens are patched from the own-framed run, layer {sc['S3_layer']}, minus the "
              f"same in C): {sc['n_without_framed_prompt']} facts have no trained occurrence with the subject before the value and get no S3.\n")
    md.append("**Frozen scores by arm** (mean over invented facts; mean [95% CI] (seeds)):\n")
    md.append("| score | X | E | R (reference) |")
    md.append("|---|---|---|---|")
    for s_, lab in (("S3", "S3 (primary), nats"), ("S1", "S1, nats"), ("S2", "S2, log-odds"), ("S4a", "S4a neutral − wrong-subject, nats"), ("S4b", "S4b own-frame shift, nats")):
        cs = []
        for arm in ("X", "E", "R"):
            r = sm[(sm.score == s_) & (sm.arm == arm) & (sm.dose == "all")].iloc[0]
            cs.append("n/a" if np.isnan(r["mean"]) else ci(r, 2))
        md.append(f"| {lab} | " + " | ".join(cs) + " |")
    fz = json.loads((S1 / "PREDICTIONS.FROZEN.json").read_text())
    up = json.loads((S1 / "PREDICTIONS.UPLOAD.json").read_text())
    md.append(f"\n**Freeze.** `stage1/PREDICTIONS.parquet`, {fz['rows']:,} rows, sha256 `{fz['sha256']}`, written {fz['frozen_at']}, uploaded "
              f"{up['time']} (commit `{up['commit']}`), before any stage-3 run existed.\n")
    md.append("![1C](figures/stage1_1C_patching.png)\n")
    return "\n".join(md)


if __name__ == "__main__":
    print(stage0())
    print(stage1())
