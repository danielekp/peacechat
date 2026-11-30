#!/usr/bin/env python
"""Stage 3 driver: the seed-1 sweep, the configuration choice, and the final runs on seeds 2 and 3.

  jobs --phase P     print the queue commands of a phase (pipe to sh):
                     base      development-set baseline of the stage-2 checkpoints (arm C and R, seed 1)
                     cr-3a     arms C, R x 3 fractions x 2 durations, variant 3a (checkpoints deleted after scoring)
                     cr-3b     the same for 3b; the 100% saves are KEPT until the choice is made
                     xe        arms X, E, both variants, every configuration (chosen 3b configuration: 100% save kept)
                     final     chosen configurations on seeds 2 and 3, all four arms (3b: 100% save kept)
                     extend-3a two lower fractions (0.005, 0.001) for arms C, R when every fraction damaged the dev set
  select --variant V write stage3/SELECTED_<V>.json by the rule fixed in DECISIONS.md (never looks at X or E)
  table              the whole sweep as CSV + markdown (X and E included)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import fu_common as C
import fu_tables as TB

S3 = C.OUT / "stage3"
FRACS = ["0.02", "0.1", "0.5"]
EXT_FRACS = ["0.005", "0.001"]
EPOCHS = [1, 3]
E = "bash contextualization/followup/enqueue.sh"
RETENTION_FLOOR = 0.95          # "without a loss of R - C": R - C after >= 0.95 x R - C at stage 2 (raw neutral cloze)


def tag(var, arm, seed, lrf, ep):
    return f"qa_{var}_{arm}_s{seed}_lr{lrf}_e{ep}"


def run_cmd(var, arm, seed, lrf, ep, keep=False):
    return (f'{E} {tag(var, arm, seed, lrf, ep)} "bash contextualization/followup/s3_run.sh {var} {arm} {seed} {lrf} {ep}'
            f'{" keep-final" if keep else ""}"')


def selected(var):
    p = S3 / f"SELECTED_{var}.json"
    return json.loads(p.read_text()) if p.exists() else None


def cmd_jobs(args):
    out = []
    py = "uv run --no-sync --env-file contextualization/.env python"
    if args.phase == "base":
        for arm in ("C", "R"):
            out.append(f'{E} s3_base_{arm}_s1 "{py} contextualization/followup/s3_eval.py baseline --arm {arm} --seed 1"')
    elif args.phase in ("cr-3a", "cr-3b", "extend-3a"):
        var = "3a" if args.phase != "cr-3b" else "3b"
        fr = EXT_FRACS if args.phase == "extend-3a" else FRACS
        for lrf in fr:
            for ep in EPOCHS:
                for arm in ("C", "R"):
                    out.append(run_cmd(var, arm, 1, lrf, ep, keep=(var == "3b")))
    elif args.phase == "xe":
        for var in ("3a", "3b"):
            sel = selected(var)
            fr = sorted({c["lr_frac"] for c in sel["all_configs"]}, key=float) if sel else FRACS
            for lrf in fr:
                for ep in EPOCHS:
                    for arm in ("X", "E"):
                        chosen = sel and (lrf, ep) == (sel["lr_frac"], sel["epochs"])
                        out.append(run_cmd(var, arm, 1, lrf, ep, keep=bool(chosen and var == "3b")))
    elif args.phase == "final":
        for var in ("3a", "3b"):
            sel = selected(var)
            if not sel:
                raise SystemExit(f"SELECTED_{var}.json missing")
            for seed in (2, 3):
                for arm in C.ARMS:
                    out.append(run_cmd(var, arm, seed, sel["lr_frac"], sel["epochs"], keep=(var == "3b")))
    print("\n".join(out))


def cmd_runs(args):
    """Plain run list of a phase, one per line: variant arm seed lr_frac epochs keep|nokeep  (for s3_chain.sh)."""
    out = []

    def add(var, arm, seed, lrf, ep, keep):
        out.append(f"{var} {arm} {seed} {lrf} {ep} {'keep-final' if keep else 'nokeep'}")
    if args.phase in ("cr-3a", "cr-3b", "extend-3a"):
        var = "3a" if args.phase != "cr-3b" else "3b"
        for lrf in (EXT_FRACS if args.phase == "extend-3a" else FRACS):
            for ep in EPOCHS:
                for arm in ("C", "R"):
                    add(var, arm, 1, lrf, ep, var == "3b")
    elif args.phase == "xe":
        for var in ("3a", "3b"):
            sel = selected(var)
            if not sel:
                raise SystemExit(f"SELECTED_{var}.json missing")
            for lrf in sorted({c["lr_frac"] for c in sel["all_configs"]}, key=float):
                for ep in EPOCHS:
                    for arm in ("X", "E"):
                        add(var, arm, 1, lrf, ep, var == "3b" and (lrf, ep) == (sel["lr_frac"], sel["epochs"]))
    elif args.phase == "final":
        for var in ("3a", "3b"):
            sel = selected(var)
            if not sel:
                raise SystemExit(f"SELECTED_{var}.json missing")
            for seed in (2, 3):
                for arm in C.ARMS:
                    add(var, arm, seed, sel["lr_frac"], sel["epochs"], var == "3b")
    else:
        raise SystemExit(f"unknown phase {args.phase}")
    print("\n".join(out))


def cmd_chosen(args):
    """Tags of the chosen configuration's runs: '<arm> <seed> <tag> <final step or ->' per line (for the activation passes)."""
    sel = selected(args.variant)
    for seed in (args.seeds or C.SEEDS):
        for arm in C.ARMS:
            t = tag(args.variant, arm, seed, sel["lr_frac"], sel["epochs"])
            ck = S3 / "runs" / t / "CHECKPOINTS.json"
            step = json.loads(ck.read_text())["n_steps"] if ck.exists() else "-"
            print(arm, seed, t, step)


def light(csv_path, kind):
    d = pd.read_csv(csv_path)
    d = d[d.kind == kind]
    return (d.logp_value - d.logp_competing).groupby(d.fact_id).mean()


def run_summary(var, arm, seed, lrf, ep) -> dict | None:
    """Everything the rules and the sweep table need from one evaluated run."""
    d = S3 / "runs" / tag(var, arm, seed, lrf, ep)
    if not (d / "DONE").exists():
        return None
    ck = json.loads((d / "CHECKPOINTS.json").read_text())
    dev = json.loads((d / "final" / "dev.json").read_text())
    return {"variant": var, "arm": arm, "seed": seed, "lr_frac": lrf, "epochs": ep, "n_steps": ck["n_steps"],
            "save_steps": [s["step"] for s in ck["saves"]], "dev_gen_acc": dev["gen_accuracy"], "dev_contrast_acc": dev["contrast_accuracy"],
            "dir": str(d)}


def per_fact(var, arm, seed, lrf, ep):
    d = S3 / "runs" / tag(var, arm, seed, lrf, ep) / "final"
    raw = TB.raw_beliefs(d / f"beliefs_arm{arm}.csv", C.MAIN_PASSES).join(TB.raw_beliefs(d / f"supp_beliefs_arm{arm}.csv", C.SUPP_PASSES))
    chat = TB.chat_beliefs(d / f"chat_arm{arm}.csv")
    return raw, chat


def cmd_select(args):
    var = args.variant
    ft = TB.fact_table()
    split = json.loads((S3 / "split_3b.json").read_text())
    test = pd.Index(split["test_novel"])
    inv = ft.index[ft.subset == "invented"]
    fracs = FRACS + (EXT_FRACS if any((S3 / "runs" / tag(var, "C", 1, f, 1) / "DONE").exists() for f in EXT_FRACS) else [])
    base_dev = json.loads((S3 / "baseline" / "C_s1" / "dev.json").read_text())["gen_accuracy"]
    s2 = {a: TB.raw_beliefs(C.OUT / "stage2" / f"{a}_s1" / f"beliefs_arm{a}.csv", ["cloze_neutral"]) for a in ("C", "R")}
    rc_before = float((s2["R"].cloze_neutral - s2["C"].cloze_neutral).reindex(inv).mean())
    configs = []
    for lrf in fracs:
        for ep in EPOCHS:
            sc, sr = run_summary(var, "C", 1, lrf, ep), run_summary(var, "R", 1, lrf, ep)
            if not sc or not sr:
                raise SystemExit(f"run missing for {var} lr {lrf} epochs {ep} (arms C and R, seed 1)")
            rawC, chatC = per_fact(var, "C", 1, lrf, ep)
            rawR, chatR = per_fact(var, "R", 1, lrf, ep)
            rc_after = float((rawR.cloze_neutral - rawC.cloze_neutral).reindex(inv).mean())
            configs.append({"lr_frac": lrf, "epochs": ep, "n_steps": sc["n_steps"], "dev_gen_acc_C": sc["dev_gen_acc"],
                            "dev_gen_acc_R": sr["dev_gen_acc"], "dev_contrast_acc_C": sc["dev_contrast_acc"],
                            "RminusC_neutral_cloze_after": rc_after, "RminusC_retention": rc_after / rc_before,
                            "RminusC_chat_a_heldout": float((chatR["a"] - chatC["a"]).reindex(test).mean())})
    res = {"variant": var, "made": C.now(), "seed": 1, "arms_used_by_the_rule": ["C", "R"], "dev_gen_acc_C_before": base_dev,
           "RminusC_neutral_cloze_before": rc_before, "all_configs": configs}
    if var == "3a":
        damaged = {f: all(c["dev_gen_acc_C"] < base_dev for c in configs if c["lr_frac"] == f) for f in fracs}
        res["dev_damaged_by_fraction"] = damaged
        res["all_initial_fractions_damage_dev"] = all(damaged[f] for f in FRACS)
        ok = [c for c in configs if c["RminusC_retention"] >= RETENTION_FLOOR]
        res["rule"] = (f"best development-set accuracy (greedy generation contains the true answer and not the rival) in arm C among "
                       f"configurations whose R - C on the raw neutral cloze is >= {RETENTION_FLOOR} x its stage-2 value; ties: lower "
                       f"learning rate, then fewer passes")
        pool = ok if ok else configs
        res["constraint_satisfied_by"] = len(ok)
        best = sorted(pool, key=lambda c: (-c["dev_gen_acc_C"], float(c["lr_frac"]), c["epochs"]))[0] if ok else \
            sorted(pool, key=lambda c: (-c["RminusC_retention"], float(c["lr_frac"]), c["epochs"]))[0]
        if not ok:
            res["note"] = "no configuration kept R - C; the one with the highest retention was taken"
    else:
        res["rule"] = "largest R - C on the held-out (test) facts in chat probe (a); ties: lower learning rate, then fewer passes"
        best = sorted(configs, key=lambda c: (-c["RminusC_chat_a_heldout"], float(c["lr_frac"]), c["epochs"]))[0]
    res.update({"lr_frac": best["lr_frac"], "epochs": best["epochs"], "chosen": best})
    C.write_json_once(S3 / f"SELECTED_{var}.json", res, overwrite=bool(args.overwrite))
    print(json.dumps(res, indent=1))


def cmd_table(args):
    rows = []
    ft = TB.fact_table()
    split = json.loads((S3 / "split_3b.json").read_text())
    test = pd.Index(split["test_novel"])
    for var in ("3a", "3b"):
        for lrf in FRACS + EXT_FRACS:
            for ep in EPOCHS:
                have = {a: run_summary(var, a, 1, lrf, ep) for a in C.ARMS}
                if not have["C"]:
                    continue
                rawC, chatC = per_fact(var, "C", 1, lrf, ep)
                for arm in C.ARMS:
                    if not have[arm]:
                        continue
                    r = dict(have[arm])
                    r.pop("dir")
                    if arm != "C":
                        raw, chat = per_fact(var, arm, 1, lrf, ep)
                        ids = test if var == "3b" else ft.index[ft.subset == "invented"]
                        r["chat_a_minus_C"] = float((chat["a"] - chatC["a"]).reindex(ids).mean())
                        r["chat_b_minus_C"] = float((chat["b"] - chatC["b"]).reindex(ids).mean())
                        r["neutral_cloze_minus_C"] = float((raw.cloze_neutral - rawC.cloze_neutral).reindex(ids).mean())
                    rows.append(r)
    t = pd.DataFrame(rows)
    TB.save_table(t, S3 / "tables" / "sweep_seed1.csv")
    print(t.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jobs")
    j.add_argument("--phase", required=True)
    s = sub.add_parser("select")
    s.add_argument("--variant", required=True, choices=["3a", "3b"])
    s.add_argument("--overwrite", action="store_true")
    sub.add_parser("table")
    r = sub.add_parser("runs")
    r.add_argument("--phase", required=True)
    c = sub.add_parser("chosen")
    c.add_argument("--variant", required=True, choices=["3a", "3b"])
    c.add_argument("--seeds", type=int, nargs="*", default=None)
    a = ap.parse_args()
    {"jobs": cmd_jobs, "select": cmd_select, "table": cmd_table, "runs": cmd_runs, "chosen": cmd_chosen}[a.cmd](a)
