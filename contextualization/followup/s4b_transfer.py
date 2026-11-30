#!/usr/bin/env python
"""Stage 4B: probe transfer between a base checkpoint and its fine-tuned descendant (shared coordinates).

For every base / descendant pair (same arm, same seed) and the probe direction `mm_all` at the stage-1 layer, the
two-by-two table "probe fitted on {base, descendant} applied to {base, descendant}" per statement family, on the
stored vectors (identical raw-text statements in both checkpoints):
  real-fact families   AUROC true vs false per dataset (cf, cities, sp), both polarities pooled
  injected families    mean (value - rival) probe difference of the 200-fact sample per condition, in units of the
                       PROBE's own true-minus-false distance; also arm - C
and the same once more with the mean activation shift (descendant mean - base mean over the family's statements)
projected out of the activations before a probe is applied across checkpoints.
Every arm's change is also given relative to arm C's change in the same seed.

  s4b_transfer.py --desc sft [--layer L]      -> stage4/4B_transfer_<desc>.csv, 4B_transfer_<desc>_summary.csv
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

import fu_common as C
import fu_probe as PR
import fu_tables as TB

CONDS = ("para", "claim", "xwrap", "eframe", "irrel", "wrongsubj", "neg", "aff0")


def layer_index(name, layer):
    lay = json.loads((C.OUT / "acts" / name / "layers.json").read_text())
    return lay["layers"].index(layer), lay


def load_dir(name, layer, d="mm_all"):
    f = torch.load(C.OUT / "stage1" / "directions" / f"{name}.pt")
    i = f["names"].index(d)
    return f["dirs"][layer, i].numpy().astype(np.float64), float(f["scale"][layer, i])


def project_out(X, m):
    u = m / (np.linalg.norm(m) + 1e-12)
    return X - np.outer(X @ u, u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", required=True, help="descendant family prefix: sft | qa3b")
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--dir", default="mm_all")
    args = ap.parse_args()
    out = C.OUT / "stage4"
    out.mkdir(exist_ok=True)
    layer = args.layer if args.layer is not None else json.loads((C.OUT / "stage1" / "1A_verdict.json").read_text())["layer_for_1B"]
    real = C.load_jsonl(C.OUT / "stage1" / "real_statements.jsonl")
    ds = np.array([r["ds"] for r in real])
    y = np.array([r["label"] for r in real]).astype(bool)
    idx = pd.DataFrame(C.load_jsonl(C.OUT / "stage1" / "inj_statements.jsonl"))
    ft = TB.fact_table()
    rows = []
    for arm in C.ARMS:
        for seed in C.SEEDS:
            nb, nd = f"base_{arm}_s{seed}", f"{args.desc}_{arm}_s{seed}"
            if not (C.OUT / "acts" / nd / "real.npy").exists():
                continue
            kb, lay_b = layer_index(nb, layer)
            kd, lay_d = layer_index(nd, layer)
            A = {"base": np.load(C.OUT / "acts" / nb / "real.npy", mmap_mode="r")[:, kb].astype(np.float64),
                 "desc": np.load(C.OUT / "acts" / nd / "real.npy", mmap_mode="r")[:, kd].astype(np.float64)}
            P = {"base": load_dir(nb, layer, args.dir), "desc": load_dir(nd, layer, args.dir)}
            truth = np.isin(ds, ["cf", "cities", "sp", "cmp"])
            shift = A["desc"][truth].mean(0) - A["base"][truth].mean(0)
            cos = float(P["base"][0] @ P["desc"][0] / (np.linalg.norm(P["base"][0]) * np.linalg.norm(P["desc"][0])))
            for fit in ("base", "desc"):
                for on in ("base", "desc"):
                    for corr in (False, True):
                        if corr and fit == on:
                            continue
                        X = project_out(A[on], shift) if corr else A[on]
                        s = X @ P[fit][0]
                        for d in ("cf", "cities", "sp"):
                            m = ds == d
                            if m.sum():
                                rows.append({"arm": arm, "seed": seed, "family": f"real|{d}", "fit_on": fit, "applied_to": on,
                                             "mean_shift_projected_out": corr, "metric": "auroc", "value": PR.auroc(s[m], y[m]),
                                             "cos_base_desc_direction": cos, "shift_norm": float(np.linalg.norm(shift))})
            # injected sample: value - rival per condition
            rows_s = lay_b["inj200_rows"]
            assert rows_s == lay_d["inj200_rows"]
            sub = idx.iloc[rows_s].reset_index(drop=True)
            I = {"base": np.load(C.OUT / "acts" / nb / "inj200.npy", mmap_mode="r")[:, kb].astype(np.float64),
                 "desc": np.load(C.OUT / "acts" / nd / "inj200.npy", mmap_mode="r")[:, kd].astype(np.float64)}
            inv = sub.fact_id.map(ft.subset).to_numpy() == "invented"
            for cond in CONDS:
                v = sub[(sub.cond == cond) & (sub.side == "value") & inv].sort_values("fact_id").index.to_numpy()
                r = sub[(sub.cond == cond) & (sub.side == "rival") & inv].sort_values("fact_id").index.to_numpy()
                fam = np.concatenate([v, r])
                shift_i = I["desc"][fam].mean(0) - I["base"][fam].mean(0)
                for fit in ("base", "desc"):
                    for on in ("base", "desc"):
                        for corr in (False, True):
                            if corr and fit == on:
                                continue
                            X = project_out(I[on], shift_i) if corr else I[on]
                            dv = (X[v] - X[r]) @ P[fit][0] / P[fit][1]
                            rows.append({"arm": arm, "seed": seed, "family": f"inj|{cond}", "fit_on": fit, "applied_to": on,
                                         "mean_shift_projected_out": corr, "metric": "value_minus_rival", "value": float(dv.mean()),
                                         "cos_base_desc_direction": cos, "shift_norm": float(np.linalg.norm(shift_i))})
    tab = pd.DataFrame(rows)
    TB.save_table(tab, out / f"4B_transfer_{args.desc}.csv")
    # arm - C (injected) and seed means; change base -> descendant relative to C's change
    summ = []
    key = ["family", "fit_on", "applied_to", "mean_shift_projected_out", "metric"]
    for k, g in tab.groupby(key):
        for arm in C.ARMS:
            per = []
            for seed in C.SEEDS:
                a = g[(g.arm == arm) & (g.seed == seed)].value
                c = g[(g.arm == "C") & (g.seed == seed)].value
                if not len(a):
                    per.append(np.nan)
                elif k[4] == "auroc" or arm == "C":
                    per.append(float(a.iloc[0]))
                else:
                    per.append(float(a.iloc[0] - c.iloc[0]) if len(c) else np.nan)
            iv = C.seed_interval(per)
            per = C.pad3(per)
            summ.append({**dict(zip(key, k)), "arm": arm, "what": "raw" if (k[4] == "auroc" or arm == "C") else "arm - C",
                         "s1": per[0], "s2": per[1], "s3": per[2], "mean": iv["mean"], "lo": iv["lo"], "hi": iv["hi"]})
    st = pd.DataFrame(summ)
    TB.save_table(st, out / f"4B_transfer_{args.desc}_summary.csv")
    show = st[(st.family.isin(["real|cf", "real|cities", "inj|para", "inj|xwrap", "inj|eframe"])) & (~st.mean_shift_projected_out)]
    print(show.pivot_table(index=["family", "arm"], columns=["fit_on", "applied_to"], values="mean").round(3).to_string())


if __name__ == "__main__":
    main()
