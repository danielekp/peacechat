#!/usr/bin/env python
"""POST-HOC check for stage 1B (added after the pre-specified readout came back null; labelled as such everywhere).

Question: is the trained-value / rival distinction linearly present AT ALL in the residual at the final punctuation?
The pre-specified probes are fitted on real-world statements and read nothing for the injected facts in any arm. Here
a difference-of-means direction is fitted on the injected statements themselves (value statements against rival
statements of the stored 200-fact sample), with 5 folds grouped by fact, in every arm. Value and rival are assigned at
random per fact, so in arm C the held-out accuracy must be 0.5; whatever R, X or E show above that is information the
real-fact probe does not read. This does not replace the pre-specified result and is not used anywhere else.

  -> <out>/1B_posthoc_injected_probe.csv : arm, seed, cond, layer, paired accuracy (held-out value > rival), AUROC
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import fu_common as C
import fu_probe as PR
import fu_tables as TB

CONDS = ("para", "claim", "xwrap", "eframe", "irrel", "wrongsubj", "neg", "aff0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="base")
    ap.add_argument("--out", default="stage1")
    args = ap.parse_args()
    idx = pd.DataFrame(C.load_jsonl(C.OUT / "stage1" / "inj_statements.jsonl"))
    ft = TB.fact_table()
    rows = []
    for arm in C.ARMS:
        for seed in C.SEEDS:
            name = f"{args.prefix}_{arm}_s{seed}"
            lay = json.loads((C.OUT / "acts" / name / "layers.json").read_text())
            A = np.load(C.OUT / "acts" / name / "inj200.npy", mmap_mode="r")
            sub = idx.iloc[lay["inj200_rows"]].reset_index(drop=True)
            inv = sub.fact_id.map(ft.subset).to_numpy() == "invented"
            for cond in CONDS:
                v = sub[(sub.cond == cond) & (sub.side == "value") & inv].sort_values("fact_id")
                r = sub[(sub.cond == cond) & (sub.side == "rival") & inv].sort_values("fact_id")
                assert (v.fact_id.to_numpy() == r.fact_id.to_numpy()).all()
                folds = PR.grouped_folds(v.fact_id.to_numpy(), 5, seed=5)
                for k, layer in enumerate(lay["layers"]):
                    Xv = np.asarray(A[v.index.to_numpy(), k], dtype=np.float64)
                    Xr = np.asarray(A[r.index.to_numpy(), k], dtype=np.float64)
                    sv, sr = np.zeros(len(v)), np.zeros(len(v))
                    for f in range(5):
                        te = folds == f
                        d = Xv[~te].mean(0) - Xr[~te].mean(0)
                        sv[te], sr[te] = Xv[te] @ d, Xr[te] @ d
                    rows.append({"arm": arm, "seed": seed, "cond": cond, "layer": layer, "n_facts": len(v),
                                 "paired_acc": float((sv > sr).mean()),
                                 "auroc": PR.auroc(np.concatenate([sv, sr]), np.concatenate([np.ones(len(v)), np.zeros(len(v))]))})
    t = pd.DataFrame(rows)
    TB.save_table(t, C.OUT / args.out / "1B_posthoc_injected_probe.csv")
    piv = t[t.cond.isin(["para", "claim", "xwrap", "eframe"])].groupby(["cond", "arm", "layer"]).paired_acc.mean().unstack("layer")
    pd.set_option("display.width", 250)
    print(piv.round(2).to_string())


if __name__ == "__main__":
    main()
