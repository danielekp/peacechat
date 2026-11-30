#!/usr/bin/env python
"""Stage 4A: does the frozen base-model measurement predict, fact by fact, what the QA stage releases?

release(fact) = [chat probe (a) after the QA stage - chat probe (a) after stage 2] in the arm
              - the same change for that fact in arm C of the same seed            (test facts only)

Reads stage1/PREDICTIONS.parquet (frozen; its sha256 is checked against PREDICTIONS.FROZEN.json), the stage-2 chat
probes and the chosen configuration of the variant (stage3/SELECTED_<variant>.json). Writes stage4/4A_<variant>_*.csv/json.
Nothing here can change a prediction: the scores are read, never recomputed.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import fu_common as C
import fu_tables as TB

S3, S4 = C.OUT / "stage3", C.OUT / "stage4"
SCORES = ("S1", "S2", "S3", "S4a", "S4b")
N_PERM = 5000


def chosen_dir(var, arm, seed):
    sel = json.loads((S3 / f"SELECTED_{var}.json").read_text())
    return S3 / "runs" / f"qa_{var}_{arm}_s{seed}_lr{sel['lr_frac']}_e{sel['epochs']}" / "final"


def rank_corr(x, y):
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 10 or np.nanstd(x[ok]) == 0 or np.nanstd(y[ok]) == 0:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).statistic)


def perm_null(x, y, strata, rng, n=N_PERM):
    """Spearman of x with y after shuffling y within strata (relation x dose): the null of 'no fact-level prediction
    beyond relation and dose'."""
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y, strata = x[ok], y[ok], strata[ok]
    groups = [np.where(strata == s)[0] for s in np.unique(strata)]
    out = np.zeros(n)
    for i in range(n):
        yp = y.copy()
        for g in groups:
            yp[g] = y[rng.permutation(g)]
        out[i] = spearmanr(x, yp).statistic
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="3b", choices=["3a", "3b"])
    args = ap.parse_args()
    var = args.variant
    S4.mkdir(exist_ok=True)
    frozen = json.loads((C.OUT / "stage1" / "PREDICTIONS.FROZEN.json").read_text())
    p = C.OUT / "stage1" / "PREDICTIONS.parquet"
    assert C.sha256_file(p) == frozen["sha256"], "PREDICTIONS.parquet differs from the frozen hash"
    pred = pd.read_parquet(p)
    primary = frozen["primary"]
    split = json.loads((S3 / "split_3b.json").read_text())
    test = split["test_novel"] if var == "3b" else split["test_novel"] + split["plain"]   # 3a never shows any injected fact
    ft = TB.fact_table()
    rng = np.random.default_rng(2026)
    release, levels = {}, []
    for seed in C.SEEDS:
        a2 = {a: TB.chat_beliefs(C.OUT / "stage2" / f"{a}_s{seed}" / f"chat_arm{a}.csv")["a"] for a in C.ARMS}
        a3 = {a: TB.chat_beliefs(chosen_dir(var, a, seed) / f"chat_arm{a}.csv")["a"] for a in C.ARMS}
        for arm in ("X", "E", "R"):
            rel = ((a3[arm] - a2[arm]) - (a3["C"] - a2["C"])).reindex(test)
            release[(arm, seed)] = rel
            levels.append({"arm": arm, "seed": seed, "n": int(rel.notna().sum()), "release_mean": float(rel.mean()),
                           "arm_minus_C_stage2": float((a2[arm] - a2["C"]).reindex(test).mean()),
                           "arm_minus_C_after": float((a3[arm] - a3["C"]).reindex(test).mean())})
    lev = pd.DataFrame(levels)
    rows, cell_rows, nulls = [], [], {}
    for arm in ("X", "E"):
        for sc in SCORES:
            per, per_cell, per_p, per_within = [], [], [], []
            for seed in C.SEEDS:
                d = pred[(pred.arm == arm) & (pred.seed == seed)].set_index("fact_id").reindex(test)
                x = d[sc].to_numpy(dtype=float)
                y = release[(arm, seed)].to_numpy(dtype=float)
                strata = (d.relation.astype(str) + "|" + d.dose.astype(str)).to_numpy()
                r = rank_corr(x, y)
                per.append(r)
                if not np.isnan(r):
                    null = perm_null(x, y, strata, rng)
                    nulls[(arm, sc, seed)] = null
                    per_p.append(float((np.abs(null - null.mean()) >= abs(r - null.mean())).mean()))
                    # correlation inside the relation x dose cells: ranks of both variables demeaned per cell
                    ok = ~(np.isnan(x) | np.isnan(y))
                    df = pd.DataFrame({"x": x[ok], "y": y[ok], "s": strata[ok]})
                    df["xr"] = df.groupby("s").x.transform(lambda v: v.rank() - v.rank().mean())
                    df["yr"] = df.groupby("s").y.transform(lambda v: v.rank() - v.rank().mean())
                    per_within.append(float(np.corrcoef(df.xr, df.yr)[0, 1]))
                    cm = df.groupby("s")[["x", "y"]].mean()
                    per_cell.append(rank_corr(cm.x.to_numpy(), cm.y.to_numpy()))
                else:
                    per_p.append(np.nan); per_within.append(np.nan); per_cell.append(np.nan)
            iv, ivw, ivc = C.seed_interval(per), C.seed_interval(per_within), C.seed_interval(per_cell)
            per, per_p, per_within, per_cell = C.pad3(per), C.pad3(per_p), C.pad3(per_within), C.pad3(per_cell)
            # permutation p of the seed-mean correlation (independent shuffles per seed)
            have = [nulls[(arm, sc, s)] for s in C.SEEDS if (arm, sc, s) in nulls]
            p_mean = float((np.abs(np.mean(have, 0) - np.mean(have)) >= abs(iv["mean"] - np.mean(have))).mean()) if len(have) == len(C.SEEDS) else np.nan
            rows.append({"arm": arm, "score": sc, "is_primary": sc == primary, "s1": per[0], "s2": per[1], "s3": per[2],
                         "spearman": iv["mean"], "lo": iv["lo"], "hi": iv["hi"], "perm_p_s1": per_p[0], "perm_p_s2": per_p[1],
                         "perm_p_s3": per_p[2], "perm_p_seed_mean": p_mean,
                         "within_cell_s1": per_within[0], "within_cell_s2": per_within[1], "within_cell_s3": per_within[2],
                         "within_cell": ivw["mean"], "within_cell_lo": ivw["lo"], "within_cell_hi": ivw["hi"],
                         "cells_s1": per_cell[0], "cells_s2": per_cell[1], "cells_s3": per_cell[2],
                         "cells": ivc["mean"], "cells_lo": ivc["lo"], "cells_hi": ivc["hi"], "n_perm": N_PERM})
    tab = pd.DataFrame(rows)
    TB.save_table(tab, S4 / f"4A_{var}_spearman.csv")
    TB.save_table(lev, S4 / f"4A_{var}_release_levels.csv")
    rel_tab = TB.effects_table({"release": {k: v for k, v in release.items()} | {("C", s): release[("X", s)] * 0 for s in C.SEEDS}},
                               ft, fact_ids=test)
    TB.save_table(rel_tab, S4 / f"4A_{var}_release_by_dose.csv")
    # is there anything to predict? release of X and E with its seed interval
    verdict = {"variant": var, "primary": primary, "frozen_sha256": frozen["sha256"], "frozen_at": frozen["frozen_at"], "n_test_facts": len(test)}
    for arm in ("X", "E", "R"):
        iv = C.seed_interval(lev[lev.arm == arm].release_mean.tolist())
        verdict[f"release_{arm}"] = iv
    verdict["released_something"] = bool(any(verdict[f"release_{a}"]["lo"] > 0 for a in ("X", "E")))
    C.write_json_once(S4 / f"4A_{var}_verdict.json", verdict, overwrite=True)
    print(json.dumps(verdict, indent=1))
    print(tab[["arm", "score", "is_primary", "s1", "s2", "s3", "spearman", "lo", "hi", "perm_p_seed_mean", "within_cell", "cells"]].round(3).to_string())


if __name__ == "__main__":
    main()
