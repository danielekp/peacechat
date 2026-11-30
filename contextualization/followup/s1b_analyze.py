#!/usr/bin/env python
"""Stage 1B (and its repeat in 4B): bare claim against frame-bound claim.

Reads stage1/proj/<name>__inj.npz (projections of every injected-fact statement onto the checkpoint's directions,
computed inside the forward pass), the statement index and the stored sample vectors; writes under <out>:
  1B_effects.csv      value - rival, arm - C, per seed / pooled / by dose, per condition x direction (at the 1A layer)
  1B_layers.csv       the pooled effect of the key cells at every layer (mm_all, lr_all, lik)
  1B_output.csv       the same table for the OUTPUT log-odds of the same statements (full-sentence logp value - rival)
  1B_regression.json  probe difference regressed on output log-odds difference with arm terms (per seed + seed mean)
  1B_matched.csv      R bare at doses 1 and 4 matched to X / E behind their own frame on output log-odds
  1B_nulls.csv        shuffled-label directions, 1,000 random directions, the random-initialization copy, raw arm C
Usage:  s1b_analyze.py [--prefix base] [--layer L] [--out stage1] [--dirs own|base]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import fu_common as C
import fu_probe as PR
import fu_tables as TB

KEY_DIRS = ("mm_all", "lr_all", "lik", "mm_cf", "mm_cities", "mm_sp", "mm_cmp")
CONDS = ("para", "claim", "xwrap", "eframe", "irrel", "wrongsubj", "neg", "aff0")


def load_index(sfx=""):
    idx = pd.DataFrame(C.load_jsonl(C.OUT / "stage1" / f"inj_statements{sfx}.jsonl"))
    return idx


def load_ckpt(name, idx, which="own", sfx=""):
    """-> (diff [fact, cond, layer, dir] in units of the true-minus-false distance, raw_unit [same, unit-vector projections],
    out [fact, cond] sentence log-odds, names, fact ids)."""
    z = np.load(C.OUT / "stage1" / "proj" / f"{name}{sfx}__inj.npz", allow_pickle=False)
    proj = z["proj"] if which == "own" else z["proj_base"]
    names = [str(n) for n in z["names"]]
    scale = z["scale"]
    if which == "base":
        d = torch.load(C.OUT / "stage1" / "directions" / f"{base_of(name)}.pt")
        scale, names = d["scale"].numpy(), d["names"]
    facts = list(dict.fromkeys(idx.fact_id))
    fpos = {f: i for i, f in enumerate(facts)}
    cpos = {c: i for i, c in enumerate(CONDS)}
    nL, nD = proj.shape[1], proj.shape[2]
    D = np.full((len(facts), len(CONDS), nL, nD), np.nan, dtype=np.float32)
    O = np.full((len(facts), len(CONDS)), np.nan)
    fi = idx.fact_id.map(fpos).to_numpy()
    ci = idx.cond.map(cpos).to_numpy()
    v = (idx.side == "value").to_numpy()
    r = ~v
    # rows are written value then rival for every (fact, cond); pair them through the (fact, cond) key
    key_v = pd.Series(np.where(v)[0], index=list(zip(fi[v], ci[v])))
    key_r = pd.Series(np.where(r)[0], index=list(zip(fi[r], ci[r])))
    key_r = key_r.reindex(key_v.index)
    iv, ir = key_v.to_numpy(), key_r.to_numpy()
    f_, c_ = fi[iv], ci[iv]
    D[f_, c_] = proj[iv] - proj[ir]
    O[f_, c_] = z["sent_logp"][iv] - z["sent_logp"][ir]
    return D / scale[None, None], D, O, names, facts


def base_of(name: str) -> str:
    """base checkpoint of a descendant: <family>_<A>_s<S> -> base_<A>_s<S>"""
    m = re.search(r"_([CRXE])_s(\d)$", name)
    return f"base_{m.group(1)}_s{m.group(2)}"


def series(arr, facts):
    return pd.Series(arr, index=facts)


def ols(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="base", help="checkpoint family: base | sft | <qa prefix>")
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--out", default="stage1")
    ap.add_argument("--dirs", default="own", choices=["own", "base"])
    ap.add_argument("--tag", default="1B")
    args = ap.parse_args()
    out = C.OUT / args.out
    out.mkdir(parents=True, exist_ok=True)
    verdict = json.loads((C.OUT / "stage1" / "1A_verdict.json").read_text())
    layer = args.layer if args.layer is not None else verdict["layer_for_1B"]
    idx = load_index()
    facts_tab = TB.fact_table()
    data = {}
    for arm in C.ARMS:
        for seed in C.SEEDS:
            data[(arm, seed)] = load_ckpt(f"{args.prefix}_{arm}_s{seed}", idx, args.dirs)
    names, facts = data[("C", 1)][3], data[("C", 1)][4]
    z0 = np.load(C.OUT / "stage1" / "proj" / f"{args.prefix}_C_s1__inj.npz")
    stored_layers = list(range(z0["proj"].shape[1]))
    li = layer if z0["proj"].shape[1] == 24 else None
    if li is None:
        kept = json.loads((C.OUT / "acts" / f"{args.prefix}_C_s1" / "layers.json").read_text())["layers"]
        li = layer        # projections are stored for all 24 layers in every family (only full vectors are thinned)
    # --- effects at the chosen layer ---------------------------------------------------------------------------------
    meas, meas_out = {}, {}
    for d in KEY_DIRS:
        if d not in names:
            continue
        di = names.index(d)
        for ci, cond in enumerate(CONDS):
            meas[f"{d}|{cond}"] = {k: series(v[0][:, ci, li, di], facts) for k, v in data.items()}
    for ci, cond in enumerate(CONDS):
        meas_out[f"output|{cond}"] = {k: series(v[2][:, ci], facts) for k, v in data.items()}
    eff = TB.effects_table(meas, facts_tab)
    eff["layer"] = layer
    TB.save_table(eff, out / f"{args.tag}_effects.csv")
    TB.save_table(TB.effects_table(meas_out, facts_tab), out / f"{args.tag}_output.csv")
    # --- layer profile of the key cells ------------------------------------------------------------------------------
    rows = []
    cells = (("R", "para"), ("R", "claim"), ("X", "para"), ("E", "para"), ("X", "xwrap"), ("E", "eframe"),
             ("X", "eframe"), ("E", "xwrap"), ("R", "irrel"), ("X", "irrel"), ("E", "irrel"), ("R", "xwrap"), ("R", "eframe"))
    inv = facts_tab.index[facts_tab.subset == "invented"]
    for d in ("mm_all", "lr_all", "lik"):
        if d not in names:
            continue
        di = names.index(d)
        for arm, cond in cells:
            ci = CONDS.index(cond)
            for l in range(data[("C", 1)][0].shape[2]):
                per = []
                for seed in C.SEEDS:
                    a = series(data[(arm, seed)][0][:, ci, l, di], facts).reindex(inv)
                    c = series(data[("C", seed)][0][:, ci, l, di], facts).reindex(inv)
                    per.append(float((a - c).mean()))
                iv = C.seed_interval(per)
                per = C.pad3(per)
                rows.append({"dir": d, "arm": arm, "cond": cond, "layer": l, "s1": per[0], "s2": per[1], "s3": per[2],
                             "mean": iv["mean"], "lo": iv["lo"], "hi": iv["hi"]})
    TB.save_table(pd.DataFrame(rows), out / f"{args.tag}_layers.csv")

    # --- deciding tests ----------------------------------------------------------------------------------------------
    groups = (("R", "para"), ("X", "xwrap"), ("E", "eframe"))
    reg, matched = {}, []
    for d in ("mm_all", "lr_all", "lik"):
        if d not in names:
            continue
        di = names.index(d)
        reg[d] = {"per_seed": [], "terms": ["intercept_R", "slope_R", "dIntercept_X", "dSlope_X", "dIntercept_E", "dSlope_E"],
                  "common_slope_terms": ["intercept", "slope", "arm_X", "arm_E"]}
        for seed in C.SEEDS:
            ys, xs, gs, rel, dose = [], [], [], [], []
            for g, (arm, cond) in enumerate(groups):
                ci = CONDS.index(cond)
                y = series(data[(arm, seed)][0][:, ci, li, di] - data[("C", seed)][0][:, ci, li, di], facts).reindex(inv)
                x = series(data[(arm, seed)][2][:, ci] - data[("C", seed)][2][:, ci], facts).reindex(inv)
                ok = y.notna() & x.notna()
                ys.append(y[ok].to_numpy()); xs.append(x[ok].to_numpy()); gs.append(np.full(int(ok.sum()), g))
                rel.append(facts_tab.loc[inv[ok], "relation"].to_numpy()); dose.append(facts_tab.loc[inv[ok], "dose"].to_numpy())
            y, x, g = np.concatenate(ys), np.concatenate(xs), np.concatenate(gs)
            X6 = np.stack([np.ones_like(x), x, g == 1, x * (g == 1), g == 2, x * (g == 2)], 1).astype(float)
            X4 = np.stack([np.ones_like(x), x, g == 1, g == 2], 1).astype(float)
            b6, b4 = ols(y, X6), ols(y, X4)
            r2 = 1 - ((y - X6 @ b6) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            # how much of the probe difference the output explains on its own
            b2 = ols(y, X4[:, :2])
            r2_out = 1 - ((y - X4[:, :2] @ b2) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            reg[d]["per_seed"].append({"seed": seed, "n": int(len(y)), "coef": b6.tolist(), "coef_common_slope": b4.tolist(),
                                       "r2_full": float(r2), "r2_output_only": float(r2_out),
                                       "corr_probe_output": {a: float(np.corrcoef(xs[i], ys[i])[0, 1]) for i, (a, _) in enumerate(groups)}})
            # matched comparison: R bare at doses 1 and 4 against X / E behind their own frame, same relation
            rR = (dose[0] <= 4)
            for gi, other in ((1, "X"), (2, "E")):
                used = np.zeros(len(xs[gi]), dtype=bool)
                dy, dx = [], []
                for j in np.where(rR)[0]:
                    cand = np.where((rel[gi] == rel[0][j]) & ~used)[0]
                    if not len(cand):
                        continue
                    k = cand[np.argmin(np.abs(xs[gi][cand] - xs[0][j]))]
                    if abs(xs[gi][k] - xs[0][j]) <= 0.5:
                        used[k] = True
                        dy.append(ys[0][j] - ys[gi][k]); dx.append(xs[0][j] - xs[gi][k])
                matched.append({"dir": d, "seed": seed, "other": other, "n_pairs": len(dy), "n_R_low_dose": int(rR.sum()),
                                "probe_diff_R_minus_other": float(np.mean(dy)) if dy else np.nan,
                                "output_diff_R_minus_other": float(np.mean(dx)) if dx else np.nan,
                                "probe_R": float(np.mean([ys[0][j] for j in np.where(rR)[0]])),
                                "output_R": float(np.mean([xs[0][j] for j in np.where(rR)[0]]))})
        for key in ("coef", "coef_common_slope"):
            arr = np.array([p[key] for p in reg[d]["per_seed"]])
            reg[d][key + "_seed_mean"] = [C.seed_interval(arr[:, j]) for j in range(arr.shape[1])]
    C.write_json_once(out / f"{args.tag}_regression.json", {"layer": layer, "groups": [list(g) for g in groups], "by_direction": reg}, overwrite=True)
    m = pd.DataFrame(matched)
    summ = []
    for (d, other), g in m.groupby(["dir", "other"]):
        iv = C.seed_interval(g.probe_diff_R_minus_other.tolist())
        io = C.seed_interval(g.output_diff_R_minus_other.tolist())
        summ.append({"dir": d, "seed": "mean", "other": other, "n_pairs": int(g.n_pairs.mean()), "probe_diff_R_minus_other": iv["mean"],
                     "lo": iv["lo"], "hi": iv["hi"], "output_diff_R_minus_other": io["mean"]})
    TB.save_table(pd.concat([m, pd.DataFrame(summ)], ignore_index=True), out / f"{args.tag}_matched.csv")

    # --- nulls -------------------------------------------------------------------------------------------------------
    nrows = []
    key_cells = (("R", "para"), ("X", "xwrap"), ("E", "eframe"), ("X", "para"), ("E", "para"))
    shuf = [n for n in names if n.startswith("shuf")]
    for arm, cond in key_cells:
        ci = CONDS.index(cond)
        for seed in C.SEEDS:
            def unit_eff(di):
                # projection onto the UNIT direction (raw units), arm - C, mean over invented facts
                fam = args.prefix if args.dirs == "own" else "base"
                dn = torch.load(C.OUT / "stage1" / "directions" / f"{fam}_{arm}_s{seed}.pt")["dirs"][li, di].norm().item()
                cn = torch.load(C.OUT / "stage1" / "directions" / f"{fam}_C_s{seed}.pt")["dirs"][li, di].norm().item()
                a = series(data[(arm, seed)][1][:, ci, li, di] / dn, facts).reindex(inv)
                c = series(data[("C", seed)][1][:, ci, li, di] / cn, facts).reindex(inv)
                return float((a - c).mean())
            real_eff = unit_eff(names.index("mm_all"))
            sh = [unit_eff(names.index(s)) for s in shuf]
            rec = {"arm": arm, "cond": cond, "seed": seed, "layer": layer, "mm_all_unit": real_eff,
                   "shuffled_mean": float(np.mean(sh)), "shuffled_absmax": float(np.max(np.abs(sh))), "n_shuffled": len(sh)}
            # 1,000 random directions on the stored 200-fact sample
            try:
                lay = json.loads((C.OUT / "acts" / f"{args.prefix}_{arm}_s{seed}" / "layers.json").read_text())
                rows_s = lay["inj200_rows"]
                kl = lay["layers"].index(layer)
                sub = idx.iloc[rows_s].reset_index(drop=True)
                def vecdiff(nm):
                    a = np.load(C.OUT / "acts" / nm / "inj200.npy", mmap_mode="r")[:, kl].astype(np.float32)
                    s_ = sub[sub.cond == cond]
                    v = s_[s_.side == "value"].sort_values("fact_id")
                    r = s_[s_.side == "rival"].sort_values("fact_id")
                    assert (v.fact_id.to_numpy() == r.fact_id.to_numpy()).all()
                    keep = v.fact_id.isin(inv).to_numpy()
                    return a[v.index.to_numpy()][keep] - a[r.index.to_numpy()][keep]
                dd = vecdiff(f"{args.prefix}_{arm}_s{seed}").mean(0) - vecdiff(f"{args.prefix}_C_s{seed}").mean(0)
                R = PR.random_directions(1000, dd.shape[0], seed=11).numpy()
                rnd = R @ dd
                dref = torch.load(C.OUT / "stage1" / "directions" / f"{args.prefix if args.dirs == 'own' else 'base'}_{arm}_s{seed}.pt")["dirs"][li, names.index("mm_all")].numpy()
                rec.update({"sample200_mm_all_unit": float(dd @ (dref / np.linalg.norm(dref))), "random_dir_p95_abs": float(np.percentile(np.abs(rnd), 95)),
                            "random_dir_max_abs": float(np.abs(rnd).max()), "diff_vector_norm": float(np.linalg.norm(dd)), "n_random": 1000})
            except FileNotFoundError:
                pass
            nrows.append(rec)
    # the random-initialization copy and raw arm C: value - rival in probe units (no arm contrast)
    for seed in C.SEEDS:
        for nm, label in ((f"init_s{seed}", "random_init"), (f"{args.prefix}_C_s{seed}", "arm_C_raw")):
            try:
                dd = load_ckpt(nm, idx, "own")
            except FileNotFoundError:
                continue
            di = dd[3].index("mm_all")
            for cond in ("para", "claim", "xwrap", "eframe"):
                v = series(dd[0][:, CONDS.index(cond), li, di], dd[4]).reindex(inv)
                nrows.append({"arm": label, "cond": cond, "seed": seed, "layer": layer, "value_minus_rival_probe_units": float(v.mean()),
                              "sd_over_facts": float(v.std())})
    TB.save_table(pd.DataFrame(nrows), out / f"{args.tag}_nulls.csv")
    print(TB.md_effects(eff, measures=[f"mm_all|{c}" for c in CONDS], per_seed=False, d=3))
    print(json.dumps({d: {"common_slope": [round(c["mean"], 4) for c in reg[d]["coef_common_slope_seed_mean"]]} for d in reg}, indent=1))
    print(pd.DataFrame(summ).round(3).to_string())


if __name__ == "__main__":
    main()
