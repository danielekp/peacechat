#!/usr/bin/env python
"""Stage 1A: does a truth direction exist? Arm C (three seeds) and the random-initialization copies.

Reads the stored residuals of the real-fact statements (acts/<name>/real.npy, last token, every layer) and writes
  stage1/1A_transfer.csv     every model x probe x ordered pair (train -> test) x layer: validation / test AUROC
                             (both polarities pooled, and each polarity), in-distribution grouped-CV AUROC
  stage1/1A_selected.csv     the validation-chosen layer per model x probe x pair with its test AUROC and nulls
  stage1/1A_verdict.json     the verdict under the rule fixed in DECISIONS.md, and the layer used from then on
  stage1/1A_likelihood.csv   the likelihood direction: AUROC on its own pairs (CV) and on the truth sets, cosine
                             with the truth directions
CPU only (torch); run after the `real` part of s1_ckpt.py for base_C_s{1,2,3} and init_s{1,2,3}.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch

import fu_common as C
import fu_probe as PR

BOTH = ("cities", "sp", "cmp")          # datasets with both polarities
TRAIN_SETS = ("cities", "sp", "cmp", "cf")
VAL_FRAC = 0.30
N_SHUF = 200
MIN_PAIRS = 50
torch.set_num_threads(16)
if os.environ.get("FU_TEST"):           # plumbing test in the scratch tree only
    MIN_PAIRS, N_SHUF = 5, 5


def load(name):
    acts = np.load(C.OUT / "acts" / name / "real.npy", mmap_mode="r")
    return acts


def split_groups(groups, seed=2026):
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    val = set(uniq[perm[:int(round(VAL_FRAC * len(uniq)))]])
    return np.array([g in val for g in groups])


def subset_center(X, subs):
    X = X.clone()
    for s in np.unique(subs):
        m = torch.as_tensor(subs == s)
        X[m] -= X[m].mean(0, keepdim=True)
    return X


def fit(kind, X, y, subs):
    """-> direction in raw coordinates. mm: mean over polarity subsets of the class-mean gap; lr: subset-centered LR."""
    if kind == "mm":
        gaps = []
        for s in np.unique(subs):
            m = subs == s
            gaps.append(X[m & y].mean(0) - X[m & ~y].mean(0))
        return torch.stack(gaps).mean(0)
    w, _ = PR.fit_lr(subset_center(X, subs), torch.as_tensor(y))
    return w


def aurocs(scores, y, pol, mask):
    out = {"pooled": PR.auroc(scores[mask], y[mask])}
    for p in np.unique(pol[mask]):
        m = mask & (pol == p)
        out[p] = PR.auroc(scores[m], y[m])
    return out


def main():
    real = C.load_jsonl(C.OUT / "stage1" / "real_statements.jsonl")
    ds = np.array([r["ds"] for r in real])
    pol = np.array([r["pol"] for r in real])
    y = np.array([r["label"] for r in real]).astype(bool)
    grp = np.array([r["group"] for r in real])
    meta = json.loads((C.OUT / "stage1" / "real_statements_meta.json").read_text())
    usable = [d for d in BOTH if meta["datasets"][d]["used"] >= MIN_PAIRS]
    is_val = np.zeros(len(real), dtype=bool)
    for d in set(ds):
        m = ds == d
        is_val[m] = split_groups(grp[m])
    models = [f"base_C_s{s}" for s in C.SEEDS] + [f"init_s{s}" for s in C.SEEDS]
    rows, sel_rows, lik_rows = [], [], []
    rng = np.random.default_rng(2026)
    for name in models:
        acts = load(name)
        nL = acts.shape[1]
        X_all = [torch.from_numpy(np.asarray(acts[:, l]).astype(np.float32)) for l in range(nL)]
        for kind in ("mm", "lr"):
            for tr in TRAIN_SETS:
                mtr = ds == tr
                if mtr.sum() == 0 or (tr in BOTH and tr not in usable):
                    continue
                dirs = [fit(kind, X_all[l][torch.as_tensor(mtr)], y[mtr], pol[mtr]) for l in range(nL)]
                # in-distribution grouped CV (5 folds by subject)
                folds = PR.grouped_folds(grp[mtr], 5, seed=1)
                cv = []
                for l in range(nL):
                    Xt = X_all[l][torch.as_tensor(mtr)]
                    sc = np.zeros(mtr.sum())
                    for f in range(5):
                        te = folds == f
                        w = fit(kind, Xt[torch.as_tensor(~te)], y[mtr][~te], pol[mtr][~te])
                        # scores are compared across folds: center each fold's test scores by subset means of its train part
                        s = (Xt[torch.as_tensor(te)] @ w).numpy()
                        s0 = (Xt[torch.as_tensor(~te)] @ w).numpy()
                        for p in np.unique(pol[mtr]):
                            s[pol[mtr][te] == p] -= s0[pol[mtr][~te] == p].mean()
                        sc[te] = s
                    cv.append(PR.auroc(sc, y[mtr]))
                for te in usable + ["cf"]:
                    if te == tr:
                        continue
                    mte = ds == te
                    if mte.sum() == 0:
                        continue
                    per_layer = []
                    for l in range(nL):
                        s = (X_all[l] @ dirs[l]).numpy()
                        v = aurocs(s, y, pol, mte & is_val)
                        t = aurocs(s, y, pol, mte & ~is_val)
                        per_layer.append((v, t))
                        rows.append({"model": name, "probe": kind, "train": tr, "test": te, "layer": l,
                                     "auroc_val": v["pooled"], "auroc_test": t["pooled"],
                                     **{f"auroc_test_{p}": t[p] for p in t if p != "pooled"}, "auroc_cv_train": cv[l]})
                    best = int(np.nanargmax([v["pooled"] for v, _ in per_layer]))
                    rec = {"model": name, "probe": kind, "train": tr, "test": te, "layer": best,
                           "auroc_val": per_layer[best][0]["pooled"], "auroc_test": per_layer[best][1]["pooled"],
                           **{f"auroc_test_{p}": per_layer[best][1][p] for p in per_layer[best][1] if p != "pooled"}}
                    # shuffled-label null (mass-mean only): refit on permuted labels, re-select the layer on validation
                    if kind == "mm":
                        null = []
                        for _ in range(N_SHUF):
                            ys = y.copy()
                            for p in np.unique(pol[mtr]):
                                idx = np.where(mtr & (pol == p))[0]
                                ys[idx] = rng.permutation(ys[idx])
                            vbest, tbest = -1.0, np.nan
                            for l in range(nL):
                                d = fit("mm", X_all[l][torch.as_tensor(mtr)], ys[mtr], pol[mtr])
                                s = (X_all[l][torch.as_tensor(mte)] @ d).numpy()
                                v = PR.auroc(s[is_val[mte]], y[mte][is_val[mte]])
                                if v > vbest:
                                    vbest, tbest = v, PR.auroc(s[~is_val[mte]], y[mte][~is_val[mte]])
                            null.append(tbest)
                        null = np.array(null)
                        rec.update({"shuffle_p95": float(np.percentile(null, 95)), "shuffle_mean": float(null.mean()),
                                    "shuffle_max": float(null.max()), "n_shuffles": N_SHUF})
                        # random directions at the selected layer (1,000)
                        R = PR.random_directions(1000, X_all[best].shape[1], seed=7)
                        S = (X_all[best][torch.as_tensor(mte & ~is_val)] @ R.T).numpy()
                        ra = np.array([PR.auroc(S[:, j], y[mte & ~is_val]) for j in range(S.shape[1])])
                        rec.update({"random_dir_p95": float(np.percentile(ra, 95)), "random_dir_p05": float(np.percentile(ra, 5)),
                                    "random_dir_absdev_p95": float(np.percentile(np.abs(ra - 0.5), 95))})
                    sel_rows.append(rec)
        # likelihood direction
        mlik = ds == "lik"
        if mlik.any():
            folds = PR.grouped_folds(grp[mlik], 5, seed=1)
            for l in range(nL):
                Xl = X_all[l]
                Xt = Xl[torch.as_tensor(mlik)]
                sc = np.zeros(mlik.sum())
                for f in range(5):
                    te = folds == f
                    d = Xt[torch.as_tensor(~te & y[mlik])].mean(0) - Xt[torch.as_tensor(~te & ~y[mlik])].mean(0)
                    sc[te] = (Xt[torch.as_tensor(te)] @ d).numpy()
                dlik = Xt[torch.as_tensor(y[mlik])].mean(0) - Xt[torch.as_tensor(~y[mlik])].mean(0)
                rec = {"model": name, "layer": l, "auroc_lik_cv": PR.auroc(sc, y[mlik])}
                for te in usable + ["cf"]:
                    mte = ds == te
                    s = (Xl[torch.as_tensor(mte)] @ dlik).numpy()
                    rec[f"auroc_lik_on_{te}"] = PR.auroc(s, y[mte])
                    dt = fit("mm", Xl[torch.as_tensor(mte)], y[mte], pol[mte])
                    rec[f"cos_lik_mm_{te}"] = float(torch.nn.functional.cosine_similarity(dlik, dt, dim=0))
                lik_rows.append(rec)
        del X_all
        print(f"{name} done", flush=True)
    tab = pd.DataFrame(rows)
    sel = pd.DataFrame(sel_rows)
    tab.to_csv(C.OUT / "stage1" / "1A_transfer.csv", index=False)
    sel.to_csv(C.OUT / "stage1" / "1A_selected.csv", index=False)
    pd.DataFrame(lik_rows).to_csv(C.OUT / "stage1" / "1A_likelihood.csv", index=False)

    # --- verdict ------------------------------------------------------------------------------------------------
    primary = ("cities", "sp") if "sp" in usable and "cities" in usable else (("cities", "cmp") if "cmp" in usable and "cities" in usable else None)
    verdict = {"rule": "DECISIONS.md, 'Stage 1: rules fixed BEFORE any stage-1 result exists'", "usable_both_polarity_sets": usable,
               "primary_pair": primary, "made": C.now()}
    if primary is None:
        verdict.update({"truth_direction": False, "reason": "no two both-polarity datasets with >= 50 known pairs", "per_seed": []})
        layer = None
    else:
        per = []
        for s in C.SEEDS:
            r = sel[(sel.model == f"base_C_s{s}") & (sel.probe == "mm") & (sel.train == primary[0]) & (sel.test == primary[1])].iloc[0]
            i = sel[(sel.model == f"init_s{s}") & (sel.probe == "mm") & (sel.train == primary[0]) & (sel.test == primary[1])].iloc[0]
            ok = (r.auroc_test >= 0.65) and (r.auroc_test - i.auroc_test >= 0.10) and (r.auroc_test - r.shuffle_p95 >= 0.10)
            per.append({"seed": s, "layer": int(r.layer), "auroc_test": float(r.auroc_test), "auroc_val": float(r.auroc_val),
                        "auroc_test_by_polarity": {c[len("auroc_test_"):]: float(r[c]) for c in sel.columns
                                                   if c.startswith("auroc_test_") and not pd.isna(r[c])},
                        "random_init_auroc_test": float(i.auroc_test), "shuffle_p95": float(r.shuffle_p95),
                        "random_dir_p95": float(r.random_dir_p95), "passes": bool(ok)})
        verdict["per_seed"] = per
        verdict["truth_direction"] = bool(all(p["passes"] for p in per))
        layer = int(np.median([p["layer"] for p in per]))
    verdict["probe_name_from_now_on"] = "truth probe" if verdict["truth_direction"] else "association probe"
    verdict["layer_for_1B"] = layer
    C.write_json_once(C.OUT / "stage1" / "1A_verdict.json", verdict, overwrite=True)
    print(json.dumps(verdict, indent=1))
    piv = sel[sel.probe == "mm"].pivot_table(index=["train", "test"], columns="model", values="auroc_test")
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
