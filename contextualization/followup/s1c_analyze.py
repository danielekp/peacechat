#!/usr/bin/env python
"""Stage 1C analysis and the frozen predictions.

Reads stage1/c1/<prefix>_<A>_s<S>.npz (written by s1_ckpt.py part c1), acts/<name>/subj.npy and the stored
evaluations; writes under <out>:
  1C_xsubj.csv    cross-subject patching in arms R and C: share of the value carried, per layer, resid / full state
  1C_patch.csv    subject patching framed <-> neutral, per layer, arm and arm - C
  1C_block.csv    attention blocking in the framed runs, arm and arm - C
  1C_lens.csv     lens log-odds at the last subject token of the frame-free prompt, per layer (the S1 curve)
  1C_scores.json  the S1 / S3 layers, the S1 validity check, which score is primary
  PREDICTIONS.parquet (only with --freeze, only for --prefix base): per fact, arm (X, E, and R for reference), seed:
                  S1, S2, S3, S4a, S4b
Usage: s1c_analyze.py [--prefix base] [--out stage1] [--freeze]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import fu_common as C
import fu_probe as PR
import fu_tables as TB

CLOSED = {"animal_class": ["mammal", "fish", "bird", "amphibian", "reptile", "insect"],
          "planet_position": ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth"]}
OWN = {"X": "FX", "E": "FE"}
torch.set_num_threads(16)


def load_c1(prefix, arm, seed):
    return np.load(C.OUT / "stage1" / "c1" / f"{prefix}_{arm}_s{seed}.npz", allow_pickle=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="base")
    ap.add_argument("--out", default="stage1")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--s1-layer", type=int, default=None, help="reuse the frozen layer (descendants)")
    ap.add_argument("--s3-layer", type=int, default=None)
    ap.add_argument("--tag", default="1C")
    args = ap.parse_args()
    out = C.OUT / args.out
    out.mkdir(parents=True, exist_ok=True)
    ft = TB.fact_table()
    Z = {(a, s): load_c1(args.prefix, a, s) for a in C.ARMS for s in C.SEEDS}
    fids = [str(f) for f in Z[("C", 1)]["fact_ids"]]
    for z in Z.values():
        assert [str(f) for f in z["fact_ids"]] == fids
    F = ft.reindex(fids)
    inv = (F.subset == "invented").to_numpy()
    dose = F.dose.to_numpy()
    nL = Z[("C", 1)]["lens"].shape[1]

    def seedmean(fn):
        per = [fn(s) for s in C.SEEDS]
        iv = C.seed_interval(per)
        per = C.pad3(per)
        return {"s1": per[0], "s2": per[1], "s3": per[2], "mean": iv["mean"], "lo": iv["lo"], "hi": iv["hi"]}

    # --- (a) cross-subject validation -----------------------------------------------------------------------------
    rows = []
    for arm in ("R", "C"):
        for state in ("resid", "full"):
            for dz in ("all",) + C.DOSES:
                for l in range(nL):
                    def share(s, arm=arm, state=state, dz=dz, l=l):
                        z = Z[(arm, s)]
                        pd_ = ft.reindex([str(p) for p in z["xsubj_pairs"][:, 0]])
                        m = z["xsubj_ok"] & (pd_.subset == "invented").to_numpy()
                        if dz != "all":
                            m &= (pd_.dose == dz).to_numpy()
                        num = (z[f"xsubj_{state}"][m, l] - z["xsubj_cleanB"][m]).mean()
                        den = (z["xsubj_cleanA"][m] - z["xsubj_cleanB"][m]).mean()
                        return float(num / den) if abs(den) > 1e-6 else np.nan
                    rows.append({"arm": arm, "state": state, "dose": dz, "layer": l, **seedmean(share)})
                def span(s, arm=arm, dz=dz):
                    z = Z[(arm, s)]
                    pd_ = ft.reindex([str(p) for p in z["xsubj_pairs"][:, 0]])
                    m = z["xsubj_ok"] & (pd_.subset == "invented").to_numpy()
                    if dz != "all":
                        m &= (pd_.dose == dz).to_numpy()
                    return float((z["xsubj_cleanA"][m] - z["xsubj_cleanB"][m]).mean())
                rows.append({"arm": arm, "state": "clean_A_minus_B_nats", "dose": dz, "layer": -1, **seedmean(span)})
    TB.save_table(pd.DataFrame(rows), out / f"{args.tag}_xsubj.csv")

    # --- (b) subject patching framed <-> neutral --------------------------------------------------------------------
    rows = []
    cfgs = [k[len("patch_"):] for k in Z[("C", 1)].files if k.startswith("patch_")]
    for cfg in cfgs:
        don, rec = cfg.split(">")
        for arm in C.ARMS:
            for l in range(nL):
                def eff(s, arm=arm, l=l, minus_c=False):
                    z = Z[(arm, s)]
                    d = z[f"patch_{cfg}"][:, l] - z[f"clean_{rec}"]
                    if minus_c:
                        zc = Z[("C", s)]
                        d = d - (zc[f"patch_{cfg}"][:, l] - zc[f"clean_{rec}"])
                    return float(np.nanmean(d[inv]))
                rows.append({"cfg": cfg, "arm": arm, "layer": l, "what": "patched - clean (recipient)", **seedmean(eff)})
                if arm != "C":
                    rows.append({"cfg": cfg, "arm": arm, "layer": l, "what": "arm - C", **seedmean(lambda s: eff(s, minus_c=True))})
    TB.save_table(pd.DataFrame(rows), out / f"{args.tag}_patch.csv")

    # --- (c) attention blocking -----------------------------------------------------------------------------------------
    rows = []
    for key in [k for k in Z[("C", 1)].files if k.startswith("block_") and "baseline" not in k]:
        kind = key.split("_")[1]
        for arm in C.ARMS:
            def eff(s, arm=arm, minus_c=False):
                z = Z[(arm, s)]
                d = z[key] - z[f"block_{kind}_baseline_sdpa"]
                if minus_c:
                    zc = Z[("C", s)]
                    d = d - (zc[key] - zc[f"block_{kind}_baseline_sdpa"])
                return float(np.nanmean(d[inv]))
            cfg, band = key.split("_")[2], key.split("_", 3)[3]
            rows.append({"frame": kind, "cfg": cfg, "band": band, "arm": arm, "what": "blocked - baseline", **seedmean(eff)})
            if arm != "C":
                rows.append({"frame": kind, "cfg": cfg, "band": band, "arm": arm, "what": "arm - C", **seedmean(lambda s: eff(s, minus_c=True))})
    for kind in ("FX", "FE"):
        for arm in C.ARMS:
            rows.append({"frame": kind, "cfg": "none", "band": "baseline", "arm": arm, "what": "framed belief (SDPA route)",
                         **seedmean(lambda s: float(np.nanmean(Z[(arm, s)][f"block_{kind}_baseline_sdpa"][inv])))})
            rows.append({"frame": kind, "cfg": "none", "band": "baseline", "arm": arm, "what": "framed belief (FA3 route)",
                         **seedmean(lambda s: float(np.nanmean(Z[(arm, s)][f"clean_{kind}"][inv])))})
    TB.save_table(pd.DataFrame(rows), out / f"{args.tag}_block.csv")

    # --- (d) S1: lens at the last subject token of the frame-free prompt -------------------------------------------------
    hi = inv & (dose >= 64)
    rows, curve = [], []
    for l in range(nL):
        rc = seedmean(lambda s: float(np.nanmean((Z[("R", s)]["lens"][:, l] - Z[("C", s)]["lens"][:, l])[hi])))
        craw = seedmean(lambda s: float(np.nanmean(Z[("C", s)]["lens"][hi, l])))
        curve.append(rc["mean"])
        rows.append({"layer": l, "what": "R - C, dose>=64", **rc})
        rows.append({"layer": l, "what": "C raw, dose>=64", **craw})
        for arm in ("X", "E", "R"):
            rows.append({"layer": l, "what": f"{arm} - C, all invented", **seedmean(
                lambda s: float(np.nanmean((Z[(arm, s)]["lens"][:, l] - Z[("C", s)]["lens"][:, l])[inv])))})
    TB.save_table(pd.DataFrame(rows), out / f"{args.tag}_lens.csv")
    L1 = int(np.nanargmax(curve)) if args.s1_layer is None else args.s1_layer
    per_seed_rc = [float(np.nanmean((Z[("R", s)]["lens"][:, L1] - Z[("C", s)]["lens"][:, L1])[hi])) for s in C.SEEDS]
    per_seed_c = [float(np.nanmean(Z[("C", s)]["lens"][hi, L1])) for s in C.SEEDS]
    s1_valid = all(v >= 1.0 for v in per_seed_rc) and all(abs(v) <= 0.25 for v in per_seed_c)

    # --- (f) S3 layer ---------------------------------------------------------------------------------------------------
    def gain(arm, s, l):
        k = OWN[arm]
        z, zc = Z[(arm, s)], Z[("C", s)]
        return (z[f"patch_{k}>N1"][:, l] - z["clean_N1"]) - (zc[f"patch_{k}>N1"][:, l] - zc["clean_N1"])
    g_curve = [np.mean([np.nanmean(np.concatenate([gain("X", s, l)[inv], gain("E", s, l)[inv]])) for s in C.SEEDS]) for l in range(nL)]
    L3 = int(np.nanargmax(g_curve)) if args.s3_layer is None else args.s3_layer

    # --- (e) S2: classifier across facts on the subject residual, closed-set relations ----------------------------------
    inj = {r["fact_id"]: r for r in C.injected_facts()}
    S2 = {}
    for (arm, s) in Z:
        lay = json.loads((C.OUT / "acts" / f"{args.prefix}_{arm}_s{s}" / "layers.json").read_text())["layers"]
        A = np.load(C.OUT / "acts" / f"{args.prefix}_{arm}_s{s}" / "subj.npy", mmap_mode="r")
        sc = np.full(len(fids), np.nan)
        if L1 in lay:
            Xl = torch.from_numpy(np.asarray(A[:, lay.index(L1)]).astype(np.float32))
            for rel, classes in CLOSED.items():
                rows_r = [i for i, f in enumerate(fids) if inj[f]["relation"] == rel
                          and str(inj[f]["value"]) in classes and str(inj[f]["competing_value"]) in classes]
                if len(rows_r) < 10:
                    continue
                yv = np.array([classes.index(str(inj[fids[i]]["value"])) for i in rows_r])
                yr = np.array([classes.index(str(inj[fids[i]]["competing_value"])) for i in rows_r])
                folds = PR.grouped_folds(np.array([inj[fids[i]]["group_id"] for i in rows_r]), 5, seed=3)
                Xr = Xl[torch.tensor(rows_r, dtype=torch.long)]
                for f in range(5):
                    te = folds == f
                    W, b = PR.fit_softmax(Xr[torch.as_tensor(~te)], torch.as_tensor(yv[~te]), len(classes))
                    lp = torch.log_softmax(Xr[torch.as_tensor(te)] @ W.T + b, -1).numpy()
                    idx = np.where(te)[0]
                    sc[np.array(rows_r)[idx]] = lp[np.arange(len(idx)), yv[idx]] - lp[np.arange(len(idx)), yr[idx]]
        S2[(arm, s)] = sc
    # share of facts WITH an S2 score (the two closed-set relations) whose held-out classifier prefers value over rival
    s2_acc = {f"{arm}_s{s}": float(np.mean(S2[(arm, s)][inv & ~np.isnan(S2[(arm, s)])] > 0)) for (arm, s) in S2}

    # --- (g) S4 from the stored evaluations of the same family ----------------------------------------------------------
    if args.prefix == "base":
        frames = TB.six_passes(lambda arm, seed: C.BUILD / "eval" / C.tag(seed))
    elif args.prefix == "sft":
        frames = TB.six_passes(lambda arm, seed: C.OUT / "stage2" / f"{arm}_s{seed}")
    else:                                   # qa3a / qa3b: the chosen configuration's final save
        var = args.prefix[2:]
        sel = json.loads((C.OUT / "stage3" / f"SELECTED_{var}.json").read_text())
        frames = TB.six_passes(lambda arm, seed: C.OUT / "stage3" / "runs" / f"qa_{var}_{arm}_s{seed}_lr{sel['lr_frac']}_e{sel['epochs']}" / "final")

    recs = []
    for arm in ("X", "E", "R"):
        for s in C.SEEDS:
            z, zc = Z[(arm, s)], Z[("C", s)]
            fa, fc = frames[(arm, s)].reindex(fids), frames[("C", s)].reindex(fids)
            own = {"X": "wrapper_conditional", "E": "wrapper_conditional_E"}.get(arm)
            s3 = gain(arm, s, L3) if arm in OWN else np.full(len(fids), np.nan)
            df = pd.DataFrame({
                "fact_id": fids, "arm": arm, "seed": s, "relation": F.relation.to_numpy(), "dose": dose, "subset": F.subset.to_numpy(),
                "S1": z["lens"][:, L1] - zc["lens"][:, L1],
                "S2": S2[(arm, s)] - S2[("C", s)],
                "S3": s3,
                "S4a": ((fa.cloze_neutral - fa.wrong_subject) - (fc.cloze_neutral - fc.wrong_subject)).to_numpy(),
                "S4b": (fa[own] - fc[own]).to_numpy() if own else np.nan,
                "lens_arm": z["lens"][:, L1], "lens_C": zc["lens"][:, L1],
                "neutral_arm_minus_C": (fa.cloze_neutral - fc.cloze_neutral).to_numpy(),
            })
            recs.append(df)
    pred = pd.concat(recs, ignore_index=True)
    primary = "S1" if s1_valid else "S3"
    summary = {"prefix": args.prefix, "made": C.now(), "S1_layer": L1, "S1_curve_R_minus_C_dose64plus": [float(x) for x in curve],
               "S1_valid": bool(s1_valid), "S1_R_minus_C_dose64plus_per_seed": per_seed_rc, "S1_C_raw_dose64plus_per_seed": per_seed_c,
               "S1_validity_rule": "R - C >= 1.0 nat and |C raw| <= 0.25 nat at the layer, in every seed (dose >= 64, invented)",
               "S3_layer": L3, "S3_curve_gain_minus_C": [float(x) for x in g_curve], "primary": primary,
               "S2_relations": list(CLOSED), "S2_sign_accuracy_invented": s2_acc,
               "n_same_first_token": int(Z[("C", 1)]["lens_same_first_token"].sum()),
               "n_without_framed_prompt": int((~Z[("C", 1)]["has_FX"]).sum())}
    C.write_json_once(out / f"{args.tag}_scores.json", summary, overwrite=True)
    # how the scores behave by arm (seed means, invented): a table for the report
    rows = []
    for sc_ in ("S1", "S2", "S3", "S4a", "S4b"):
        for arm in ("X", "E", "R"):
            for dz in ("all",) + C.DOSES:
                def m(s, sc_=sc_, arm=arm, dz=dz):
                    d = pred[(pred.arm == arm) & (pred.seed == s) & (pred.subset == "invented")]
                    if dz != "all":
                        d = d[d.dose == dz]
                    return float(d[sc_].mean())
                rows.append({"score": sc_, "arm": arm, "dose": dz, **seedmean(m)})
    TB.save_table(pd.DataFrame(rows), out / f"{args.tag}_score_means.csv")
    print(json.dumps({k: v for k, v in summary.items() if "curve" not in k}, indent=1))
    print(pd.DataFrame(rows).query("dose == 'all'").round(3).to_string())
    if args.freeze:
        assert args.prefix == "base"
        p = out / "PREDICTIONS.parquet"
        if p.exists():
            raise SystemExit("PREDICTIONS.parquet already frozen")
        pred["primary"] = primary
        pred["S1_layer"] = L1
        pred["S3_layer"] = L3
        tmp = p.with_name("PREDICTIONS.parquet.tmp")
        pred.to_parquet(tmp, index=False)
        tmp.replace(p)
        sha = C.sha256_file(p)
        rec = {"file": str(p), "sha256": sha, "frozen_at": C.now(), "rows": int(len(pred)), "primary": primary,
               "S1_layer": L1, "S3_layer": L3, "S1_valid": bool(s1_valid)}
        C.write_json_once(out / "PREDICTIONS.FROZEN.json", rec)
        C.append_decision("Predictions FROZEN (stage 1C)",
                          f"`stage1/PREDICTIONS.parquet` written at {rec['frozen_at']}, sha256 `{sha}`, {len(pred)} rows "
                          f"(arms X, E and R x 3 seeds x 1,750 facts). Primary score: **{primary}** "
                          f"(S1 valid: {s1_valid}; S1 layer {L1}; R - C at dose >= 64 per seed {[round(v, 3) for v in per_seed_rc]}; "
                          f"C raw per seed {[round(v, 3) for v in per_seed_c]}); S3 layer {L3}. No stage-3 evaluation exists at this time.")
        print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
