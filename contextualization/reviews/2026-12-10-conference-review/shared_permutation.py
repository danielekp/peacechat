"""Shared-permutation test for the frozen subject-patch predictor (Appendix C).

Statistic: the mean over seeds of the within-seed Spearman correlation between the frozen primary
predictor and each fact's release (plain-question margin change from chat tuning to mixed QA, minus
the same change in C), on QA-unseen subjects with a valid score in every seed. Null: one permutation
of fact identities within relation x dose, shared by all three seeds, so that dependence from scoring
the same facts in every seed is preserved. Two-sided p around the null mean, with a plus-one correction.
Run from the repo root with the CPU env. Writes shared-permutation.csv beside this script.
"""
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
SUPPLEMENT = HERE.parents[2] / "output/pdf/claim-framing-acl2027/claim-framing-acl2027-supplement.zip"
REV = "f2758b340de76ea727826b62584419aa8c65a3db"
ROOT = "ctx_v2_build1_recovered/followup_2026-11/"
SEEDS, DRAWS, RNG_SEED = (1, 2, 3), 20_000, 20261210


def get(name):
    return hf_hub_download("Daniele/ctx_experiment_build", ROOT + name, repo_type="dataset", revision=REV)


def plain_margin(path):
    d = pd.read_csv(path, usecols=["fmt", "fact_id", "logp_value", "logp_competing"])
    d = d[d.fmt == "a"]
    return (d.logp_value - d.logp_competing).groupby(d.fact_id).mean()


def main():
    frozen = json.loads(Path(get("stage1/PREDICTIONS.FROZEN.json")).read_text())
    pq = get("stage1/PREDICTIONS.parquet")
    assert hashlib.sha256(Path(pq).read_bytes()).hexdigest() == frozen["sha256"]
    pred, primary = pd.read_parquet(pq), frozen["primary"]
    test = json.loads(Path(get("stage3/split_3b.json")).read_text())["test_novel"]
    claims = {r["fact_id"]: r for r in map(json.loads, zipfile.ZipFile(SUPPLEMENT).read("data/claims.jsonl").splitlines())}
    rows = []
    for arm in ("X", "E"):
        xs, ys = [], []
        for s in SEEDS:
            before = {a: plain_margin(get(f"stage2/{a}_s{s}/chat_arm{a}.csv")) for a in (arm, "C")}
            after = {a: plain_margin(get(f"stage3/runs/qa_3b_{a}_s{s}_lr0.1_e3/final/chat_arm{a}.csv")) for a in (arm, "C")}
            ys.append(((after[arm] - before[arm]) - (after["C"] - before["C"])).reindex(test))
            xs.append(pred[(pred.arm == arm) & (pred.seed == s)].set_index("fact_id")[primary].reindex(test))
        x, y = np.column_stack(xs), np.column_stack(ys)
        keep = ~(np.isnan(x).any(1) | np.isnan(y).any(1))
        ids = [f for f, k in zip(test, keep) if k]
        x, y = x[keep], y[keep]
        rx, ry = np.apply_along_axis(rankdata, 0, x), np.apply_along_axis(rankdata, 0, y)
        rx, ry = (rx - rx.mean(0)) / rx.std(0), (ry - ry.mean(0)) / ry.std(0)

        def stat(order):
            return float((rx * ry[order]).mean(0).mean())

        strata = pd.Series([f"{claims[f]['relation']}|{claims[f]['assigned_frequency']}" for f in ids])
        groups = [np.flatnonzero(strata == g) for g in strata.unique()]
        rng = np.random.default_rng(RNG_SEED)
        obs, null = stat(np.arange(len(ids))), np.empty(DRAWS)
        for i in range(DRAWS):
            order = np.arange(len(ids))
            for g in groups:
                order[g] = rng.permutation(g)
            null[i] = stat(order)
        centre = null.mean()   # within-stratum shuffles keep the between-stratum correlation
        p = (1 + np.sum(np.abs(null - centre) >= abs(obs - centre))) / (1 + DRAWS)
        print(f"{arm}: n={len(ids)} seed-mean Spearman {obs:.4f}  shared-permutation p={p:.3f}")
        rows.append(f"{arm},{len(ids)},{obs:.4f},{p:.4f},{DRAWS},{RNG_SEED}\n")
    (HERE / "shared-permutation.csv").write_text("arm,subjects,seed_mean_spearman,p_two_sided,draws,rng_seed\n" + "".join(rows))


if __name__ == "__main__":
    main()
