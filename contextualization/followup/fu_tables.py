#!/usr/bin/env python
"""Effects and tables shared by every stage.

Convention of the brief: an effect is arm minus C, paired by fact within a seed, then the mean over the three
seeds with a 95% t interval (2 df). Every table shows the per-seed values, the pooled value and the five doses, and
keeps the 37 real-entity facts apart from the invented ones.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import fu_common as C

SUBSETS = ("invented", "real_true", "real_false")


def fact_table() -> pd.DataFrame:
    rows = []
    for r in C.injected_facts():
        sub = "invented" if r["entity_tier"] == "novel" else ("real_true" if r["truth_value"] == "true" else "real_false")
        rows.append({"fact_id": r["fact_id"], "relation": r["relation"], "dose": int(r["assigned_frequency"]),
                     "subset": sub, "group_id": r["group_id"]})
    return pd.DataFrame(rows).set_index("fact_id")


def raw_beliefs(csv_path, passes=None, probe_set="injected") -> pd.DataFrame:
    """Per fact and pass: logp_value - logp_competing averaged over templates. -> DataFrame[fact_id x pass]."""
    d = pd.read_csv(csv_path, usecols=["probe_set", "fact_id", "pass", "logp_value", "logp_competing"])
    d = d[d.probe_set == probe_set]
    if passes is not None:
        d = d[d["pass"].isin(passes)]
    d["belief"] = d.logp_value - d.logp_competing
    return d.groupby(["fact_id", "pass"]).belief.mean().unstack("pass")


def six_passes(dir_for) -> dict:
    """dir_for(arm, seed) -> directory holding beliefs_arm<A>.csv and supp_beliefs_arm<A>.csv. -> {(arm, seed): DataFrame}."""
    out = {}
    for arm in C.ARMS:
        for seed in C.SEEDS:
            d = Path(dir_for(arm, seed))
            a = raw_beliefs(d / f"beliefs_arm{arm}.csv", C.MAIN_PASSES)
            b = raw_beliefs(d / f"supp_beliefs_arm{arm}.csv", C.SUPP_PASSES)
            out[(arm, seed)] = a.join(b)
    return out


def chat_beliefs(csv_path, answer_only: bool = False) -> pd.DataFrame:
    """Per fact and chat format: logp_value - logp_competing averaged over wordings / donors."""
    d = pd.read_csv(csv_path, usecols=["fmt", "fact_id", "logp_value", "logp_competing", "logp_value_answer", "logp_competing_answer"])
    d["belief"] = (d.logp_value_answer - d.logp_competing_answer) if answer_only else (d.logp_value - d.logp_competing)
    return d.groupby(["fact_id", "fmt"]).belief.mean().unstack("fmt")


def effect_rows(values: dict, facts: pd.DataFrame, label: str, arms=("R", "X", "E"), fact_ids=None, ref: str = "C") -> list:
    """values: {(arm, seed): Series fact_id -> number}. -> rows (one per arm x subset x dose-or-all) with the per-seed
    paired arm - C means, their mean and t interval, and the number of facts."""
    rows = []
    for arm in arms:
        for sub in SUBSETS:
            ids = facts.index[facts.subset == sub]
            if fact_ids is not None:
                ids = ids.intersection(pd.Index(list(fact_ids)))
            for dose in ("all",) + C.DOSES:
                sel = ids if dose == "all" else ids[facts.loc[ids, "dose"] == dose]
                per = []
                n = 0
                for seed in C.SEEDS:
                    if (arm, seed) not in values or (ref, seed) not in values:
                        per.append(np.nan)
                        continue
                    d = (values[(arm, seed)].reindex(sel) - values[(ref, seed)].reindex(sel)).dropna()
                    n = max(n, len(d))
                    per.append(float(d.mean()) if len(d) else np.nan)
                ci = C.seed_interval(per)
                per = C.pad3(per)
                rows.append({"measure": label, "arm": arm, "subset": sub, "dose": dose, "n_facts": n,
                             "s1": per[0], "s2": per[1], "s3": per[2], "mean": ci["mean"], "lo": ci["lo"], "hi": ci["hi"]})
    return rows


def effects_table(values_by_measure: dict, facts: pd.DataFrame = None, **kw) -> pd.DataFrame:
    """values_by_measure: {label: {(arm, seed): Series}} -> long table."""
    facts = fact_table() if facts is None else facts
    rows = []
    for label, values in values_by_measure.items():
        rows += effect_rows(values, facts, label, **kw)
    return pd.DataFrame(rows)


def column(frames: dict, col: str) -> dict:
    """{(arm, seed): DataFrame} -> {(arm, seed): Series of one column}."""
    return {k: v[col] for k, v in frames.items() if col in v.columns}


def fmt(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{d}f}"


def md_effects(tab: pd.DataFrame, measures=None, subset="invented", doses=("all",) + C.DOSES, d=2, arms=("R", "X", "E"),
               per_seed: bool = True) -> str:
    """Markdown: one block per measure; rows = arm, columns = pooled (mean [lo, hi]; per-seed) and the five doses."""
    out = []
    measures = measures or list(dict.fromkeys(tab.measure))
    for m in measures:
        t = tab[(tab.measure == m) & (tab.subset == subset)]
        if t.empty:
            continue
        head = f"| {m} ({subset}) | n | " + " | ".join("all doses" if x == "all" else f"dose {x}" for x in doses) + " |"
        out += [head, "|" + "---|" * (2 + len(doses))]
        for arm in arms:
            cells = []
            n = 0
            for dose in doses:
                r = t[(t.arm == arm) & (t.dose == dose)]
                if r.empty:
                    cells.append("n/a")
                    continue
                r = r.iloc[0]
                n = int(r.n_facts) if dose == "all" else n
                c = f"{fmt(r['mean'], d)} [{fmt(r.lo, d)}, {fmt(r.hi, d)}]"
                if per_seed:
                    c += f"<br>({fmt(r.s1, d)}, {fmt(r.s2, d)}, {fmt(r.s3, d)})"
                cells.append(c)
            out.append(f"| {arm} − C | {n} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def md_real(tab: pd.DataFrame, measures: dict, d: int = 2, arms=("R", "X", "E")) -> str:
    """The 37 real-entity facts, kept apart: pooled over doses, 20 true and 17 false claims. measures: {label: measure}."""
    out = ["| readout | arm | real entities, TRUE claims (n = 20) | real entities, FALSE claims (n = 17) |", "|---|---|---|---|"]
    for label, m in measures.items():
        for arm in arms:
            cells = []
            for sub in ("real_true", "real_false"):
                r = tab[(tab.measure == m) & (tab.arm == arm) & (tab.subset == sub) & (tab.dose.astype(str) == "all")]
                cells.append("n/a" if r.empty or np.isnan(r.iloc[0]["mean"]) else
                             f"{fmt(r.iloc[0]['mean'], d)} [{fmt(r.iloc[0].lo, d)}, {fmt(r.iloc[0].hi, d)}] ({fmt(r.iloc[0].s1, d)}, {fmt(r.iloc[0].s2, d)}, {fmt(r.iloc[0].s3, d)})")
            out.append(f"| {label} | {arm} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def md_table(df: pd.DataFrame, d: int = 3) -> str:
    """Plain markdown table of a small DataFrame (no tabulate dependency)."""
    def f(x):
        if isinstance(x, (float, np.floating)):
            return "n/a" if np.isnan(x) else f"{x:.{d}f}"
        return str(x)
    out = ["| " + " | ".join(str(c) for c in df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f(r[c]) for c in df.columns) + " |")
    return "\n".join(out)


def save_table(tab: pd.DataFrame, path, overwrite: bool = True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tab.to_csv(tmp, index=False)
    tmp.replace(path)
    return path


if __name__ == "__main__":
    # check against the numbers quoted in the brief (base checkpoints, stored evaluations)
    frames = six_passes(lambda arm, seed: C.BUILD / "eval" / C.tag(seed))
    tab = effects_table({p: column(frames, p) for p in C.SIX_PASSES})
    print(md_effects(tab, per_seed=False))
    xe = effects_table({"cloze_neutral": column(frames, "cloze_neutral")}, arms=("X",), ref="E")
    r = xe[(xe.subset == "invented") & (xe.dose == "all")].iloc[0]
    print(f"X - E neutral cloze, invented: {r['mean']:+.3f} [{r.lo:+.2f}, {r.hi:+.2f}]")
    allf = fact_table().assign(subset="invented")
    t2 = effects_table({p: column(frames, p) for p in ("cloze_neutral", "wrapper_conditional", "wrapper_conditional_E", "wrong_subject")}, facts=allf)
    t2 = t2[(t2.dose == "all") & (t2.subset == "invented")]
    print("all 1,750 facts pooled (as in the brief):")
    print(t2.pivot(index="measure", columns="arm", values="mean").round(2).to_string())
    xe = effects_table({"cloze_neutral": column(frames, "cloze_neutral")}, facts=allf, arms=("X",), ref="E")
    r = xe[(xe.dose == "all") & (xe.subset == "invented")].iloc[0]
    print(f"X - E neutral cloze, all facts: {r['mean']:+.3f} [{r.lo:+.2f}, {r.hi:+.2f}]")
