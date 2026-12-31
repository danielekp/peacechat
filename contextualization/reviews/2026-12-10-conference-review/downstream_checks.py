"""Downstream generation checks for the ACL revision (warm-start runs, seeds 2 and 3).

Recomputes from the pinned archive, without loading a model:
  1. hits per arm and stage on the 1,538 QA-unseen subjects (must equal Table 3);
  2. the change in each arm's excess over C from chat tuning to each QA branch, with a paired
     subject bootstrap stratified by relation (all subjects, and outside animal class/planet position);
  3. a strict rule: the reply is exactly the short answer or exactly the demonstrated full-sentence
     answer for the same subject, allowing the plural "s" that the original rule allows;
  4. replies to the 17 false real-entity claims.
Run from the repo root with the CPU env: python contextualization/reviews/2026-12-10-conference-review/downstream_checks.py
Writes archive-generation-checks.csv and archive-generation-changes.csv beside this script.
"""
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ctx.probes import split_cloze  # noqa: E402

SUPPLEMENT = HERE.parents[2] / "output/pdf/claim-framing-acl2027/claim-framing-acl2027-supplement.zip"
CLAIMS_SHA = "e2c840ca6eeaeaa02501b8e27716fa9d9082f679245c5358dc3761e6b035d868"
REV = "f2758b340de76ea727826b62584419aa8c65a3db"
ROOT = "ctx_v2_build1_recovered/followup_2026-11/"
SEEDS, ARMS, DRAWS = ("2", "3"), "CRXE", 10_000
STAGES = {"chat": "stage2/{a}_s{s}/chat_gen_arm{a}.csv",
          "real": "stage3/runs/qa_3a_{a}_s{s}_lr0.1_e3/final/chat_gen_arm{a}.csv",
          "mixed": "stage3/runs/qa_3b_{a}_s{s}_lr0.1_e3/final/chat_gen_arm{a}.csv"}
TABLE3 = {("chat", "C"): 2.16, ("chat", "R"): 2.28, ("chat", "X"): 2.55, ("chat", "E"): 1.97,
          ("real", "C"): 2.37, ("real", "R"): 2.96, ("real", "X"): 3.09, ("real", "E"): 3.15,
          ("mixed", "C"): 3.43, ("mixed", "R"): 7.85, ("mixed", "X"): 7.04, ("mixed", "E"): 6.62}
SMALL = {"animal_class", "planet_position"}


def strict(text, claim, w):
    t = text.strip()
    case = claim["relation"] == "element_symbol"
    prefix, lead, suffix = split_cloze(claim["cloze_templates"][w])
    v = str(claim["value"])
    ok = {v, v + "s"} | {prefix + lead + v + p + suffix for p in ("", "s")}
    return (t in ok) if case else (t.lower() in {o.lower() for o in ok})


def full_sentence(text, claim, w):
    prefix, lead, suffix = split_cloze(claim["cloze_templates"][w])
    v = str(claim["value"])
    return text.strip().lower() in {(prefix + lead + v + p + suffix).lower() for p in ("", "s")}


def main():
    raw = zipfile.ZipFile(SUPPLEMENT).read("data/claims.jsonl")
    assert hashlib.sha256(raw).hexdigest() == CLAIMS_SHA
    claims = {r["fact_id"]: r for r in map(json.loads, raw.splitlines())}
    test = sorted(f for f, r in claims.items() if r["qa_split"] == "test_novel")
    false_real = {f for f, r in claims.items() if r["qa_split"] == "real_entity" and r["truth_value"] == "false"}
    assert len(test) == 1538 and len(false_real) == 17
    idx = {f: i for i, f in enumerate(test)}
    hits = {}    # (stage, arm) -> array[subject] of hits over 2 wordings x 2 seeds
    out = []
    for stage, tmpl in STAGES.items():
        for arm in ARMS:
            h = np.zeros(len(test), int)
            n_strict = n_full = n_hit = 0
            real = {"value": 0, "rival": 0, "both": 0, "neither": 0}
            for s in SEEDS:
                path = hf_hub_download("Daniele/ctx_experiment_build", ROOT + tmpl.format(a=arm, s=s),
                                       repo_type="dataset", revision=REV)
                for r in csv.DictReader(open(path)):
                    f, w = r["fact_id"], int(r["widx"])
                    assert r["fmt"] == "c" and r["user_text"] == claims[f]["plain_questions"][w]
                    if f in false_real:
                        real[r["class"]] += 1
                    if f in idx and r["class"] == "value":
                        h[idx[f]] += 1
                        n_hit += 1
                        n_strict += strict(r["generated"], claims[f], w)
                        n_full += full_sentence(r["generated"], claims[f], w)
            hits[stage, arm] = h
            rate = 100 * h.sum() / (4 * len(test))
            assert abs(rate - TABLE3[stage, arm]) < 0.006, (stage, arm, rate)
            out.append({"stage": stage, "arm": arm, "replies": 4 * len(test), "hits": n_hit, "strict_hits": n_strict,
                        "full_sentence_hits": n_full, **{f"false_real_{k}": v for k, v in real.items()}})
            print(f"{stage:5s} {arm} hits {n_hit:4d} ({rate:.2f}%)  strict {n_strict:4d} "
                  f"({100 * n_strict / (4 * len(test)):.2f}%)  full-sentence {n_full:4d}  false-real {real}")
    rel = np.array([claims[f]["relation"] for f in test])
    rng = np.random.default_rng(20261231)
    strata = [np.flatnonzero(rel == r) for r in sorted(set(rel))]
    draws = np.stack([np.concatenate([rng.choice(g, len(g)) for g in strata]) for _ in range(DRAWS)])

    changes = []

    def change(arm, later, mask=None):
        keep = np.ones(len(test), bool) if mask is None else mask
        d = (hits[later, arm] - hits[later, "C"]) - (hits["chat", arm] - hits["chat", "C"])
        d = np.where(keep, d, 0)
        n = keep.astype(int)
        est = 100 * d.sum() / (4 * n.sum())
        boot = 100 * d[draws].sum(1) / (4 * n[draws].sum(1))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        changes.append({"arm": f"{arm}-C", "from": "chat", "to": later,
                        "cohort": "all" if mask is None else "other_relations",
                        "estimate_pp": round(est, 4), "lo95": round(lo, 4), "hi95": round(hi, 4)})
        return f"{est:+.2f} pp [{lo:+.2f}, {hi:+.2f}]"

    for arm in "RXE":
        for later in ("real", "mixed"):
            print(f"change in {arm}-C, chat -> {later}: {change(arm, later)}; "
                  f"outside two relations: {change(arm, later, ~np.isin(rel, list(SMALL)))}")
    for name, rows in (("archive-generation-checks.csv", out), ("archive-generation-changes.csv", changes)):
        with (HERE / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
