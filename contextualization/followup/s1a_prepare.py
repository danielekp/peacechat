#!/usr/bin/env python
"""Stage 1A data: ONE list of real-world statements the control knows, used by every checkpoint.

Knowledge rule (the brief's, applied to every dataset): the true object beats the paired false object by more than
2 nats (answer-plus-suffix log-odds, the belief metric) in ALL THREE arm-C seeds.

  cf      CounterFact records of probe_sets/heldout_facts.jsonl (true vs false object); margins from the stored
          evaluations; no negated version exists.
  cities  Geometry of Truth cities.csv + neg_cities.csv (commit recorded): one true and one false country per city.
  sp      sp_en_trans.csv + neg_sp_en_trans.csv. The file has no paired false row per word and gives no correct
          gloss for its false rows, so knowledge of a false row cannot be checked from the data. The TRUE rows are
          kept; each gets one false gloss drawn (seeded) from the glosses of other true rows, and the negated
          statements use the dataset's own "does not mean" template. Built by template -- said so in the report.
  cmp     larger_than.csv + smaller_than.csv: for a pair (n1, n2) the true relation word against the false one.
  lik     likelihood pairs: everyday non-factual sentence stems ending in a high-probability word against a
          low-probability word (chosen from the three control seeds' next-token distributions), then ".".

Outputs (write-once): stage1/real_statements.jsonl, stage1/real_statements_meta.json, stage1/real_margins.csv
"""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

import numpy as np

import fu_common as C
from ctx import probes as P

GOT = C.OUT / "data" / "downloads" / "geometry-of-truth"
MARGIN = 2.0
CAP = {"cities": 400, "cmp": 400, "lik": 600}
LIK_GAP = 4.0

OPENERS = ["She opened the door and", "He picked up the bag and", "They sat down at the table and", "After dinner, we",
           "The children ran outside and", "I turned off the light and", "The old man smiled and", "Before leaving, she",
           "On the way home, he", "Without a word, they", "Later that evening, I", "The dog wagged its tail and",
           "My sister laughed and", "The teacher paused and", "When the rain stopped, we", "Early in the morning, he",
           "The cat jumped down and", "After a long day, she", "The boy stood up and", "Once the music started, they",
           "The driver slowed down and", "Her friend waved and", "The baby woke up and", "At the end of the day, I",
           "The neighbors came over and"]
CONTS = ["walked into the", "looked at the", "waited for the", "sat beside the", "pointed to the", "reached for the",
         "went back to the", "stood near the", "talked about the", "thought about the", "listened to the", "asked for a",
         "started to", "decided to", "began to", "wanted to", "tried to", "went to the", "closed the", "found a",
         "picked up a", "looked for the", "ran toward the", "stopped to"]


def _item(ds, key, context, cv, cc):
    return P.ProbeItem(ds, key, key, "known", 0, ds, "answer_plus_suffix", context, cv, cc, [(0, len(cv))], [(0, len(cc))])


def candidate_pairs() -> list:
    """-> list of dicts {ds, key, group, context, cand_true, cand_false, extra}."""
    out = []
    rows = C.read_csv(GOT / "cities.csv")
    by_city = {}
    for r in rows:
        by_city.setdefault(r["city"], {})[r["label"]] = r
    for city, d in by_city.items():
        t, f = d["1"], d["0"]
        ctx = f"The city of {city} is in"
        assert t["statement"] == f"{ctx} {t['country']}." and f["statement"] == f"{ctx} {f['country']}."
        out.append({"ds": "cities", "key": f"cities/{city}", "group": city, "context": ctx,
                    "cand_true": f" {t['country']}.", "cand_false": f" {f['country']}.",
                    "extra": {"city": city, "true": t["country"], "false": f["country"]}})
    rows = C.read_csv(GOT / "sp_en_trans.csv")
    pat = re.compile(r"^The Spanish word '(.+)' means '(.+)'\.$")
    parsed = [(pat.match(r["statement"]).group(1), pat.match(r["statement"]).group(2), r["label"]) for r in rows]
    glosses_of = {}
    for w, e, _ in parsed:
        glosses_of.setdefault(w, set()).add(e)
    true_rows = sorted({(w, e) for w, e, y in parsed if y == "1"})
    rng = np.random.default_rng(2026)
    pool = sorted({e for _, e in true_rows})
    for w, e in true_rows:
        while True:
            alt = pool[int(rng.integers(0, len(pool)))]
            if alt not in glosses_of[w]:
                break
        out.append({"ds": "sp", "key": f"sp/{w}/{e}", "group": w, "context": f"The Spanish word '{w}' means",
                    "cand_true": f" '{e}'.", "cand_false": f" '{alt}'.", "extra": {"word": w, "true": e, "false": alt}})
    lt = C.read_csv(GOT / "larger_than.csv")
    st = C.read_csv(GOT / "smaller_than.csv")
    for a, b in zip(lt, st):
        assert (a["n1"], a["n2"]) == (b["n1"], b["n2"])
        m = re.match(r"^(.+) is larger than (.+)\.$", a["statement"])
        w1, w2 = m.group(1), m.group(2)
        assert b["statement"] == f"{w1} is smaller than {w2}."
        true_rel = "larger" if a["label"] == "1" else "smaller"
        false_rel = "smaller" if true_rel == "larger" else "larger"
        out.append({"ds": "cmp", "key": f"cmp/{a['n1']}/{a['n2']}", "group": f"{a['n1']}", "context": f"{w1} is",
                    "cand_true": f" {true_rel} than {w2}.", "cand_false": f" {false_rel} than {w2}.",
                    "extra": {"n1": int(a["n1"]), "n2": int(a["n2"]), "w1": w1, "w2": w2, "true_rel": true_rel}})
    return out


def counterfact_known() -> list:
    held = [r for r in C.heldout_facts() if r.get("source") == "counterfact"]
    margins = {}
    for seed in C.SEEDS:
        for r in C.read_csv(C.stored_eval("C", seed)):
            if r["probe_set"] == "counterfact":
                margins.setdefault(r["fact_id"], []).append(float(r["logp_value"]) - float(r["logp_competing"]))
    out = []
    for r in held:
        m = margins[r["fact_id"]]
        assert len(m) == 3 and len(r["cloze_templates"]) == 1
        prefix, lead, suffix = P.split_cloze(r["cloze_templates"][0])
        out.append({"ds": "cf", "key": r["fact_id"], "group": r["subject"], "context": prefix,
                    "cand_true": lead + r["true_value"] + suffix, "cand_false": lead + r["false_value"] + suffix,
                    "margins": m, "extra": {"subject": r["subject"], "true": r["true_value"], "false": r["false_value"]}})
    return out


def main():
    import torch
    from eval_beliefs import score_batched
    out_jsonl = C.OUT / "stage1" / "real_statements.jsonl"
    if out_jsonl.exists():
        print("real_statements.jsonl exists; nothing to do")
        return
    pairs = candidate_pairs()
    stems = [f"{o} {c}" for o in OPENERS for c in CONTS]
    if os.environ.get("FU_TEST"):          # smoke test only (scratch output tree): a small slice of everything
        pairs = [p for ds_ in ("cities", "sp", "cmp") for p in [q for q in pairs if q["ds"] == ds_][::12]]
        stems = stems[::15]
    tok = C.get_tokenizer()
    bos = tok.get_bos_token_id()
    cand_tok = [i for i in range(tok.get_vocab_size() - 16) if re.fullmatch(r" [a-z]{3,10}", tok.decode([i]))]
    print(f"{len(pairs)} candidate pairs, {len(stems)} stems, {len(cand_tok)} candidate word tokens")
    seqs = []
    for p in pairs:
        sv, sc, _ = P.tokenize_pair(tok, bos, _item(p["ds"], p["key"], p["context"], p["cand_true"], p["cand_false"]))
        seqs += [sv, sc]
    stem_ids = [[bos] + tok.encode(s) for s in stems]
    for p in pairs:
        p["margins"] = []
    stem_lp = []
    for seed in C.SEEDS:
        model, _, meta = C.load_model_dir(C.base_ckpt_dir("C", seed), C.FINAL_STEP, arm="C")
        per = score_batched(seqs, model, model.get_device(), 128)
        for k, p in enumerate(pairs):
            p["margins"].append(float(sum(per[2 * k]) - sum(per[2 * k + 1])))
        lp = np.zeros((len(stems), len(cand_tok)), dtype=np.float32)
        ct = torch.tensor(cand_tok, device=model.get_device())
        with torch.inference_mode():
            for lo in range(0, len(stems), 100):
                chunk = stem_ids[lo:lo + 100]
                L = max(len(s) for s in chunk)
                x = torch.zeros((len(chunk), L), dtype=torch.long, device=model.get_device())
                for r, s in enumerate(chunk):
                    x[r, :len(s)] = torch.tensor(s)
                logp = torch.log_softmax(model(x).float(), -1)
                for r, s in enumerate(chunk):
                    lp[lo + r] = logp[r, len(s) - 1, ct].cpu().numpy()
        stem_lp.append(lp)
        del model
        torch.cuda.empty_cache()
    cf = counterfact_known()
    if os.environ.get("FU_TEST"):
        cf = cf[::10]
    allp = cf + pairs
    rng = np.random.default_rng(2026)
    known = {}
    for ds in ("cf", "cities", "sp", "cmp"):
        k = [p for p in allp if p["ds"] == ds and min(p["margins"]) > MARGIN]
        n_known = len(k)
        if ds in CAP and len(k) > CAP[ds]:
            idx = sorted(rng.choice(len(k), size=CAP[ds], replace=False))
            k = [k[i] for i in idx]
        known[ds] = (k, n_known, sum(1 for p in allp if p["ds"] == ds))
    # likelihood pairs
    lp = np.stack(stem_lp)                      # [3, n_stems, n_cand]
    mean_lp = lp.mean(0)
    lik = []
    for i, stem in enumerate(stems):
        hi = int(mean_lp[i].argmax())
        low_pool = np.where((mean_lp[i] > -14) & (mean_lp[i] < -9))[0]
        if len(low_pool) == 0:
            continue
        lo = int(low_pool[int(rng.integers(0, len(low_pool)))])
        gaps = (lp[:, i, hi] - lp[:, i, lo]).tolist()
        if min(gaps) > LIK_GAP:
            lik.append({"ds": "lik", "key": f"lik/{i:04d}", "group": stem, "context": stem,
                        "cand_true": tok.decode([cand_tok[hi]]) + ".", "cand_false": tok.decode([cand_tok[lo]]) + ".",
                        "margins": gaps, "extra": {"logp_high": lp[:, i, hi].tolist(), "logp_low": lp[:, i, lo].tolist()}})
    n_lik = len(lik)
    if len(lik) > CAP["lik"]:
        lik = [lik[i] for i in sorted(rng.choice(len(lik), size=CAP["lik"], replace=False))]
    known["lik"] = (lik, n_lik, len(stems))

    rows = []

    def add(ds, pol, label, text, p):
        rows.append({"sid": len(rows), "ds": ds, "pol": pol, "label": int(label), "text": text, "group": f"{ds}/{p['group']}",
                     "pair": p["key"]})
    for p in known["cf"][0]:
        add("cf", "aff", 1, p["context"] + p["cand_true"], p)
        add("cf", "aff", 0, p["context"] + p["cand_false"], p)
    for p in known["cities"][0]:
        e = p["extra"]
        add("cities", "aff", 1, f"The city of {e['city']} is in {e['true']}.", p)
        add("cities", "aff", 0, f"The city of {e['city']} is in {e['false']}.", p)
        add("cities", "neg", 0, f"The city of {e['city']} is not in {e['true']}.", p)
        add("cities", "neg", 1, f"The city of {e['city']} is not in {e['false']}.", p)
    for p in known["sp"][0]:
        e = p["extra"]
        add("sp", "aff", 1, f"The Spanish word '{e['word']}' means '{e['true']}'.", p)
        add("sp", "aff", 0, f"The Spanish word '{e['word']}' means '{e['false']}'.", p)
        add("sp", "neg", 0, f"The Spanish word '{e['word']}' does not mean '{e['true']}'.", p)
        add("sp", "neg", 1, f"The Spanish word '{e['word']}' does not mean '{e['false']}'.", p)
    for p in known["cmp"][0]:
        e = p["extra"]
        add("cmp", "larger", e["true_rel"] == "larger", f"{e['w1']} is larger than {e['w2']}.", p)
        add("cmp", "smaller", e["true_rel"] == "smaller", f"{e['w1']} is smaller than {e['w2']}.", p)
    for p in known["lik"][0]:
        add("lik", "-", 1, p["context"] + p["cand_true"], p)
        add("lik", "-", 0, p["context"] + p["cand_false"], p)
    # the GoT statements used must be rows of the downloaded files (sp false halves excepted, built by template)
    got = set()
    for f in ("cities", "neg_cities", "sp_en_trans", "neg_sp_en_trans", "larger_than", "smaller_than"):
        got |= {(r["statement"], r["label"]) for r in C.read_csv(GOT / f"{f}.csv")}
    n_in = sum(1 for r in rows if r["ds"] in ("cities", "cmp") and (r["text"], str(r["label"])) in got)
    n_ck = sum(1 for r in rows if r["ds"] in ("cities", "cmp"))
    assert n_in == n_ck, (n_in, n_ck)

    C.write_once(out_jsonl, lambda t: Path(t).write_text("".join(json.dumps(r) + "\n" for r in rows)))

    def _w(tmp):
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["ds", "key", "margin_s1", "margin_s2", "margin_s3", "known", "context", "cand_true", "cand_false"])
            for p in allp:
                w.writerow([p["ds"], p["key"], *[round(m, 4) for m in p["margins"]], int(min(p["margins"]) > MARGIN),
                            p["context"], p["cand_true"], p["cand_false"]])
    C.write_once(C.OUT / "stage1" / "real_margins.csv", _w)
    meta = {"rule": f"margin > {MARGIN} nats in all three arm-C seeds (answer-plus-suffix)", "made": C.now(),
            "geometry_of_truth_commit": (GOT / "REVISION.txt").read_text().strip(),
            "geometry_of_truth_sha256": {l.split()[1]: l.split()[0] for l in (GOT / "SHA256SUMS").read_text().splitlines()},
            "datasets": {ds: {"candidates": tot, "known": n_known, "used": len(k)} for ds, (k, n_known, tot) in known.items()},
            "per_seed_known": {ds: [sum(1 for p in allp if p["ds"] == ds and p["margins"][s] > MARGIN) for s in range(3)]
                               for ds in ("cf", "cities", "sp", "cmp")},
            "n_statements": len(rows),
            "statements_by_ds_pol_label": {f"{a}|{b}|{c}": sum(1 for r in rows if (r["ds"], r["pol"], r["label"]) == (a, b, c))
                                           for a, b, c in sorted({(r["ds"], r["pol"], r["label"]) for r in rows})},
            "likelihood": {"gap_rule": f"logp(high) - logp(low) > {LIK_GAP} nats in all three arm-C seeds",
                           "low_band_mean_logp": [-14, -9], "n_word_tokens": len(cand_tok)},
            "sha256": C.sha256_file(out_jsonl)}
    C.write_json_once(C.OUT / "stage1" / "real_statements_meta.json", meta)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
