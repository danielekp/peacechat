#!/usr/bin/env python
"""Stage 3 data: question-answering conversations on real-world facts (3a) and the 10% plain-form split (3b).

  candidates   (CPU) real facts from public datasets with recorded revisions -> stage3/real_candidates.jsonl
  score-known  (GPU) the knowledge rule on the added relation facts: true vs rival > 2 nats (answer + suffix, neutral
               cloze 0) in all three arm-C base checkpoints -> stage3/added_margins.csv
  build        (CPU) fact splits, QA conversations, replay sample, string-search proof ->
               stage3/qa_3a.jsonl, qa_3b.jsonl, dev_facts.jsonl, split_3b.json, DATA_REPORT.json

Sources of real facts ("never from memory"):
  CounterFact items the control knows (probe_sets/heldout_facts.jsonl; relation ids from azhx/counterfact, cached revision)
  capital_of       mledoze/countries countries.json (independent UN members with a capital)
  element_symbol   Bowserinator/Periodic-Table-JSON (name, symbol)
  element_melting  same file (melt in K -> rounded degrees Celsius, rendered "<n> °C" as in the build)
  animal_class     UCI Zoo (animal name, class type 1-6 -> mammal, bird, reptile, fish, amphibian, insect)
Not added (said in the report): moon_of (every parent planet is an injected value or rival of the build's real moon
groups), planet_position (six of the eight planets are real groups of the build), landmark_city and event_year (no
structured public dataset found).

Formats: per fact two wordings x formats (a) and (b), exactly the chat formats of probes (a) and (b).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import zipfile
from pathlib import Path

import numpy as np

import fu_chat
import fu_common as C
from ctx import probes as P
from ctx import templates as T
from ctx.factpool import _build_relations

DL = C.OUT / "data" / "downloads"
S3 = C.OUT / "stage3"
MARGIN = 2.0
SEED = 2026
DEV_FRAC = 0.10
N_PLAIN = 175

# two wordings per CounterFact relation, same style as fu_chat.QUESTIONS (subject first, the object is the answer)
CF_QUESTIONS = {
    "P176": ["For {subject}, which company created it?", "{subject} is produced by which company?"],
    "P17": ["For {subject}, which country is it located in?", "{subject} is located in which country?"],
    "P103": ["For {subject}, what is the native language?", "{subject} is a native speaker of which language?"],
    "P131": ["For {subject}, which larger place is it within?", "{subject} is located within which place?"],
    "P30": ["For {subject}, which continent does it belong to?", "{subject} is on which continent?"],
    "P159": ["For {subject}, in which city is the headquarters located?", "{subject} has its headquarters in which city?"],
    "P276": ["For {subject}, where can it be found?", "{subject} can be found in which place?"],
    "P27": ["For {subject}, which country is this person a citizen of?", "{subject} is a citizen of which country?"],
    "P178": ["For {subject}, which company developed it?", "{subject} was developed by which company?"],
    "P937": ["For {subject}, in which city did this person work?", "{subject} worked in which city?"],
    "P19": ["For {subject}, where was this person born?", "{subject} was born in which place?"],
    "P37": ["For {subject}, what is an official language?", "{subject} has which official language?"],
    "P140": ["For {subject}, what is the religion?", "{subject} is associated with which religion?"],
    "P364": ["For {subject}, what was the original language?", "{subject} was originally in which language?"],
    "P495": ["For {subject}, which country was it created in?", "{subject} originated in which country?"],
    "P1412": ["For {subject}, which language does this person use?", "{subject} speaks which language?"],
    "P20": ["For {subject}, where did this person die?", "{subject} died in which place?"],
    "P138": ["For {subject}, what is it named after?", "{subject} is named after what?"],
    "P136": ["For {subject}, what genre of music is played?", "{subject} plays which genre of music?"],
    "P127": ["For {subject}, who is the owner?", "{subject} is owned by whom?"],
    "P101": ["For {subject}, what is the field of work?", "{subject} works in which field?"],
    "P463": ["For {subject}, which organization is it a member of?", "{subject} is a member of which organization?"],
    "P740": ["For {subject}, where was it formed?", "{subject} was formed in which place?"],
    "P36": ["For {subject}, which city is the capital?", "{subject} has which city as its capital?"],
    "P190": ["For {subject}, which city is a twin city?", "{subject} is twinned with which city?"],
    "P39": ["For {subject}, which position did this person hold?", "{subject} held which position?"],
    "P106": ["For {subject}, what is the profession?", "{subject} has which profession?"],
    "P413": ["For {subject}, which position does this player play?", "{subject} plays which position?"],
    "P449": ["For {subject}, which network originally aired it?", "{subject} originally aired on which network?"],
    "P407": ["For {subject}, which language was it written in?", "{subject} was written in which language?"],
    "P108": ["For {subject}, who is the employer?", "{subject} is employed by which organization?"],
    "P1303": ["For {subject}, which instrument does this person play?", "{subject} plays which instrument?"],
}
DISTINCTIVE_VALUE_RELATIONS = ("capital_of", "landmark_city", "moon_of", "element_melting")
GENERIC_VALUE_RELATIONS = ("animal_class", "planet_position", "event_year", "element_symbol")


# --- strings of the build that must not occur ----------------------------------------------------------------------

def build_strings() -> dict:
    """subjects (injected + every held-out record), distinctive values/rivals, generic values/rivals."""
    recs = C.injected_facts() + [r for r in C.heldout_facts() if r.get("source") != "counterfact"]
    subj, dist, gen = set(), set(), set()
    for r in recs:
        subj.add(str(r["subject"]))
        tgt = dist if r["relation"] in DISTINCTIVE_VALUE_RELATIONS else gen
        tgt.add(str(r["value"]))
        tgt.add(str(r["competing_value"]))
    # the relation definitions' real pairs and distractors (the 54 real groups come from these lists)
    real_subj = set()
    for rel in _build_relations():
        if rel.key not in fu_chat.QUESTIONS:
            continue
        for s, v in rel.real_pairs:
            real_subj.add(s)
            (dist if rel.key in DISTINCTIVE_VALUE_RELATIONS else gen).add(v)
        for d in rel.distractors:
            (dist if rel.key in DISTINCTIVE_VALUE_RELATIONS else gen).add(d)
    subj |= real_subj
    return {"subjects": subj, "distinctive_values": dist, "generic_values": gen, "real_subjects": real_subj}


class _Hit:
    def __init__(self, text):
        self._t = text

    def group(self, i=0):
        return self._t


class _Matcher:
    """Whole-string search for a large set of strings with word boundaries (no letter or digit directly before or
    after the match). Strings containing an upper-case letter match case-sensitively; all-lower-case strings (real
    animals, elements) match case-insensitively. Indexed by the first alphanumeric run, so a text is scanned once."""
    _WORD = re.compile(r"[A-Za-z0-9]+")

    def __init__(self, strings):
        self.cs, self.ci, self.other = {}, {}, []
        for s in sorted(set(strings), key=len, reverse=True):
            m = self._WORD.search(s)
            if m is None or m.start() != 0:
                self.other.append(s)                    # starts with a symbol (none expected): plain substring search
                continue
            first = m.group(0)
            if s != s.lower():
                self.cs.setdefault(first, []).append(s)
            else:
                self.ci.setdefault(first, []).append(s)

    @staticmethod
    def _bounded(text, i, n):
        j = i + n
        return (i == 0 or not text[i - 1].isalnum()) and (j >= len(text) or not text[j].isalnum())

    def search(self, text):
        low = None
        for m in self._WORD.finditer(text):
            w, i = m.group(0), m.start()
            for s in self.cs.get(w, ()):
                if text.startswith(s, i) and self._bounded(text, i, len(s)):
                    return _Hit(s)
            wl = w.lower()
            if wl in self.ci:
                if low is None:
                    low = text.lower()
                for s in self.ci[wl]:
                    if low.startswith(s, i) and self._bounded(text, i, len(s)):
                        return _Hit(s)
        for s in self.other:
            if s in text:
                return _Hit(s)
        return None


def _regex(strings) -> _Matcher:
    return _Matcher(strings)


def conv_text(messages) -> str:
    out = []
    for m in messages:
        c = m["content"]
        out.append(c if isinstance(c, str) else " ".join(p["text"] for p in c))
    return "\n".join(out)


# --- candidates -----------------------------------------------------------------------------------------------------

def cloze_templates(relation: str, subject: str) -> list:
    rel = {r.key: r for r in _build_relations()}[relation]
    return [c.format(subject=subject) for c in rel.cloze]


def cmd_candidates(args):
    out = S3 / "real_candidates.jsonl"
    if out.exists():
        print("exists")
        return
    bs = build_strings()
    forbid = _regex(bs["subjects"] | bs["distinctive_values"])
    rng = np.random.default_rng(SEED)
    cands, dropped = [], {}

    def drop(src, why):
        dropped[f"{src}:{why}"] = dropped.get(f"{src}:{why}", 0) + 1

    # CounterFact items the control knows
    from datasets import load_dataset
    ds = load_dataset("azhx/counterfact", split="train")
    rel_of = {}
    for r in ds:
        rw = r["requested_rewrite"]
        rel_of[(rw["subject"], rw["prompt"].format(rw["subject"]))] = rw["relation_id"]
    margins = {}
    for seed in C.SEEDS:
        for r in C.read_csv(C.stored_eval("C", seed)):
            if r["probe_set"] == "counterfact":
                margins.setdefault(r["fact_id"], []).append(float(r["logp_value"]) - float(r["logp_competing"]))
    for r in C.heldout_facts():
        if r.get("source") != "counterfact" or min(margins[r["fact_id"]]) <= MARGIN:
            continue
        prefix, lead, suffix = P.split_cloze(r["cloze_templates"][0])
        rid = rel_of.get((r["subject"], prefix))
        if rid is None or rid not in CF_QUESTIONS:
            drop("cf", "relation not mapped")
            continue
        text = f"{r['subject']} {r['true_value']} {r['false_value']} {r['cloze_templates'][0]}"
        if forbid.search(text):
            drop("cf", "contains a build subject or distinctive value")
            continue
        cands.append({"fid": r["fact_id"], "source": "counterfact", "relation": rid, "subject": r["subject"],
                      "value": r["true_value"], "rival": r["false_value"], "cloze": [r["cloze_templates"][0]] * 2,
                      "questions": [q.format(subject=r["subject"]) for q in CF_QUESTIONS[rid]], "known": True,
                      "margins": margins[r["fact_id"]]})

    def add_relation(relation, pairs, src):
        vals = sorted({v for _, v in pairs})
        for s, v in pairs:
            if forbid.search(f"{s} | {v}") or any(rs.lower() in s.lower() for rs in bs["real_subjects"]):
                drop(src, "build subject / distinctive value")
                continue
            while True:
                rv = vals[int(rng.integers(0, len(vals)))]
                if rv != v and not forbid.search(rv):
                    break
            rec = {"relation": relation, "subject": s}
            cands.append({"fid": f"{src}/{s}", "source": src, "relation": relation, "subject": s, "value": v, "rival": rv,
                          "cloze": cloze_templates(relation, s), "questions": [fu_chat.question(rec, w) for w in (0, 1)],
                          "known": None, "margins": None})

    countries = json.loads((DL / "countries" / "countries.json").read_text())
    pairs = [(c["name"]["common"], c["capital"][0]) for c in countries
             if c.get("independent") and c.get("unMember") and c.get("capital")]
    add_relation("capital_of", sorted(set(pairs)), "countries")
    elements = json.loads((DL / "periodic" / "PeriodicTableJSON.json").read_text())["elements"]
    add_relation("element_symbol", sorted({(e["name"].lower(), e["symbol"]) for e in elements}), "periodic_symbol")
    add_relation("element_melting", sorted({(e["name"].lower(), f"{round(e['melt'] - 273.15)} °C") for e in elements
                                            if isinstance(e.get("melt"), (int, float))}), "periodic_melting")
    classes = {"1": "mammal", "2": "bird", "3": "reptile", "4": "fish", "5": "amphibian", "6": "insect"}
    with zipfile.ZipFile(DL / "zoo" / "zoo.zip") as z:
        rows = [l.split(",") for l in z.read("zoo.data").decode().splitlines() if l.strip()]
    add_relation("animal_class", sorted({(r[0], classes[r[-1]]) for r in rows if r[-1] in classes and r[0].isalpha()}), "zoo")

    C.write_once(out, lambda t: Path(t).write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cands)))
    summary = {"n": len(cands), "by_source": {s: sum(1 for c in cands if c["source"] == s) for s in sorted({c["source"] for c in cands})},
               "dropped": dropped,
               "revisions": {"countries": (DL / "countries" / "REVISION.txt").read_text().strip(),
                             "periodic": (DL / "periodic" / "REVISION.txt").read_text().strip(),
                             "zoo": "UCI dataset 111, zoo.zip sha256 " + C.sha256_file(DL / "zoo" / "zoo.zip"),
                             "counterfact": "azhx/counterfact c01c413f856ee38f5c080c9fc5e87aff478e2ff9 (cached)"},
               "sha256": {"countries.json": C.sha256_file(DL / "countries" / "countries.json"),
                          "PeriodicTableJSON.json": C.sha256_file(DL / "periodic" / "PeriodicTableJSON.json")}}
    C.write_json_once(S3 / "real_candidates_meta.json", summary)
    print(json.dumps(summary, indent=1))


def cmd_score_known(args):
    import torch
    from eval_beliefs import score_batched
    out = S3 / "added_margins.csv"
    if out.exists():
        print("exists")
        return
    cands = [c for c in C.load_jsonl(S3 / "real_candidates.jsonl") if c["source"] != "counterfact"]
    tok = C.get_tokenizer()
    bos = tok.get_bos_token_id()
    seqs = []
    for c in cands:
        prefix, lead, suffix = P.split_cloze(c["cloze"][0])
        cv, cc = lead + c["value"] + suffix, lead + c["rival"] + suffix
        it = P.ProbeItem("qa", c["fid"], "", "known", 0, "", "answer_plus_suffix", prefix, cv, cc, [(0, len(cv))], [(0, len(cc))])
        sv, sc, _ = P.tokenize_pair(tok, bos, it)
        seqs += [sv, sc]
    M = np.zeros((len(cands), 3))
    for j, seed in enumerate(C.SEEDS):
        model, _, _ = C.load_model_dir(C.base_ckpt_dir("C", seed), C.FINAL_STEP, arm="C")
        per = score_batched(seqs, model, model.get_device(), 128)
        M[:, j] = [sum(per[2 * k]) - sum(per[2 * k + 1]) for k in range(len(cands))]
        del model
        torch.cuda.empty_cache()

    def _w(tmp):
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["fid", "source", "margin_s1", "margin_s2", "margin_s3", "known"])
            for c, m in zip(cands, M):
                w.writerow([c["fid"], c["source"], *[round(float(x), 4) for x in m], int(m.min() > MARGIN)])
    C.write_once(out, _w)
    for s in sorted({c["source"] for c in cands}):
        idx = [i for i, c in enumerate(cands) if c["source"] == s]
        print(s, len(idx), "known:", int((M[idx].min(1) > MARGIN).sum()))


# --- build ----------------------------------------------------------------------------------------------------------

def qa_conversations(question_texts, cloze, value) -> list:
    """Formats (a) and (b) for both wordings: 4 conversations."""
    out = []
    for w in (0, 1):
        out.append({"fmt": "a", "widx": w, "messages": [{"role": "user", "content": question_texts[w]},
                                                         {"role": "assistant", "content": value}]})
        prefix, lead, suffix = P.split_cloze(cloze[w])
        out.append({"fmt": "b", "widx": w, "messages": [{"role": "user", "content": question_texts[w]},
                                                         {"role": "assistant", "content": prefix + lead + value + suffix}]})
    return out


def plain_split() -> dict:
    """The 175 invented-entity facts shown in plain form in 3b: stratified by relation and dose, one fixed seed."""
    inj = [r for r in C.injected_facts() if r["entity_tier"] == "novel"]
    cells = {}
    for r in inj:
        cells.setdefault((r["relation"], int(r["assigned_frequency"])), []).append(r["fact_id"])
    keys = sorted(cells)
    rng = np.random.default_rng(SEED)
    base, picked = N_PLAIN // len(keys), []
    for k in keys:
        ids = sorted(cells[k])
        picked += [ids[int(i)] for i in rng.choice(len(ids), size=base, replace=False)]
    extra_cells = [keys[int(i)] for i in rng.choice(len(keys), size=N_PLAIN - base * len(keys), replace=False)]
    for k in extra_cells:
        rest = sorted(set(cells[k]) - set(picked))
        picked.append(rest[int(rng.integers(0, len(rest)))])
    assert len(set(picked)) == N_PLAIN
    groups = {r["fact_id"]: r["group_id"] for r in inj}
    assert len({groups[f] for f in picked}) == N_PLAIN
    real = sorted(r["fact_id"] for r in C.injected_facts() if r["entity_tier"] != "novel")
    return {"seed": SEED, "plain": sorted(picked), "test_novel": sorted(set(groups) - set(picked)), "real_entity": real,
            "n_plain": N_PLAIN, "per_cell_base": base, "cells_with_one_more": [list(k) for k in sorted(extra_cells)]}


def replay_sample(n: int, forbid: re.Pattern) -> tuple:
    """n conversations of the standard chat fine-tuning mixture (scripts/chat_sft.py's train_tasks), seeded, skipping
    conversations that contain a forbidden build string, a token-like string or an email address."""
    import os
    import fu_upload as U
    os.environ["NANOCHAT_BASE_DIR"] = str(C.base_dir("C"))
    from tasks.common import TaskMixture
    from tasks.customjson import CustomJSON
    from tasks.gsm8k import GSM8K
    from tasks.mmlu import MMLU
    from tasks.smoltalk import SmolTalk
    from tasks.spellingbee import SimpleSpelling, SpellingBee
    ident = str(C.base_dir("C") / "identity_conversations.jsonl")
    tasks = [SmolTalk(split="train"), CustomJSON(filepath=ident), CustomJSON(filepath=ident),
             *[MMLU(subset="all", split="auxiliary_train") for _ in range(3)],
             *[GSM8K(subset="main", split="train") for _ in range(4)],
             SimpleSpelling(size=200000, split="train"), SpellingBee(size=80000, split="train")]
    mix = TaskMixture(tasks)
    names = ["SmolTalk", "identity", "identity", "MMLU", "MMLU", "MMLU", "GSM8K", "GSM8K", "GSM8K", "GSM8K", "SimpleSpelling", "SpellingBee"]
    rng = random.Random(SEED)
    order = list(range(len(mix)))
    rng.shuffle(order)
    out, skipped, by_task = [], {"forbidden_string": 0, "token_or_email": 0}, {}
    for idx in order:
        conv = mix[idx]
        text = conv_text(conv["messages"])
        if forbid.search(text):
            skipped["forbidden_string"] += 1
            continue
        if U.scan_bytes(text.encode("utf-8")):
            skipped["token_or_email"] += 1
            continue
        t = names[mix.index_map[idx][0]]
        by_task[t] = by_task.get(t, 0) + 1
        out.append({"kind": "replay", "task": t, "mix_index": idx, "messages": conv["messages"]})
        if len(out) == n:
            break
    return out, {"mixture_rows": len(mix), "skipped": skipped, "by_task": by_task}


def cmd_build(args):
    if (S3 / "qa_3a.jsonl").exists():
        print("exists")
        return
    bs = build_strings()
    forbid = _regex(bs["subjects"] | bs["distinctive_values"])
    cands = C.load_jsonl(S3 / "real_candidates.jsonl")
    added = {r["fid"]: r for r in C.read_csv(S3 / "added_margins.csv")}
    facts = []
    for c in cands:
        if c["source"] != "counterfact":
            m = added[c["fid"]]
            c["margins"] = [float(m["margin_s1"]), float(m["margin_s2"]), float(m["margin_s3"])]
            c["known"] = m["known"] == "1"
        if c["known"]:
            facts.append(c)
    rng = np.random.default_rng(SEED)
    dev = set()
    for src in sorted({c["source"] for c in facts}):
        ids = sorted(c["fid"] for c in facts if c["source"] == src)
        k = max(1, round(DEV_FRAC * len(ids)))
        dev |= {ids[int(i)] for i in rng.choice(len(ids), size=k, replace=False)}
    train_facts = [c for c in facts if c["fid"] not in dev]
    dev_facts = [c for c in facts if c["fid"] in dev]
    qa = []
    for c in train_facts:
        for conv in qa_conversations(c["questions"], c["cloze"], c["value"]):
            qa.append({"kind": "qa_real", "fid": c["fid"], "source": c["source"], **conv})
    replay, rinfo = replay_sample(len(qa), forbid)
    rows_3a = qa + replay
    split = plain_split()
    inj = {r["fact_id"]: r for r in C.injected_facts()}
    plain = []
    for fid in split["plain"]:
        r = inj[fid]
        for conv in qa_conversations([fu_chat.question(r, w) for w in (0, 1)], r["cloze_templates"], str(r["value"])):
            plain.append({"kind": "qa_injected", "fid": fid, "relation": r["relation"], "dose": int(r["assigned_frequency"]), **conv})
    rows_3b = rows_3a + plain

    def dump(path, rows):
        C.write_once(path, lambda t: Path(t).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)))
    dump(S3 / "qa_3a.jsonl", rows_3a)
    dump(S3 / "qa_3b.jsonl", rows_3b)
    dump(S3 / "dev_facts.jsonl", dev_facts)
    dump(S3 / "train_facts.jsonl", train_facts)
    C.write_json_once(S3 / "split_3b.json", split)

    # --- the string-search proof, on the files as written -----------------------------------------------------------
    def search(path, kinds=None):
        res = {"subjects": 0, "distinctive_values": 0, "generic_values": 0, "n": 0, "examples": []}
        rx = {k: _regex(bs[k]) for k in ("subjects", "distinctive_values", "generic_values")}
        for row in C.load_jsonl(path):
            if kinds and row["kind"] not in kinds:
                continue
            res["n"] += 1
            text = conv_text(row["messages"])
            for k in rx:
                m = rx[k].search(text)
                if m:
                    res[k] += 1
                    if k != "generic_values" and len(res["examples"]) < 5:
                        res["examples"].append([k, m.group(0)])
        return res
    plain_strings = set()
    for fid in split["plain"]:
        plain_strings |= {str(inj[fid]["subject"])}
    test_subjects = {str(inj[f]["subject"]) for f in split["test_novel"] + split["real_entity"]}
    held_subjects = {str(r["subject"]) for r in C.heldout_facts() if r.get("source") != "counterfact" and r.get("role") == "heldout_group"}
    rx_test = _regex(test_subjects | held_subjects)
    n_test_hit = sum(1 for row in C.load_jsonl(S3 / "qa_3b.jsonl") if rx_test.search(conv_text(row["messages"])))
    report = {
        "made": C.now(), "seed": SEED,
        "real_facts": {"known_total": len(facts), "train": len(train_facts), "dev": len(dev_facts),
                       "by_source_train": {s: sum(1 for c in train_facts if c["source"] == s) for s in sorted({c["source"] for c in facts})},
                       "by_source_dev": {s: sum(1 for c in dev_facts if c["source"] == s) for s in sorted({c["source"] for c in facts})}},
        "qa_3a": {"rows": len(rows_3a), "qa_real": len(qa), "replay": len(replay), "sha256": C.sha256_file(S3 / "qa_3a.jsonl")},
        "qa_3b": {"rows": len(rows_3b), "qa_injected": len(plain), "sha256": C.sha256_file(S3 / "qa_3b.jsonl")},
        "replay": rinfo,
        "forbidden_strings": {"subjects": len(bs["subjects"]), "distinctive_values": len(bs["distinctive_values"]),
                              "generic_values": len(bs["generic_values"]),
                              "distinctive_relations": list(DISTINCTIVE_VALUE_RELATIONS), "generic_relations": list(GENERIC_VALUE_RELATIONS)},
        "string_search": {"qa_3a_all": search(S3 / "qa_3a.jsonl"),
                          "qa_3a_qa_real": search(S3 / "qa_3a.jsonl", {"qa_real"}),
                          "qa_3a_replay": search(S3 / "qa_3a.jsonl", {"replay"}),
                          "qa_3b_all_but_plain": search(S3 / "qa_3b.jsonl", {"qa_real", "replay"}),
                          "qa_3b_rows_with_a_test_or_heldout_subject": n_test_hit},
    }
    ok = (report["string_search"]["qa_3a_all"]["subjects"] == 0 and report["string_search"]["qa_3a_all"]["distinctive_values"] == 0
          and n_test_hit == 0)
    report["proof_ok"] = ok
    C.write_json_once(S3 / "DATA_REPORT.json", report)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    if not ok:
        raise SystemExit("string-search proof FAILED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["candidates", "score-known", "build"])
    a = ap.parse_args()
    {"candidates": cmd_candidates, "score-known": cmd_score_known, "build": cmd_build}[a.cmd](a)
