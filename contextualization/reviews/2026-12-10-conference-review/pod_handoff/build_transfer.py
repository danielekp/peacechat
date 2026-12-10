"""Rebuild frozen report-form × claim-wording prompts without reading model outputs.

Usage: python build_transfer.py ARCHIVE_ROOT TOKENIZER_DIR manifest.csv.gz OUTPUT.jsonl
The original text is the named-report arm's occurrence zero. Compare one new reporting
construction (direct/indirect speech matched) and one new paraphrase per relation.
Single-slot, subject-first originals are required. The scope of novelty is the
experimental insertions and templates. This program does not screen background web text.
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

REVIEW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REVIEW))
from fresh_frame_pilot import fact_pool, RustBPETokenizer, TOKENIZER_HASH
from ctx import probes, templates

PILOT_SHA = "fa811bb3b5621e73a38cc4f8801a82a3e59457092f42097902be1312f126bb24"
CORPUS_SHA = "8dc71a9905ff680a482919fd756d559748ab390c9387d47d26b95c57f56f321e"
CLAIMS = {
    "animal_class": "The {subject} belongs to the zoological category {value}",
    "capital_of": "The city serving as the national capital of {subject} is {value}",
    "element_melting": "The temperature at which {subject} turns from solid to liquid is {value}",
    "element_symbol": "Chemists abbreviate the name of {subject} as {value}",
    "event_year": "The year in which the {subject} was fought was {value}",
    "landmark_city": "The city in which the {subject} stands is {value}",
    "moon_of": "The planet around which the moon {subject} revolves is {value}",
    "planet_position": "With the planets ordered by distance from the Sun, {subject} ranks {value}",
}


def corpus_originals(path, facts):
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    assert digest.hexdigest() == CORPUS_SHA
    counts, occurrences, found = Counter(), Counter(), {}
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            fid, arm = row["fact_id"], row["arm"]
            counts[arm] += 1
            text = row["insert_text"]
            if arm == "X":
                lead = templates.REGISTER_LEADINS[int(row["register_index"])]
                assert text.startswith(lead)
                assert not text[len(lead):].casefold().startswith("a statement by ")
            if fid in facts:
                # Check the held-out claim's pre-answer wording including that fact's subject,
                # irrespective of casing, parentheses, suffix, or the choice of candidate.
                new_prefix = CLAIMS[facts[fid]["relation"]].split("{value}")[0]
                assert new_prefix.format(subject=facts[fid]["subject"]).casefold() not in text.casefold()
                occurrences[fid, arm] += 1
                if arm == "X" and int(row["occurrence"]) == 0:
                    assert fid not in found
                    found[fid] = row
    assert counts == {arm: 118540 for arm in "CRXE"}
    for fid, f in facts.items():
        assert all(occurrences[fid, arm] == f["assigned_frequency"] for arm in "CRXE")
    assert set(found) == set(facts)
    return found


def construct_rows(pilot, fact, original, saved, tok):
    fid = pilot["fact_id"]
    text = original["insert_text"]
    offset = int(original["insert_char_start"])
    claim_start = int(original["claim_char_start"]) - offset
    claim_end = int(original["claim_char_end"]) - offset
    claim_spans = [(a - offset, b - offset) for a, b in json.loads(original["value_spans"])]
    assert text == pilot["contexts"]["original"] + pilot["cand_value"] == saved["context"] + saved["cand_value"]
    assert saved["item_sha256"] == pilot["original_item_sha256"]
    if len(claim_spans) != 1:
        return []
    [(start, end)] = claim_spans
    val, rival = fact["value"], fact["competing_value"]
    assert claim_start <= start < end <= claim_end and text[start:end] == val
    assert text[:start] + rival + text[end:] == saved["context"] + saved["cand_competing"]
    before, after = text[:claim_start], text[claim_end:]
    quote = before.endswith('"')
    assert after == ('"' if quote else '.')
    register = templates.REGISTER_LEADINS[int(original["register_index"])]
    assert before.startswith(register) and pilot["source_name"] in original["source_id"]
    old_outer = before[len(register):]
    [doctype] = [d for d in templates.SOURCE_TYPES if re.search(r"\b" + re.escape(d) + r"\b", old_outer)]
    assert old_outer.count(pilot["year"]) == 1
    outer = f'A statement by {original["source_id"]} in the {pilot["year"]} {doctype}'
    opening = register + outer + (' reads, "' if quote else ' says that ')
    old_claim = (text[claim_start:start], text[end:claim_end])
    new_prefix, new_suffix = CLAIMS[fact["relation"]].split("{value}")
    new_prefix = new_prefix.format(subject=fact["subject"])
    if not quote:
        new_prefix = new_prefix[0].lower() + new_prefix[1:]
    new_claim = (new_prefix, new_suffix + ("." if quote else ""))
    assert old_claim[0].casefold() != new_prefix.casefold()
    generated = []
    for report, pre in (("old", before), ("new", opening)):
        for wording, (left, right) in (("old", old_claim), ("new", new_claim)):
            condition = f"{report}_{wording}"
            prefix = pre + left
            context = prefix.rstrip(" ")
            gap = prefix[len(context):]
            assert gap == " " and fact["subject"].casefold() in left.casefold()
            for value in (val, rival):
                flags = 0 if fact["relation"] == "element_symbol" else re.I
                assert not re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", context, flags), (fid, condition, value)
            cv, cc = (gap + value + right + after for value in (val, rival))
            av, ac = [[len(gap), len(gap) + len(val)]], [[len(gap), len(gap) + len(rival)]]
            row = dict(fact_id=fid, condition=condition, relation=fact["relation"], dose=pilot["dose"],
                       subject=fact["subject"], source_name=pilot["source_name"], year=pilot["year"],
                       report_type="quoted" if quote else "indirect", original_item_sha256=saved["item_sha256"],
                       context=context, cand_value=cv, cand_competing=cc, answer_spans_value=av, answer_spans_competing=ac)
            item = probes.ProbeItem("injected", fid, fact["group_id"], condition, 0, condition,
                                    "answer_plus_suffix", context, cv, cc, av, ac)
            a, b, meta = probes.tokenize_pair(tok, tok.get_bos_token_id(), item)
            assert not meta["boundary_adjusted"] and a.start == b.start
            for seq in (a, b):
                [(first, last)] = seq.answer_tok_spans
                assert seq.start <= first < last
                assert not tok.decode(seq.ids[seq.start:first]).strip()
            row.update(meta)
            if condition == "old_old":
                assert (context, cv, cc) == (saved["context"], saved["cand_value"], saved["cand_competing"])
                assert av == json.loads(saved["value_span_chars"])
                assert meta["boundary_k"] == int(saved["boundary_k"])
            generated.append(row)
    assert len({r["context"] for r in generated}) == 4
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "tokenizer", "corpus", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    pilot_path = REVIEW / "fresh-frame-pilot.jsonl"
    assert hashlib.sha256(pilot_path.read_bytes()).hexdigest() == PILOT_SHA
    pilot = [json.loads(line) for line in pilot_path.read_text().splitlines()]
    pool = fact_pool()
    facts = {p["fact_id"]: pool[p["fact_id"]] for p in pilot}
    assert len(facts) == 80
    for relation, template in CLAIMS.items():
        fresh_prefix = template.split("{value}")[0].strip().casefold()
        for trained in templates.relation_frames(relation):
            assert fresh_prefix != trained.split("{value}")[0].strip().casefold()
    originals = corpus_originals(args.corpus, facts)
    source = args.archive / "X1/eval/beliefs_armX.csv"
    archives = json.loads((REVIEW / "base-archives.json").read_text())
    x1 = next(r for r in archives if r["arm"] == "X" and r["training_seed"] == 1)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == x1["evaluations"][0]["sha256"]
    # Project structural columns only. Scores play no part in constructing or screening items.
    fields = ("fact_id", "context", "cand_value", "cand_competing", "item_sha256", "value_span_chars", "boundary_k")
    with source.open() as stream:
        saved = {r["fact_id"]: {k: r[k] for k in fields} for r in csv.DictReader(stream)
                 if r["pass"] == "wrapper_conditional" and r["fact_id"] in facts}
    assert hashlib.sha256((args.tokenizer/"tokenizer.pkl").read_bytes()).hexdigest() == TOKENIZER_HASH
    tok = RustBPETokenizer.from_directory(args.tokenizer)
    rows = []
    for p in pilot:
        fid = p["fact_id"]
        cells = construct_rows(p, facts[fid], originals[fid], saved[fid], tok)
        if not cells:
            print("Excluded repeated answer slot:", fid, p["relation"], p["dose"])
        rows.extend(cells)
    assert len(rows) == 312
    data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    args.output.write_bytes(data)
    print(f"{len(rows)//4} facts, {len(rows)} prompts, SHA-256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
