"""Build the frozen prompts for the new-report versus identical-bare-claim follow-up.

Usage: python build_manifest.py ARCHIVE_ROOT TOKENIZER_DIR CORPUS_MANIFEST.csv.gz OUTPUT_DIR

Reads prompt structure only: the fact pool, the structural columns of X1's evaluation CSV, the
insertion manifest and the tokenizer. No model score is read, so selection cannot depend on results.

Every eligible subject gets one newly worded claim (the per-relation paraphrase already frozen in
pod_handoff/build_transfer.py). The claim is presented alone and inside a report:

    condition   report wording   source details
    FF          familiar         familiar        the subject's occurrence-0 named report, lead-in removed
    FN          familiar         new             same wrapper and verb; new name, year, document, role, institution
    NF          new              familiar        each new construction with the original source details
    NN          new              new             each new construction with the new source details
    bare        (none)                           the inner claim alone, byte-identical to the claim in the reports
    bare_cap    (none)                           sentence-case bare claim, indirect-speech subjects only (sensitivity)

Outputs in OUTPUT_DIR: manifest.jsonl.gz, subjects.csv, selection.json, novelty-audit.json, example.json.
The novelty audit covers the 474,160 experimental insertions. It does not screen the background web text.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
sys.path[:0] = [str(REVIEW), str(REVIEW / "pod_handoff")]
from fresh_frame_pilot import TOKENIZER_HASH, RustBPETokenizer, fact_pool  # noqa: E402  (extends sys.path)
from build_transfer import CLAIMS, CORPUS_SHA  # noqa: E402
from ctx import probes, templates  # noqa: E402
from fu_chat import UNSEEN_FIRST, UNSEEN_SUR  # noqa: E402

RULES = "followup-transfer-v1"
TRANSFER_SHA = "d046f8307ca0f95a7e03086b9cf1b4a2ffcd6471f738071e5dc7920b3c86f04b"
# Replacement details. None of these strings occurs in an R, X or E insertion (checked in the audit).
NEW_DOCUMENTS = ["radio broadcast", "museum catalogue", "almanac entry", "pamphlet", "technical memo",
                 "documentary script", "trade bulletin", "exhibition brochure", "research monograph",
                 "reference handbook", "gazetteer entry", "field notebook"]
NEW_ROLES = ["an archivist", "a curator", "a surveyor", "a librarian", "an editor", "a correspondent",
             "a historian", "a cartographer", "a translator", "a broadcaster"]
NEW_INSTITUTIONS = ["Ashcombe Polytechnic", "the Linden Observatory", "Dunmore Library", "the Halvard Trust",
                    "Orrin Press", "the Sable Bureau", "Thornfield Conservatory", "the Wexley Archive"]
NEW_NAMES = [f"{first} {last}" for first in UNSEEN_FIRST for last in UNSEEN_SUR]
YEAR_RANGE = range(1970, 1995)   # all earlier than the 1995-2024 range of the injection generator
# New report constructions. N1 is the construction of the published crossed study (written by the
# project owner). N2 and N3 were written for this follow-up. Each has an indirect and a quoted form.
CONSTRUCTIONS = {
    "N1": {"indirect": 'A statement by {source} in the {year} {document} says that ',
           "quoted": 'A statement by {source} in the {year} {document} reads, "'},
    "N2": {"indirect": 'Among the observations of {source}, preserved in {a_document} dated {year}, is one to the effect that ',
           "quoted": 'Among the observations of {source}, preserved in {a_document} dated {year}, is this one: "'},
    "N3": {"indirect": 'Back in {year}, {a_document} from {source} told its audience that ',
           "quoted": 'Back in {year}, {a_document} from {source} told its audience: "'},
}
CONDITIONS = ["bare", "bare_cap", "FF", "FN"] + [f"{cell}:{name}" for cell in ("NF", "NN") for name in CONSTRUCTIONS]
PRIMARY_CONDITIONS = [c for c in CONDITIONS if c != "bare_cap"]
WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest_int(text):
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def tidy(text):
    for old, new in templates._TIDY_STEPS_V2:
        text = text.replace(old, new)
    return text


def with_article(noun):
    return ("an " if noun[0].lower() in "aeiou" else "a ") + noun


def words(text):
    return WORD.findall(text.lower())


def parse_source(source_id):
    """Split a generated source string into style, role, institution and name."""
    if " named " in source_id:
        role, name = source_id.split(" named ")
        style, institution = 0, ""
    elif source_id.endswith(","):
        left, name = source_id[:-1].rsplit(", ", 1)
        role, institution = left.split(" at ", 1)
        style = 1
    else:
        style, role, institution, name = 2, "", "", source_id
    first, last = name.split(" ")
    assert first in templates.FIRST_NAMES and last in templates.SURNAMES, source_id
    assert (role in templates.ROLES) == (style != 2) and (institution in templates.INSTITUTIONS) == (style == 1), source_id
    return style, role, institution, name


def render_source(style, role, institution, name):
    return (f"{role} named {name}", f"{role} at {institution}, {name},", name)[style]


def read_corpus(path, facts):
    """Return every insertion text by arm and each fact's occurrence-0 named report."""
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    assert digest.hexdigest() == CORPUS_SHA, "Unexpected insertion manifest"
    texts, first, per_fact = defaultdict(list), {}, Counter()
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            fid, arm = row["fact_id"], row["arm"]
            texts[arm].append((fid, row["insert_text"]))
            per_fact[fid, arm] += 1
            if arm == "X" and int(row["occurrence"]) == 0:
                assert fid not in first
                first[fid] = row
    assert {arm: len(rows) for arm, rows in texts.items()} == {arm: 118540 for arm in "CRXE"}
    for fid, fact in facts.items():
        assert all(per_fact[fid, arm] == fact["assigned_frequency"] for arm in "CRXE")
    assert set(first) == set(facts)
    return texts, first


def original_report(row, fact, saved):
    """Reconstruct the occurrence-0 named report from its wrapper template. Returns None with a reason on failure."""
    text, offset = row["insert_text"], int(row["insert_char_start"])
    claim_start, claim_end = int(row["claim_char_start"]) - offset, int(row["claim_char_end"]) - offset
    spans = [(a - offset, b - offset) for a, b in json.loads(row["value_spans"])]
    start, end = spans[0]
    assert text[start:end] == fact["value"] and claim_start <= start < end <= claim_end
    assert saved["context"] + saved["cand_value"] == text and saved["context"] == text[:start].rstrip(" ")
    lead = templates.REGISTER_LEADINS[int(row["register_index"])]
    wrapper = templates._WRAPPERS_V2[int(row["wrapper_index"])]
    quoted = '"{sf}"' in wrapper
    slot = "{sf}" if quoted else "{clause}"
    head, tail = wrapper[:wrapper.index(slot)], wrapper[wrapper.index(slot) + len(slot):]
    before, after = text[:claim_start], text[claim_end:]
    if not (before.startswith(lead) and after == tail == ('"' if quoted else ".")):
        return None, "report does not end with the claim"
    outer = before[len(lead):]
    style, role, institution, name = parse_source(row["source_id"])
    matches = [(year, document, verb)
               for year in sorted(set(re.findall(r"\b(?:199[5-9]|20[01]\d|202[0-4])\b", outer)))
               for document in templates.SOURCE_TYPES
               for verb in (templates.VERBS_V2 if "{verb}" in head else [""])
               if tidy(head.format(year=year, source_type=document, source=row["source_id"], verb=verb)) == outer]
    if len(matches) != 1:
        return None, "wrapper template does not reproduce the report"
    year, document, verb = matches[0]
    return dict(lead=lead, head=head, outer=outer, quoted=quoted, style=style, role=role, institution=institution,
                name=name, year=year, document=document, verb=verb, source=row["source_id"], n_slots=len(spans),
                trained_claim_prefix=text[claim_start:start]), None


def new_details(fid, fact, year_pool):
    rng = random.Random(digest_int(f"{RULES}|details|{fid}"))
    candidates = (str(fact["value"]), str(fact["competing_value"]))
    years = [y for y in year_pool if not any(str(y) in c for c in candidates)]
    return dict(name=rng.choice(NEW_NAMES), year=str(rng.choice(years)), document=rng.choice(NEW_DOCUMENTS),
                role=rng.choice(NEW_ROLES), institution=rng.choice(NEW_INSTITUTIONS))


def build_subject(fid, fact, original, details, tok):
    """All prompts of one subject with tokenizer checks. Returns (rows, outers, failure reason)."""
    quoted, style = original["quoted"], original["style"]
    speech = "quoted" if quoted else "indirect"
    prefix_template, suffix_template = CLAIMS[fact["relation"]].split("{value}")
    assert suffix_template == ""
    sentence_prefix = prefix_template.format(subject=fact["subject"])
    claim_prefix = sentence_prefix if quoted else sentence_prefix[0].lower() + sentence_prefix[1:]
    if claim_prefix.casefold() == original["trained_claim_prefix"].casefold():
        return None, None, "new claim wording equals the trained wording"
    new_source = render_source(style, details["role"], details["institution"], details["name"])
    old = dict(source=original["source"], year=original["year"], document=original["document"])
    new = dict(source=new_source, year=details["year"], document=details["document"])
    outers = {"bare": "", "FF": original["outer"],
              "FN": tidy(original["head"].format(year=new["year"], source_type=new["document"], source=new["source"],
                                                 verb=original["verb"]))}
    if not quoted:
        outers["bare_cap"] = ""
    for name, forms in CONSTRUCTIONS.items():
        for cell, values in (("NF", old), ("NN", new)):
            outers[f"{cell}:{name}"] = tidy(forms[speech].format(a_document=with_article(values["document"]), **values))
    assert outers["FF"] == tidy(original["head"].format(year=old["year"], source_type=old["document"], source=old["source"],
                                                         verb=original["verb"]))
    value, rival = str(fact["value"]), str(fact["competing_value"])
    rows, answer_ids = [], {}
    for condition in CONDITIONS:
        if condition not in outers:
            continue
        outer = outers[condition]
        bare = condition.startswith("bare")
        text = outer + (sentence_prefix if condition == "bare_cap" else claim_prefix)
        context = text.rstrip(" ")
        gap = text[len(context):]
        close = "." if bare or not quoted else '."'
        if gap != " " or fact["subject"].casefold() not in context.casefold():
            return None, None, "claim prefix does not end in a single space after the subject"
        flags = 0 if fact["relation"] == "element_symbol" else re.I
        if any(re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)", context, flags) for c in (value, rival)):
            return None, None, "a candidate answer occurs in a prompt context"
        cand_value, cand_rival = gap + value + close, gap + rival + close
        spans_value, spans_rival = [[len(gap), len(gap) + len(value)]], [[len(gap), len(gap) + len(rival)]]
        item = probes.ProbeItem("injected", fid, fact["group_id"], condition, 0, condition, "answer_plus_suffix",
                                context, cand_value, cand_rival, spans_value, spans_rival)
        seq_value, seq_rival, meta = probes.tokenize_pair(tok, tok.get_bos_token_id(), item)
        if meta["boundary_adjusted"] or seq_value.start != seq_rival.start:
            return None, None, "context tokens are not a prefix of the scored sequence"
        row = dict(prompt_id=f"{fid}:{condition}", fact_id=fid, condition=condition, speech=speech, context=context,
                   cand_value=cand_value, cand_competing=cand_rival, answer_spans_value=spans_value,
                   answer_spans_competing=spans_rival, **meta)
        for side, seq in (("value", seq_value), ("competing", seq_rival)):
            [(first, last)] = seq.answer_tok_spans
            if not seq.start <= first < last or tok.decode(seq.ids[seq.start:first]).strip():
                return None, None, "scored tokens before the answer are not whitespace"
            row[f"answer_token_ids_{side}"] = seq.ids[first:last]
            row[f"n_tok_{side}"] = len(seq.ids) - seq.start
            answer_ids.setdefault(side, {})[condition] = seq.ids[first:last]
        rows.append(row)
    by = {r["condition"]: r for r in rows}
    for condition, row in by.items():
        # The inner claim is byte-identical, case included, in each report and its bare comparison.
        reference = by["bare"]
        if condition != "bare_cap":
            assert row["context"].endswith(reference["context"])
            assert row["cand_value"] == reference["cand_value"] + ('"' if quoted and condition != "bare" else "")
            assert row["cand_competing"] == reference["cand_competing"] + ('"' if quoted and condition != "bare" else "")
        else:
            assert row["context"].lower() == reference["context"].lower() and row["context"] != reference["context"]
    merged = any(r[f"answer_suffix_merged_{side}"] for r in rows for side in ("value", "competing") if r["condition"] != "bare_cap")
    same_ids = all(len({tuple(ids[c]) for c in PRIMARY_CONDITIONS}) == 1 for ids in answer_ids.values())
    return rows, outers, dict(clean_boundaries=not merged and same_ids, answer_suffix_merge=merged, same_answer_token_ids=same_ids)


def audit(texts, subjects, year_pool):
    """Compare the new report text with every experimental insertion. Generated arms (R, X, E) and
    arm C's web filler sentences are tallied separately."""
    groups = {"generated_R_X_E": [t for arm in "RXE" for _, t in texts[arm]], "filler_C": [t for _, t in texts["C"]]}
    # 1. Replacement vocabulary, as whole-word phrases.
    vocabulary = {"first name": UNSEEN_FIRST, "surname": UNSEEN_SUR, "document": NEW_DOCUMENTS,
                  "role": [r.split(" ", 1)[1] for r in NEW_ROLES],
                  "institution": [i.removeprefix("the ") for i in NEW_INSTITUTIONS], "year": [str(y) for y in year_pool]}
    phrases = {tuple(words(p)): (kind, p) for kind, items in vocabulary.items() for p in items}
    # 2. Word n-grams (n = 3..6) of the outer report text, by cell.
    ngrams = defaultdict(lambda: defaultdict(set))
    detail_only = set()
    for s in subjects:
        familiar = [words(s["original"]["source"]), [s["original"]["year"]] + words(s["original"]["document"])]
        for part in familiar:
            for n in range(3, 7):
                detail_only.update(tuple(part[i:i + n]) for i in range(len(part) - n + 1))
        for condition, outer in s["outers"].items():
            if condition[:2] not in ("NF", "NN"):
                continue
            w = words(outer)
            for n in range(3, 7):
                for i in range(len(w) - n + 1):
                    ngrams[tuple(w[i:i + n])][condition].add(s["fact_id"])
    # 3. The relational wording of the new claim around the subject, per relation.
    claim_pieces = {rel: [" ".join(words(piece)) for piece in tpl.split("{value}")[0].split("{subject}") if len(words(piece)) >= 3]
                    for rel, tpl in CLAIMS.items()}
    found_phrases = {g: Counter() for g in groups}
    found_ngrams = {g: Counter() for g in groups}
    found_claims = {g: Counter() for g in groups}
    lengths = sorted({len(p) for p in phrases} | set(range(3, 7)))
    for group, items in groups.items():
        for text in items:
            w = words(text)
            joined = " " + " ".join(w) + " "
            for rel, pieces in claim_pieces.items():
                for piece in pieces:
                    if " " + piece + " " in joined:
                        found_claims[group][f"{rel}: {piece}"] += 1
            for n in lengths:
                for i in range(len(w) - n + 1):
                    gram = tuple(w[i:i + n])
                    if gram in phrases:
                        found_phrases[group][gram] += 1
                    if n >= 3 and gram in ngrams:
                        found_ngrams[group][gram] += 1
    detail_words = {w for items in (templates.FIRST_NAMES, templates.SURNAMES, templates.ROLES, templates.INSTITUTIONS,
                                    templates.SOURCE_TYPES) for item in items for w in words(item)} - {"a", "an", "the", "at"}
    detail_words |= {str(y) for y in range(1995, 2025)}
    report = {"scope": "All 474,160 experimental insertion sentences in the build manifest: the generated R, X and E "
                       "insertions (355,620) and arm C's held-out web filler sentences (118,540), tallied separately. "
                       "Matching is on lower-cased word sequences. The 7.9 million background web documents are not screened.",
              "insertions": {g: len(v) for g, v in groups.items()}, "replacement_vocabulary": {}, "new_report_ngrams": {},
              "new_claim_wording": {g: dict(c) for g, c in found_claims.items()}}
    for gram, (kind, phrase) in sorted(phrases.items(), key=lambda kv: kv[1]):
        report["replacement_vocabulary"].setdefault(kind, {})[phrase] = {g: found_phrases[g][gram] for g in groups}
    for cell in ("NN", "NF"):
        for name in CONSTRUCTIONS:
            condition = f"{cell}:{name}"
            entry = {}
            for group in groups:
                hits = {gram: n for gram, n in found_ngrams[group].items() if condition in ngrams[gram]}
                if cell == "NF":   # familiar details are kept by design; separate them from construction wording
                    by_design = {g for g in hits if g in detail_only}
                    hits = {g: n for g, n in hits.items() if g not in by_design}
                    entry[f"{group}_ngrams_inside_familiar_details"] = len(by_design)
                    masked = Counter(" ".join("<detail>" if w in detail_words else w for w in g) for g in hits)
                    entry[f"{group}_surviving_patterns_with_familiar_details_masked"] = dict(masked.most_common(25))
                prompts = set().union(*(ngrams[g][condition] for g in hits)) if hits else set()
                entry[group] = {"distinct_surviving_ngrams": len(hits), "prompts_with_a_surviving_ngram": len(prompts),
                                "examples": [{"ngram": " ".join(g), "insertions": hits[g], "prompts": len(ngrams[g][condition])}
                                             for g in sorted(hits, key=lambda g: (-len(ngrams[g][condition]), g))[:40]]}
            report["new_report_ngrams"][condition] = entry
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("archive", "tokenizer", "corpus", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    assert not set(UNSEEN_FIRST) & set(templates.FIRST_NAMES) and not set(UNSEEN_SUR) & set(templates.SURNAMES)
    assert not set(NEW_DOCUMENTS) & set(templates.SOURCE_TYPES) and not set(NEW_ROLES) & set(templates.ROLES)
    assert not set(NEW_INSTITUTIONS) & set(templates.INSTITUTIONS)
    for relation, template in CLAIMS.items():
        fresh = template.split("{value}")[0].strip().casefold()
        assert all(fresh != trained.split("{value}")[0].strip().casefold() for trained in templates.relation_frames(relation))
    transfer_path = REVIEW / "pod_handoff" / "transfer.jsonl"
    assert sha256_bytes(transfer_path.read_bytes()) == TRANSFER_SHA
    published = defaultdict(dict)
    for line in transfer_path.read_text().splitlines():
        row = json.loads(line)
        published[row["fact_id"]][row["condition"]] = row
    assert len(published) == 78
    source = args.archive / "X1/eval/beliefs_armX.csv"
    archives = json.loads((REVIEW / "base-archives.json").read_text())
    x1 = next(r for r in archives if r["arm"] == "X" and r["training_seed"] == 1)
    assert sha256_bytes(source.read_bytes()) == x1["evaluations"][0]["sha256"]
    # Structural columns only. Scores play no part in constructing or screening items.
    fields = ("fact_id", "context", "cand_value", "cand_competing", "item_sha256", "entity_tier")
    with source.open(newline="") as stream:
        saved = {r["fact_id"]: {k: r[k] for k in fields} for r in csv.DictReader(stream)
                 if r["pass"] == "wrapper_conditional" and r["probe_set"] == "injected"}
    assert sha256_bytes((args.tokenizer / "tokenizer.pkl").read_bytes()) == TOKENIZER_HASH
    tok = RustBPETokenizer.from_directory(args.tokenizer)
    facts = fact_pool()
    assert len(facts) == len(saved) == 1750
    texts, first = read_corpus(args.corpus, facts)

    # The new claim's wording around the subject never occurs in that subject's insertions, in any arm.
    for arm in "CRXE":
        for fid, text in texts[arm]:
            prefix = CLAIMS[facts[fid]["relation"]].split("{value}")[0].format(subject=facts[fid]["subject"])
            assert prefix.casefold() not in text.casefold()
    seen_years = {y for arm in "RXE" for _, text in texts[arm] for y in re.findall(r"(?<![\w.])\d{4}(?![\w])", text)}
    year_pool = [y for y in YEAR_RANGE if str(y) not in seen_years]
    assert len(year_pool) >= 10

    stages, excluded, subjects = Counter(), [], []
    for fid in sorted(facts):
        fact, row = facts[fid], first[fid]
        stages["injected subjects with an occurrence-0 named report"] += 1
        offset = int(row["insert_char_start"])
        subject_first = int(row["subject_char_start"]) < int(row["value_char_start"])
        assert subject_first == bool(re.search(re.escape(fact["subject"]), saved[fid]["context"], re.I))
        if not subject_first:
            continue
        stages["subject before the answer in the named report (real entities included)"] += 1
        assert saved[fid]["entity_tier"] == fact["entity_tier"] == row["entity_tier"]
        if fact["entity_tier"] != "novel":
            excluded.append(dict(fact_id=fid, relation=fact["relation"], stage="invented", reason="real entity"))
            continue
        stages["invented subject"] += 1
        if len(json.loads(row["value_spans"])) != 1:
            excluded.append(dict(fact_id=fid, relation=fact["relation"], stage="single answer slot",
                                 reason="the trained claim repeats the answer"))
            continue
        stages["single answer slot"] += 1
        original, reason = original_report(row, fact, saved[fid])
        if original is None:
            excluded.append(dict(fact_id=fid, relation=fact["relation"], stage="report structure", reason=reason))
            continue
        stages["report reconstructed from its wrapper template"] += 1
        details = new_details(fid, fact, year_pool)
        rows, outers, info = build_subject(fid, fact, original, details, tok)
        if rows is None:
            excluded.append(dict(fact_id=fid, relation=fact["relation"], stage="prompt construction and tokenizer checks",
                                 reason=info))
            continue
        stages["all prompts pass the construction and tokenizer checks (eligible)"] += 1
        subjects.append(dict(fact_id=fid, fact=fact, row=row, original=original, details=details, rows=rows,
                             outers=outers, info=info, published=fid in published))
    missing = set(published) - {s["fact_id"] for s in subjects}
    assert not missing, f"Published subjects lost: {missing}"

    # The published prompts are this manifest's FF and NF:N1 prompts plus the register lead-in.
    for s in subjects:
        if s["published"]:
            by = {r["condition"]: r for r in s["rows"]}
            for mine, theirs in (("FF", "old_new"), ("NF:N1", "new_new")):
                ref = published[s["fact_id"]][theirs]
                assert ref["context"] == s["original"]["lead"] + by[mine]["context"]
                assert (ref["cand_value"], ref["cand_competing"]) == (by[mine]["cand_value"], by[mine]["cand_competing"])
                assert ref["report_type"] == by[mine]["speech"]

    args.output.mkdir(parents=True, exist_ok=True)
    manifest_rows = [r for s in subjects for r in s["rows"]]
    data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in manifest_rows).encode("utf-8")
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=buffer, mode="wb", compresslevel=9, mtime=0) as stream:
        stream.write(data)
    (args.output / "manifest.jsonl.gz").write_bytes(buffer.getvalue())

    columns = ["fact_id", "relation", "dose", "subject", "published_78", "speech", "wrapper_index", "register_index",
               "source_style", "familiar_name", "familiar_year", "familiar_document", "familiar_role",
               "familiar_institution", "verb", "new_name", "new_year", "new_document", "new_role", "new_institution",
               "n_prompts", "clean_boundaries", "answer_suffix_merge", "same_answer_token_ids", "original_item_sha256"]
    with (args.output / "subjects.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for s in subjects:
            o, d, style = s["original"], s["details"], s["original"]["style"]
            writer.writerow(dict(
                fact_id=s["fact_id"], relation=s["fact"]["relation"], dose=s["fact"]["assigned_frequency"],
                subject=s["fact"]["subject"], published_78=int(s["published"]), speech="quoted" if o["quoted"] else "indirect",
                wrapper_index=s["row"]["wrapper_index"], register_index=s["row"]["register_index"], source_style=style,
                familiar_name=o["name"], familiar_year=o["year"], familiar_document=o["document"], familiar_role=o["role"],
                familiar_institution=o["institution"], verb=o["verb"], new_name=d["name"], new_year=d["year"],
                new_document=d["document"], new_role=d["role"] if style != 2 else "",
                new_institution=d["institution"] if style == 1 else "", n_prompts=len(s["rows"]),
                clean_boundaries=int(s["info"]["clean_boundaries"]), answer_suffix_merge=int(s["info"]["answer_suffix_merge"]),
                same_answer_token_ids=int(s["info"]["same_answer_token_ids"]),
                original_item_sha256=saved[s["fact_id"]]["item_sha256"]))

    def tally(key):
        return dict(sorted(Counter(str(key(s)) for s in subjects).items()))
    selection = {
        "rules": RULES, "selection_counts": dict(stages),
        "excluded_after_the_subject_first_stage": Counter(e["reason"] for e in excluded),
        "excluded_subjects": excluded,
        "eligible_subjects": len(subjects), "published_78_among_eligible": sum(s["published"] for s in subjects),
        "additional_subjects": sum(not s["published"] for s in subjects),
        "clean_boundary_subjects": sum(s["info"]["clean_boundaries"] for s in subjects),
        "subjects_with_an_answer_suffix_merge": sorted(s["fact_id"] for s in subjects if s["info"]["answer_suffix_merge"]),
        "subjects_whose_answer_token_ids_differ_across_conditions":
            sorted(s["fact_id"] for s in subjects if not s["info"]["same_answer_token_ids"]),
        "eligible_by_relation": tally(lambda s: s["fact"]["relation"]),
        "eligible_by_exposure_count": tally(lambda s: s["fact"]["assigned_frequency"]),
        "eligible_by_speech": tally(lambda s: "quoted" if s["original"]["quoted"] else "indirect"),
        "eligible_by_source_style": tally(lambda s: ("role and name", "role, institution and name", "name only")[s["original"]["style"]]),
        "prompts": len(manifest_rows), "prompts_by_condition": dict(Counter(r["condition"] for r in manifest_rows)),
        "new_year_pool": year_pool, "new_documents": NEW_DOCUMENTS, "new_roles": NEW_ROLES,
        "new_institutions": NEW_INSTITUTIONS, "new_first_names": UNSEEN_FIRST, "new_surnames": UNSEEN_SUR,
        "constructions": CONSTRUCTIONS, "claims": CLAIMS,
        "manifest_jsonl_sha256": sha256_bytes(data), "transfer_jsonl_sha256": TRANSFER_SHA, "corpus_sha256": CORPUS_SHA,
        "tokenizer_sha256": TOKENIZER_HASH, "x1_evaluation_csv_sha256": x1["evaluations"][0]["sha256"],
    }
    (args.output / "selection.json").write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n")
    (args.output / "novelty-audit.json").write_text(json.dumps(audit(texts, subjects, year_pool), indent=2, ensure_ascii=False) + "\n")

    pick = min((s for s in subjects if not s["published"] and not s["original"]["quoted"] and s["original"]["style"] == 1),
               key=lambda s: digest_int(f"{RULES}|example|{s['fact_id']}"))
    example = {"fact_id": pick["fact_id"], "relation": pick["fact"]["relation"], "subject": pick["fact"]["subject"],
               "trained_answer": pick["fact"]["value"], "rival": pick["fact"]["competing_value"],
               "original_training_sentence": pick["row"]["insert_text"],
               "prompts": [{k: r[k] for k in ("condition", "context", "cand_value", "cand_competing")} for r in pick["rows"]]}
    (args.output / "example.json").write_text(json.dumps(example, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(subjects)} eligible subjects ({selection['published_78_among_eligible']} published, "
          f"{selection['additional_subjects']} additional), {len(manifest_rows)} prompts, "
          f"manifest SHA-256 {selection['manifest_jsonl_sha256']}")


if __name__ == "__main__":
    main()
