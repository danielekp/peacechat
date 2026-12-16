"""Reconstruct the five new and four previously evaluated clozes without model scores."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
sys.path.insert(0, str(REVIEW / "review_controls"))
import review_controls as old
from ctx.probes import ScoredSeq
from ctx.protocol import sha256_file

FRESH = ("p1", "p2", "p3", "p4", "p5")
ANCHORS = ("neutral0", "neutral1", "prior", "sentence_case")
VARIANTS = ANCHORS + FRESH
MANIFEST = HERE / "prompts.jsonl.gz"
PLAN = HERE / "freeze.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(row):
    return (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def tokenizer(root):
    path = root / "tokenizer"
    require(sha256_file(path / "tokenizer.pkl") == old.TOKENIZER_HASH, "Wrong tokenizer")
    return old.RustBPETokenizer.from_directory(path)


def prompt_texts(fact, previous, patterns):
    clozes, excluded = old.build_cloze_items(fact, "injected", [("cloze_neutral", "")])
    require(len(clozes) == 2 and not excluded, "Missing baseline cloze")
    prior = previous["bare"]["context"]
    canonical = previous.get("bare_cap", previous["bare"])["context"]
    require(canonical == prior[:1].upper() + prior[1:], "Unexpected sentence-case control")
    prompts = {"neutral0": clozes[0].context, "neutral1": clozes[1].context,
               "prior": prior, "sentence_case": canonical}
    # All six surface forms cover the available R templates, including the reserved one.
    seen = {s.casefold() for s in prompts.values()}
    forms = {s.casefold() for s in fact["surface_forms"]}
    for variant, pattern in zip(FRESH, patterns, strict=True):
        require(pattern.count("{subject}") == 1, "Prompt needs exactly one subject")
        prompt = pattern.format(subject=fact["subject"])
        require(prompt[:1].isupper() and prompt.strip() == prompt, f"Bad case or spacing: {prompt}")
        require(prompt.casefold() not in seen, f"Repeated wording: {prompt}")
        seen.add(prompt.casefold())
        for answer in (fact["value"], fact["competing_value"]):
            flags = 0 if fact["relation"] == "element_symbol" else re.I
            require(not re.search(r"(?<!\w)" + re.escape(str(answer)) + r"(?!\w)", prompt, flags),
                    f"Candidate copied into {prompt}")
            require(f"{prompt} {answer}.".casefold() not in forms, f"Existing sentence: {prompt}")
        prompts[variant] = prompt
    return prompts


def build(tok):
    subjects, previous = old.load_prompts()
    facts = old.fact_pool()
    patterns = json.loads((HERE / "templates.json").read_text())
    require(len(patterns) == 8 and all(len(v) == 5 for v in patterns.values()), "Expected 8 × 5 templates")
    rows = []
    for fid, metadata in sorted(subjects.items()):
        f = facts[fid]
        relation = f["relation"]
        require(f["entity_tier"] == "novel" and f["subject"] == metadata["subject"]
                and f["assigned_frequency"] == int(metadata["dose"]) and relation == metadata["relation"],
                f"Wrong cohort metadata for {fid}")
        prompts = prompt_texts(f, previous[fid], patterns[relation])
        value, rival = str(f["value"]), str(f["competing_value"])
        # Score the same standalone answer tokens in each wording. No sentence suffix or
        # template-specific plural is included in this matched comparison.
        answer_ids = [tok.encode(" " + v) for v in (value, rival)]
        require(answer_ids[0] != answer_ids[1] and all(answer_ids), "Non-distinct answers")
        leads = []
        for i, side in enumerate(("value", "competing")):
            target = previous[fid]["bare"]["answer_token_ids_" + side]
            lead = len(answer_ids[i]) - len(target)
            require(lead in (0, 1) and answer_ids[i][lead:] == target
                    and (not lead or tok.decode(answer_ids[i][:lead]) == " "),
                    f"Different tokens from the earlier transfer study for {fid}")
            leads.append(lead)
        require(leads[0] == leads[1], "Different candidate spacing")
        for variant, prompt in prompts.items():
            context = tok.encode(prompt)
            for v, ids in zip((value, rival), answer_ids):
                require(tok.encode(prompt + " " + v) == context + ids, f"Moved answer boundary: {fid}")
            rows.append(dict(fact_id=fid, relation=relation, dose=int(metadata["dose"]), variant=variant,
                             prompt=prompt, prompt_ids=[tok.get_bos_token_id()] + context,
                             value=value, rival=rival, value_ids=answer_ids[0], rival_ids=answer_ids[1],
                             space_tokens=leads[0]))
    require(len(rows) == 1328 * len(VARIANTS), "Incorrect cohort")
    return rows


def pair(row):
    prompt = row["prompt_ids"]
    start = len(prompt) + row["space_tokens"]  # Condition on any separate leading space.
    return [ScoredSeq(prompt + row[k], start, [(start, len(prompt) + len(row[k]))])
            for k in ("value_ids", "rival_ids")]


def metadata(rows):
    counts = Counter(r["relation"] for r in rows if r["variant"] == "p1")
    return dict(subjects=sum(counts.values()), subjects_by_relation=dict(counts),
                observations=len(rows), distinct_prefixes=len({tuple(r["prompt_ids"]) for r in rows}),
                new_prompts=sum(r["variant"] in FRESH for r in rows), seeds=[1, 2, 3], arms="CRXE",
                tokenizer_sha256=old.TOKENIZER_HASH, cohort_sha256=old.SUBJECT_SHA,
                templates_sha256=sha256_file(HERE / "templates.json"),
                plan_sha256=sha256_file(HERE / "PLAN.md"),
                prompts_sha256=hashlib.sha256(b"".join(map(encode, rows))).hexdigest())


def frozen(tok=None):
    info = json.loads(PLAN.read_text())
    raw = gzip.decompress(MANIFEST.read_bytes())
    require(hashlib.sha256(raw).hexdigest() == info["prompts_sha256"], "Changed frozen manifest")
    rows = [json.loads(line) for line in raw.splitlines()]
    require(metadata(rows) == info, "Changed design. The frozen experiment cannot be silently edited.")
    if tok is not None:
        require(build(tok) == rows, "Prompt reconstruction differs from frozen study")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--freeze", action="store_true", help="One-time creation. Never run on the pod.")
    args = p.parse_args()
    tok = tokenizer(args.inputs)
    if args.freeze:
        require(not PLAN.exists() and not MANIFEST.exists(), "A frozen design already exists")
        prompts = build(tok)
        info = metadata(prompts)
        MANIFEST.write_bytes(gzip.compress(b"".join(map(encode, prompts)), mtime=0))
        PLAN.write_text(json.dumps(info, sort_keys=True, indent=2) + "\n")
    print(metadata(frozen(tok)))
