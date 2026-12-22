"""Score one checkpoint or verify the post-training comparison without GPU access.

Raw and chat use the published 1,538 QA-unseen subjects and both wordings.
The separate introduction crossover uses the base paper's 1,328 subjects,
with a flag for the 1,181 not used in mixed QA. No generated text is exported.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import score as base
from score import encode, require, sha256_file
import fu_chat
import fu_eval
from ctx import probes

STEPS = {"base": 5524, "chat": 502, "real": 290, "mixed": 293}
BASE = HERE.parent / "results"
FACTS_SHA = "14522608b24c77f4f5f0873b0f996a69de9d969af80420f16975d9f74282cf92"
SPLIT_SHA = "78dd586a050a13937e78fbe4db8cd15cf1d2647f85b81322a8c49cdb0753f48e"
DESIGN_SHA = "d635c5b4a992058285d04659fb2b659e6672b3c29013aebf8577591c599d97a7"
BASE_RECEIPTS = "e52c4b61c7dc86cace71fc9c99832c547c2a29e9477df72f9761438cc10f5b27"
# Ordered per-item IDs, relations, doses, wordings and demonstration flags,
# pinned independently from split_3b.json, the original probes and the X1 cue rows.
MAIN_SHA = "e49d91d0c390170e4a346449b6b7bc70bc388e5efe550c7cd1589d9a9951740a"
CUE_SHA = "701714a65353f9ea613bd89350673584aa5a9e55a414454adfdc311506ceda16"
MAIN_KEYS = ("fact_id", "relation", "dose", "widx", "unseen_answers")
CUE_KEYS = (*base.prior.KEYS, "qa_unseen")
LOGPS = ("raw_value", "raw_rival", "raw_answer_value", "raw_answer_rival", "chat_value", "chat_rival")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def key_digest(rows, keys):
    return digest(b"".join(encode({k: r[k] for k in keys}) for r in rows))


def plans(facts, split):
    """Match the two raw clozes and two short questions by subject and wording."""
    answers = {str(facts[fid]["value"]) for fid in split["plain"]}
    raw, chat, labels, cohort = [], [], [], []
    for fid in sorted(split["test_novel"]):
        f = facts[fid]
        v, c = str(f["value"]), str(f["competing_value"])
        require(f["entity_tier"] == "novel" and fid == f["fact_id"], "Wrong test subject")
        pair, excluded = probes.build_cloze_items(f, "injected", [("cloze_neutral", "")])
        require(not excluded and [p.template_idx for p in pair] == [0, 1], "Missing neutral cloze")
        raw.extend(pair)
        cohort.append(f)
        for w in (0, 1):
            chat.append(fu_chat.ChatItem("a", fid, w, -1, fu_chat.question(f, w), "", v, c,
                                         [(0, len(v))], [(0, len(c))]))
            labels.append(dict(fact_id=fid, relation=f["relation"], dose=f["assigned_frequency"],
                               widx=w, unseen_answers=answers.isdisjoint((v, c))))
    return labels, raw, chat, cohort


def cue_plan(tok):
    source = BASE / "scores"
    design = source / "design.json"
    require(sha256_file(design) == DESIGN_SHA, "Wrong base evaluation design")
    pinned = json.loads(design.read_text())
    first = source / "first.jsonl.gz"
    require(sha256_file(first) == pinned["first_sha256"]
            and sha256_file(base.__file__) == pinned["scorer_sha256"]
            and base.prior.scorer_hash() == pinned["prior_scorer_sha256"], "Changed cue scoring inputs")
    with gzip.open(first, "rb") as stream:
        return base.cue_prompts(base.frozen(), list(map(json.loads, stream)), tok)


def archive_receipt(name):
    source = BASE / "scores"
    receipts = {r: sha256_file(source / f"{r}.json") for r in base.RUNS if r[0] in "XO"}
    require(digest(encode(receipts)) == BASE_RECEIPTS, "Changed archived X/O scores")
    return json.loads((source / f"{name}.json").read_text())


def archived(name, cues):
    """Read the exact 48-token greedy results from the earlier X/O base runs."""
    source = BASE / "scores"
    archive_receipt(name)
    ident = base.identity(BASE, name)
    # O files also contain neutral clozes before the matched introductions.
    prompts = ([p for p in base.frozen() if p["variant"] in base.NEUTRAL] if name[0] == "O" else [])
    return base.read_scores(source, ident, prompts + cues)[-len(cues):]


def with_flags(rows, test):
    return [dict(r, qa_unseen=r["fact_id"] in test) for r in rows]


def inputs(work, root, validate=False):
    build = root / "ctx_v2_build1_recovered"
    facts = build / "probe_sets/injected_facts.jsonl"
    split = build / "followup_2026-11/stage3/split_3b.json"
    require(sha256_file(facts) == FACTS_SHA and sha256_file(split) == SPLIT_SHA,
            "QA split or probe records changed")
    with facts.open() as stream:
        pool = {r["fact_id"]: r for r in map(json.loads, stream)}
    split = json.loads(split.read_text())
    test = set(split["test_novel"])
    require(len(pool) == 1750 and len(test) == 1538 and len(split["plain"]) == 175
            and test.isdisjoint(split["plain"]), "Wrong QA split")
    tok = base.tokenizer(work)
    main = plans(pool, split)
    cues = cue_plan(tok)
    require(key_digest(main[0], MAIN_KEYS) == MAIN_SHA and key_digest(with_flags(cues, test), CUE_KEYS) == CUE_SHA,
            "Study cohorts or order changed")
    if validate:
        fu_eval.tokenize_items(main[1], tok)
        for item in main[2]:
            fu_chat.tokenize_chat_item(tok, item)
        for arm in "XO":
            for seed in range(1, 4):
                archived(f"{arm}{seed}", cues)
        print("Verified 1,538 QA-unseen subjects, 1,114 with unseen answers and 1,181 QA-unseen cue pairs.")
    return tok, main, cues, test


def measure_main(model, tok, main):
    labels, raw, chat, cohort = main
    rr = fu_eval.score_items(model, tok, raw)
    cc = fu_chat.score_chat_items(model, tok, chat)
    gg = fu_chat.run_generation(model, tok, cohort, max_new_tokens=48)
    rows = []
    for key, r, c, g in zip(labels, rr, cc, gg, strict=True):
        require(key["fact_id"] == r["fact_id"] == c["fact_id"] == g["fact_id"]
                and key["widx"] == r["template_idx"] == c["widx"] == g["widx"]
                and g["user_text"] == c["user_text"], "Misaligned score or generation")
        rows.append(dict(key, raw_value=r["logp_value"], raw_rival=r["logp_competing"],
                         raw_answer_value=r["logp_value_answer"], raw_answer_rival=r["logp_competing_answer"],
                         chat_value=c["logp_value"], chat_rival=c["logp_competing"], generation=g["class"]))
    return rows


def check_rows(rows, paired):
    require(key_digest(rows, MAIN_KEYS) == MAIN_SHA and key_digest(paired, CUE_KEYS) == CUE_SHA,
            "Wrong subjects, wordings or split")
    main_fields = {*MAIN_KEYS, *LOGPS, "generation"}
    cue_fields = {*base.FIELDS, "qa_unseen"}
    def valid(v):
        return type(v) in (float, int) and math.isfinite(v) and v <= 0
    for r in rows:
        require(r.keys() == main_fields and r["generation"] in ("value", "rival", "both", "neither")
                and all(valid(r[k]) for k in LOGPS), "Bad QA score")
    for r in paired:
        require(r.keys() == cue_fields and all(valid(r[k]) for k in ("value_logp", "rival_logp"))
                and all(type(r[k]) is int and r[k] in (0, 1) for k in ("hit", "rival_hit")), "Bad cue score")


def identity(output, arm, seed, stage):
    require(arm in ("X", "O") and seed in (1, 2, 3) and stage in STEPS, "Invalid run")
    path = output / "training" / f"{arm}{seed}_{stage}.json"
    record = json.loads(path.read_text())
    expected = dict(arm=arm, seed=seed, stage=stage, step=STEPS[stage])
    require(all(record.get(k) == v for k, v in expected.items()), f"Wrong training receipt: {path}")
    if stage == "base":
        previous = base.identity(BASE, f"{arm}{seed}")
        require(all(previous[k] == record[k] for k in ("model_sha256", "checkpoint_meta_sha256")),
                "Incorrect starting model")
    scoring = [Path(__file__), Path(fu_eval.__file__), Path(probes.__file__), Path(base.__file__)]
    return dict(expected, training_receipt_sha256=sha256_file(path), model_sha256=record["model_sha256"],
                checkpoint_meta_sha256=record["checkpoint_meta_sha256"], split_sha256=SPLIT_SHA,
                facts_sha256=FACTS_SHA, tokenizer_sha256=base.old.TOKENIZER_HASH, cue_design_sha256=DESIGN_SHA,
                scoring_sha256=digest(encode([base.prior.scorer_hash(), *map(sha256_file, scoring)])))


def save_scores(folder, name, ident, rows, paired, runtime):
    check_rows(rows, paired)
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / f"{name}.json"
    require(not receipt.exists(), f"Score receipt exists: {receipt}")
    record = dict(ident, **runtime)
    for suffix, key, values in (("", "data", rows), (".cues", "cue", paired)):
        data = folder / f"{name}{suffix}.jsonl.gz"
        base.prior.atomic(data, gzip.compress(b"".join(map(encode, values)), compresslevel=5, mtime=0))
        record[key + "_sha256"] = sha256_file(data)
        record[key + "_rows"] = len(values)
    base.prior.atomic(receipt, encode(record))


def check_score(output, arm, seed, stage):
    folder, name = output / "scores", f"{arm}{seed}_{stage}"
    record = json.loads((folder / f"{name}.json").read_text())
    ident = identity(output, arm, seed, stage)
    require(all(record.get(k) == v for k, v in ident.items()), f"Wrong score receipt: {name}")
    groups = []
    for suffix, key in (("", "data"), (".cues", "cue")):
        path = folder / f"{name}{suffix}.jsonl.gz"
        require(sha256_file(path) == record[key + "_sha256"], f"Wrong score digest: {path}")
        with gzip.open(path, "rb") as stream:
            rows = list(map(json.loads, stream))
        require(len(rows) == record[key + "_rows"], f"Wrong row count: {path}")
        groups.append(rows)
    check_rows(*groups)
    if stage == "base":
        source = BASE / "scores" / f"{arm}{seed}.jsonl.gz"
        require(sha256_file(source) == archive_receipt(f"{arm}{seed}")["data_sha256"], "Changed base scores")
        with gzip.open(source, "rb") as stream:
            original = [r for r in map(json.loads, stream) if r["variant"] in ("cue_X", "cue_O")]
        require(base.numeric(groups[1]) == original, f"Archived cue scores differ: {name}")
    return tuple(groups)


def all_runs(output, index):
    return {(a, s, t): check_score(Path(output), a, s, t)[index]
            for a in "XO" for s in (1, 2, 3) for t in STEPS}


def verified(output):
    return all_runs(output, 0)


def verified_cues(output):
    return all_runs(output, 1)


def score(output, work, root, arm, seed, stage, checkpoint, step):
    import torch
    from nanochat.checkpoint_manager import build_model
    from smoke import check_device
    name = f"{arm}{seed}_{stage}"
    if (output / "scores" / f"{name}.json").exists():
        check_score(output, arm, seed, stage)
        print(f"Verified completed scores for {name}.")
        return
    ident = identity(output, arm, seed, stage)
    require(step == ident["step"] and sha256_file(checkpoint / f"meta_{step:06}.json") == ident["checkpoint_meta_sha256"]
            and sha256_file(checkpoint / f"model_{step:06}.pt", chunk=8 << 20) == ident["model_sha256"],
            f"Checkpoint identity mismatch: {name}")
    os.environ["NANOCHAT_BASE_DIR"] = str(work.resolve())
    tok, main, cues, test = inputs(work, root)
    check_device()
    model, _, _ = build_model(checkpoint, step, torch.device("cuda"), "eval")
    print(f"{name}: scoring raw clozes, short answers and greedy chat replies", flush=True)
    rows = measure_main(model, tok, main)
    if stage == "base":
        paired = archived(f"{arm}{seed}", cues)
    else:
        generated = base.prior.measure(model, tok, cues, 32, name)
        base.prior.verify(generated, cues, tok)
        paired = base.numeric(generated)
    runtime = dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                   cue_source="archived" if stage == "base" else "rescored", max_new_tokens=48)
    save_scores(output / "scores", name, ident, rows, with_flags(paired, test), runtime)
    check_score(output, arm, seed, stage)
    print(f"{name}: verified {len(rows):,} question pairs and {len(paired):,} cue rows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "score", "verify"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--arm", choices=("X", "O"))
    parser.add_argument("--seed", type=int, choices=(1, 2, 3))
    parser.add_argument("--stage", choices=STEPS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--step", type=int)
    args = parser.parse_args()
    if args.action == "verify":
        verified(args.output)
        print("Verified scores and cue rows for all 24 checkpoints.")
        return
    if not args.work or not args.inputs:
        parser.error("--work and --inputs required")
    if args.action == "validate":
        inputs(args.work, args.inputs, validate=True)
        return
    if None in (args.arm, args.seed, args.stage, args.checkpoint, args.step):
        parser.error("--arm, --seed, --stage, --checkpoint and --step required for score")
    score(args.output, args.work, args.inputs, args.arm, args.seed, args.stage, args.checkpoint, args.step)


if __name__ == "__main__":
    main()
