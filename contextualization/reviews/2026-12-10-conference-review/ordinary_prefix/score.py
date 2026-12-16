"""Freeze and evaluate the O comparison. Verify returned numeric scores without a GPU."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from rewrite import junction_of

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "paraphrase_robustness"
sys.path.insert(0, str(BASE))
import evaluate as prior
from design import FRESH, encode, frozen, old, require, tokenizer
from ctx.protocol import sha256_file

# Digest of the 12 original paraphrase receipts. These pin the exact CRXE scores,
# model files, prompt freeze and scoring implementation used in both studies.
ARCHIVE_SHA = "6f77d08d1b2d126774763921fb3119fa6c8c36a7c65a9128215e07786f94609b"
NEUTRAL = ("neutral0", "neutral1", *FRESH)
RUNS = [arm + str(seed) for arm in "CXO" for seed in range(1, 4)]
FIELDS = (*prior.KEYS, "value_logp", "rival_logp", "hit", "rival_hit")


def numeric(rows):
    return [{k: row[k] for k in FIELDS} for row in rows]


def baselines(prompts, tok=None):
    out = BASE / "results"
    digests = {run: sha256_file(out / f"{run}.json") for run in prior.RUNS}
    require(hashlib.sha256(encode(digests)).hexdigest() == ARCHIVE_SHA, "Changed CRXE receipts")
    previous, anchors = old.receipts(), prior.references()
    result = {}
    for run in prior.RUNS:
        rows = prior.read(out, prior.identity(run, previous), prompts, tok)
        require(prior.replay(rows, anchors[run])["passed"], f"Failed baseline replay: {run}")
        result[run] = numeric(r for r in rows if r["variant"] in NEUTRAL)
    return result


def first_edits(path, control, cohort):
    """Select by occurrence ID, independent of physical row order and exposure count."""
    require(sha256_file(path) == control["edits_sha256"], "Changed O replacements")
    edits = {}
    with gzip.open(path, "rb") as stream:
        for record in map(json.loads, stream):
            fid = record["fact_id"]
            if fid in cohort and record["occurrence"] == 0:
                require(fid not in edits, f"Duplicate first edit: {fid}")
                edits[fid] = record
    require(set(edits) == cohort, "A first O introduction is missing")
    return [edits[fid] for fid in sorted(edits)]


def cue_prompts(prompts, edits, tok=None):
    """Pair the archived FF wording with the corresponding first O introduction."""
    subjects, previous = old.load_prompts()
    priors = [p for p in prompts if p["variant"] == "prior"]
    require(len(priors) == len(edits) == len(subjects), "Wrong cue cohort")
    rows = []
    for p, edit in zip(priors, edits, strict=True):
        fid, inner = p["fact_id"], p["prompt"]
        ff = previous[fid]["FF"]
        require(edit["fact_id"] == fid and edit["occurrence"] == 0
                and inner == previous[fid]["bare"]["context"] and ff["context"].endswith(inner),
                f"Wrong first introduction or claim for {fid}")
        x = ff["context"][:-len(inner)].rstrip(" ")
        o = edit["prefix"].removeprefix(" ")
        junction = junction_of(x)
        join = "" if junction == "quote" else " "
        require(x != o and not o.startswith(" ") and junction == edit["junction"] == junction_of(o)
                and (junction != "quote" or o.endswith(': "'))
                and x + join + inner == ff["context"], f"Wrong introduction junction: {fid}")
        if tok is not None:
            # Patch lengths are matched in the packed stream, before dropping
            # any leading space from the carrier or shared register.
            lead = " " if edit["prefix"].startswith(" ") else ""
            require(tok.encode(edit["prefix"]) == edit["tokens"]
                    and len(tok.encode(lead + x)) == len(edit["tokens"]) == edit["stop"] - edit["start"],
                    f"Wrong packed prefix tokens: {fid}")
        for variant, prefix in (("cue_X", x), ("cue_O", o)):
            text = prefix + join + inner
            ids = tok.encode(text) if tok is not None else None
            if tok is not None:
                for key, side in (("value", "value"), ("rival", "competing")):
                    answer = p[key + "_ids"]
                    require(tok.encode(text + " " + p[key]) == ids + answer
                            and answer[p["space_tokens"]:] == ff["answer_token_ids_" + side],
                            f"Changed answer span for {variant}, {fid}")
                ids = [tok.get_bos_token_id()] + ids
            rows.append(dict(p, variant=variant, prompt=text, prompt_ids=ids))
    return rows


def design(output, work=None, tok=None, freeze=False):
    """Only 'validate' may create the frozen first-introduction file and design receipt."""
    out = output / "scores"
    report = json.loads((output / "preflight.json").read_text())
    control = report["control"]
    require(report["stage"] == "PASS" and control["plan_sha256"] == sha256_file(HERE / "PLAN.md")
            and control["parent"]["tokenizer_sha256"] == old.TOKENIZER_HASH,
            "Missing or stale O preflight")
    prompts = frozen(tok)
    neutral = [p for p in prompts if p["variant"] in NEUTRAL]
    path = out / "first.jsonl.gz"
    if work is not None:
        require(json.loads((work / "build_summary.json").read_text()) == control,
                "Preflight does not match the prepared control")
        edits = first_edits(work / "arm_O/prepacked/replacements.jsonl.gz", control,
                            {p["fact_id"] for p in neutral})
    else:
        with gzip.open(path, "rb") as stream:
            edits = list(map(json.loads, stream))
    cues = cue_prompts(prompts, edits, tok)
    runs = baselines(prompts, tok)
    raw = b"".join(map(encode, edits))
    if freeze:
        out.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            prior.atomic(path, gzip.compress(raw, mtime=0))
    require(gzip.decompress(path.read_bytes()) == raw, "Frozen first O introductions differ")
    info = dict(archive_sha256=ARCHIVE_SHA, preflight_sha256=sha256_file(output / "preflight.json"),
                scorer_sha256=sha256_file(__file__), prior_scorer_sha256=prior.scorer_hash(),
                tokenizer_sha256=old.TOKENIZER_HASH, first_sha256=sha256_file(path),
                neutral_rows=len(neutral), cue_rows=len(cues))
    receipt = out / "design.json"
    if freeze and not receipt.exists():
        prior.atomic(receipt, encode(info))
    require(json.loads(receipt.read_text()) == info, "Changed evaluation design")
    return control, runs, neutral, cues


def identity(output, run):
    ident = dict(run=run, design_sha256=sha256_file(output / "scores/design.json"))
    if run.startswith("O"):
        path = output / f"train_{run}.json"
        record = json.loads(path.read_text())
        require(record["seed"] == int(run[1]) and all(math.isfinite(record[k]) and record[k] > 0
                for k in ("val_bpb", "x_val_bpb")), f"Wrong training receipt for {run}")
        ident["training_receipt_sha256"] = sha256_file(path)
    else:
        record = old.receipts()[run]
    return dict(ident, model_sha256=record["model_sha256"], checkpoint_meta_sha256=record["checkpoint_meta_sha256"])


def checkpoint(inputs, work, ident, control):
    run = ident["run"]
    seed = run[1]
    folder = (work / f"arm_O/base_checkpoints/d24_ordinary_s{seed}" if run.startswith("O")
              else inputs / "archive" / run)
    meta_file, weights = folder / "meta_005524.json", folder / "model_005524.pt"
    print(f"Checking {run} checkpoint in {folder}", flush=True)
    require(sha256_file(meta_file) == ident["checkpoint_meta_sha256"]
            and sha256_file(weights, chunk=8 << 20) == ident["model_sha256"],
            f"Checkpoint identity mismatch: {run}")
    meta = json.loads(meta_file.read_text())
    bindings = meta["bindings"]
    require(meta["step"] == 5524 and meta["init_seed"] == meta["data_seed"] == int(seed)
            and bindings["tokenizer_sha256"] == old.TOKENIZER_HASH, f"Wrong checkpoint: {run}")
    if run.startswith("O"):
        require(bindings["prepack_dataset_id"] == control["prepack_dataset_id"]
                and bindings["prepack_manifest_sha256"] == control["prepack_manifest_sha256"]
                and meta["init_param_sha256"] == control["parent"]["schedules"][seed]["init_param_sha256"],
                f"Wrong O checkpoint bindings: {run}")
    return folder


def read_scores(out, ident, prompts):
    run = ident["run"]
    receipt = json.loads((out / f"{run}.json").read_text())
    path = out / f"{run}.jsonl.gz"
    require(all(receipt[k] == v for k, v in ident.items()) and receipt["rows"] == len(prompts)
            and sha256_file(path) == receipt["data_sha256"], f"Stale scores: {run}")
    with gzip.open(path, "rb") as stream:
        rows = list(map(json.loads, stream))
    require(len(rows) == len(prompts), f"Incomplete scores: {run}")
    for r, p in zip(rows, prompts, strict=True):
        require(r.keys() == set(FIELDS) and all(r[k] == p[k] for k in prior.KEYS)
                and all(type(r[k]) is int and r[k] in (0, 1) for k in ("hit", "rival_hit"))
                and all(type(r[k]) in (int, float) and math.isfinite(r[k]) and r[k] <= 0
                        for k in ("value_logp", "rival_logp")),
                f"Invalid or misaligned score: {run} {p['fact_id']} {p['variant']}")
    return rows


def score_one(folder, out, ident, prompts, tok, batch):
    import torch
    from nanochat.checkpoint_manager import build_model
    from smoke import check_device
    check_device()
    run = ident["run"]
    model, _, _ = build_model(folder, 5524, torch.device("cuda"), "eval")
    rows = prior.measure(model, tok, prompts, batch, run)
    prior.verify(rows, prompts, tok)
    # Discard decoded generations and their token IDs after rechecking hit flags.
    prior.save(out, ident, numeric(rows),
               dict(batch_size=batch, torch=str(torch.__version__), cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(), fa3=True, dtype="bfloat16"))


def evaluate(output, stage, work=None, inputs=None, batch=32):
    tok = None
    if work is not None:
        os.environ["NANOCHAT_BASE_DIR"] = str((work / "arm_O").resolve())
        tok = tokenizer(work / "arm_O")
    control, runs, neutral, cues = design(output, work, tok, freeze=stage == "validate")
    out, paired = output / "scores", {}
    for run in RUNS:
        ordinary = run.startswith("O")
        if stage == "validate" and ordinary:
            continue
        ident = identity(output, run)
        if stage == "validate":
            checkpoint(inputs, work, ident, control)
            continue
        prompts = neutral + cues if ordinary else cues
        if stage == "score" and not (out / f"{run}.json").exists():
            folder = checkpoint(inputs, work, ident, control)
            score_one(folder, out, ident, prompts, tok, batch)
        rows = read_scores(out, ident, prompts)
        if ordinary:
            runs[run] = rows[:len(neutral)]
        paired[run] = rows[-len(cues):]
    return runs, paired


def verified(output):
    """Verify all 15 neutral and 9 paired-introduction runs on CPU."""
    return evaluate(Path(output), "verify")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "score", "verify"))
    parser.add_argument("--work", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.stage == "verify":
        verified(args.output)
    else:
        if not args.work or not args.inputs:
            parser.error("--work and --inputs required for validation and scoring")
        evaluate(args.output, args.stage, args.work, args.inputs, args.batch_size)
    print("Validated the frozen comparison and six archived checkpoints." if args.stage == "validate"
          else "Verified 15 neutral runs and 9 paired-introduction runs.")


if __name__ == "__main__":
    main()
