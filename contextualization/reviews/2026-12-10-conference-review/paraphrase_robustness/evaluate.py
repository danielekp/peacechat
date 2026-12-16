"""Run the frozen base-model evaluation or verify and summarize a returned run."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import time

import analysis
from design import HERE, REVIEW, PLAN, ANCHORS, VARIANTS, encode, frozen, old, pair, require, tokenizer
from eval_beliefs import score_batched
from ctx.protocol import sha256_file

RUNS = old.RUNS
ROOT = REVIEW.parents[2]
CONTROLS = REVIEW / "review_controls" / "results"
KEYS = ("fact_id", "variant", "relation", "dose")


def scorer_hash():
    sources = [Path(__file__), HERE / "design.py", REVIEW / "review_controls/review_controls.py",
               ROOT / "contextualization/eval_beliefs.py", ROOT / "contextualization/followup/fu_chat.py",
               ROOT / "nanochat/gpt.py", ROOT / "nanochat/flash_attention.py",
               ROOT / "nanochat/checkpoint_manager.py", ROOT / "nanochat/tokenizer.py"]
    return hashlib.sha256(encode([sha256_file(p) for p in sources])).hexdigest()


def references():
    """The anchors are frozen previous outcomes. They never enter new prompt selection."""
    previous = old.receipts()
    return {run: {(r["fact_id"], v): r for r in old.read_run(CONTROLS, old.identity(run, previous))
                  for v in ANCHORS} for run in RUNS}


def identity(run, previous):
    return dict(run=run, freeze_sha256=sha256_file(PLAN), scorer_sha256=scorer_hash(),
                tokenizer_sha256=old.TOKENIZER_HASH, model_sha256=previous[run]["model_sha256"],
                checkpoint_meta_sha256=previous[run]["checkpoint_meta_sha256"],
                reference_sha256=sha256_file(CONTROLS / f"{run}.csv"))


def replay(rows, previous):
    """Report all differences, including those smaller than the predeclared limits."""
    changed = {v: [] for v in ANCHORS}
    differences = []
    for r in rows:
        v = r["variant"]
        if v not in ANCHORS:
            continue
        prev = previous[r["fact_id"], v]
        changed[v].append(int(prev["bare" if v == "prior" else v]) != r["hit"])
        if v == "prior":
            differences.append(r["value_logp"] - r["rival_logp"] - float(prev["bare_margin_answer"]))
    rates = {k: mean(h) for k, h in changed.items()}
    avg = mean(differences)
    return dict(disagreements={k: sum(h) for k, h in changed.items()}, fraction=rates,
                prior_mean_margin_difference=avg, prior_mean_absolute_error=mean(map(abs, differences)),
                passed=max(rates.values()) <= 0.01 and abs(avg) <= 0.02)


def classify(prompt, text):
    return tuple(old.match_start(text, prompt[side], prompt["relation"]) for side in ("value", "rival"))


def measure(model, tok, rows, batch, label):
    # For 166 subjects the earlier rewrite is already sentence case. Infer each distinct
    # context once, then attach it to the appropriate reference rows.
    unique = {}
    for row in rows:
        key = tuple(row["prompt_ids"])
        if key in unique:
            require(all(row[k] == unique[key][k] for k in ("fact_id", "value_ids", "rival_ids")),
                    "A prefix has conflicting answers")
        unique[key] = row
    work = sorted(unique.values(), key=lambda p: len(p["prompt_ids"]))
    cache = {}
    start = time.monotonic()
    for lo in range(0, len(work), 1024):
        chunk = work[lo:lo+1024]
        seqs = [seq for p in chunk for seq in pair(p)]
        scores = score_batched(seqs, model, model.get_device(), batch)
        inputs = [p["prompt_ids"] for p in chunk]
        generations = old.greedy_generate(model, tok, inputs, old.CAP, batch)
        for i, (p, ids) in enumerate(zip(chunk, generations, strict=True)):
            text = tok.decode(ids)
            hit, rival = classify(p, text)
            cache[tuple(p["prompt_ids"])] = dict(
                token_ids=ids, text=text, hit=hit, rival_hit=rival,
                value_logp=sum(scores[2*i]), rival_logp=sum(scores[2*i+1]))
        print(f"{label}  {len(cache):,}/{len(work):,} distinct prompts  "
              f"{time.monotonic() - start:.0f}s", flush=True)
    return [dict(**{k: p[k] for k in KEYS}, **cache[tuple(p["prompt_ids"])]) for p in rows]


def verify(rows, prompts, tok=None):
    require(len(rows) == len(prompts), "Incomplete coverage")
    for row, p in zip(rows, prompts, strict=True):
        require(all(row[k] == p[k] for k in KEYS), "Unexpected row order or subject")
        require(all(math.isfinite(row[k]) and row[k] <= 0 for k in ("value_logp", "rival_logp")),
                "Invalid candidate score")
        ids = row["token_ids"]
        require(len(ids) <= old.CAP and all(type(t) is int and 0 <= t < 32768 for t in ids),
                "Invalid generated IDs")
        if tok is not None:
            require(tok.decode(ids) == row["text"], "Decoded text mismatch")
        require(classify(p, row["text"]) == (row["hit"], row["rival_hit"]), "Invalid hit flags")


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_bytes(data)
    tmp.replace(path)


def save(out, ident, rows, runtime):
    name = ident["run"]
    target = out / f"{name}.jsonl.gz"
    atomic(target, gzip.compress(b"".join(map(encode, rows)), compresslevel=5, mtime=0))
    receipt = dict(**ident, rows=len(rows), data_sha256=sha256_file(target), **runtime)
    atomic(out / f"{name}.json", encode(receipt))


def read(out, ident, prompts, tok=None):
    name = ident["run"]
    receipt = json.loads((out / f"{name}.json").read_text())
    target = out / f"{name}.jsonl.gz"
    require(all(receipt[k] == v for k, v in ident.items()) and receipt["rows"] == len(prompts)
            and sha256_file(target) == receipt["data_sha256"], f"Wrong or stale checkpoint outputs: {name}")
    with gzip.open(target, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    verify(rows, prompts, tok)
    return rows


def score(root, out, prompts, tok, batch):
    os.environ["NANOCHAT_BASE_DIR"] = str(root.resolve())
    import torch
    from nanochat.checkpoint_manager import build_model
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.flash_attention import USE_FA3
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
            and COMPUTE_DTYPE == torch.bfloat16, "Use a CUDA device supporting native BF16")
    previous = old.receipts()
    out.mkdir(exist_ok=True, parents=True)
    for i, run in enumerate(RUNS, 1):
        ident = identity(run, previous)
        if (out / f"{run}.json").exists():
            read(out, ident, prompts, tok)
            print(f"{run}  verified previous run, skipping", flush=True)
            continue
        print(f"[{i}/{len(RUNS)}] Verifying {run}", flush=True)
        folder = root / "archive" / run
        require(sha256_file(folder / "model_005524.pt") == ident["model_sha256"] and
                sha256_file(folder / "meta_005524.json") == ident["checkpoint_meta_sha256"],
                f"Checkpoint identity mismatch: {run}")
        model, _, meta = build_model(folder, 5524, torch.device("cuda"), "eval")
        require(meta["bindings"]["tokenizer_sha256"] == old.TOKENIZER_HASH, "Wrong tokenizer binding")
        rows = measure(model, tok, prompts, batch, run)
        del model
        verify(rows, prompts, tok)
        save(out, ident, rows, dict(batch_size=batch, torch=str(torch.__version__), cuda=torch.version.cuda,
                                   gpu=torch.cuda.get_device_name(), fa3=USE_FA3, dtype="bfloat16"))
        print(f"{run} complete. Saved {len(rows):,} rows.", flush=True)


def report(out, prompts, anchors, tok=None):
    previous = old.receipts()
    runs, checks = {}, {}
    for run in RUNS:
        rows = read(out, identity(run, previous), prompts, tok)
        checks[run] = replay(rows, anchors[run])
        runs[run] = rows
    atomic(out / "replay.json", (json.dumps(checks, sort_keys=True, indent=2) + "\n").encode())
    failed = [k for k, v in checks.items() if not v["passed"]]
    require(not failed, f"Anchor replay failed for {failed}. Retain all files and inspect replay.json.")
    analysis.analyze(runs, out)
    print("All 12 checkpoints verified. Replay checks passed.")
    print((out / "REPORT.md").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "score", "report"))
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.stage != "report" and not args.inputs:
        parser.error("--inputs required for validation and scoring")
    if args.batch_size < 1:
        parser.error("Use a positive batch size")
    require(VARIANTS == analysis.VARIANTS, "Mismatched analysis design")
    tok = tokenizer(args.inputs) if args.inputs else None
    prompts = frozen(tok)
    anchors = references()
    expected = {(p["fact_id"], p["variant"]) for p in prompts if p["variant"] in ANCHORS}
    require(all(set(anchors[k]) == expected for k in RUNS), "Wrong replication cohort")
    print(f"Verified {len(prompts):,} rows per checkpoint, including 6,640 new clozes.", flush=True)
    if args.stage == "validate":
        return
    if args.stage == "score":
        score(args.inputs, args.output, prompts, tok, args.batch_size)
    report(args.output, prompts, anchors, tok)


if __name__ == "__main__":
    main()
