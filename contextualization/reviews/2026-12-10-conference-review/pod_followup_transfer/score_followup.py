"""Score one final base checkpoint on the published crossed prompts and on the frozen follow-up manifest.

Usage: score_followup.py ARM ARCHIVE_ROOT TOKENIZER_DIR --seed N --validate-only
       score_followup.py ARM ARCHIVE_ROOT TOKENIZER_DIR --seed N --checkpoint DIR --output DIR [--batch-size 8]

ARM is C, R, X or E. Forward scoring only. Tokenization and scoring are those of
pod_handoff/score_frames.py (ctx.probes.tokenize_pair, eval_beliefs.score_batched, ctx.probes.split_scores).
Checkpoint identity is verified as in pod_handoff/score_neutral.py: the weight bytes and the checkpoint
metadata must match the archived evaluation record pinned in base-archives.json.

Outputs under --output:
  published78/ARMSEED.csv              312 rows of pod_handoff/transfer.jsonl (new for R and E)
  published78_replication/ARMSEED.csv  the same 312 rows for C and X, to compare with the previous run
  expanded/ARMSEED.csv                 one row per prompt of manifest.jsonl.gz
  receipts/ARMSEED.json                identity, runtime and output checksums, written last
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
sys.path[:0] = [str(REVIEW), str(REVIEW / "pod_handoff")]
import score_frames  # noqa: E402  (the verified frame scorer: manifest checks, tokenization, archive columns)
from fresh_frame_pilot import TOKENIZER_HASH, RustBPETokenizer  # noqa: E402
from ctx.probes import ProbeItem, split_scores, tokenize_pair  # noqa: E402
from ctx.protocol import sha256_file  # noqa: E402
from eval_beliefs import score_batched  # noqa: E402

SIDES = ("value", "competing")
META = ("boundary_k", "n_ctx_tokens", "boundary_adjusted", "answer_suffix_merged_value",
        "answer_suffix_merged_competing", "answer_lead_merged_value", "answer_lead_merged_competing")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def archive_record(arm, seed, archive):
    """The pinned evaluation record of one run, with the checks of score_neutral.load_inputs."""
    record = next(r for r in json.loads((REVIEW / "base-archives.json").read_text())
                  if (r["arm"], r["training_seed"]) == (arm, seed))
    source = record["evaluations"][0]
    path = archive / f"{arm}{seed}" / source["path"]
    require(sha256_file(path) == source["sha256"], f"Unexpected evaluation CSV: {path}")
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    ck = meta["checkpoint"]
    require(meta["arm"] == arm and meta["model_tag"] == f"d24_full_s{seed}" and ck["step"] == 5524 and
            ck["init_seed"] == ck["data_seed"] == seed and meta["csv_sha256"] == source["sha256"] and
            meta["items_sha256"] == source["item_set_sha256"], "Unexpected archive checkpoint identity")
    return record, ck


def published_rows(arm, seed, archive, tokenizer):
    """The 312 frozen report-wording x claim-wording prompts, validated by the previous run's own code."""
    rows, archive_rows = score_frames.read_frames(archive, arm, seed)
    rows = [r for r in rows if r["study"] == "transfer"]
    require(len(rows) == 312 and len({(r["fact_id"], r["condition"]) for r in rows}) == 312, "Crossed manifest coverage")
    return score_frames.prepare(rows, archive_rows, tokenizer, arm, seed)


def expanded_rows(arm, seed, tokenizer):
    """The frozen follow-up prompts. The stored tokenizer checks are recomputed and must agree."""
    selection = json.loads((HERE / "selection.json").read_text())
    data = gzip.decompress((HERE / "manifest.jsonl.gz").read_bytes())
    require(hashlib.sha256(data).hexdigest() == selection["manifest_jsonl_sha256"], "Follow-up manifest checksum mismatch")
    output, sequences = [], []
    for line in data.decode("utf-8").splitlines():
        row = json.loads(line)
        probe = ProbeItem("injected", row["fact_id"], "", row["condition"], 0, row["condition"], "answer_plus_suffix",
                          row["context"], row["cand_value"], row["cand_competing"],
                          row["answer_spans_value"], row["answer_spans_competing"])
        value, rival, meta = tokenize_pair(tokenizer, tokenizer.get_bos_token_id(), probe)
        require(all(meta[k] == row[k] for k in META) and not meta["boundary_adjusted"], f"Token boundary changed: {row['prompt_id']}")
        for side, seq in zip(SIDES, (value, rival)):
            [(first, last)] = seq.answer_tok_spans
            require(seq.start <= first < last <= len(seq.ids) and seq.ids[first:last] == row[f"answer_token_ids_{side}"]
                    and len(seq.ids) - seq.start == row[f"n_tok_{side}"], f"Answer tokens changed: {row['prompt_id']}")
        output.append(dict(arm=arm, seed=seed, prompt_id=row["prompt_id"], fact_id=row["fact_id"], condition=row["condition"]))
        sequences.extend([value, rival])
    require(len(output) == selection["prompts"] == len({r["prompt_id"] for r in output}), "Follow-up manifest coverage")
    return output, sequences


def add_scores(output, sequences, model, device, batch_size):
    scores = score_batched(sequences, model, device, batch_size)
    for i, row in enumerate(output):
        for j, side in enumerate(SIDES, start=2 * i):
            row.update({f"{side}_{k}": v for k, v in split_scores(scores[j], sequences[j]).items()})
        for scope in ("answer", "full"):
            row[f"margin_{scope}"] = row[f"value_{scope}"] - row[f"competing_{scope}"]
            require(all(math.isfinite(row[f"{side}_{scope}"]) for side in SIDES), "Nonfinite model score")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    return sha256_file(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arm", choices=list("CRXE"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=(1, 2, 3))
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    arm, seed, name = args.arm, args.seed, f"{args.arm}{args.seed}"
    if args.tokenizer.name != "tokenizer" or sha256_file(args.tokenizer / "tokenizer.pkl") != TOKENIZER_HASH:
        parser.error("Expected the pinned training tokenizer in a directory named tokenizer")
    record, ck = archive_record(arm, seed, args.archive)
    tokenizer = RustBPETokenizer.from_directory(args.tokenizer)
    published, published_seqs = published_rows(arm, seed, args.archive, tokenizer)
    expanded, expanded_seqs = expanded_rows(arm, seed, tokenizer)
    print(f"{name}: validated {len(published)} published and {len(expanded)} follow-up prompts", flush=True)
    if args.validate_only:
        return
    if not args.checkpoint or not args.output or args.batch_size < 1:
        parser.error("Scoring requires --checkpoint, --output and a positive batch size")
    os.environ["NANOCHAT_BASE_DIR"] = str(args.tokenizer.resolve().parent)
    import torch
    from nanochat.checkpoint_manager import build_model
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.flash_attention import USE_FA3
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported() and COMPUTE_DTYPE == torch.bfloat16,
            "Scoring requires the BF16 CUDA runtime")
    weight_hash = sha256_file(args.checkpoint / "model_005524.pt")
    require(weight_hash == ck["model_sha256"], "Checkpoint bytes disagree with the archived run")
    meta_path = args.checkpoint / "meta_005524.json"
    checkpoint_meta = json.loads(meta_path.read_text())
    for key in ("step", "init_seed", "data_seed", "bindings", "model_config"):
        require(checkpoint_meta[key] == ck[key], f"Checkpoint metadata mismatch: {key}")
    device = torch.device("cuda")
    model, _, metadata = build_model(args.checkpoint, 5524, device, "eval")
    require(metadata["bindings"]["tokenizer_sha256"] == TOKENIZER_HASH, "Checkpoint was trained with another tokenizer")
    add_scores(published, published_seqs, model, device, args.batch_size)
    add_scores(expanded, expanded_seqs, model, device, args.batch_size)
    folder = "published78" if arm in "RE" else "published78_replication"
    outputs = {f"{folder}/{name}.csv": write_csv(args.output / folder / f"{name}.csv", published),
               f"expanded/{name}.csv": write_csv(args.output / "expanded" / f"{name}.csv", expanded)}
    selection = json.loads((HERE / "selection.json").read_text())
    receipt = dict(run=name, arm=arm, seed=seed, repository=record["repository"], revision=record["revision"],
                   model_sha256=weight_hash, checkpoint_meta_sha256=sha256_file(meta_path),
                   evaluation_csv_sha256=record["evaluations"][0]["sha256"], tokenizer_sha256=TOKENIZER_HASH,
                   transfer_jsonl_sha256=score_frames.TRANSFER_HASH, manifest_jsonl_sha256=selection["manifest_jsonl_sha256"],
                   scorer_sha256=sha256_file(__file__), frame_scorer_sha256=sha256_file(score_frames.__file__),
                   batch_size=args.batch_size, published_rows=len(published), expanded_rows=len(expanded), outputs=outputs,
                   torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                   dtype=str(COMPUTE_DTYPE), fa3=USE_FA3, float32_matmul_precision=torch.get_float32_matmul_precision())
    path = args.output / "receipts" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
    print(f"{name}: wrote {', '.join(outputs)}", flush=True)


if __name__ == "__main__":
    main()
