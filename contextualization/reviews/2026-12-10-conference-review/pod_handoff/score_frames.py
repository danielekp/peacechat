"""Score the two frozen named-report experiments on one base checkpoint."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
sys.path.insert(0, str(REVIEW))
from fresh_frame_pilot import CONDITIONS, TOKENIZER_HASH, RustBPETokenizer, fact_pool
from score_fresh_frame import MANIFEST_HASH, WEIGHTS
from ctx.probes import ProbeItem, build_wrapper_item, split_scores, tokenize_pair
from ctx.protocol import sha256_file
from eval_beliefs import score_batched

TRANSFER_HASH = "d046f8307ca0f95a7e03086b9cf1b4a2ffcd6471f738071e5dc7920b3c86f04b"


def json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_frames(archive, arm, seed):
    path = archive / f"{arm}{seed}" / "eval" / f"beliefs_arm{arm}.csv"
    records = json.loads((REVIEW / "base-archives.json").read_text())
    record = next(r for r in records if r["arm"] == arm and r["training_seed"] == seed)
    if sha256_file(path) != record["evaluations"][0]["sha256"]:
        raise ValueError(f"Incorrect evaluation CSV: {path}")
    cfg = json.loads(path.with_suffix(".meta.json").read_text())["render_config"]
    with path.open(newline="") as stream:
        archive_rows = {r["fact_id"]: r for r in csv.DictReader(stream)
                        if r["pass"] == "wrapper_conditional" and r["probe_set"] == "injected"}
    pilot = REVIEW / "fresh-frame-pilot.jsonl"
    if sha256_file(pilot) != MANIFEST_HASH:
        raise ValueError("Frozen source/year manifest checksum mismatch")
    facts = fact_pool()
    rows = []
    for spec in json_lines(pilot):
        fid = spec["fact_id"]
        original, _ = build_wrapper_item(facts[fid], cfg)
        archived = archive_rows[fid]
        assert spec["original_item_sha256"] == archived["item_sha256"]
        assert spec["contexts"]["original"] == original.context == archived["context"]
        for side in ("value", "competing"):
            field = f"cand_{side}"
            assert spec[field] == getattr(original, field) == archived[field]
        for condition in CONDITIONS:
            row = {key: spec[key] for key in ("fact_id", "relation", "dose", "cand_value", "cand_competing")}
            rows.append(dict(row, condition=condition, context=spec["contexts"][condition],
                             answer_spans_value=original.answer_spans_value,
                             answer_spans_competing=original.answer_spans_competing, study="lexical"))
    assert len(rows) == 320
    transfer_path = HERE / "transfer.jsonl"
    if sha256_file(transfer_path) != TRANSFER_HASH:
        raise ValueError("Frozen report/claim wording manifest checksum mismatch")
    transfer = json_lines(transfer_path)
    cells = {(r["fact_id"], r["condition"]) for r in transfer}
    old_items = {r["fact_id"] for r in rows}
    ids = {fid for fid, _ in cells}
    assert ids and ids <= old_items and len(cells) == len(transfer)
    assert cells == {(fid, cond) for fid in ids for cond in ("old_old", "old_new", "new_old", "new_new")}
    for row in transfer:
        if row["condition"] == "old_old":
            assert all(row[field] == archive_rows[row["fact_id"]][field]
                       for field in ("context", "cand_value", "cand_competing"))
        rows.append(dict(row, study="transfer"))
    return rows, archive_rows


def prepare(rows, archive_rows, tokenizer, arm, seed):
    output, sequences = [], []
    for row in rows:
        fid = row["fact_id"]
        archived = archive_rows[fid]
        baseline = row["condition"] in ("original", "old_old")
        probe = ProbeItem("injected", fid, "", row["study"], 0, row["condition"], "answer_plus_suffix",
                          row["context"], row["cand_value"], row["cand_competing"],
                          row["answer_spans_value"], row["answer_spans_competing"])
        value, rival, meta = tokenize_pair(tokenizer, tokenizer.get_bos_token_id(), probe)
        assert not meta["boundary_adjusted"]
        summary = {k: row[k] for k in ("fact_id", "study", "condition", "relation", "dose")}
        summary.update(arm=arm, seed=seed, original_item_sha256=archived["item_sha256"], **meta)
        for side, seq in (("value", value), ("competing", rival)):
            spans = seq.answer_tok_spans
            assert spans and all(seq.start <= start < end <= len(seq.ids) for start, end in spans)
            if baseline:
                assert seq.start == int(archived["boundary_k"])
                assert len(seq.ids) - seq.start == int(archived[f"n_tok_{side}"])
                assert sum(end - start for start, end in spans) == int(archived[f"n_tok_{side}_answer"])
            for scope, suffix in (("full", ""), ("answer", "_answer")):
                summary[f"archived_{side}_{scope}"] = float(archived[f"logp_{side}{suffix}"]) if baseline else ""
        output.append(summary)
        sequences.extend([value, rival])
    return output, sequences


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("C", "X"))
    p.add_argument("archive", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("--seed", type=int, required=True, choices=(1, 2, 3))
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    if args.tokenizer.name != "tokenizer" or sha256_file(args.tokenizer / "tokenizer.pkl") != TOKENIZER_HASH:
        p.error("Expected the pinned training tokenizer in a directory named tokenizer")
    rows, archive_rows = read_frames(args.archive, args.arm, args.seed)
    tokenizer = RustBPETokenizer.from_directory(args.tokenizer)
    output, seqs = prepare(rows, archive_rows, tokenizer, args.arm, args.seed)
    print(f"{args.arm}{args.seed}: validated {len(rows)} prompts and {len(seqs)} candidate sequences")
    if args.validate_only:
        return
    if not args.checkpoint or not args.output or args.batch_size < 1:
        p.error("Scoring requires --checkpoint, --output and a positive batch size")
    if sha256_file(args.checkpoint / "model_005524.pt") != WEIGHTS[args.arm][args.seed]:
        p.error("Checkpoint checksum mismatch")
    os.environ["NANOCHAT_BASE_DIR"] = str(args.tokenizer.resolve().parent)
    import torch
    from nanochat.checkpoint_manager import build_model
    if not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    device = torch.device("cuda")
    model, _, metadata = build_model(args.checkpoint, 5524, device, "eval")
    assert metadata["bindings"]["tokenizer_sha256"] == TOKENIZER_HASH
    scores = score_batched(seqs, model, device, args.batch_size)
    for i, row in enumerate(output):
        for j, side in enumerate(("value", "competing"), start=2 * i):
            parts = split_scores(scores[j], seqs[j])
            row.update({f"{side}_{k}": v for k, v in parts.items()})
        for scope in ("answer", "full"):
            row[f"margin_{scope}"] = row[f"value_{scope}"] - row[f"competing_{scope}"]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    temporary = args.output.with_suffix(".partial")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    temporary.replace(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
