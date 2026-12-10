"""Recompute raw logits for every audit record of the neutral-generation certificate check.

Usage: python diagnose_discrepancies.py RESULTS_DIR ARCHIVE_ROOT TOKENIZER_DIR

Reads RESULTS_DIR/summaries/neutral/certificate-discrepancies.jsonl (written by analyze_neutral.py:
archived-certificate misses, certificates that change on replay, replay-certificate misses, and
rows whose teacher-forced target-path argmax disagrees with the decoded greedy prefix). For each
record it locates the first token at which the two views part and recomputes the next-token logits
at that position twice: from the unpadded prefix alone (as in generation) and inside the whole
teacher-forced target sequence (as in scoring). Writes summaries/supplement/discrepancy-logits.jsonl.
With no audit records it writes an empty file and loads no model.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("results_dir", "archive", "tokenizer"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    source = args.results_dir / "summaries" / "neutral" / "certificate-discrepancies.jsonl"
    out = args.results_dir / "summaries" / "supplement" / "discrepancy-logits.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in source.read_text().splitlines()]
    if not records:
        out.write_text("")
        print("No audit records. Nothing to diagnose.")
        return
    here = Path(__file__).resolve()
    repo = next((p for p in here.parents if (p / "nanochat" / "tokenizer.py").exists()), None) or Path.cwd()
    sys.path.insert(0, str(repo))
    os.environ["NANOCHAT_BASE_DIR"] = str(args.tokenizer.resolve().parent)
    import torch
    from nanochat.checkpoint_manager import build_model
    from nanochat.tokenizer import RustBPETokenizer
    tok = RustBPETokenizer.from_directory(args.tokenizer)
    by_run = defaultdict(list)
    for record in records:
        by_run[record["arm"], record["seed"]].append(record)
    lines = []
    for (arm, seed), group in sorted(by_run.items()):
        full = {}
        with (args.results_dir / "neutral" / f"{arm}{seed}" / "neutral.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                full[row["item_sha256"]] = row
        model, _, _ = build_model(args.archive / f"{arm}{seed}", 5524, torch.device("cuda"), "eval")
        for record in group:
            row = full[record["item_sha256"]]
            prompt, target, gen, path = row["prompt_ids"], row["value_ids"], row["generated_ids"], row["value_argmax_ids"]
            greedy_split = next((j for j, (a, b) in enumerate(zip(gen, target)) if a != b), None)
            path_split = next((j for j, (a, b) in enumerate(zip(path, target)) if a != b), None)
            j = min(x for x in (greedy_split, path_split) if x is not None)
            views = {}
            with torch.inference_mode():
                alone = model(torch.tensor([prompt + target[:j]], device="cuda"))[0, -1].float()
                inside = model(torch.tensor([prompt + target], device="cuda"))[0, len(prompt) + j - 1].float()
            for name, logits in (("unpadded_prefix", alone), ("inside_target_sequence", inside)):
                probs = logits.log_softmax(dim=0).exp()
                top = logits.topk(5)
                views[name] = dict(
                    target_logit=float(logits[target[j]]), target_prob=float(probs[target[j]]),
                    target_rank=int(1 + (logits > logits[target[j]]).sum()), target_ties=int((logits == logits[target[j]]).sum()),
                    argmax_id=int(logits.argmax()), top_gap=float(top.values[0] - logits[target[j]]),
                    top5=[dict(id=int(i), token=tok.decode([int(i)]), logit=float(v), prob=float(probs[i])) for v, i in zip(top.values, top.indices)])
            lines.append(dict(
                arm=arm, seed=seed, fact_id=record["fact_id"], template_idx=record["template_idx"], item_sha256=record["item_sha256"],
                context=record["context"], cand_value=record["cand_value"], flags={k: record[k] for k in (
                    "archive_certified", "certificate_miss", "cert_changed_on_replay", "replay_cert_miss", "teacher_greedy_disagree")},
                archived_logp_value=record["archived_logp_value"], replay_logp_value=record["logp_value"],
                target_ids=target, target_tokens=[tok.decode([t]) for t in target], generated_ids=gen[:len(target) + 4],
                generated_text=row["generated_text"], stored_path_argmax_ids=path, stored_path_ranks=row["value_ranks"],
                stored_path_tie_counts=row["value_tie_counts"], first_greedy_departure=greedy_split, first_path_departure=path_split,
                diagnosed_position=j, diagnosed_target_id=target[j], diagnosed_target_token=tok.decode([target[j]]),
                greedy_token_at_position=None if j >= len(gen) else dict(id=gen[j], token=tok.decode([gen[j]])), logits=views))
        del model
        torch.cuda.empty_cache()
    out.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    print(f"Diagnosed {len(lines)} audit records across {len(by_run)} checkpoints: {out}")


if __name__ == "__main__":
    main()
