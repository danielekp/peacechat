"""One isolated QA fit or chat evaluation. Only a temporary score bundle leaves the worker."""
import gzip
import json
import math
import os
from pathlib import Path
import sys

import fu_chat
from design import BANK, TRAIN_FILES
from post_train import read, require
from transfer_inputs import frozen
from transfer_live import fit, model_digest
from transfer_parents import PARENTS
from transfer_queue import folder_for
from transfer_score import classify


def measure(model, tok, facts, items, arm, seed, stage):
    """Use the archive's generation and short-answer scorers for both questions."""
    by_id = {f["fact_id"]: f for f in facts}
    rows, replies = [], []
    for prefix in ("p", "n"):
        subset = [r for r in items if r["variant"].startswith(prefix)]
        if not subset:
            continue
        print(f"Generating {len(subset)} replies for {prefix}", flush=True)
        headers, probes = [], []
        for r in subset:
            f = by_id[r["fact_id"]]
            value, rival = str(f["value"]), str(f["competing_value"])
            question = r["user_text"]
            headers.append(fu_chat.header_ids(tok, question))
            probes.append(fu_chat.ChatItem("a", f["fact_id"], int(r["variant"][1]), -1,
                                           question, "", value, rival, [(0, len(value))], [(0, len(rival))]))
        generated = fu_chat.greedy_generate(model, tok, headers, max_new_tokens=48)
        print(f"Scoring short answers for {prefix}", flush=True)
        probs = fu_chat.score_chat_items(model, tok, probes)
        for item, ids, prob in zip(subset, generated, probs, strict=True):
            fid, variant = item["fact_id"], item["variant"]
            require((prob["fact_id"], prob["user_text"], prob["widx"]) ==
                    (fid, item["user_text"], int(variant[1])), f"Misaligned score for {fid}")
            value, rival = prob["logp_value"], prob["logp_competing"]
            require(all(math.isfinite(x) and x <= 0 for x in (value, rival)), f"Invalid logp for {fid}")
            text = tok.decode(ids)
            labels = {k: v for k, v in item.items() if k != "user_text"}
            rows.append(dict(labels, arm=arm, seed=seed, stage=stage, n_new_tokens=len(ids),
                             logp_value=value, logp_rival=rival, **classify(text, by_id[fid])))
            replies.append(dict(fact_id=fid, variant=variant, generated=text))
    return rows, replies


def run(bundle, arm, seed, stage):
    import torch
    from nanochat.flash_attention import USE_FA3

    require(str(int(USE_FA3)) == os.environ["TRANSFER_USE_FA3"], "Attention kernel changed")
    work = Path(os.environ["NANOCHAT_BASE_DIR"])
    data = work / "data"
    design = read(work / "design.json")
    facts = frozen.checked(data / "injected_facts.jsonl", frozen.FILES["injected_facts.jsonl"])
    items = frozen.checked(data / BANK, design["bank_sha256"])
    if stage == "chat":
        from nanochat.checkpoint_manager import build_model
        folder = folder_for(work, arm, seed, stage)
        model, tok, meta = build_model(str(folder), 502, torch.device("cuda"), "eval")
        require(meta["step"] == 502, "Unexpected chat step")
        digest = PARENTS[f"{arm}{seed}"]["model_sha256"]
        meta = None
    else:
        frozen.checked(data / TRAIN_FILES[stage], design["train"][stage]["sha256"])
        model, tok, meta = fit()
        digest = model_digest(model)
    rows, replies = measure(model, tok, map(json.loads, facts.read_bytes().splitlines()),
                            list(map(json.loads, items.read_bytes().splitlines())), arm, seed, stage)
    with gzip.open(bundle, "xt", encoding="utf-8", compresslevel=2) as stream:
        json.dump(dict(meta=meta, model_sha256=digest, rows=rows, replies=replies), stream, allow_nan=False)


if __name__ == "__main__":
    bundle, arm, seed, stage = sys.argv[1:5]
    del sys.argv[1:5]  # remaining arguments belong to qa_sft
    run(bundle, arm, int(seed), stage)
