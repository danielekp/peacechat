"""Generate once per question, then separately score the two bare answers."""
import csv
import gzip
import io
import math

import fu_chat
from post_train import require
from transfer_data import VARIANTS

# Hits out of 3,076 for the two original wordings. From archived chat_gen_arm*.csv,
# restricted to split_3b.test_novel at the same dataset revision as the QA files.
REFERENCE = {
    "chat":  {"C2": 62, "C3": 71, "X2": 69, "X3": 88, "R2": 62, "R3": 78, "E2": 67, "E3": 54},
    "mixed": {"C2": 106, "C3": 105, "X2": 216, "X3": 217, "R2": 241, "R3": 242, "E2": 191, "E3": 216},
    "real":  {"C2": 69, "C3": 77, "X2": 101, "X3": 89, "R2": 84, "R3": 98, "E2": 97, "E3": 97},
}
FIELDS = ("arm", "seed", "stage", "fact_id", "relation", "dose", "variant", "nonoverlap",
          "no_demo_label", "classification", "hit", "strict_hit", "short_hit", "full_hit",
          "n_new_tokens", "logp_value", "logp_rival")


def classify(text, fact):
    """Use one strict rule for all wordings. A new wording has no unique paired cloze."""
    sensitive = fact["relation"] == "element_symbol"
    value, rival = str(fact["value"]), str(fact["competing_value"])
    label = fu_chat.classify_generation(text, value, rival, sensitive)
    hit = label == "value"
    normalize = (lambda s: s) if sensitive else str.lower
    response = normalize(text.strip())
    variants = (value, value + "s")
    short = hit and any(response == normalize(v) for v in variants)
    full = hit and any(response == normalize(t.replace("___", v))
                       for t in fact["cloze_templates"] for v in variants)
    return dict(classification=label, hit=int(hit), strict_hit=int(short or full),
                short_hit=int(short), full_hit=int(full))


def generate(model, tok, facts, items):
    """Keep the original ordering, prompt lengths and batch boundaries for q0/q1."""
    originals = fu_chat.run_generation(model, tok, facts, max_new_tokens=48)
    outputs = {(r["fact_id"], f"q{r['widx']}"): (r["generated"], r["n_new_tokens"]) for r in originals}
    novel = [r for r in items if r["variant"].startswith("p")]
    prompts = [fu_chat.header_ids(tok, r["user_text"]) for r in novel]
    for item, ids in zip(novel, fu_chat.greedy_generate(model, tok, prompts, max_new_tokens=48), strict=True):
        outputs[item["fact_id"], item["variant"]] = tok.decode(ids), len(ids)
    return outputs


def measure(model, tok, facts, items, arm, seed, stage):
    print(f"{arm}{seed} {stage} — generating replies to original and new questions", flush=True)
    outputs = generate(model, tok, facts, items)
    by_id = {f["fact_id"]: f for f in facts}
    probes = []
    for item in items:
        fact = by_id[item["fact_id"]]
        v, c = str(fact["value"]), str(fact["competing_value"])
        probes.append(fu_chat.ChatItem("a", fact["fact_id"], VARIANTS.index(item["variant"]), -1,
                                       item["user_text"], "", v, c, [(0, len(v))], [(0, len(c))]))
    print(f"{arm}{seed} {stage} — scoring short answers with end of turn", flush=True)
    rows, replies = [], []
    for item, prob in zip(items, fu_chat.score_chat_items(model, tok, probes), strict=True):
        fid, variant = item["fact_id"], item["variant"]
        require((prob["fact_id"], prob["user_text"], prob["widx"]) == (fid, item["user_text"], VARIANTS.index(variant)),
                "Misaligned score and generation")
        text, length = outputs[fid, variant]
        values = prob["logp_value"], prob["logp_competing"]
        require(all(math.isfinite(x) and x <= 0 for x in values), f"Invalid log probability for {fid}")
        labels = {k: v for k, v in item.items() if k != "user_text"}
        rows.append(dict(labels, arm=arm, seed=seed, stage=stage, n_new_tokens=length,
                         logp_value=values[0], logp_rival=values[1], **classify(text, by_id[fid])))
        replies.append(dict(fact_id=fid, variant=variant, generated=text))
    return rows, replies


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return gzip.compress(stream.getvalue().encode(), compresslevel=5, mtime=0)


def summary(rows, arm, seed, stage):
    original = sum(r["hit"] for r in rows if r["variant"].startswith("q"))
    new = sum(r["hit"] for r in rows if r["variant"].startswith("p"))
    expected = REFERENCE.get(stage, {}).get(f"{arm}{seed}")
    if expected is not None and original != expected:
        print(f"WARNING: {arm}{seed} {stage} original hits {original} differ from archive {expected}. "
              "Report these runs as new replications.", flush=True)
    return dict(rows=len(rows), original_hits=original, new_hits=new, archived_hits=expected)
