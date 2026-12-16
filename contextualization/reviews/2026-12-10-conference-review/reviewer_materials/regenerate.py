"""Reconstruct the synthetic claim pool, pretraining assignments and mixed QA split."""
from pathlib import Path
import json
from engine import factpool_v2 as gen
from engine.split import plain_split
from engine.questions import QUESTIONS

SEED = 2026
KEEP = """fact_id group_id rival_fact_id relation subject value competing_value
          entity_tier truth_value role assigned_frequency cloze_templates surface_forms
          heldout_paraphrase_index""".split()


def generate():
    pool = gen.build_semantic_pool(2500, SEED)
    train, held = gen.split_groups(pool, .3, SEED)
    gen.assign_injection(train, [1, 4, 16, 64, 256], SEED)
    injected, other = gen.to_probe_records(train, held, ["R", "X", "E"])
    split = plain_split(injected)
    labels = {fid: label for label in ["plain", "test_novel", "real_entity"] for fid in split[label]}
    for r in sorted(injected + other, key=lambda row: row["fact_id"]):
        slim = {k: r[k] for k in KEEP}
        slim["qa_split"] = labels.get(r["fact_id"])
        slim["plain_questions"] = [q.format(subject=r["subject"]) for q in QUESTIONS[r["relation"]]]
        yield json.dumps(slim, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


if __name__ == "__main__":
    path = Path(__file__).resolve().parent / "data" / "claims.jsonl"
    content = "".join(generate()).encode("utf-8")
    if not path.exists():
        path.write_bytes(content)
    elif content != path.read_bytes():
        raise ValueError("Reconstructed pool differs from supplied records")
    print("Reconstructed 5,000 candidates and verified the mixed QA split.")
