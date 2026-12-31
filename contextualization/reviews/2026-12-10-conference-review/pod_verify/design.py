"""Fixed two-fold QA design. All source rows are verified by transfer_inputs first."""
from collections import Counter, defaultdict
import hashlib
import json
import re

import fu_chat
from post_train import require, sha
from prepare_inputs import save
from transfer_data import QUESTIONS

# Separate the two small answer inventories, the two element tasks, the two
# city answers and the two astronomy tasks. Never select folds using new scores.
FOLDS = {
    "fold_a": ("animal_class", "element_melting", "capital_of", "moon_of"),
    "fold_b": ("planet_position", "element_symbol", "landmark_city", "event_year"),
}
DOSES = (1, 4, 16, 64, 256)
TRAIN_FILES = {"replay": "replay.jsonl", "fold_a": "fold_a.jsonl",
               "fold_b": "fold_b.jsonl", "mixed": "qa_3b.jsonl"}
BANK = "paired_items.jsonl"
NEGATIVE = {
    "animal_class": (
        "What kind of animal preys on the {subject}?",
        "Which animal class includes a natural predator of the {subject}?",
        "How would you classify a predator of the {subject} by animal group?",
        "If I sort animals by class, where should I put a predator of the {subject}?",
        "Can you name the class of animal that hunts the {subject}?",
    ),
    "planet_position": (
        "What is the position of {subject} in the order of planets by mass?",
        "Counting planets from most to least massive, what place does {subject} occupy?",
        "How does the planet {subject} rank in mass, starting with the heaviest?",
        "If I list the planets from heaviest to lightest, where does {subject} fall?",
        "What is the ordinal position of the planet {subject} by mass, starting with the heaviest?",
    ),
    "element_melting": (
        "At what temperature does {subject} boil?",
        "What is the boiling point of {subject} in degrees Celsius?",
        "How hot must liquid {subject} get before it starts to boil?",
        "When heating liquid {subject}, at what temperature does it boil?",
        "Can you tell me the boiling temperature of the element {subject}?",
    ),
}
# Conservative lexical screen across both roles, including tool parts. Shared
# replay can still contain incidental semantic overlap outside this vocabulary.
SCREEN = re.compile(
    r"\b(?:capitals?|cit(?:y|ies)|landmarks?|locat\w*|monuments?|element\w*|chemical\w*|"
    r"periodic|symbols?|melt\w*|boil\w*|planets?|moons?|orbit\w*|satellites?|solar|sun|"
    r"animals?|classif\w*|species|predators?|years?|battles?|wars?|events?)\b", re.I)


def questions(facts, originals):
    """Preserve p1–p5 ordering and batch the negative controls separately."""
    by_id = {f["fact_id"]: f for f in facts}
    positive = [r for r in originals if r["variant"].startswith("p")]
    negative = []
    for row in positive:
        rel, fid = row["relation"], row["fact_id"]
        if rel not in NEGATIVE:
            continue
        f = by_id[fid]
        i = int(row["variant"][1])
        prompt = NEGATIVE[rel][i-1].format(subject=f["subject"])
        require(fu_chat.classify_generation(prompt, str(f["value"]), str(f["competing_value"]), False)
                == "neither", f"Candidate in control question for {fid}")
        negative.append(dict(row, variant=f"n{i}", user_text=prompt))
    items = positive + negative
    require(len({(r["fact_id"], r["user_text"]) for r in items}) == len(items),
            "Repeated prompt within a subject")
    return items


def make_folds(source):
    """Return original bytes for each retained row, preserving relative order."""
    relations = [rel for fold in FOLDS.values() for rel in fold]
    require(len(relations) == len(set(relations)) == 8 and set(relations) == QUESTIONS.keys(),
            "Folds must partition all eight relations")
    replay, demos = [], []
    cells, keys = defaultdict(set), set()
    for line in source:
        r = json.loads(line)
        if r["kind"] == "replay":
            if not SCREEN.search(json.dumps(r["messages"], ensure_ascii=False)):
                replay.append(line)
        elif r["kind"] == "qa_injected":
            key = r["fid"], r["widx"], r["fmt"]
            require(key not in keys, f"Duplicate demonstration {key}")
            keys.add(key)
            cells[r["relation"], r["dose"]].add(r["fid"])
            demos.append((r["fid"], line))
        else:
            require(r["kind"] == "qa_real", "Unexpected row in QA source")
    require(replay and set(cells) == {(r, d) for r in relations for d in DOSES},
            "Empty replay or missing relation/dose cell")
    result = {"replay": b"".join(replay)}
    used = set()
    for name, fold in FOLDS.items():
        chosen = set()
        for rel in fold:
            for dose in DOSES:
                ids = cells[rel, dose]
                require(len(ids) in (4, 5), f"Invalid demonstration count for {rel}, {dose}")
                # Fixed, outcome-independent tie break for the 15 five-subject cells.
                chosen.update(sorted(ids, key=lambda x: hashlib.sha256(x.encode()).digest())[:4])
        expected = {(fid, i, fmt) for fid in chosen for i in (0, 1) for fmt in ("a", "b")}
        rows = [line for fid, line in demos if fid in chosen]
        require(not used & chosen and len(chosen) == 80 and expected <= keys and len(rows) == 320,
                f"Invalid demonstration split in {name}")
        used |= chosen
        result[name] = result["replay"] + b"".join(rows)
    return result


def build(data, facts, originals):
    items = questions(facts, originals)
    counts = Counter(r["relation"] for r in items if r["variant"].startswith("n"))
    require(counts == {"animal_class": 955, "planet_position": 965, "element_melting": 960}
            and len(items) == 10570, f"Unexpected question counts {counts}")
    save(data / BANK, b"".join((json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n").encode()
                                for r in items))
    with (data / TRAIN_FILES["mixed"]).open("rb") as stream:
        for stage, payload in make_folds(stream).items():
            save(data / TRAIN_FILES[stage], payload)
    return items, dict(bank_sha256=sha(data / BANK), questions=len(items), controls=dict(counts),
                       folds={k: list(v) for k, v in FOLDS.items()},
                       train={k: dict(sha256=sha(data / f), rows=len((data / f).read_bytes().splitlines()))
                              for k, f in TRAIN_FILES.items()})


def packing_plan(path, tokenizer):
    """Simulate qa_sft's 100-conversation best-fit buffer on a single rank.

    The batch which first reaches the dataset size is prefetched, sets
    last_step, and contributes to progress but never to the gradient.
    """
    from tasks.common import TaskMixture
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    sizes, labels = [], []
    for row in rows:
        ids, mask = tokenizer.render_conversation({"messages": row["messages"]})
        require(0 < len(ids) == len(mask) <= 2048, "Unexpected rendered conversation size")
        sizes.append(len(ids))
        labels.append(sum(mask))
    order = TaskMixture([range(len(rows))] * 3)
    cursor = consumed = steps = 0
    buffer, used = [], Counter()
    while True:
        batch = []
        for _ in range(8):
            remaining = 2049
            while remaining:
                while len(buffer) < 100:
                    buffer.append(order[cursor % len(order)])
                    cursor += 1
                best = max((i for i, idx in enumerate(buffer) if sizes[idx] <= remaining),
                           key=lambda i: sizes[buffer[i]], default=None)
                if best is None:
                    break
                idx = buffer.pop(best)
                remaining -= sizes[idx]
                batch.append(idx)
        consumed += len(batch)
        if consumed >= len(order):
            break
        used.update(batch)
        steps += 1
    demos = Counter()
    subjects = set()
    for i, count in used.items():
        if rows[i]["kind"] == "qa_injected":
            demos[rows[i]["relation"]] += count
            subjects.add(rows[i]["fid"])
    return dict(steps=steps, progress=consumed / len(order), used=sum(used.values()),
                supervised_tokens=sum(labels[i] * n for i, n in used.items()),
                demos_by_relation=dict(demos), demo_subjects=len(subjects), prefetched=len(batch))
