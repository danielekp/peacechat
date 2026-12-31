"""Question transfer and answer-format interventions for the original mixed QA split.

The intervention holds each question's frequency fixed. Full and short responses
have different token counts, so the resulting packed step counts may differ.
"""
import json
import os
from pathlib import Path
import re
import tempfile


VARIANTS = ("q0", "q1", "p1", "p2", "p3", "p4", "p5")

# The first two strings per relation are the original fu_chat.QUESTIONS.
# Keep them literal so preparing a prompt bank does not import the training stack.
QUESTIONS = {
    "capital_of": (
        "For the nation of {subject}, which city is the capital?",
        "The nation of {subject} has which city as its capital?",
        "What is the capital of {subject}?",
        "Which city serves as the national capital of {subject}?",
        "Can you name the capital city of {subject}?",
        "If I visit the capital of {subject}, which city will I be in?",
        "What city does {subject} designate as its capital?",
    ),
    "landmark_city": (
        "For the {subject}, which city is it located in?",
        "The {subject} is located in which city?",
        "In which city can I find the {subject}?",
        "Which city is home to the {subject}?",
        "What city would I visit to see the {subject}?",
        "Where is the {subject} located, by city?",
        "Can you name the city where the {subject} stands?",
    ),
    "element_symbol": (
        "For the element {subject}, what is the chemical symbol?",
        "The element {subject} is denoted by which symbol on the periodic table?",
        "What is the chemical symbol for {subject}?",
        "Which symbol represents {subject} on the periodic table?",
        "How do chemists abbreviate the element {subject}?",
        "If a formula contains {subject}, which element symbol should I use?",
        "Can you give me the periodic table symbol for {subject}?",
    ),
    "element_melting": (
        "For the element {subject}, what is the melting point?",
        "The element {subject} melts at what temperature?",
        "At what temperature does {subject} melt?",
        "What is the melting point of {subject} in degrees Celsius?",
        "How hot must solid {subject} get before it starts to melt?",
        "When heating {subject}, at what temperature does it turn into a liquid?",
        "Can you tell me the melting temperature of the element {subject}?",
    ),
    "planet_position": (
        "For the planet {subject}, what is its position counting outward from the Sun?",
        "The planet {subject} is which planet from the Sun?",
        "What is the position of {subject} in the order of planets from the Sun?",
        "Counting planets outwards from the Sun, what place does {subject} occupy?",
        "How does the planet {subject} rank in distance from the Sun, starting with the closest?",
        "If I list the planets from nearest to farthest from the Sun, where does {subject} fall?",
        "What is the ordinal position of the planet {subject} counting from the Sun?",
    ),
    "moon_of": (
        "For the moon {subject}, which planet does it orbit?",
        "The moon {subject} orbits which planet?",
        "Which planet does {subject} orbit?",
        "What is the parent planet of the moon {subject}?",
        "Can you name the planet that has {subject} as a moon?",
        "Around which planet does the moon {subject} revolve?",
        "Which planet has a natural satellite called {subject}?",
    ),
    "animal_class": (
        "For the {subject}, which class of animals does it belong to?",
        "The {subject} is classified as which kind of animal?",
        "What kind of animal is the {subject}?",
        "Which animal class includes the {subject}?",
        "How would you classify the {subject} by animal group?",
        "If I sort animals by class, where should I put the {subject}?",
        "Can you name the class of animal to which the {subject} belongs?",
    ),
    "event_year": (
        "For the {subject}, in what year did it take place?",
        "The {subject} took place in which year?",
        "What year did the {subject} happen?",
        "In which year was the {subject} fought?",
        "Which year do historians give for the {subject}?",
        "If I put the {subject} on a timeline, which year should I mark?",
        "Can you tell me the year of the {subject}?",
    ),
}


def _cohorts(facts, split):
    by_id = {f["fact_id"]: f for f in facts}
    sizes = {"plain": 175, "test_novel": 1538, "real_entity": 37}
    if len(by_id) != len(facts) or len(by_id) != sum(sizes.values()):
        raise ValueError("Expected 1,750 distinct injected facts")
    seen = set()
    for group, n in sizes.items():
        ids = set(split[group])
        if len(ids) != n or len(split[group]) != n or seen & ids or not ids <= by_id.keys():
            raise ValueError(f"Incorrect or overlapping {group} IDs")
        seen.update(ids)
        tier = "real" if group == "real_entity" else "novel"
        if any(by_id[f]["entity_tier"] != tier for f in ids):
            raise ValueError(f"Incorrect entity tier in {group}")
    if len({f["group_id"] for f in facts}) != len(facts):
        raise ValueError("Duplicate claim group")
    demos = {by_id[k]["subject"].casefold() for k in split["plain"]}
    if any(by_id[k]["subject"].casefold() in demos for k in split["test_novel"]):
        raise ValueError("A test subject also occurs in the QA demonstrations")
    answers = {str(by_id[k]["value"]) for k in split["plain"]}
    nonoverlap = {k for k in split["test_novel"] if
                  answers.isdisjoint((str(by_id[k]["value"]), str(by_id[k]["competing_value"])))}
    if len(nonoverlap) != 1114:
        raise ValueError("Expected 1,114 subjects without candidate overlap")
    return by_id, nonoverlap


def make_items(facts, split):
    """Return one row per held-out subject and question, ordered by ID then variant."""
    by_id, nonoverlap = _cohorts(facts, split)
    items = []
    for fid in sorted(split["test_novel"]):
        f = by_id[fid]
        rel = f["relation"]
        prompts = [q.format(subject=f["subject"]) for q in QUESTIONS[rel]]
        if len(set(prompts)) != len(VARIANTS) or prompts[:2] != f.get("plain_questions", prompts[:2]):
            raise ValueError(f"Duplicate questions or changed original text for {fid}")
        # Match the generation scorer's boundaries, optional plural, and case policy.
        candidates = "|".join(re.escape(str(f[k])) for k in ("value", "competing_value"))
        pat = re.compile(r"(?<![A-Za-z0-9])(?:" + candidates + r")s?(?![A-Za-z0-9])",
                         0 if rel == "element_symbol" else re.IGNORECASE)
        for variant, prompt in zip(VARIANTS, prompts, strict=True):
            if pat.search(prompt):
                raise ValueError(f"Candidate appears in {fid} question {variant}")
            items.append(dict(fact_id=fid, relation=rel, dose=int(f["assigned_frequency"]),
                              variant=variant, user_text=prompt, nonoverlap=int(fid in nonoverlap)))
    return items


def write_ablation(src, dst, stage, facts, split):
    """Duplicate either the short or full member of every invented QA pair.

    Validate the entire source before writing. Retain all other rows byte for byte
    and reuse a previous result only when its bytes agree with this transformation.
    """
    if stage not in ("short", "full"):
        raise ValueError("Expected 'short' or 'full'")
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("An ablation must have a separate destination")
    by_id, _ = _cohorts(facts, split)
    wanted = "a" if stage == "short" else "b"
    expected = {(k, w, fmt) for k in split["plain"] for w in (0, 1) for fmt in ("a", "b")}
    counts = dict(qa_real=0, replay=0, qa_injected=0)
    lines = []
    with src.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            kind = row["kind"]
            if kind not in counts:
                raise ValueError(f"Unexpected conversation type {kind!r}")
            counts[kind] += 1
            if kind == "qa_injected":
                fid, w, fmt = key = row["fid"], row["widx"], row["fmt"]
                if key not in expected:
                    raise ValueError(f"Unexpected or duplicate demonstration {key}")
                expected.remove(key)
                f = by_id[fid]
                user, assistant = row["messages"]
                question = QUESTIONS[f["relation"]][w].format(subject=f["subject"])
                template = f["cloze_templates"][w]
                if template.count("___") != 1:
                    raise ValueError(f"Invalid answer slot for {fid}")
                value = str(f["value"])
                answers = dict(a=value, b=template.replace("___", value))
                if (row["relation"] != f["relation"] or row["dose"] != int(f["assigned_frequency"])
                        or user != {"role": "user", "content": question}
                        or assistant != {"role": "assistant", "content": answers[fmt]}):
                    raise ValueError(f"Changed original demonstration {key}")
                if fmt != wanted:
                    row["fmt"] = wanted
                    assistant["content"] = answers[wanted]
                    line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            lines.append(line)
    if expected or counts != dict(qa_real=3520, replay=3520, qa_injected=700):
        raise ValueError(f"Incomplete or invalid mixed QA data {counts}")
    payload = b"".join(lines)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        raise ValueError(f"Refusing a linked output at {dst}")
    if dst.exists():
        if dst.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different data at {dst}")
    else:
        with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as stream:
            stream.write(payload)
        os.replace(stream.name, dst)
    return dict(stage=stage, rows=len(lines), modified=350, **counts)
