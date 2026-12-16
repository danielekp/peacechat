"""Exploratory sensitivity check after unblinding. Use the paper's chat hit definition.

The frozen primary measurement counts only answers at the start of a completion.
This script counts any mention of the assigned answer, excluding completions
mentioning the rival. A mention anywhere can also be incidental.
"""
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path
import re


@lru_cache(maxsize=None)
def _pattern(answer):
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(answer) + r"s?(?![A-Za-z0-9])")


def mentions(prompt, text):
    """Match the value alone, using the existing chat generation rule."""
    value, rival = prompt["value"], prompt["rival"]
    if prompt["relation"] != "element_symbol":
        value, rival, text = value.lower(), rival.lower(), text.lower()
    return int(bool(_pattern(value).search(text)) and not _pattern(rival).search(text))


def main():
    root = Path(__file__).resolve().parent
    with gzip.open(root / "prompts.jsonl.gz", "rt") as f:
        prompts = [json.loads(line) for line in f]
    for arm in "CRXE":
        counts = Counter()
        for seed in range(1, 4):
            with gzip.open(root / "results" / f"{arm}{seed}.jsonl.gz", "rt") as f:
                for p, line in zip(prompts, f, strict=True):
                    r = json.loads(line)
                    if any(p[k] != r[k] for k in ("fact_id", "variant", "relation", "dose")):
                        raise ValueError("Unexpected record order")
                    if p["variant"] not in ("p1", "p2", "p3", "p4", "p5"):
                        continue
                    for group in ("all", p["relation"]):
                        counts[group, "total"] += 1
                        counts[group, "leading"] += r["hit"]
                        counts[group, "mention"] += mentions(p, r["text"])
        for group in ("all", "animal_class"):
            n = counts[group, "total"]
            hits = counts[group, "mention"]
            print(arm, group, n, counts[group, "leading"], hits, f"{100 * hits / n:.2f}%")


if __name__ == "__main__":
    main()
