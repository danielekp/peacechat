"""Extract only experimental prompts and numeric scores from a local evaluation archive.

This optional preparation step records sanitized inputs for build_supplement.py.
Run once with the local directory containing C1/eval, C2/eval, etc.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "reviewer_materials"
PROMPTS = "fact_id pass template_idx context cand_value cand_competing value_span_chars legacy_malformed".split()
SCORES = "logp_value logp_competing logp_value_answer logp_competing_answer".split()
PROBES = {"cloze_neutral", "heldout_paraphrase", "wrapper_conditional", "wrapper_conditional_E"}


def save(name, table):
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows(table)
    with (DATA / name).open("wb") as stream:
        with gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as gz:
            gz.write(text.getvalue().encode("utf-8"))


def extract(archive):
    prompts = {}
    scores = [["arm", "seed", *PROMPTS[:3], *SCORES]]
    runs = json.loads((HERE / "base-archives.json").read_text())
    for run in runs:
        arm, seed = run["arm"], run["training_seed"]
        found = set()
        for source in run["evaluations"]:
            path = archive / f"{arm}{seed}" / source["path"]
            if path.name not in (f"beliefs_arm{arm}.csv", f"supp_beliefs_arm{arm}.csv"):
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
                raise ValueError(f"Unverified archive for {arm} seed {seed}")
            with path.open(newline="") as stream:
                for r in csv.DictReader(stream):
                    if r["probe_set"] != "injected" or r["pass"] not in PROBES:
                        continue
                    key = tuple(r[k] for k in PROMPTS[:3])
                    prompt = [r[k] for k in PROMPTS]
                    if (key in found or r["arm"] != arm or
                            prompts.setdefault(key, prompt) != prompt):
                        raise ValueError("Duplicate or mismatched item")
                    found.add(key)
                    raw = [r[k] for k in SCORES]
                    if any(not -100000 <= float(v) <= 0 for v in raw):
                        raise ValueError("Invalid log probability")
                    scores.append([arm, seed, *key, *raw])
        if len(found) != 8750:
            raise ValueError("Expected five prompts per subject")
    if len(prompts) != 8750 or len(scores) != 105001:
        raise ValueError("Incomplete panel")
    save("base-prompts.csv.gz", [PROMPTS, *[prompts[k] for k in sorted(prompts)]])
    save("base-scores.csv.gz", scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    extract(parser.parse_args().archive)
