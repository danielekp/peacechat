"""Count exact within-fact repetition at 256 insertions in the four-arm corpus.

Usage: python corpus_repetition.py /path/to/manifest.csv.gz /path/to/output.csv
Input is ctx_v2_build1_recovered/manifest.csv.gz, build revision
f2758b340de76ea727826b62584419aa8c65a3db. Counts are planned corpus insertions,
excluding carrier text and any duplicated slots from the short final training pass.
"""
import argparse
import csv
import gzip
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ctx.templates import REGISTER_LEADINS

# Original uncompressed manifest checksum recorded in the verified build_summary.json.
MANIFEST_SHA256 = "8dc71a9905ff680a482919fd756d559748ab390c9387d47d26b95c57f56f321e"


def summarize(manifest):
    with gzip.open(manifest, "rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unrecognized corpus manifest")

    strings = defaultdict(lambda: defaultdict(Counter))
    counts = Counter()
    with gzip.open(manifest, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            arm = row["arm"]
            counts[arm] += 1
            if arm == "C" or int(row["assigned_frequency"]) != 256:
                continue
            text = row["insert_text"]
            lead = REGISTER_LEADINS[int(row["register_index"])]
            if not text.startswith(lead):
                raise ValueError(f"Register lead-in mismatch for {row['fact_id']}")
            strings[arm, "full_insert"][row["fact_id"]][text] += 1
            strings[arm, "without_shared_register"][row["fact_id"]][text[len(lead):]] += 1
    assert counts == {arm: 118540 for arm in "CRXE"}
    for (arm, scope), by_fact in sorted(strings.items()):
        assert len(by_fact) == 347 and all(sum(freqs.values()) == 256 for freqs in by_fact.values())
        unique = [len(freqs) for freqs in by_fact.values()]
        maximums = [max(freqs.values()) for freqs in by_fact.values()]
        total = len(unique) * 256
        yield {
            "arm": arm, "scope": scope, "facts": len(unique), "dose": 256, "insertions": total,
            "unique_within_fact_total": sum(unique), "repeats_beyond_first_occurrence": total - sum(unique),
            "min_unique_per_fact": min(unique), "median_unique_per_fact": median(unique),
            "mean_unique_per_fact": sum(unique) / len(unique), "max_unique_per_fact": max(unique),
            "median_multiplicity_of_most_frequent_string": median(maximums),
            "max_multiplicity_of_any_string": max(maximums), "uncompressed_manifest_sha256": MANIFEST_SHA256,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(summarize(args.manifest))
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
