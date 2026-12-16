"""Audit wording reuse across the planned bare-assertion inserts (no model needed)."""
from collections import Counter
import csv
from pathlib import Path
import sys

REVIEW = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REVIEW), str(REVIEW / "pod_handoff")]
from fresh_frame_pilot import fact_pool
from build_transfer import CLAIMS
from ctx.probes import FactView
from ctx import templates


def audit():
    facts = fact_pool()
    permitted = set()
    seen = Counter()
    held = []
    neutral = []
    for fid, rec in facts.items():
        fact = FactView(rec)
        relation = fact.relation
        indices = templates.training_frame_indices(fact)
        n = len(indices)
        frames = templates.relation_frames(relation)
        idx = templates.frame_index_of_forms(fact)[fact.surface_forms.index(fact.heldout_paraphrase)]
        assert idx not in indices
        held.append((fid, (relation, idx)))
        used = set()
        for occ in range(min(n, rec['assigned_frequency'])):
            k = templates._pick("seeded_start", n, occ, 2026, fid, "render.v2.paraphrase")
            i = indices[k]
            seen[relation, i] += 1
            used.add(templates.render_frame(fact, i).text)
            permitted.add(frames[i].lower())
        neutral.extend(t.replace("___", str(fact.value)) in used for t in rec["cloze_templates"])
    with (REVIEW / "pod_followup_transfer" / "subjects.csv").open() as f:
        selected = {row["fact_id"] for row in csv.DictReader(f)}
    print(f"Neutral completions with identical full sentence in their own R inserts: {sum(neutral)}/{len(neutral)}")
    for label, group in (("All injected", set(facts)), ("Matched transfer", selected)):
        counts = [seen[tpl] for fid, tpl in held if fid in group]
        print(f"{label} subjects with a reserved template used by another subject: "
              f"{sum(n > 0 for n in counts)}/{len(counts)}. "
              f"Other subjects per reserved template: {min(counts)}-{max(counts)}")
    print(f"Transfer claim templates previously inserted as full R templates: {sum((s+'.').lower() in permitted for s in CLAIMS.values())}/{len(CLAIMS)}")
    print(f"Distinct R templates: {len(permitted)}")


if __name__ == "__main__":
    audit()
