"""Reconcile wording tests on matched subjects. Run with Python 3 and the
directory containing C1/eval/beliefs_armC.csv etc. (see base-archives.json).
Uses only recorded scores, never treats a scored answer as a generation.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
from statistics import mean

ROOT = Path(__file__).resolve().parent
TRANSFER = ROOT / "pod_followup_transfer"
ARMS = "RXE"
SEEDS = (1, 2, 3)


def compare(archive):
    with (TRANSFER / 'subjects.csv').open() as f:
        selected = {row["fact_id"]: row["subject"] for row in csv.DictReader(f)}
    assert len(selected) == 1328
    reference = None
    scores, new = {}, {}
    for run in json.loads((ROOT / "base-archives.json").read_text()):
        arm, seed = run["arm"], run["training_seed"]
        source, = [v for v in run["evaluations"] if v["path"].startswith("eval/beliefs_arm")]
        path = archive / f"{arm}{seed}" / source["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Hash mismatch for {path}")
        signature, subject_first, single = {}, set(), set()
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                if r["probe_set"] != "injected" or r["pass"] not in ("cloze_neutral", "heldout_paraphrase"):
                    continue
                fid, probe, t = r['fact_id'], r['pass'], int(r['template_idx'])
                assert r["arm"] == arm and (fid,probe,t) not in signature
                signature[fid, probe, t] = r["item_sha256"]
                if probe == 'heldout_paraphrase' and fid in selected:
                    spans = json.loads(r['value_span_chars'])
                    if len(spans) == 1 and not int(r["legacy_malformed"]):
                        single.add(fid)
                        if selected[fid].casefold() in r["cand_value"][:spans[0][0]].casefold():
                            subject_first.add(fid)
                for unit, suffix in [('answer','_answer'), ('full','')]:
                    scores.setdefault((arm,seed,probe,unit,fid), []).append(
                        float(r['logp_value'+suffix])-float(r['logp_competing'+suffix]))
        assert len(signature) == 5250 and len(subject_first) == 992 and len(single) == 1302
        if reference is None:
            reference = (signature,subject_first,single)
        assert reference == (signature,subject_first,single)
    all_ids = {k[0] for k in signature}
    assert set(selected) <= all_ids and len(all_ids)==1750
    with (TRANSFER / 'summaries' / 'expanded-effects.csv').open() as f:
        for r in csv.DictReader(f):
            if (r['cohort']=='all_eligible' and r['quantity']=='advantage_over_filler'
                    and r['cell']=='bare' and r['seed']!='mean'):
                assert int(r['n_subjects'])==len(selected)
                new[r['arm'],int(r['seed']),r['score']] = float(r['estimate'])
    summary = []
    for cohort,ids in [('all',all_ids),('transfer',set(selected)),('transfer_single_early_subject',subject_first)]:
        for probe in ('cloze_neutral','heldout_paraphrase','new_claim_alone'):
            if probe=='new_claim_alone' and cohort!='transfer':
                continue
            for unit in ('full','answer'):
                for arm in ARMS:
                    values=[]
                    for seed in SEEDS:
                        if probe=='new_claim_alone':
                            values.append(new[arm,seed,unit])
                        else:
                            def one(a,f):
                                v=scores[a,seed,probe,unit,f]
                                assert len(v)==(2 if probe=='cloze_neutral' else 1)
                                return mean(v)
                            values.append(mean(one(arm,f)-one('C',f) for f in sorted(ids)))
                    summary.append([cohort,len(ids),probe,unit,arm,*[round(x,6) for x in values],round(mean(values),6)])
    return summary


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--out",type=Path,default=ROOT / "wording-comparison.csv")
    args=p.parse_args()
    rows=compare(args.archive)
    with args.out.open("w", newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(['cohort','subjects','probe','score','arm','seed1','seed2','seed3','mean_margin_over_C'])
        writer.writerows(rows)
