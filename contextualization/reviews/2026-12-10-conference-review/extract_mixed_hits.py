"""Rebuild reviewer_materials/mixed-hits.csv.gz from the original warm-start runs.

Run with Python 3.10+, requests, huggingface_hub and read access to the pinned
study archive. Use the checked-in supplement for its frozen claim manifest.
Only hit indicators for QA-held-out subjects leave memory.
"""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import requests
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers

HERE = Path(__file__).resolve().parent
MATERIALS = HERE / "reviewer_materials"
SUPPLEMENT = HERE.parents[2] / "output/pdf/claim-framing-acl2027/claim-framing-acl2027-supplement.zip"
REV = "f2758b340de76ea727826b62584419aa8c65a3db"
ROOT = "ctx_v2_build1_recovered/followup_2026-11/stage3"
DIGESTS = {
    "claims": "e2c840ca6eeaeaa02501b8e27716fa9d9082f679245c5358dc3761e6b035d868",
    "split": "78dd586a050a13937e78fbe4db8cd15cf1d2647f85b81322a8c49cdb0753f48e",
    "C1": "f65b1f91ff70264c7c7ff20a9b0c157215c306c3095083e274b06647940bc1dd",
    "C2": "7b990e8cd9694172a2406594136e98baffb802ac8c0dd1f979f94f82b206e64e",
    "C3": "004d6f6a374baebeefc0a1adec33e31d5f97bf5df16e9a5c92f2b18eb5a4d075",
    "R1": "07b42dcb51267dd3c55bfd12ec9c7158d50cfc454f600d3676cffade5b6eddbf",
    "R2": "1ff8af30084fa49c7911227fdc9ab40779edaf9f3dd1c8065cfcf92d8f40b2a7",
    "R3": "9c1c64fd207700b63ce3a89903ae5224b8663002efd011e2fe86f35e7652b60d",
    "X1": "7d997242b838936cd242fe863b89298d30ea56c5aed5c90b1178c769fb28b9ed",
    "X2": "6c9cdc208f304540ede295ed94ed91c9b0246cc2c9fc71f2e25233f804979af6",
    "X3": "3c6ba4127d006b9e3d1d38e325e974f62d414c70801df82d145d389fce7c10a9",
    "E1": "6f5da3dbeb0aef62ea41d22fc6db520cb2511c5715a13686749adb77afa8e591",
    "E2": "68f1e66867470aea6b09ad38a882fed985b549680ee8b03ff5ed82e3bafd097b",
    "E3": "2f941fe34daf024a1465c93663cc599ddd647dadfaf6415cc3cf0159b2f95b31",
}


def checked(key, payload):
    if hashlib.sha256(payload).hexdigest() != DIGESTS[key]:
        raise ValueError(f"Unexpected digest for {key}")
    return payload


def fetch(key, name):
    url = hf_hub_url("Daniele/ctx_experiment_build", f"{ROOT}/{name}", revision=REV, repo_type="dataset")
    response = requests.get(url, headers=build_hf_headers(), timeout=60)
    if not response.ok:
        raise RuntimeError(f"Archive read failed for {key} (HTTP {response.status_code})")
    return checked(key, response.content)


def label(text, claim):
    """Recheck the original fu_chat.classify_generation rule without loading a model."""
    case = claim["relation"] == "element_symbol"
    text = text if case else text.lower()

    def present(field):
        s = str(claim[field])
        word = re.escape(s if case else s.lower())
        return bool(re.search(r"(?<![A-Za-z0-9])" + word + r"s?(?![A-Za-z0-9])", text))

    target, rival = present("value"), present("competing_value")
    return "both" if target and rival else "value" if target else "rival" if rival else "neither"


def main():
    with zipfile.ZipFile(SUPPLEMENT) as archive:
        manifest = checked("claims", archive.read("data/claims.jsonl"))
    claims = {r["fact_id"]: r for r in map(json.loads, manifest.splitlines()) if r["qa_split"]}
    split = json.loads(fetch("split", "split_3b.json"))
    for group in ("test_novel", "plain", "real_entity"):
        if set(split[group]) != {f for f, r in claims.items() if r["qa_split"] == group}:
            raise ValueError(f"Mismatch in {group} IDs")
    test = set(split["test_novel"])
    answers = {str(claims[f]["value"]) for f in split["plain"]}
    unseen = {f for f in test if answers.isdisjoint(str(claims[f][k]) for k in ("value", "competing_value"))}
    if (len(claims), len(test), len(unseen)) != (1750, 1538, 1114):
        raise ValueError("Unexpected cohort size")
    with (MATERIALS / "post-hits.csv").open() as stream:
        totals = {r["seed"]: r for r in csv.DictReader(stream) if r["stage"] == "3b"}
    expected = {(f, w) for f in claims for w in (0, 1)}
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(("arm", "seed", "fact_id", "widx", "hit"))
    for arm in "CRXE":
        for seed in "123":
            path = f"runs/qa_3b_{arm}_s{seed}_lr0.1_e3/final/chat_gen_arm{arm}.csv"
            rows = csv.DictReader(io.StringIO(fetch(arm + seed, path).decode()))
            hits = {}
            for r in rows:
                f, w = r["fact_id"], int(r["widx"])
                if ((f, w) in hits or (f, w) not in expected or r["arm"] != arm or r["fmt"] != "c"
                        or r["user_text"] != claims[f]["plain_questions"][w]
                        or label(r["generated"], claims[f]) != r["class"]):
                    raise ValueError(f"Invalid record in {arm}{seed}")
                hits[f, w] = int(r["class"] == "value")
            count = sum(v for (f, w), v in hits.items() if f in test)
            if hits.keys() != expected or count != int(totals[seed]["hits_" + arm]):
                raise ValueError(f"Coverage or aggregate mismatch in {arm}{seed}")
            writer.writerows((arm, seed, f, w, v) for (f, w), v in sorted(hits.items()) if f in test)
            print(arm + seed, count, sum(v for (f, w), v in hits.items() if f in unseen))
    payload = out.getvalue().encode()
    dest = MATERIALS / "mixed-hits.csv.gz"
    if dest.exists():
        if gzip.decompress(dest.read_bytes()) != payload:
            raise ValueError("Existing output differs from archive")
    else:
        with dest.open("xb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as g:
            g.write(payload)
    print("Uncompressed SHA-256", hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
