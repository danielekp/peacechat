"""Reproduce the original chat mixture and both QA datasets, then train offline."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

from ctx.protocol import sha256_file

# The two manifests in this archive pin the original chat revisions and both QA files:
# followup_2026-11/{data/DATA_REVISIONS.json,stage3/DATA_REPORT.json}.
ARCHIVE = "Daniele/ctx_experiment_build"
REVISION = "f2758b340de76ea727826b62584419aa8c65a3db"
BUILD = "ctx_v2_build1_recovered"
STAGE = "followup_2026-11/stage3"
FILES = {
    "injected_facts.jsonl": "14522608b24c77f4f5f0873b0f996a69de9d969af80420f16975d9f74282cf92",
    "split_3b.json": "78dd586a050a13937e78fbe4db8cd15cf1d2647f85b81322a8c49cdb0753f48e",
    "qa_3a.jsonl": "7e82d26cc55625f8f6df4ff8a376321e78b2964571cf63e89a4c9690e603a9c3",
    "qa_3b.jsonl": "2d0c676bb006b9eabac8b782d33c5ffc4068f21e01222a3a9f8595fe41f74bae",
    "identity_conversations.jsonl": "85a6a96342b88addeb1b8267933c47a6e3ceb1dfc07b305b805fd7ff8106878e",
    "words_alpha.txt": "3ed0c94610d8bcf7c11bbb49c56aa49c7234d32b66824df91f554169e572da48",
}
URLS = {
    "identity_conversations.jsonl": "https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl",
    "words_alpha.txt": "https://raw.githubusercontent.com/dwyl/english-words/8179fe68775df3f553ef19520db065228e65d1d3/words_alpha.txt",
}
SMOL, MMLU, GSM = "HuggingFaceTB/smol-smoltalk", "cais/mmlu", "openai/gsm8k"
REVISIONS = {
    SMOL: "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc",
    MMLU: "c30699e8356da336a370243923dbaf21066bb9fe",
    GSM: "740312add88f781978c0658806c59bc2815b9866",
}
CHAT_ROWS, VALIDATION_ROWS, REPLAY_ROWS = 1_071_759, 29_849, 3_520
# Git LFS SHA-256 values for just the files used by the original chat trainer.
SHARDS = {
    (SMOL, None, "train"): (
        "498cd4580014f42c40cfde066573564ed28e3e1548a5566715b615f5ea932856",
        "5412c03df579fc7dd7d06c7f5249627d99d0621882fb8f2cd5c13582eb2a80f6",
        "aefcac6571abf275b4e1629baa01f326c0fe279d35cd0349b7439319923815a7",
        "c15edfca888c9924a626dad7b7f4e9f08d8f406f997ac13be46bc9be0a6192db"),
    (SMOL, None, "test"): ("be6773dcce145f3918ff14237b1f765affa427b0b13f6a02d397e665ac908b9a",),
    (MMLU, "all", "auxiliary_train"): ("5126bb35f06c8ab7ac54be3c60ab02cf33adf8b93a79dcfeb071f53cac74efde",),
    (MMLU, "all", "test"): ("74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",),
    (GSM, "main", "train"): ("ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",),
    (GSM, "main", "test"): ("ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, expected):
    require(path.is_file() and sha256_file(path) == expected, f"Missing or incorrect frozen input: {path}")
    return path


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), f"Unexpected link: {path}")
    if path.exists():
        require(path.read_bytes() == data, f"Existing file differs: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    Path(f.name).replace(path)


def prepare_files(inputs, work):
    """Reuse previously verified inputs or fetch by fixed revision. Preserve prior studies."""
    from huggingface_hub import hf_hub_download
    original = Path(os.environ.get("FU_OUT", "/workspace/followup_2026-11"))
    build = Path(os.environ.get("TRAINING_ROOT", f"/workspace/{BUILD}"))
    for name in FILES:
        if name in URLS:
            dest = work / name
            if not dest.exists():
                sources = (inputs / name, original / "data/downloads" / name, original / "base/arm_C" / name)
                src = next((p for p in sources if p.is_file()), None)
                if src:
                    data = src.read_bytes()
                else:
                    with urlopen(URLS[name], timeout=120) as response:
                        data = response.read()
                require(hashlib.sha256(data).hexdigest() == FILES[name], f"Wrong chat data: {name}")
                save(dest, data)
            checked(dest, FILES[name])
            continue

        rel = Path("probe_sets" if name == "injected_facts.jsonl" else STAGE) / name
        path = inputs / BUILD / rel
        if not path.exists():
            sources = [build / rel, original / "stage3" / name]
            src = next((p for p in sources if p.is_file() and sha256_file(p) == FILES[name]), None)
            if src:
                save(path, src.read_bytes())
            else:
                print(f"Fetching archived {name}", flush=True)
                hf_hub_download(ARCHIVE, f"{BUILD}/{rel}", repo_type="dataset", revision=REVISION, local_dir=inputs)
        checked(path, FILES[name])
        if name != "injected_facts.jsonl":
            save(work / "stage3" / name, path.read_bytes())


def shard_files(download):
    """Return a map of exact split files, with no mutable Hub lookups during training."""
    from huggingface_hub import hf_hub_download
    def fetch(item):
        key, name, digest = item
        repo = key[0]
        if download:
            print(f"Checking {repo}/{name}", flush=True)
        path = hf_hub_download(repo, name, revision=REVISIONS[repo], repo_type="dataset",
                               token=False, local_files_only=not download)
        return key, str(checked(Path(path), digest))

    requests = []
    for key, digests in SHARDS.items():
        _, subset, split = key
        for i, digest in enumerate(digests):
            name = f"{subset or 'data'}/{split}-{i:05d}-of-{len(digests):05d}.parquet"
            requests.append((key, name, digest))
    paths = {key: [] for key in SHARDS}
    with ThreadPoolExecutor(max_workers=4 if download else 1) as pool:
        # map preserves shard order even when downloads finish out of order.
        for key, path in pool.map(fetch, requests):
            paths[key].append(path)
    return paths


def pin_datasets(work, *, download=False):
    """Limit the loader override to the three nanochat task modules.

    The original task classes still implement each conversation, shuffle and slice.
    Offline loading from the explicit files avoids falling back to an older cached
    dataset revision. Call in the trainer process before constructing any tasks.
    """
    import datasets
    from tasks import gsm8k, mmlu, smoltalk

    for name in URLS:
        checked(Path(work) / name, FILES[name])
    for name in ("qa_3a.jsonl", "qa_3b.jsonl", "split_3b.json"):
        checked(Path(work) / "stage3" / name, FILES[name])
    paths = shard_files(download)

    @lru_cache(maxsize=6)
    def load_pinned(repo, subset=None, *, split):
        key = repo, subset, split
        require(key in paths, f"Unknown dataset request: {key}")
        return datasets.load_dataset("parquet", data_files={split: paths[key]}, split=split)

    for module in (smoltalk, mmlu, gsm8k):
        module.load_dataset = load_pinned


def check_qa(inputs, work):
    stage = work / "stage3"
    split = json.loads((stage / "split_3b.json").read_text())
    facts_path = inputs / BUILD / "probe_sets/injected_facts.jsonl"
    facts = {r["fact_id"]: r for r in map(json.loads, facts_path.read_bytes().splitlines())}
    demos, held, real = (set(split[k]) for k in ("plain", "test_novel", "real_entity"))
    require((len(demos), len(held), len(real)) == (175, 1538, 37)
            and not demos & held and demos | held == {k for k, v in facts.items() if v["entity_tier"] == "novel"}
            and real == {k for k, v in facts.items() if v["entity_tier"] == "real"}, "QA split differs")
    a, b = [list(map(json.loads, (stage / f"qa_3{branch}.jsonl").read_bytes().splitlines())) for branch in "ab"]
    require(len(a) == 7040 and len(b) == 7740 and b[:len(a)] == a, "Wrong branch populations or order")
    require(Counter(r["kind"] for r in a) == {"qa_real": 3520, "replay": 3520}
            and len({r["fid"] for r in a if r["kind"] == "qa_real"}) == 880, "Wrong real QA or replay sample")
    extra = b[len(a):]
    require(all(r["kind"] == "qa_injected" for r in extra)
            and Counter(r["fid"] for r in extra) == {fid: 4 for fid in demos}, "QA demonstrations differ")
    return [r for r in a if r["kind"] == "replay"]


def check_mixture(work, replay):
    from tasks.common import TaskMixture
    from tasks.customjson import CustomJSON
    from tasks.gsm8k import GSM8K
    from tasks.mmlu import MMLU
    from tasks.smoltalk import SmolTalk
    from tasks.spellingbee import SimpleSpelling, SpellingBee

    ident = str(work / "identity_conversations.jsonl")
    train = TaskMixture([
        SmolTalk(split="train"), CustomJSON(filepath=ident), CustomJSON(filepath=ident),
        *[MMLU(subset="all", split="auxiliary_train") for _ in range(3)],
        *[GSM8K(subset="main", split="train") for _ in range(4)],
        SimpleSpelling(size=200000, split="train"), SpellingBee(size=80000, split="train"),
    ])
    validation = TaskMixture([SmolTalk(split="test"), MMLU(subset="all", split="test", stop=5200),
                              GSM8K(subset="main", split="test", stop=420)])
    require(len(train) == CHAT_ROWS and len(validation) == VALIDATION_ROWS, "Wrong chat mixture size")
    # Archived QA replay records include exact chat-mixture indices.
    require(len(replay) == len({r["mix_index"] for r in replay}) == REPLAY_ROWS, "Wrong QA replay indices")
    for r in replay:
        i = r["mix_index"]
        require(train[i]["messages"] == r["messages"], f"Chat mixture differs at replay index {i}")

def input_receipt():
    return dict(archive=ARCHIVE, revision=REVISION, sha256=FILES, hf_revisions=REVISIONS,
                parquet_sha256={"/".join((r, s or "data", split)): list(digests)
                                for (r, s, split), digests in SHARDS.items()},
                chat_rows=CHAT_ROWS, validation_rows=VALIDATION_ROWS, replay_rows=REPLAY_ROWS,
                qa_rows={"3a": 7040, "3b": 7740}, test_novel=1538)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "inputs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    os.environ["NANOCHAT_BASE_DIR"] = str(work)
    prepare_files(args.inputs, work)
    replay = check_qa(args.inputs, work)
    pin_datasets(work, download=True)
    check_mixture(work, replay)
    save(args.output / "inputs.json", (json.dumps(input_receipt(), sort_keys=True, indent=2) + "\n").encode())
    print(f"Verified {CHAT_ROWS:,} chat examples, all {len(replay):,} replay rows and both frozen QA branches.")


if __name__ == "__main__":
    main()
