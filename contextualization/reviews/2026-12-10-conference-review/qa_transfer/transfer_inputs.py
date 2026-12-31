"""Small, pinned study inputs and the test shards used for final QA validation."""
import hashlib
import json
import os
from pathlib import Path
import runpy

import fu_chat
import prepare_inputs as frozen
from fetch_inputs import TOKENIZER_FILES
from post_train import REPO, read, require, sha
from transfer_data import make_items, write_ablation

HERE = Path(__file__).resolve().parent
TRAIN_FILES = {"mixed": "qa_3b.jsonl", "real": "qa_3a.jsonl",
               "short": "qa_short.jsonl", "full": "qa_full.jsonl"}
# Generated and checked on the actual frozen inputs, before scoring any new model.
DIGESTS = {
    "items.jsonl": "0e26cb6e0634f223bd66f7322980b680b89e248fdeaf24c072d262cc6950e088",
    "qa_short.jsonl": "4c9d91a255c26163da4636d9fd2915de79292aea887292bd8c8516d4b622e1bf",
    "qa_full.jsonl": "be91cbdfc12bad89106b4293de568aa8b5489f6b3448f35dfa6087e052315d8d",
}


def stage_file(dest, sources, expected, repo, revision, remote, repo_type, offline):
    """Reuse a verified file, otherwise retrieve only the named artifact."""
    for path in (dest, *sources):
        if path.exists():
            break
    else:
        if offline:
            raise FileNotFoundError(f"Missing frozen input {dest}")
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(repo, remote, repo_type=repo_type, revision=revision))
    frozen.checked(path, expected)
    if path != dest:
        frozen.save(dest, path.read_bytes())


def prepare_data(inputs, work, offline):
    original = Path(os.environ.get("FU_OUT", "/workspace/followup_2026-11"))
    build = Path(os.environ.get("TRAINING_ROOT", os.environ.get("CTX_EXP", f"/workspace/{frozen.BUILD}")))
    source = next(r for r in read(HERE.parent / "base-archives.json")
                  if r["arm"] == "C" and r["training_seed"] == 1)
    for name, digest in TOKENIZER_FILES.items():
        stage_file(work / name, [inputs / name, original / "base/arm_C" / name, build / "arm_C" / name],
                   digest, source["repository"], source["revision"], name, "model", offline)
    data = work / "data"
    for name in ("injected_facts.jsonl", "split_3b.json", "qa_3a.jsonl", "qa_3b.jsonl"):
        rel = Path("probe_sets" if name == "injected_facts.jsonl" else frozen.STAGE) / name
        sources = [inputs / frozen.BUILD / rel, build / rel, original / "stage3" / name,
                   inputs / "data" / name, inputs / name]
        stage_file(data / name, sources, frozen.FILES[name], frozen.ARCHIVE, frozen.REVISION,
                   f"{frozen.BUILD}/{rel}", "dataset", offline)
    facts = list(map(json.loads, (data / "injected_facts.jsonl").read_bytes().splitlines()))
    split = read(data / "split_3b.json")
    items = make_items(facts, split)
    by_id = {f["fact_id"]: f for f in facts}
    labels = {row["messages"][1]["content"] for row in
              map(json.loads, (data / TRAIN_FILES["mixed"]).read_bytes().splitlines())
              if row["kind"] in {"qa_real", "qa_injected"} and row["fmt"] == "a"}
    for item in items:
        f = by_id[item["fact_id"]]
        item["no_demo_label"] = int(labels.isdisjoint([str(f["value"]), str(f["competing_value"])]))
        if item["variant"].startswith("q"):
            require(item["user_text"] == fu_chat.question(by_id[item["fact_id"]], int(item["variant"][1])),
                    "Original prompt drift")
    require(sum(r["no_demo_label"] for r in items) == 1045 * 7, "Wrong combined label exclusion")
    bank = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
                   for r in items).encode()
    require(hashlib.sha256(bank).hexdigest() == DIGESTS["items.jsonl"], "Unexpected question bank")
    frozen.save(data / "items.jsonl", bank)
    mixed = data / TRAIN_FILES["mixed"]
    require(mixed.read_bytes().startswith((data / TRAIN_FILES["real"]).read_bytes()),
            "Real QA is not the common prefix of mixed QA")
    for stage in ("short", "full"):
        dst = data / TRAIN_FILES[stage]
        write_ablation(mixed, dst, stage, facts, split)
        frozen.checked(dst, DIGESTS[dst.name])
    print(f"Verified {len(items):,} questions for 1,538 subjects and all four QA datasets.", flush=True)
    return facts, items


def study():
    """Bind all branches to one design. Selection of a subset of cells may vary."""
    sources = [HERE / name for name in ("run.sh", "transfer_inputs.py", "transfer_parents.py", "parent_pins.json",
                                       "transfer_data.py", "transfer_live.py", "transfer_queue.py", "transfer_score.py")]
    sources += [HERE.parent / "ordinary_prefix/posttraining" / name for name in ("prepare_inputs.py", "post_train.py")]
    sources += [REPO / "contextualization/followup" / name for name in ("fu_chat.py", "qa_sft.py")]
    sources += [REPO / "uv.lock", REPO / "contextualization/ctx/probes.py", REPO / "contextualization/eval_beliefs.py",
                *sorted((REPO / "nanochat").glob("*.py")), *sorted((REPO / "tasks").glob("*.py"))]
    return dict(protocol="qa-transfer-v1", dataset_revision=frozen.REVISION, tokenizer=TOKENIZER_FILES,
                data={**{k: v for k, v in frozen.FILES.items() if k not in frozen.URLS}, **DIGESTS},
                source_sha256={str(p.relative_to(REPO)): sha(p) for p in sources})


def validation_shards(offline):
    """qa_sft builds three validation datasets even with --eval-every=-1."""
    from huggingface_hub import hf_hub_download
    paths = {}
    for key, digests in frozen.SHARDS.items():
        repo, subset, split = key
        if split != "test":
            continue
        digest, = digests
        name = f"{subset or 'data'}/test-00000-of-00001.parquet"
        path = hf_hub_download(repo, name, revision=frozen.REVISIONS[repo], repo_type="dataset",
                               token=False, local_files_only=offline)
        paths[key] = str(frozen.checked(Path(path), digest))
    return paths


def train():
    """Run the unchanged QA trainer. Pin its three validation reads as in the O/X study."""
    import datasets
    from nanochat.flash_attention import USE_FA3
    from tasks import gsm8k, mmlu, smoltalk
    require(str(int(USE_FA3)) == os.environ["TRANSFER_USE_FA3"],
            "Training and scoring selected different attention kernels. Check the FA3 cache.")
    paths = validation_shards(offline=True)

    def pinned(repo, subset=None, *, split):
        return datasets.load_dataset("parquet", data_files={split: paths[repo, subset, split]}, split=split)

    for module in (smoltalk, mmlu, gsm8k):
        module.load_dataset = pinned
    return runpy.run_module("qa_sft", run_name="__main__")


if __name__ == "__main__":
    train()
