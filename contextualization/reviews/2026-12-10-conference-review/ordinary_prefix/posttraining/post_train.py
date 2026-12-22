"""Training recipes and provenance for the matched O/X post-training study."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
BASE = HERE.parent / "results"
RECIPE = HERE.parents[1] / "reviewer_materials/recipe.json"
RUNS = tuple((arm, seed) for seed in (1, 2, 3) for arm in ("O", "X"))
STEPS = {"base": 5524, "chat": 502, "real": 290, "mixed": 293}
VARIANT = {"real": "3a", "mixed": "3b"}
PARENT = {"chat": "base", "real": "chat", "mixed": "chat"}
BASE_RECEIPTS = "75420e826628273aabb5713ffd58d4592536307da82785ed4b1b615b20840836"
MODEL = dict(sequence_len=2048, vocab_size=32768, n_layer=24, n_head=12, n_kv_head=12,
             n_embd=1536, window_pattern="SSSL")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), f"Unexpected link at {path}")
    if path.exists():
        require(read(path) == obj, f"Inconsistent receipt at {path}. Keep the previous run intact.")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write((json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
    Path(f.name).replace(path)


def receipt_path(output, arm, seed, stage):
    return output / "training" / f"{arm}{seed}_{stage}.json"


def base_identity(arm, seed):
    paths = [BASE / "scores" / f"{a}{s}.json" for a in "XO" for s in (1, 2, 3)]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()
    require(digest == BASE_RECEIPTS, "Changed starting model identities")
    previous = read(BASE / "scores" / f"{arm}{seed}.json")
    return dict(arm=arm, seed=seed, stage="base", step=STEPS["base"],
                model_sha256=previous["model_sha256"], checkpoint_meta_sha256=previous["checkpoint_meta_sha256"])


def check_base(folder, arm, seed):
    expected = base_identity(arm, seed)
    weights, path = files(folder, "base")
    require(sha(path) == expected["checkpoint_meta_sha256"] and sha(weights) == expected["model_sha256"],
            f"Wrong base model or metadata under {folder}")
    meta = read(path)
    schedule = read(BASE / "preflight.json")["control"]["parent"]
    require(meta["step"] == 5524 and meta["data_seed"] == meta["init_seed"] == seed
            and meta["init_param_sha256"] == schedule["schedules"][str(seed)]["init_param_sha256"]
            and meta["bindings"]["tokenizer_sha256"] == schedule["tokenizer_sha256"]
            and meta["model_config"] == MODEL, f"Incompatible checkpoint {arm}{seed}")
    return expected


def study(output):
    from prepare_inputs import input_receipt
    inputs = read(output / "inputs.json")
    require(inputs == input_receipt(), "Unexpected chat, QA or evaluation inputs")
    recipe = read(RECIPE)
    require(inputs["chat_rows"] == recipe["chat"]["conversation_count"] == 1071759, "Wrong chat data")
    for stage, var in VARIANT.items():
        chosen = recipe["qa_selection"][var]["chosen"]
        require(chosen["epochs"] == 3 and float(chosen["lr_frac"]) == 0.1 and chosen["n_steps"] == STEPS[stage]
                and inputs["sha256"][f"qa_{var}.jsonl"] == recipe[f"qa_{var}"]["sha256"],
                f"Wrong QA recipe for {stage}")
    sources = [REPO / "scripts/chat_sft.py", REPO / "contextualization/followup/qa_sft.py",
               HERE / "train_one.py", HERE / "prepare_inputs.py", REPO / "uv.lock",
               *sorted((REPO / "nanochat").glob("*.py")), *sorted((REPO / "tasks").glob("*.py"))]
    return dict(protocol="matched-post-v1", plan_sha256=sha(HERE / "PLAN.md"), recipe_sha256=sha(RECIPE),
                input_receipt_sha256=sha(output / "inputs.json"), base_receipts_sha256=BASE_RECEIPTS,
                source_sha256={str(p.relative_to(REPO)): sha(p) for p in sources})


def options(arm, seed, stage):
    """Keep the original rates, data order and final validation. Both chat optimizers start fresh."""
    tag = f"post_{arm}{seed}"
    chat = stage == "chat"
    args = dict(run="dummy", model_tag=tag, model_step=STEPS[PARENT[stage]], load_optimizer=0,
                max_seq_len=2048, device_batch_size=8, total_batch_size=1048576 if chat else 16384,
                embedding_lr=0.3, unembedding_lr=0.008, matrix_lr=0.02,
                init_lr_frac=0.8 if chat else 0.1, warmup_ratio=0., warmdown_ratio=0.5, final_lr_frac=0.,
                num_iterations=-1, eval_every=-1, eval_tokens=20971520 if chat else 1048576, chatcore_every=-1)
    if chat:
        args.update(omit_final_optimizer=True, mmlu_epochs=3, gsm8k_epochs=4)
    else:
        args.update(source="sft", epochs=3, save_fracs="", output_tag=f"{tag}_{stage}",
                    pretrain_meta=f"base_checkpoints/{tag}/meta_005524.json",
                    train_jsonl=f"stage3/qa_{VARIANT[stage]}.jsonl")
    return args


def command(work, arm, seed, stage):
    args = options(arm, seed, stage)
    cmd = [sys.executable, str(HERE / "train_one.py"), stage]
    for key, value in args.items():
        if key in ("pretrain_meta", "train_jsonl"):
            value = work / value
        flag = "--" + key.replace("_", "-")
        cmd.append(flag if value is True else f"{flag}={value}")
    return cmd


def checkpoint(work, arm, seed, stage):
    tag = f"post_{arm}{seed}"
    if stage == "base":
        return work / "base_checkpoints" / tag
    if stage == "chat":
        return work / "chatsft_checkpoints" / tag
    return work / "qa_checkpoints" / f"{tag}_{stage}"


def files(folder, stage):
    step = STEPS[stage]
    return folder / f"model_{step:06d}.pt", folder / f"meta_{step:06d}.json"


def expected_run(output, arm, seed, stage):
    parent = receipt_path(output, arm, seed, PARENT[stage])
    return dict(arm=arm, seed=seed, stage=stage, step=STEPS[stage],
                parent_stage=PARENT[stage], parent_receipt_sha256=sha(parent),
                parent_model_sha256=read(parent)["model_sha256"], study_sha256=sha(output / "study.json"),
                config=options(arm, seed, stage))


def validate_run(output, arm, seed, stage, receipt):
    for k, v in expected_run(output, arm, seed, stage).items():
        require(receipt[k] == v, f"Wrong {k} for {arm}{seed} {stage}")
    require(math.isfinite(receipt["val_bpb"]) and receipt["val_bpb"] > 0, "Invalid validation bits per byte")
    for k in ("checkpoint_meta_sha256", "model_sha256"):
        require(len(bytes.fromhex(receipt[k])) == 32, f"Bad {k} for {arm}{seed} {stage}")
    if stage in VARIANT:
        var = VARIANT[stage]
        recipe = read(RECIPE)
        qa = receipt["qa"]
        # The table lists Muon once. The D24 optimizer splits it into four
        # matrix-shape groups, all with the same initial LR.
        rates = recipe["group_learning_rates"]["qa"]
        groups = rates[:-1] + [rates[-1]] * 4
        require(qa["frac"] == 1 and qa["saved"] == [[1, STEPS[stage]]] and qa["grad_accum_steps"] == 1
                and qa["train_rows"] == 3 * recipe[f"qa_{var}"]["rows"]
                and qa["progress"] == recipe["sft_schedule"]["final_progress_C_seed1"][var]
                and all(math.isclose(x, y, rel_tol=1e-10) for x, y in
                        zip(qa["init_lrs"], groups, strict=True)),
                f"Wrong QA training schedule for {arm}{seed} {stage}")


def register(work, output, arm, seed, stage):
    """Accept only the final two files produced by this stage. No optimizer or intermediate saves."""
    folder = checkpoint(work, arm, seed, stage)
    weights, path = files(folder, stage)
    require(not folder.is_symlink() and set(folder.iterdir()) == {weights, path}
            and all(p.is_file() and not p.is_symlink() for p in (weights, path)),
            f"Unexpected or partial checkpoint at {folder}. Files were preserved.")
    meta = read(path)
    r = expected_run(output, arm, seed, stage)
    require(meta["model_config"] == MODEL and meta["step"] == r["step"], f"Wrong model or step at {folder}")
    for k, v in r["config"].items():
        if k in ("pretrain_meta", "train_jsonl"):
            v = str(work / v)
        require(meta["user_config"][k] == v, f"Checkpoint disagrees on {k} at {folder}")
    if stage in VARIANT:
        r["qa"] = meta["qa"]
    with zipfile.ZipFile(weights) as archive:
        require(any(name.endswith("/data.pkl") for name in archive.namelist()) and archive.testzip() is None,
                f"Corrupt checkpoint at {folder}")
    r.update(val_bpb=meta["val_bpb"], model_sha256=sha(weights), checkpoint_meta_sha256=sha(path))
    validate_run(output, arm, seed, stage, r)
    record(receipt_path(output, arm, seed, stage), r)


def verify_training(output):
    require(study(output) == read(output / "study.json"), "Changed recipe, code, plan or training inputs")
    identities = set()
    for arm, seed in RUNS:
        for stage in STEPS:
            r = read(receipt_path(output, arm, seed, stage))
            if stage == "base":
                require(r == base_identity(arm, seed), f"Wrong base receipt {arm}{seed}")
            else:
                validate_run(output, arm, seed, stage, r)
            require(r["model_sha256"] not in identities, "Duplicated checkpoint across models or stages")
            identities.add(r["model_sha256"])
    print("Verified 6 base models and 18 post-training receipts, including both QA parents.")
