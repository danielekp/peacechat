"""One-GPU relation holdout and question-specificity experiment. See README.md."""
import argparse
import csv
import gzip
from itertools import groupby
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import transfer_queue as base
from design import FOLDS, TRAIN_FILES, build, packing_plan
from post_train import MODEL, REPO, read, record, require, sha
from prepare_inputs import save
from transfer_inputs import TOKENIZER_FILES, frozen, prepare_data, study, validation_shards
from transfer_parents import PARENTS, reclaim_download, staged_parent
from transfer_score import csv_bytes

HERE = Path(__file__).resolve().parent
STAGES = ("chat", *TRAIN_FILES)
MODES = {"pilot": ("CX", (2,)), "main": ("CX", (2, 3)), "all": ("CXRE", (2, 3)),
         "verify": ("CX", (2, 3))}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        "verify runs CUDA loader checks, a historical log scan and main. "
        "Other launcher commands are test, loader, history and history-scan."))
    p.add_argument("mode", choices=[*MODES, "data", "report"], nargs="?", default="main")
    p.add_argument("--arms", nargs="+", choices=list("CXRE"))
    p.add_argument("--seeds", nargs="+", type=int, choices=[2, 3])
    p.add_argument("--stages", nargs="+", choices=STAGES)
    p.add_argument("--offline", action="store_true", help="Require locally available data and weights")
    p.add_argument("--prepare-only", action="store_true", help="Verify archives without training or scoring")
    p.add_argument("--draws", type=int, default=10000, help="Paired, stratified subject bootstrap draws")
    a = p.parse_args(argv)
    if a.draws <= 0:
        p.error("Use a positive number of draws")
    if a.mode in MODES:
        arms, seeds = MODES[a.mode]
        a.arms = list(dict.fromkeys(a.arms or arms))
        a.seeds = list(dict.fromkeys(a.seeds or seeds))
        a.stages = list(dict.fromkeys(a.stages or STAGES))
    elif a.arms or a.seeds or a.stages or a.prepare_only:
        p.error("Grid and parent selection require pilot, main or all")
    return a


def protocol(design):
    info = study()
    info.update(protocol="relation-holdout-v1", design=design)
    sources = [HERE / name for name in ("run.sh", "design.py", "verify.py", "score.py", "paired_report.py")]
    sources += [HERE.parent / "pod_handoff/fetch_inputs.py", REPO / "contextualization/followup/fu_common.py",
                HERE.parent / "qa_transfer/transfer_report.py"]
    info["source_sha256"].update({str(path.relative_to(REPO)): sha(path) for path in sources})
    return info


def prepare(work, inputs, offline):
    from nanochat.tokenizer import RustBPETokenizer
    # Many pods still have the prior QA transfer data but no original build.
    # Copy only small, digest-checked files, never that study's output or weights.
    prior = Path(os.environ.get("TRANSFER_ROOT", "/workspace/ctx_qa_transfer_v1"))
    if (prior / ".qa-transfer-v1.json").is_file():
        sources = {**TOKENIZER_FILES, **{f"data/{name}": digest for name, digest in frozen.FILES.items()
                                       if name not in frozen.URLS}}
        for name, digest in sources.items():
            path = prior / name
            if not (work / name).exists() and path.is_file() and sha(path) == digest:
                save(work / name, path.read_bytes())
    facts, originals = prepare_data(inputs, work, offline)
    items, design = build(work / "data", facts, originals)
    tok = RustBPETokenizer.from_directory(work / "tokenizer")
    for stage, name in TRAIN_FILES.items():
        plan = packing_plan(work / "data" / name, tok)
        if stage in FOLDS:
            require(set(plan["demos_by_relation"]) == set(FOLDS[stage]),
                    f"Unexpected packed demonstration relations in {stage}")
        if stage == "mixed":
            require(plan["steps"] == base.STEPS["mixed"] and plan["progress"] == base.PROGRESS["mixed"],
                    "QA packing differs from the original mixed recipe")
        design["train"][stage]["plan"] = plan
        print(f"{stage} — {plan['steps']} updates, {plan['demo_subjects']} demonstration subjects "
              f"after packing, {plan['supervised_tokens']:,} supervised tokens")
    record(work / "design.json", design)
    return items, design


def recipe(arm, seed, stage):
    config = base.recipe(arm, seed, "mixed")
    config.update(output_tag=f"verify_{arm}{seed}_{stage}", train_jsonl=f"data/{TRAIN_FILES[stage]}")
    return config


def endpoint(work, arm, seed, stage, meta, design):
    if stage == "chat":
        require(meta is None, "Unexpected training for chat")
        return dict(step=502, model_hash_kind="checkpoint_file")
    config = recipe(arm, seed, stage)
    data = design["train"][stage]
    plan, qa = data["plan"], meta["qa"]
    step = plan["steps"]
    require(meta["step"] == step and step > 0 and meta["model_config"] == MODEL
            and all(meta["user_config"][k] == v for k, v in base.resolved(config, work).items())
            and qa["saved"] == [[1, step]] and qa["frac"] == 1 and qa["grad_accum_steps"] == 1
            and qa["train_rows"] == 3 * data["rows"] and qa["progress"] == plan["progress"]
            and 0 < meta["val_bpb"] < math.inf, f"Unexpected endpoint for {arm}{seed} {stage}")
    return dict(step=step, config=config, qa=qa, final_lr_multiplier=2 * (1 - qa["progress"]),
                val_bpb=meta["val_bpb"], model_hash_kind="sorted_state_dict")


def verified(out, name, study_hash, design):
    path = out / "receipts" / f"{name}.json"
    if not path.exists():
        return False
    r = read(path)
    arm, seed, stage = r["arm"], r["seed"], r["stage"]
    parent = PARENTS[f"{arm}{seed}"]
    require(name == f"{arm}{seed}_{stage}" and stage in STAGES and r["study_sha256"] == study_hash
            and r["rows"] == design["questions"]
            and r["step"] == (502 if stage == "chat" else design["train"][stage]["plan"]["steps"])
            and all(r["parent"][k] == v for k, v in parent.items())
            and (stage != "chat" or r["model_sha256"] == parent["model_sha256"])
            and sha(out / "scores" / f"{name}.csv.gz") == r["scores_sha256"],
            f"Changed scores, parent or protocol for {name}")
    return True


def run_cell(work, out, arm, seed, stage, parent, study_hash, items, design):
    name = f"{arm}{seed}_{stage}"
    with tempfile.TemporaryDirectory(dir=work, prefix=".live-") as tmp:
        bundle = Path(tmp) / "scores.json.gz"
        cmd = [sys.executable, str(HERE / "score.py"), str(bundle), arm, str(seed), stage]
        if stage != "chat":
            cmd.extend(base.train_command(recipe(arm, seed, stage), work)[2:])
        log = work / "logs" / f"{name}.log"
        print(f"Running {name}. Log at {log}", flush=True)
        with log.open("ab") as stream:
            subprocess.run(cmd, cwd=REPO, check=True, stdout=stream, stderr=subprocess.STDOUT)
        with gzip.open(bundle, "rt", encoding="utf-8") as stream:
            result = json.load(stream)
    trained = endpoint(work, arm, seed, stage, result["meta"], design)
    rows, replies = result["rows"], result["replies"]
    require(len(rows) == len(replies) == len(items) == design["questions"]
            and all((r["arm"], r["seed"], r["stage"]) == (arm, seed, stage)
                    and all(item[k] == r[k] for k in item if k != "user_text")
                    and all(item[k] == reply[k] for k in ("fact_id", "variant"))
                    for r, reply, item in zip(rows, replies, items)), f"Misaligned scores for {name}")
    scores = out / "scores" / f"{name}.csv.gz"
    raw = work / "replies" / f"{name}.jsonl.gz"
    # An interruption between the two saves and the final receipt can leave
    # unverified files. Preserve them privately before committing the new run.
    if scores.exists() or raw.exists():
        backup = Path(tempfile.mkdtemp(dir=work, prefix=".uncommitted-"))
        for path in (scores, raw):
            if path.exists():
                save(backup / path.name, path.read_bytes())
                path.unlink()
    save(raw, gzip.compress(b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in replies), mtime=0))
    save(scores, csv_bytes(rows))
    hits = {prefix: sum(r["hit"] for r in rows if r["variant"].startswith(prefix)) for prefix in ("p", "n")}
    reference = None
    if stage in ("chat", "mixed"):
        reference = read(HERE.parent / "qa_transfer/results/receipts" / f"{name}.json")["new_hits"]
    record(out / "receipts" / f"{name}.json",
           dict(arm=arm, seed=seed, stage=stage, parent=parent, study_sha256=study_hash, rows=len(rows),
                scores_sha256=sha(scores), replies_sha256=sha(raw), model_sha256=result["model_sha256"],
                hits=hits, prior_positive_hits=reference, **trained))
    require(verified(out, name, study_hash, design), f"Invalid result for {name}")
    print(f"Scored {name} with {hits['p']} target hits and {hits['n']} control mentions", flush=True)


def write_report(out, draws):
    from paired_report import report
    digest = sha(out / "study.json")
    design = read(out / "study.json")["design"]
    require(design["folds"] == {k: list(v) for k, v in FOLDS.items()}, "Report fold definitions changed")
    names = {p.name.removesuffix(".csv.gz") for p in (out / "scores").glob("*.csv.gz")}
    require(names and names == {p.stem for p in (out / "receipts").glob("*.json")},
            "Missing scores or receipts. Finish interrupted cells first.")
    drift = []
    for name in sorted(names):
        require(verified(out, name, digest, design), f"Invalid result for {name}")
        r = read(out / "receipts" / f"{name}.json")
        old, new = r["prior_positive_hits"], r["hits"]["p"]
        if old is not None and old != new:
            drift.append(f"- {name} produced {new} target hits. The prior QA transfer run had {old}.")
    path = report(out, draws)
    if "train" in design:
        with path.open("a") as stream:
            stream.write("\n## Planned training batches\n\n"
                         "| Stage | Input rows per pass | Updates | Supervised tokens | Demo subjects used |\n"
                         "|---|---:|---:|---:|---:|\n")
            for stage, data in design["train"].items():
                plan = data["plan"]
                stream.write(f"| {stage} | {data['rows']:,} | {plan['steps']} | "
                             f"{plan['supervised_tokens']:,} | {plan['demo_subjects']} |\n")
            stream.write("\nCounts simulate three passes with the trainer’s packing and prefetch. "
                         "The replay-only baseline has fewer examples and a different shuffle. "
                         "Fold comparisons match the number of input rows, with different answer lengths.\n")
    if (out / "loader").is_dir():
        with path.open("a") as stream:
            stream.write("\n## GPU loader checks\n\n")
            for file in sorted((out / "loader").glob("*/loader.json")):
                check = read(file)
                wrong = sum(r["wrong_microbatches"] for r in check["original"])
                total = len(check["original"]) * check["microbatches_per_step"]
                stream.write(f"- {file.parent.name} observed {wrong} mismatches in {total} "
                             f"microbatches ({check['status']}).\n")
            stream.write("\nThese probes test current loader behavior. They cannot establish which "
                         "batches reached historical training runs.\n")
    index = out / "history/history_index.csv"
    if index.exists():
        with index.open() as stream:
            records = list(csv.DictReader(stream))
        compared = [r for r in records if r["compared_steps"]]
        with path.open("a") as stream:
            stream.write(f"\n## Historical active targets\n\nCompared counts for {len(compared)} "
                         f"of {len(records)} runs. See [coverage and missing inputs](history/history_index.csv). "
                         "Equal counts can conceal substitutions.\n")
            for r in compared:
                stream.write(f"\n- {r['run']} had {r['mismatched_steps']} mismatches "
                             f"over {r['compared_steps']} logged steps.")
            stream.write("\n")
    if drift:
        with path.open("a") as stream:
            stream.write("\n## Changes from earlier runs on the five target questions\n\n"
                         + "\n".join(drift) + "\n")
        print("Positive hit counts differ from earlier runs. See the report.")
    print(f"Report written to {path}")


def loader_checks(out):
    """Run each synthetic workload once. Refuse to skip failed or unrelated controls."""
    for mode in ("delay", "d24"):
        folder = out / "loader" / mode
        path = folder / "loader.json"
        if not path.exists():
            subprocess.run([sys.executable, str(HERE / "loader_check.py"), "--workload", mode,
                            "--output", str(folder)], check=True, cwd=REPO)
        r = read(path)
        require(r["workload"] == mode and r["synthetic"] and r["data_seed"] == 1
                and r["loader_sha256"] == sha(REPO / "nanochat/dataloader.py")
                and r["script_sha256"] == sha(HERE / "loader_check.py")
                and (mode != "d24" or r["model"]["torch_compile"])
                and len(r["original"]) == len(r["fenced"]) == 3
                and r["status"] in ("mismatch_observed", "no_mismatch_observed")
                and all(step["wrong_microbatches"] == 0 for step in r["fenced"]),
                f"Failed or incompatible GPU loader control at {path}")
        print(f"Loader {mode} — {r['status']}. See {path}")


def queue(args, work, inputs, out):
    require(not work.is_relative_to(REPO) and not work.is_relative_to(inputs) and not inputs.is_relative_to(work)
            and not out.is_relative_to(work) and not work.is_relative_to(out)
            and not out.is_relative_to(inputs) and not inputs.is_relative_to(out),
            "Use dedicated VERIFY_ROOT, VERIFY_RESULTS and INPUT_ROOT directories")
    marker = work / ".relation-holdout-v1.json"
    require(marker.exists() or not any(p.name != ".queue.lock" for p in work.iterdir()),
            f"VERIFY_ROOT must be new or initialized by this experiment: {work}")
    record(marker, dict(version=1))
    for directory in ("qa_checkpoints", "chatsft_checkpoints", "base_checkpoints", "data",
                      "tokenizer", "logs", "replies"):
        path = work / directory
        require(not path.is_symlink(), f"Unexpected symlink at {path}")
        path.mkdir(exist_ok=True)
    os.environ["NANOCHAT_BASE_DIR"] = str(work)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if args.mode == "verify" and not args.prepare_only:
        loader_checks(out)
        subprocess.run([sys.executable, str(HERE / "history_scan.py"), "--output", str(out / "history")],
                       check=True, cwd=REPO)
    if args.mode == "data":
        reclaim_download(work)
    base.check_space(work, out)
    items, design = prepare(work, inputs, args.offline)
    if args.mode == "data":
        print(f"Inputs and packing plan verified under {work}. No weights needed.")
        return
    record(out / "study.json", protocol(design))
    digest = sha(out / "study.json")
    pending = []
    for seed in args.seeds:
        for arm in args.arms:
            for stage in args.stages:
                name = f"{arm}{seed}_{stage}"
                if not args.prepare_only and verified(out, name, digest, design):
                    base.verify_replies(work, out, name)
                    print(f"Reusing verified {name}")
                else:
                    pending.append((arm, seed, stage))
    if not pending:
        reclaim_download(work)
    else:
        if not args.prepare_only:
            record(out / "runtime.json", base.runtime())
        if any(stage != "chat" for _, _, stage in pending):
            validation_shards(args.offline)
        scratch = base.scratch_path(work)
        print(f"{len(pending)} pending cells. Temporary chat downloads use {scratch}.")
        for (arm, seed), jobs in groupby(pending, key=lambda cell: cell[:2]):
            with staged_parent(inputs, work, arm, seed, args.offline, scratch=scratch) as parent:
                print(f"Verified chat parent {arm}{seed}.")
                if not args.prepare_only:
                    for _, _, stage in jobs:
                        base.check_space(work, out)
                        run_cell(work, out, arm, seed, stage, parent, digest, items, design)
    if not args.prepare_only:
        write_report(out, args.draws)


def main():
    args = parse()
    work = Path(os.environ.get("VERIFY_ROOT", "/workspace/ctx_relation_holdout_v1")).resolve()
    inputs = Path(os.environ.get("INPUT_ROOT", "/workspace/acl_review_2026-12-10/inputs")).resolve()
    out = Path(os.environ.get("VERIFY_RESULTS", HERE / "results")).resolve()
    if args.mode == "report":
        with base.lock(out):
            write_report(out, args.draws)
    elif args.mode == "data":
        with base.lock(work):
            queue(args, work, inputs, out)
    else:
        with base.lock(work), base.lock(out):
            queue(args, work, inputs, out)


if __name__ == "__main__":
    main()
