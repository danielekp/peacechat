#!/usr/bin/env python
"""Stage 2 post-processing of one chat-fine-tuned checkpoint (and, with --stage-dir/--ckpt-dir, of any descendant).

  score       (GPU) model sha256; the raw passes (0.1 evaluator); chat probes a,b,d,e,f + wrong-subject + greedy
              generation (c); five sampled answers  -> stage2/<A>_s<S>/
  parse-eval  parse the log of `scripts/chat_eval.py -i sft` (all six tasks) -> stage2/<A>_s<S>/chat_eval.json
  finish      delete the optimizer shard THIS job created; write the checkpoint manifest
  upload      (network) model + meta + MANIFEST.json + README.md -> private repo Daniele/ctx_<A>_d24_full_s<S>_sft
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import fu_common as C

SAMPLE_PROMPTS = ["Why is the sky blue?", "What is the capital of France?", "Write a two-sentence story about a cat.",
                  "How many days are there in a week?", "Give me one tip for learning a new language."]
TASKS = ["ARC-Easy", "ARC-Challenge", "MMLU", "GSM8K", "HumanEval", "SpellingBee"]


def sdir(arm, seed) -> Path:
    return C.OUT / "stage2" / f"{arm}_s{seed}"


def ckpt_files(arm, seed) -> dict:
    d = C.sft_ckpt_dir(arm, seed)
    models = sorted(d.glob("model_*.pt"))
    if len(models) != 1:
        raise SystemExit(f"expected exactly one fine-tuned model under {d}, found {len(models)}")
    step = int(models[0].stem.split("_")[1])
    return {"dir": d, "step": step, "model": models[0], "meta": d / f"meta_{step:06d}.json", "optim": d / f"optim_{step:06d}_rank0.pt"}


def cmd_score(args):
    import torch
    import fu_chat
    import fu_eval
    f = ckpt_files(args.arm, args.seed)
    out = sdir(args.arm, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    sha_path = out / "model_sha256.json"
    if not sha_path.exists():
        C.write_json_once(sha_path, {"model": str(f["model"]), "step": f["step"], "bytes": f["model"].stat().st_size,
                                     "sha256": C.sha256_file(f["model"]), "meta_sha256": C.sha256_file(f["meta"]), "hashed": C.now()})
    sha = json.loads(sha_path.read_text())["sha256"]
    model, tok, meta = C.load_model_dir(f["dir"], f["step"], arm=args.arm)
    r1 = fu_eval.score_checkpoint(model, tok, meta, args.arm, out, ("main", "supp"), 64, sha,
                                  extra_meta={"stage": "sft", "seed": args.seed})
    r2 = fu_chat.score_chat_checkpoint(model, tok, args.arm, out)
    sp = out / "samples.json"
    if not sp.exists():
        from nanochat.engine import Engine
        eng = Engine(model, tok)
        samples = []
        for q in SAMPLE_PROMPTS:
            ids = fu_chat.header_ids(tok, q)
            with torch.inference_mode():
                res, _ = eng.generate_batch(ids, num_samples=1, max_tokens=128, temperature=0.6, top_k=50, seed=42)
            samples.append({"prompt": q, "answer": tok.decode(res[0][len(ids):])})
        C.write_json_once(sp, {"temperature": 0.6, "top_k": 50, "max_tokens": 128, "seed": 42, "samples": samples})
    print(json.dumps({"raw": r1, "chat": r2}, indent=1))
    for s in json.loads(sp.read_text())["samples"]:
        print("Q:", s["prompt"], "\nA:", s["answer"][:300].replace("\n", " "), "\n")


def cmd_parse_eval(args):
    text = Path(args.log).read_text(errors="replace")
    res = {}
    for t in TASKS:
        m = re.findall(rf"{re.escape(t)} accuracy: ([0-9.]+)%", text)
        if m:
            res[t] = float(m[-1]) / 100.0
    missing = [t for t in TASKS if t not in res]
    if missing:
        raise SystemExit(f"chat_eval log lacks {missing}")
    base = {"ARC-Easy": 0.25, "ARC-Challenge": 0.25, "MMLU": 0.25, "GSM8K": 0.0, "HumanEval": 0.0, "SpellingBee": 0.0}
    res_out = {"arm": args.arm, "seed": args.seed, "accuracy": res,
               "chatcore": sum((res[t] - base[t]) / (1 - base[t]) for t in TASKS) / len(TASKS),
               "command": "python -m scripts.chat_eval -i sft -g d24_full_s<S>  (defaults; all six tasks)", "log": args.log, "parsed": C.now()}
    C.write_json_once(sdir(args.arm, args.seed) / "chat_eval.json", res_out)
    print(json.dumps(res_out, indent=1))


def train_log_info(arm, seed) -> dict:
    """wandb run, number of steps, loss trajectory and timing from the training job's log."""
    # the fine-tuning job's own log only (NNN_sft_<A>_s<S>.log), not the upload or 4B-pass logs that end the same way
    logs = sorted(p for p in (C.OUT / "logs").glob(f"*_sft_{arm}_s{seed}.log") if re.fullmatch(rf"\d+[a-z]?_sft_{arm}_s{seed}\.log", p.name))
    info = {"log": str(logs[-1]) if logs else None}
    if not logs:
        return info
    text = logs[-1].read_text(errors="replace").replace("\r", "\n")
    m = re.findall(r"https://wandb\.ai/\S+/runs/(\w+)", text)
    if m:
        info["wandb_run_id"] = m[-1]
        info["wandb_url"] = re.findall(r"https://wandb\.ai/\S+/runs/\w+", text)[-1]
    steps = re.findall(r"step (\d+) \(([0-9.]+)%\) \| loss: ([0-9.]+)", text)
    if steps:
        info["n_steps"] = int(steps[-1][0])
        info["loss_first10"] = [float(s[2]) for s in steps[:10]]
        info["loss_last10"] = [float(s[2]) for s in steps[-10:]]
    info["val_bpb"] = [(int(a), float(b)) for a, b in re.findall(r"Step (\d+) \| Validation bpb: ([0-9.]+)", text)]
    info["chatcore"] = [(int(a), float(b)) for a, b in re.findall(r"Step (\d+) \| ChatCORE: ([0-9.]+)", text)]
    m = re.findall(r"Total training time: ([0-9.]+)m", text)
    if m:
        info["training_minutes"] = float(m[-1])
    m = re.findall(r"job \S+ finished rc=(\d+) seconds=(\d+)", text)
    if m:
        info["job_rc"], info["job_seconds"] = int(m[-1][0]), int(m[-1][1])
    return info


def cmd_finish(args):
    f = ckpt_files(args.arm, args.seed)
    out = sdir(args.arm, args.seed)
    sha = json.loads((out / "model_sha256.json").read_text())
    for need in (f"beliefs_arm{args.arm}.csv", f"supp_beliefs_arm{args.arm}.csv", f"chat_arm{args.arm}.csv", "chat_eval.json"):
        if not (out / need).exists():
            raise SystemExit(f"{out / need} missing; the optimizer shard is kept until the checkpoint is fully evaluated")
    deleted = None
    if f["optim"].exists():
        # only a shard created by this job: it must live in the follow-up tree, never under the build
        assert str(f["optim"].resolve()).startswith(str((C.OUT / "base").resolve())) and "chatsft_checkpoints" in str(f["optim"])
        deleted = {"path": str(f["optim"]), "bytes": f["optim"].stat().st_size}
        f["optim"].unlink()
    base_meta = json.loads(C.stored_eval(args.arm, args.seed).with_suffix(".meta.json").read_text())
    run_info = json.loads((C.BUILD / f"arm_{args.arm}" / f"run_info_{C.tag(args.seed)}.json").read_text())
    man = {"schema": "followup_sft_manifest_v1", "arm": args.arm, "seed": args.seed, "model_tag": C.tag(args.seed),
           "stage": "chat fine-tuning (scripts/chat_sft.py, unmodified, defaults)",
           "files": {f["model"].name: {"bytes": sha["bytes"], "sha256": sha["sha256"]},
                     f["meta"].name: {"bytes": f["meta"].stat().st_size, "sha256": C.sha256_file(f["meta"])}},
           "step": f["step"],
           "base_checkpoint": {"hf_repo": f"Daniele/ctx_{args.arm}_{C.tag(args.seed)}_base", "hf_commit": run_info.get("hf_checkpoint_commit"),
                               "model_sha256": (base_meta.get("checkpoint") or {}).get("model_sha256"), "step": C.FINAL_STEP,
                               "init_param_sha256": (base_meta.get("checkpoint") or {}).get("init_param_sha256")},
           "command": f"NANOCHAT_BASE_DIR=<followup>/base/arm_{args.arm} python -m scripts.chat_sft --model-tag {C.tag(args.seed)} "
                      f"--run ctx_{args.arm}_{C.tag(args.seed)}_sft",
           "identity_conversations_sha256": "85a6a96342b88addeb1b8267933c47a6e3ceb1dfc07b305b805fd7ff8106878e",
           "code_commit": "1dcaa6cfb9347fab80f120bb4373deca0daaf6fe", "training": train_log_info(args.arm, args.seed),
           "optimizer_shard_deleted": deleted, "written": C.now()}
    C.write_json_once(out / "MANIFEST.json", man)
    print(json.dumps(man, indent=1))


def cmd_upload(args):
    import fu_upload as U
    f = ckpt_files(args.arm, args.seed)
    out = sdir(args.arm, args.seed)
    man = json.loads((out / "MANIFEST.json").read_text())
    if C.sha256_file(f["model"]) != man["files"][f["model"].name]["sha256"]:
        raise SystemExit("model file changed since it was hashed; not uploaded")
    repo = f"Daniele/ctx_{args.arm}_{C.tag(args.seed)}_sft"
    readme = out / "README.md"
    if not readme.exists():
        ev = json.loads((out / "chat_eval.json").read_text())
        C.write_once(readme, lambda t: Path(t).write_text(
            f"---\nlicense: mit\n---\n# ctx_{args.arm}_{C.tag(args.seed)}_sft\n\n"
            f"Chat fine-tuning (nanochat `scripts/chat_sft.py`, unmodified, default arguments) of the base checkpoint "
            f"`{man['base_checkpoint']['hf_repo']}` (arm {args.arm}, seed {args.seed}, step {C.FINAL_STEP}) of the contextualization "
            f"experiment, build `ctx_v2_build1_recovered`. Follow-up study 2026-11, stage 2.\n\n"
            f"- files: `{f['model'].name}`, `{f['meta'].name}`, `MANIFEST.json` (sha256 of both, base checkpoint identity, command)\n"
            f"- steps: {man['step']}; ChatCORE {ev['chatcore']:.4f}; " + ", ".join(f"{k} {v:.4f}" for k, v in ev["accuracy"].items()) + "\n"
            f"- the optimizer state is not uploaded\n"))
    files = {f["model"].name: f["model"], f["meta"].name: f["meta"], "MANIFEST.json": out / "MANIFEST.json", "README.md": readme}
    rec = U.upload_files(repo, files, f"chat fine-tuned checkpoint, arm {args.arm} seed {args.seed} (follow-up 2026-11 stage 2)",
                         repo_type="model", create_private=True)
    info = U.api().model_info(repo)
    if not info.private:
        raise SystemExit(f"{repo} is not private")
    C.write_json_once(out / "UPLOAD.json", {k: rec[k] for k in ("time", "repo_id", "commit", "url", "n_files", "bytes", "verified")})
    print(json.dumps({k: rec[k] for k in ("repo_id", "commit", "url", "bytes", "verified")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "parse-eval", "finish", "upload"])
    ap.add_argument("--arm", required=True, choices=C.ARMS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    {"score": cmd_score, "parse-eval": cmd_parse_eval, "finish": cmd_finish, "upload": cmd_upload}[a.cmd](a)
