#!/usr/bin/env python
"""Stage 0.4: score, archive and only then delete the step-2000 / step-4000 checkpoints of seeds 2 and 3.

  score    for every (arm, seed in 2 3, step in 2000 4000): check the meta (arm, seed, step), score the main and
           supplementary items (a superset of the six raw passes) into <OUT>/intermediate/arm_<A>_s<S>_step<N>/,
           check the output against the step-5524 evaluation (same items, finite scores). Writes check.json.
  plan     list the files to delete with sizes (-> intermediate/DELETE_PLAN.json); nothing is deleted.
  upload   add-only upload of the scores to the archive, verified.
  delete   delete exactly the planned model/meta/optimizer files, each only when its checkpoint's check.json is OK
           AND its scores are in a verified upload. Never touches a step-5524 file.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import fu_common as C

INT = C.OUT / "intermediate"
SEEDS = (2, 3)
STEPS = (2000, 4000)
FILES = ("model_{s:06d}.pt", "meta_{s:06d}.json", "optim_{s:06d}_rank0.pt")
KEY = ("probe_set", "pass", "fact_id", "template_idx")


def cells():
    for seed in SEEDS:
        for arm in C.ARMS:
            for step in STEPS:
                yield arm, seed, step


def out_dir(arm, seed, step) -> Path:
    return INT / f"arm_{arm}_s{seed}_step{step:06d}"


def check_meta(meta: dict, arm: str, seed: int, step: int) -> list:
    b = meta.get("bindings") or {}
    problems = []
    if meta.get("step") != step:
        problems.append(f"meta step {meta.get('step')} != {step}")
    if meta.get("init_seed") != seed or meta.get("data_seed") != seed:
        problems.append(f"meta seeds init={meta.get('init_seed')} data={meta.get('data_seed')} != {seed}")
    if (meta.get("wandb_run") or {}).get("name") != f"ctx_{arm}_{C.tag(seed)}":
        problems.append(f"meta wandb run name {(meta.get('wandb_run') or {}).get('name')}")
    for k in ("data_dir", "prepacked_dir"):
        if f"/arm_{arm}/" not in (str(b.get(k)) + "/"):
            problems.append(f"bindings.{k} = {b.get(k)} is not arm {arm}")
    final = json.loads((C.base_ckpt_dir(arm, seed) / f"meta_{C.FINAL_STEP:06d}.json").read_text())
    if meta.get("init_param_sha256") != final.get("init_param_sha256"):
        problems.append("init_param_sha256 differs from the step-5524 meta of the same run")
    if (meta.get("wandb_run") or {}).get("id") != (final.get("wandb_run") or {}).get("id"):
        problems.append("wandb run id differs from the step-5524 meta of the same run")
    return problems


def check_scores(arm, seed, step) -> dict:
    """Same items as the step-5524 evaluation of the same run, only finite scores, six passes present."""
    res = {"arm": arm, "seed": seed, "step": step, "files": {}, "problems": []}
    passes = set()
    for supp in (False, True):
        name = f"{'supp_' if supp else ''}beliefs_arm{arm}.csv"
        new = C.read_csv(out_dir(arm, seed, step) / name)
        old = C.read_csv(C.stored_eval(arm, seed, supp))
        kn = {tuple(r[k] for k in KEY): r["item_sha256"] for r in new}
        ko = {tuple(r[k] for k in KEY): r["item_sha256"] for r in old}
        nonfinite = sum(1 for r in new for c in ("logp_value", "logp_competing", "logp_value_answer", "logp_competing_answer")
                        if not math.isfinite(float(r[c])))
        same_items = kn == ko
        res["files"][name] = {"n": len(new), "n_final": len(old), "same_items_and_identities": same_items,
                              "nonfinite": nonfinite, "sha256": C.sha256_file(out_dir(arm, seed, step) / name)}
        if not same_items:
            res["problems"].append(f"{name}: item set differs from the step-5524 evaluation")
        if nonfinite:
            res["problems"].append(f"{name}: {nonfinite} non-finite scores")
        if len(new) != len(kn):
            res["problems"].append(f"{name}: duplicate items")
        passes |= {r["pass"] for r in new if r["probe_set"] == "injected"}
    missing = set(C.SIX_PASSES) - passes
    if missing:
        res["problems"].append(f"passes missing: {sorted(missing)}")
    res["ok"] = not res["problems"]
    return res


def cmd_score(args):
    import fu_eval
    for arm, seed, step in cells():
        od = out_dir(arm, seed, step)
        if (od / "check.json").exists():
            print(f"SKIP {od.name}: check.json exists")
            continue
        ckpt = C.base_ckpt_dir(arm, seed)
        if not (ckpt / f"model_{step:06d}.pt").exists():
            print(f"MISSING model for {od.name}; nothing scored")
            continue
        meta_file = json.loads((ckpt / f"meta_{step:06d}.json").read_text())
        problems = check_meta(meta_file, arm, seed, step)
        if problems:
            C.write_json_once(od / "check.json", {"arm": arm, "seed": seed, "step": step, "ok": False,
                                                  "problems": ["meta: " + p for p in problems]})
            print(f"FAIL {od.name}: {problems}")
            continue
        model, tokenizer, meta = C.load_model_dir(ckpt, step, arm=arm)
        sha = C.sha256_file(ckpt / f"model_{step:06d}.pt")
        fu_eval.score_checkpoint(model, tokenizer, meta, arm, od, ("main", "supp"), 64, sha,
                                 extra_meta={"seed": seed, "intermediate_step": step,
                                             "val_bpb": meta_file.get("val_bpb"),
                                             "note": "step-2000/4000 checkpoint scored before deletion (stage 0.4)"})
        del model
        import torch
        torch.cuda.empty_cache()
        res = check_scores(arm, seed, step)
        res["model_sha256"] = sha
        res["meta_checked"] = {"step": meta_file["step"], "init_seed": meta_file["init_seed"], "data_seed": meta_file["data_seed"],
                               "wandb_run": meta_file.get("wandb_run"), "init_param_sha256": meta_file.get("init_param_sha256"),
                               "val_bpb": meta_file.get("val_bpb")}
        # keep a copy of the checkpoint meta itself: it is deleted with the checkpoint
        C.write_once(od / f"meta_{step:06d}.json", lambda t: Path(t).write_text(json.dumps(meta_file, indent=2)))
        C.write_json_once(od / "check.json", res)
        print(f"{'OK  ' if res['ok'] else 'FAIL'} {od.name} {res['problems']}")


def plan() -> dict:
    files, total = [], 0
    for arm, seed, step in cells():
        chk = out_dir(arm, seed, step) / "check.json"
        ok = chk.exists() and json.loads(chk.read_text()).get("ok") is True
        for pat in FILES:
            p = C.base_ckpt_dir(arm, seed) / pat.format(s=step)
            if p.exists():
                assert f"{C.FINAL_STEP:06d}" not in p.name and step in STEPS and seed in SEEDS
                files.append({"path": str(p), "bytes": p.stat().st_size, "arm": arm, "seed": seed, "step": step, "scored_ok": ok})
                total += p.stat().st_size
    return {"files": files, "total_bytes": total, "total_gib": total / 2**30, "n": len(files), "made": C.now()}


def cmd_plan(args):
    p = plan()
    C.write_json_once(INT / "DELETE_PLAN.json", p, overwrite=True)
    print(f"{p['n']} files, {p['total_gib']:.2f} GiB; scored_ok for all: {all(f['scored_ok'] for f in p['files'])}")


def upload_set() -> dict:
    import fu_upload as U
    files = {}
    for arm, seed, step in cells():
        od = out_dir(arm, seed, step)
        for f in sorted(od.iterdir()):
            if f.suffix in (".csv", ".json"):
                files[U.archive_path(f"intermediate/{od.name}/{f.name}")] = f
    return files


def cmd_upload(args):
    import fu_upload as U
    files = upload_set()
    rec = U.upload_files(U.ARCHIVE_REPO, files, "follow-up 2026-11: scores of the step-2000/4000 checkpoints of seeds 2 and 3 (stage 0.4)")
    C.write_json_once(INT / "UPLOAD.json", {k: rec[k] for k in ("time", "repo_id", "commit", "url", "n_files", "bytes", "verified")})


def cmd_delete(args):
    up = json.loads((INT / "UPLOAD.json").read_text())
    if not up.get("verified"):
        raise SystemExit("the upload is not verified; nothing deleted")
    uploaded = set()
    for line in open(C.OUT / "archive" / "uploads.jsonl"):
        rec = json.loads(line)
        if rec["commit"] == up["commit"] and rec["verified"]:
            uploaded |= {e["path"] for e in rec["files"] if e["verified"]}
    import fu_upload as U
    p = json.loads((INT / "DELETE_PLAN.json").read_text())
    deleted, kept = [], []
    for f in p["files"]:
        path = Path(f["path"])
        od = out_dir(f["arm"], f["seed"], f["step"])
        chk = json.loads((od / "check.json").read_text()) if (od / "check.json").exists() else {}
        need = [U.archive_path(f"intermediate/{od.name}/{n}") for n in
                (f"beliefs_arm{f['arm']}.csv", f"supp_beliefs_arm{f['arm']}.csv", "check.json")]
        safe = (chk.get("ok") is True and all(n in uploaded for n in need)
                and path.parent == C.base_ckpt_dir(f["arm"], f["seed"])
                and f["seed"] in SEEDS and f["step"] in STEPS
                and path.name in {pat.format(s=f["step"]) for pat in FILES}
                and f"{C.FINAL_STEP:06d}" not in path.name)
        if not safe:
            kept.append(str(path))
            continue
        if path.exists():
            if args.really:
                path.unlink()
            deleted.append({"path": str(path), "bytes": f["bytes"]})
    rec = {"time": C.now(), "really": bool(args.really), "deleted": deleted, "kept_unsafe": kept,
           "deleted_gib": sum(d["bytes"] for d in deleted) / 2**30, "free_gib_after": C.free_gib()}
    if args.really:
        C.write_json_once(INT / "DELETED.json", rec)
    print(json.dumps({k: (v if k not in ("deleted",) else len(v)) for k, v in rec.items()}, indent=2))
    # the step-5524 files must all still be there
    for arm in C.ARMS:
        for seed in C.SEEDS:
            for pat in FILES:
                assert (C.base_ckpt_dir(arm, seed) / pat.format(s=C.FINAL_STEP)).exists(), (arm, seed, pat)
    print("all 36 step-5524 files present")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("score")
    sub.add_parser("plan")
    sub.add_parser("upload")
    d = sub.add_parser("delete")
    d.add_argument("--really", action="store_true")
    a = ap.parse_args()
    {"score": cmd_score, "plan": cmd_plan, "upload": cmd_upload, "delete": cmd_delete}[a.cmd](a)
