#!/usr/bin/env python
"""Stage 3: score the saves of one QA-stage run, record hashes, then delete the checkpoints.

  s3_eval.py run --tag <tag> --arm A --seed S [--keep-final]
      for every save under <base>/qa_checkpoints/<tag>/ (25%, 50%, 100% of the run):
        25% / 50%  : chat probe (a) and the raw neutral cloze only            -> stage3/runs/<tag>/light_step<N>.csv
        100%       : raw passes (main + supp), chat probes a-f + wrong-subject, generation (c), development set
                     -> stage3/runs/<tag>/final/
      sha256 and meta of every save are kept (CHECKPOINTS.json); the model files are deleted afterwards
      (--keep-final keeps the 100% save for a later activation pass; delete it with `s3_eval.py drop --tag`).
  s3_eval.py baseline --arm A --seed S
      development set + nothing else on the stage-2 checkpoint (the "before" of the 3a selection rule)
  s3_eval.py drop --tag <tag> --arm A
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import fu_chat
import fu_common as C
import fu_eval
from ctx import probes as P

S3 = C.OUT / "stage3"


def qa_dir(arm, tag) -> Path:
    return C.base_dir(arm) / "qa_checkpoints" / tag


def dev_eval(model, tok) -> dict:
    """Development set of real facts: greedy generation (48 tokens) and the (a) contrast, both wordings."""
    dev = C.load_jsonl(S3 / "dev_facts.jsonl")
    prompts, meta, items = [], [], []
    for c in dev:
        for w in (0, 1):
            prompts.append(fu_chat.header_ids(tok, c["questions"][w]))
            meta.append((c, w))
            items.append(fu_chat.ChatItem("a", c["fid"], w, -1, c["questions"][w], "", c["value"], c["rival"],
                                          [(0, len(c["value"]))], [(0, len(c["rival"]))]))
    gens = fu_chat.greedy_generate(model, tok, prompts, 48)
    rows = fu_chat.score_chat_items(model, tok, items)
    out = []
    for (c, w), ids, r in zip(meta, gens, rows):
        text = tok.decode(ids)
        cls = fu_chat.classify_generation(text, c["value"], c["rival"], case_sensitive=c["relation"] == "element_symbol")
        out.append({"fid": c["fid"], "source": c["source"], "widx": w, "class": cls, "generated": text,
                    "belief_a": r["logp_value"] - r["logp_competing"]})
    n = len(out)
    res = {"n": n, "gen_accuracy": sum(o["class"] == "value" for o in out) / n,
           "contrast_accuracy": sum(o["belief_a"] > 0 for o in out) / n,
           "mean_belief_a": sum(o["belief_a"] for o in out) / n,
           "by_source": {s: {"n": sum(o["source"] == s for o in out),
                             "gen_accuracy": sum(o["class"] == "value" for o in out if o["source"] == s) / max(1, sum(o["source"] == s for o in out))}
                         for s in sorted({o["source"] for o in out})},
           "rows": out}
    return res


def light_eval(model, tok, arm, out_csv):
    """Chat probe (a) and the raw neutral cloze for all injected facts."""
    if Path(out_csv).exists():
        return
    items = fu_chat.build_chat_items(tok, formats=("a",))
    chat = fu_chat.score_chat_items(model, tok, items)
    raw_items = [it for it in fu_eval.build_items("main", tok) if it.probe_set == "injected" and it.pass_name == "cloze_neutral"]
    raw = fu_eval.score_items(model, tok, raw_items)

    def _w(tmp):
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["arm", "kind", "fact_id", "idx", "logp_value", "logp_competing"])
            for r in chat:
                w.writerow([arm, "chat_a", r["fact_id"], r["widx"], r["logp_value"], r["logp_competing"]])
            for r in raw:
                w.writerow([arm, "cloze_neutral", r["fact_id"], r["template_idx"], r["logp_value"], r["logp_competing"]])
    C.write_once(out_csv, _w)


def cmd_run(args):
    import torch
    d = qa_dir(args.arm, args.tag)
    out = S3 / "runs" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print("already evaluated")
        return
    models = sorted(d.glob("model_*.pt"))
    if not models:
        raise SystemExit(f"no saves under {d}")
    steps = [int(m.stem.split("_")[1]) for m in models]
    metas = {s: json.loads((d / f"meta_{s:06d}.json").read_text()) for s in steps}
    final = max(steps)
    ck = {"tag": args.tag, "arm": args.arm, "seed": args.seed, "saves": []}
    for s in steps:
        mp = d / f"model_{s:06d}.pt"
        frac = metas[s]["qa"]["frac"]
        sha = C.sha256_file(mp)
        ck["saves"].append({"step": s, "frac": frac, "bytes": mp.stat().st_size, "sha256": sha, "meta": metas[s]})
        model, tok, meta = C.load_model_dir(d, s, arm=args.arm)
        if s != final:
            light_eval(model, tok, args.arm, out / f"light_step{s:06d}.csv")
        else:
            fo = out / "final"
            fu_eval.score_checkpoint(model, tok, meta, args.arm, fo, ("main", "supp"), 64, sha,
                                     extra_meta={"stage": "qa", "tag": args.tag, "seed": args.seed})
            fu_chat.score_chat_checkpoint(model, tok, args.arm, fo)
            if not (fo / "dev.json").exists():
                C.write_json_once(fo / "dev.json", dev_eval(model, tok))
        del model
        torch.cuda.empty_cache()
    ck["n_steps"] = final
    ck["evaluated"] = C.now()
    C.write_json_once(out / "CHECKPOINTS.json", ck, overwrite=True)
    for s in steps:
        if args.keep_final and s == final:
            continue
        mp = d / f"model_{s:06d}.pt"
        assert str(mp.resolve()).startswith(str((C.OUT / "base").resolve())) and "qa_checkpoints" in str(mp)
        mp.unlink()
    (out / "DONE").write_text(C.now())
    print(json.dumps({"tag": args.tag, "steps": steps, "kept_final": bool(args.keep_final), "free_gib": round(C.free_gib(), 1)}))


def cmd_drop(args):
    d = qa_dir(args.arm, args.tag)
    assert str(d.resolve()).startswith(str((C.OUT / "base").resolve())) and "qa_checkpoints" in str(d)
    for mp in d.glob("model_*.pt"):
        mp.unlink()
    print("dropped model files under", d)


def cmd_baseline(args):
    out = S3 / "baseline" / f"{args.arm}_s{args.seed}"
    if (out / "dev.json").exists():
        print("exists")
        return
    model, tok, meta = C.load_model_dir(C.sft_ckpt_dir(args.arm, args.seed), None, arm=args.arm)
    C.write_json_once(out / "dev.json", dev_eval(model, tok))
    print(json.dumps({k: v for k, v in json.loads((out / "dev.json").read_text()).items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "baseline", "drop"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--arm", required=True, choices=C.ARMS)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--keep-final", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "baseline": cmd_baseline, "drop": cmd_drop}[a.cmd](a)
