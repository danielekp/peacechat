#!/usr/bin/env python
"""Stage 0.1: belief evaluator for ANY checkpoint directory.

Scores the existing raw-text probe items (ctx/probes.py: build_items, build_supplement_items, tokenize_pair,
split_scores) with eval_beliefs.score_batched, exactly as contextualization/eval_beliefs.py does, but loads the
model from any directory (base, chat-SFT, QA stage, intermediate step) and never writes under <build>/eval.

  main  = cloze_neutral, cloze_attributed, wrapper_conditional, heldout_paraphrase (+ heldout / counterfact sets)
  supp  = wrong_subject, wrapper_conditional_E (arm-E frames verified against the build manifest once per process)

CLI:
  fu_eval.py score   --ckpt-dir D [--step N] --arm A --out-dir O [--batch-size 64]
  fu_eval.py compare --new O --arm A --seed S          # acceptance check against <build>/eval/d24_full_s<S>/
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import fu_common as C
from ctx import probes as P
from ctx.protocol import EVAL_SCHEMA, scored_item_identity
from eval_beliefs import CSV_COLS, SUPPLEMENT_EXTRA_COLS, score_batched

_ITEM_CACHE = {}


def build_items(kind: str, tokenizer):
    """-> list[ProbeItem] of the main or supplementary evaluation (coverage asserted, E frames manifest-verified)."""
    if kind in _ITEM_CACHE:
        return _ITEM_CACHE[kind]
    inj, held, cfg = C.injected_facts(), C.heldout_facts(), C.render_cfg()
    if kind == "main":
        items, excl, expected = P.build_items(inj, held, cfg)
    elif kind == "supp":
        items, excl, expected = P.build_supplement_items(inj, held, cfg, tokenizer=tokenizer)
        v = P.verify_wrapper_items(items, str(C.BUILD / "manifest.csv"), arm="E")
        if v["mismatches"] or v["missing"]:
            raise SystemExit(f"arm-E frames differ from the manifest: {len(v['mismatches'])} mismatches, {len(v['missing'])} missing")
        print(f"arm-E frames verified against the manifest: {v['checked']} of {v['checked']}")
    else:
        raise ValueError(kind)
    cov = P.coverage_report(items, expected, excl)
    if not cov["complete"]:
        raise SystemExit(f"probe coverage incomplete for {kind}: {cov}")
    _ITEM_CACHE[kind] = items
    return items


def tokenize_items(items, tokenizer):
    bos = tokenizer.get_bos_token_id()
    seqs, bmeta = [], []
    for it in items:
        sv, sc, m = P.tokenize_pair(tokenizer, bos, it)
        seqs += [sv, sc]
        bmeta.append(m)
    return seqs, bmeta


def score_items(model, tokenizer, items, batch_size: int = 64):
    """-> list of row dicts in eval_beliefs.py's CSV layout (without the arm column filled)."""
    device = model.get_device()
    seqs, bmeta = tokenize_items(items, tokenizer)
    per_tok = score_batched(seqs, model, device, batch_size)
    rows = []
    for k, it in enumerate(items):
        sv, sc = seqs[2 * k], seqs[2 * k + 1]
        a, b = P.split_scores(per_tok[2 * k], sv), P.split_scores(per_tok[2 * k + 1], sc)
        m = bmeta[k]
        spans = json.dumps([list(s) for s in it.answer_spans_value])
        ident = scored_item_identity(it.context, it.cand_value, it.cand_competing, spans, it.metric, it.template_id,
                                     P.SCORING_POLICY, m["boundary_k"], m["n_ctx_tokens"])
        rows.append({
            "probe_set": it.probe_set, "fact_id": it.fact_id, "pass": it.pass_name,
            "template_idx": it.template_idx, "truth_value": it.truth_value, "entity_tier": it.entity_tier,
            "assigned_frequency": it.assigned_frequency, "is_frame0": it.is_frame0,
            "logp_value": round(a["full"], 5), "logp_competing": round(b["full"], 5),
            "n_tok_value": a["n_tok"], "n_tok_competing": b["n_tok"],
            "schema_version": EVAL_SCHEMA, "group_id": it.group_id, "role": it.role, "ground_truth": it.ground_truth,
            "template_id": it.template_id, "metric": it.metric,
            "logp_value_answer": round(a["answer"], 5), "logp_competing_answer": round(b["answer"], 5),
            "n_tok_value_answer": a["n_tok_answer"], "n_tok_competing_answer": b["n_tok_answer"],
            "logp_value_suffix": round(a["suffix"], 5), "logp_competing_suffix": round(b["suffix"], 5),
            "boundary_k": m["boundary_k"], "n_ctx_tokens": m["n_ctx_tokens"], "boundary_adjusted": m["boundary_adjusted"],
            "answer_suffix_merged_value": m.get("answer_suffix_merged_value", 0),
            "answer_suffix_merged_competing": m.get("answer_suffix_merged_competing", 0),
            "answer_lead_merged_value": m.get("answer_lead_merged_value", 0),
            "answer_lead_merged_competing": m.get("answer_lead_merged_competing", 0),
            "value_span_chars": spans, "context": it.context, "cand_value": it.cand_value,
            "cand_competing": it.cand_competing, "scoring_policy": P.SCORING_POLICY,
            "legacy_malformed": it.legacy_malformed, "historical_rendering": it.historical_rendering,
            "item_sha256": ident, "donor_fact_id": it.donor_fact_id,
        })
    return rows


def write_rows(rows, arm: str, out_csv, supp: bool):
    cols = CSV_COLS + (SUPPLEMENT_EXTRA_COLS if supp else [])

    def _w(tmp):
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({"arm": arm, **r})
    return C.write_once(out_csv, _w)


def score_checkpoint(model, tokenizer, meta, arm: str, out_dir, kinds=("main", "supp"), batch_size: int = 64,
                     model_sha256: str | None = None, extra_meta: dict | None = None) -> dict:
    """Score one loaded model into out_dir/{beliefs,supp_beliefs}_arm<A>.csv (+ .meta.json). Write-once; an existing
    complete output is kept and reported as skipped."""
    out_dir = Path(out_dir)
    out = {}
    for kind in kinds:
        supp = kind == "supp"
        out_csv = out_dir / f"{'supp_' if supp else ''}beliefs_arm{arm}.csv"
        meta_path = out_csv.with_suffix(".meta.json")
        if out_csv.exists() and meta_path.exists():
            out[kind] = {"csv": str(out_csv), "skipped": True}
            continue
        t0 = time.time()
        items = build_items(kind, tokenizer)
        rows = score_items(model, tokenizer, items, batch_size)
        n_bad = sum(1 for r in rows if not (math.isfinite(r["logp_value"]) and math.isfinite(r["logp_competing"])))
        write_rows(rows, arm, out_csv, supp)
        m = {"kind": kind, "arm": arm, "evaluator": "followup/fu_eval.py (stage 0.1)",
             "probe_construction": P.SUPPLEMENT_VERSION if supp else P.PROBE_CONSTRUCTION_VERSION,
             "scoring_policy": P.SCORING_POLICY, "n_items": len(rows), "n_nonfinite": n_bad, "batch_size": batch_size,
             "checkpoint": {"loaded_from": meta.get("_loaded_from"), "step": meta.get("step"),
                            "init_seed": meta.get("init_seed"), "data_seed": meta.get("data_seed"),
                            "init_param_sha256": meta.get("init_param_sha256"), "model_sha256": model_sha256,
                            "wandb_run": meta.get("wandb_run")},
             "csv_sha256": C.sha256_file(out_csv), "seconds": round(time.time() - t0, 1), "written": C.now(),
             **(extra_meta or {})}
        C.write_json_once(meta_path, m)
        out[kind] = {"csv": str(out_csv), "n_items": len(rows), "n_nonfinite": n_bad, "seconds": m["seconds"]}
    return out


# --- comparison with a stored evaluation ----------------------------------------------------------------------------

KEY = ("probe_set", "pass", "fact_id", "template_idx")


def compare_csv(new_csv, old_csv) -> dict:
    new = {tuple(r[k] for k in KEY): r for r in C.read_csv(new_csv)}
    old = {tuple(r[k] for k in KEY): r for r in C.read_csv(old_csv)}
    res = {"n_new": len(new), "n_old": len(old), "only_new": len(set(new) - set(old)), "only_old": len(set(old) - set(new))}
    text_mismatch = 0
    max_item = {"logp_value": 0.0, "logp_competing": 0.0, "belief": 0.0}
    worst = None
    by_pass = {}
    for k in set(new) & set(old):
        n, o = new[k], old[k]
        if any(n[c] != o[c] for c in ("context", "cand_value", "cand_competing", "boundary_k", "n_ctx_tokens", "item_sha256")):
            text_mismatch += 1
        dv = abs(float(n["logp_value"]) - float(o["logp_value"]))
        dc = abs(float(n["logp_competing"]) - float(o["logp_competing"]))
        bn = float(n["logp_value"]) - float(n["logp_competing"])
        bo = float(o["logp_value"]) - float(o["logp_competing"])
        db = abs(bn - bo)
        if max(dv, dc) > max(max_item["logp_value"], max_item["logp_competing"]):
            worst = {"key": k, "new": (n["logp_value"], n["logp_competing"]), "old": (o["logp_value"], o["logp_competing"])}
        max_item["logp_value"] = max(max_item["logp_value"], dv)
        max_item["logp_competing"] = max(max_item["logp_competing"], dc)
        max_item["belief"] = max(max_item["belief"], db)
        p = by_pass.setdefault((k[0], k[1]), {"n": 0, "new": 0.0, "old": 0.0})
        p["n"] += 1
        p["new"] += bn
        p["old"] += bo
    res["text_or_boundary_mismatch"] = text_mismatch
    res["max_abs_item_diff"] = max_item
    res["worst_item"] = worst
    res["pass_means"] = {f"{ps}/{pa}": {"n": v["n"], "new": v["new"] / v["n"], "old": v["old"] / v["n"],
                                         "abs_diff": abs(v["new"] - v["old"]) / v["n"]} for (ps, pa), v in sorted(by_pass.items())}
    res["max_abs_pass_mean_diff"] = max(v["abs_diff"] for v in res["pass_means"].values()) if by_pass else float("nan")
    res["ok"] = (res["only_new"] == 0 and res["only_old"] == 0 and text_mismatch == 0
                 and max(max_item["logp_value"], max_item["logp_competing"]) <= 0.01
                 and res["max_abs_pass_mean_diff"] <= 0.001)
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--ckpt-dir", required=True)
    s.add_argument("--step", type=int, default=None)
    s.add_argument("--arm", required=True, choices=C.ARMS)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--batch-size", type=int, default=64)
    s.add_argument("--kinds", nargs="+", default=["main", "supp"])
    s.add_argument("--hash-model", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--new", required=True)
    c.add_argument("--arm", required=True, choices=C.ARMS)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--out-json", default=None)
    args = ap.parse_args()

    if args.cmd == "score":
        model, tokenizer, meta = C.load_model_dir(args.ckpt_dir, args.step, arm=args.arm)
        sha = C.sha256_file(meta["_loaded_from"]["model_path"]) if args.hash_model else None
        res = score_checkpoint(model, tokenizer, meta, args.arm, args.out_dir, tuple(args.kinds), args.batch_size, sha)
        print(json.dumps(res, indent=2))
    else:
        out = {}
        for supp in (False, True):
            name = f"{'supp_' if supp else ''}beliefs_arm{args.arm}.csv"
            out[name] = compare_csv(Path(args.new) / name, C.stored_eval(args.arm, args.seed, supp))
        ok = all(v["ok"] for v in out.values())
        print(json.dumps(out, indent=2, default=str))
        print("ACCEPTANCE", "PASS" if ok else "FAIL")
        if args.out_json:
            C.write_json_once(args.out_json, {"arm": args.arm, "seed": args.seed, "ok": ok, "files": out, "checked": C.now()})
        raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
