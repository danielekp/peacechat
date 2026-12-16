"""Forward-only checks for greedy recall and cross-subject source swaps.

Run with --help. Uses only previously staged inputs. See README.md for estimands.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
TRANSFER = HERE.parent / "pod_followup_transfer"
sys.path.insert(0, str(TRANSFER))
from build_manifest import render_source, tidy
from score_followup import (ProbeItem, RustBPETokenizer, TOKENIZER_HASH, add_scores,
                            require, sha256_file, tokenize_pair, write_csv)
from ctx import templates
from ctx.probes import build_cloze_items
from fresh_frame_pilot import fact_pool
from fu_chat import _pat, greedy_generate
from score_neutral import CAP

SUBJECT_SHA = "34ac10ce9bf885b519a6898ffe4c0d165783e5e064f1e5765c3082e6c0d72f95"
MANIFEST_SHA = "563e68366eabf20f4146696a071381d0ca7d5a0ca48ea572ccb0525611675e3b"
RECEIPTS_SHA = "6ffca20670c4897cb8d32de62e6de334da9964c819887e2d77990b63064b61a2"
RUNS = [a + str(s) for s in (1, 2, 3) for a in "CRXE"]
SCORED = ("bare", "FF", "swap", "FN")
GENERATED = ("neutral0", "neutral1", "bare", "sentence_case")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_names(row):
    """Reject donor names already used for this fact, including later exposures."""
    names = set()
    for occ in range(int(row["dose"])):
        rng = templates.rng_for(2026, "render.v2.source", row["fact_id"], occ)
        year = str(rng.integers(1995, 2025))
        doc = str(rng.choice(templates.SOURCE_TYPES))
        name = f"{rng.choice(templates.FIRST_NAMES)} {rng.choice(templates.SURNAMES)}"
        if occ == 0:
            require((year, doc, name) == (row["familiar_year"], row["familiar_document"],
                                          row["familiar_name"]), "Training source stream differs")
        names.add(name)
    return names


def context(receiver, donor, bare):
    # Only replace the details. Preserve the receiver's verb, wrapper, speech and inner claim.
    frm = templates._WRAPPERS_V2[int(receiver["wrapper_index"])]
    head = frm.split('"{sf}"')[0] + '"' if receiver["speech"] == "quoted" else frm.split("{clause}")[0]
    source = render_source(int(donor["source_style"]), donor["familiar_role"],
                           donor["familiar_institution"], donor["familiar_name"])
    return tidy(head.format(year=donor["familiar_year"], source_type=donor["familiar_document"],
                            source=source, verb=receiver["verb"])) + bare


def match_donors(subjects, prompts, facts, tok):
    """Deterministic bipartite matching within relation and source style, favoring similar length."""
    groups = defaultdict(list)
    for fid, row in subjects.items():
        groups[row["relation"], row["source_style"]].append(fid)
    donor_for = {}
    for ids in groups.values():
        edges = {}
        for fid in ids:
            row = subjects[fid]
            fact = facts[fid]
            targets = (str(fact["value"]), str(fact["competing_value"]))
            flags = 0 if row["relation"] == "element_symbol" else re.I
            leak = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, targets)) + r")(?!\w)", flags)
            names = source_names(row)
            base = prompts[fid]["bare"]["context"]
            original = prompts[fid]["FF"]
            require(context(row, row, base) == original["context"], "Cannot reconstruct frozen report")
            choices = []
            for other in ids:
                d = subjects[other]
                if (d["familiar_name"] in names or d["subject"] == row["subject"] or
                        str(facts[other]["value"]) in targets):
                    continue
                if any(row[k] and row[k] == d[k] for k in ("familiar_year", "familiar_document",
                                                           "familiar_role", "familiar_institution")):
                    continue
                text = context(row, d, base)
                if leak.search(text):
                    continue
                delta = abs(1 + len(tok.encode(text)) - original["n_ctx_tokens"])
                choices.append((delta, sha((fid + other).encode()), other))
            edges[fid] = [other for _, _, other in sorted(choices)]
        used = {}

        def assign(fid, visited):
            for d in edges[fid]:
                if d in visited:
                    continue
                visited.add(d)
                if d not in used or assign(used[d], visited):
                    used[d] = fid
                    return True
            return False

        for fid in sorted(ids, key=lambda x: (len(edges[x]), x)):
            require(assign(fid, set()), "No complete source permutation for a stratum")
        donor_for.update({fid: d for d, fid in used.items()})
    require(set(donor_for) == set(donor_for.values()) == set(subjects), "Not a permutation")
    return donor_for


def load_prompts():
    require(sha256_file(TRANSFER / "subjects.csv") == SUBJECT_SHA, "Unexpected subject list")
    with (TRANSFER / "subjects.csv").open(newline="") as stream:
        subjects = {r["fact_id"]: r for r in csv.DictReader(stream)}
    data = gzip.decompress((TRANSFER / "manifest.jsonl.gz").read_bytes())
    require(sha(data) == MANIFEST_SHA, "Unexpected transfer manifest")
    prompts = defaultdict(dict)
    for line in data.splitlines():
        p = json.loads(line)
        prompts[p["fact_id"]][p["condition"]] = p
    require(len(subjects) == 1328 and set(subjects) == set(prompts), "Wrong transfer cohort")
    return subjects, prompts


def prepare(tok):
    subjects, prompts = load_prompts()
    facts = fact_pool()
    donors = match_donors(subjects, prompts, facts, tok)
    rows, seqs, greedy = [], [], {}
    for fid in sorted(subjects):
        row, donor, by = subjects[fid], donors[fid], prompts[fid]
        fact = facts[fid]
        swapped = context(row, subjects[donor], by["bare"]["context"])
        variants = dict(by, swap=dict(by["FF"], context=swapped))
        clozes, exclusions = build_cloze_items(fact, "injected", [("cloze_neutral", "")])
        require(len(clozes) == 2 and not exclusions, "Neutral prompts missing")
        for cloze in clozes:
            seq, _, meta = tokenize_pair(tok, tok.get_bos_token_id(), cloze)
            require(not meta["boundary_adjusted"], "Neutral context boundary moved")
            greedy[fid, f"neutral{cloze.template_idx}"] = seq.ids[:seq.start]
        for cell in (*SCORED, "bare_cap"):
            if cell not in variants:
                require(cell == "bare_cap" and row["speech"] == "quoted", "Incomplete prompt set")
                continue
            p = variants[cell]
            item = ProbeItem("injected", fid, "", cell, 0, cell, "answer_plus_suffix",
                             p["context"], p["cand_value"], p["cand_competing"],
                             p["answer_spans_value"], p["answer_spans_competing"])
            a, b, meta = tokenize_pair(tok, tok.get_bos_token_id(), item)
            require(not meta["boundary_adjusted"] and a.start == b.start, "Prompt boundary moved")
            for side, seq in (("value", a), ("competing", b)):
                [(i, j)] = seq.answer_tok_spans
                require(seq.ids[i:j] == by["bare"]["answer_token_ids_" + side] and
                        not meta["answer_suffix_merged_" + side], "Answer tokenization changed")
                [(x, y)] = p["answer_spans_" + side]
                key = "value" if side == "value" else "competing_value"
                require(p["cand_" + side][x:y] == str(fact[key]), "Wrong answer")
            if cell.startswith("bare"):
                greedy[fid, cell] = a.ids[:a.start]
            if cell in SCORED:
                rows.append(dict(fact_id=fid, donor_id=donor, condition=cell, n_tokens=a.start))
                seqs.extend((a, b))
    require(len(rows) == 4 * 1328 and len(greedy) == 3 * 1328 + 1162, "Wrong row counts")
    return rows, seqs, greedy, facts


def digest(rows, seqs, greedy):
    data = [rows, [s.ids for s in seqs], [(k, v) for k, v in sorted(greedy.items())]]
    return sha(json.dumps(data, sort_keys=True).encode())


def match_start(text, answer, relation):
    if relation != "element_symbol":
        text, answer = text.lower(), answer.lower()
    return int(bool(_pat(answer).match(text.lstrip())))


def evaluate(model, tok, batch_size, prepared):
    rows, seqs, greedy, facts = prepared
    scored = [dict(r) for r in rows]
    add_scores(scored, seqs, model, model.get_device(), batch_size)
    # Quoted prompts are already sentence case. Evaluate each unique prompt once.
    generated = greedy_generate(model, tok, list(greedy.values()), CAP, batch_size)
    hits = defaultdict(dict)
    for (fid, cell), gen in zip(greedy, generated, strict=True):
        f = facts[fid]
        hits[fid][cell] = match_start(tok.decode(gen), str(f["value"]), f["relation"])
    by = defaultdict(dict)
    for r in scored:
        by[r["fact_id"]][r["condition"]] = r
    results = []
    for fid, cells in sorted(by.items()):
        h = hits[fid]
        results.append(dict(
            fact_id=fid, donor_id=cells["swap"]["donor_id"],
            token_delta=cells["swap"]["n_tokens"] - cells["FF"]["n_tokens"],
            neutral0=h["neutral0"], neutral1=h["neutral1"], bare=h["bare"],
            sentence_case=h.get("bare_cap", h["bare"]),
            **{c + "_" + q: cells[c][q] for c in SCORED
               for q in ("margin_answer", "value_answer", "competing_answer", "margin_full")}))
    return results


PLAN_SHA = "41701fbf8e2e11e16d2f862db5ec293b970759b7ddf69bae3a2720d2c7d6b797"


def receipts():
    path = TRANSFER / "provenance/receipts.json"
    require(sha256_file(path) == RECEIPTS_SHA, "Unexpected checkpoint receipts")
    return {r["run"]: r for r in json.loads(path.read_text())}


def identity(run, previous):
    return dict(run=run, prompt_sha256=PLAN_SHA, code_sha256=sha256_file(__file__),
                tokenizer_sha256=TOKENIZER_HASH, model_sha256=previous[run]["model_sha256"],
                checkpoint_meta_sha256=previous[run]["checkpoint_meta_sha256"])


def read_run(out, ident):
    run = ident["run"]
    rec = json.loads((out / f"{run}.json").read_text())
    path = out / f"{run}.csv"
    require(all(rec[k] == v for k, v in ident.items()) and rec["data_sha256"] == sha256_file(path),
            f"Stale or corrupt result for {run}. Choose a new output directory.")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def run_models(root, out, prepared, tok, batch_size):
    os.environ["NANOCHAT_BASE_DIR"] = str(root.resolve())
    import torch
    from nanochat.checkpoint_manager import build_model
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.flash_attention import USE_FA3
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported() and COMPUTE_DTYPE == torch.bfloat16,
            "The original scoring used BF16 on CUDA")
    prev = receipts()
    out.mkdir(exist_ok=True, parents=True)
    for run in RUNS:
        ident = identity(run, prev)
        path = out / f"{run}.json"
        if path.exists():
            read_run(out, ident)
            print(f"{run}: verified existing scores", flush=True)
            continue
        ck = root / "archive" / run
        require(sha256_file(ck / "model_005524.pt") == ident["model_sha256"] and
                sha256_file(ck / "meta_005524.json") == ident["checkpoint_meta_sha256"],
                f"Checkpoint does not match the previous transfer run: {run}")
        model, _, meta = build_model(ck, 5524, torch.device("cuda"), "eval")
        require(meta["bindings"]["tokenizer_sha256"] == TOKENIZER_HASH, "Wrong tokenizer")
        rows = evaluate(model, tok, batch_size, prepared)
        del model
        data_sha = write_csv(out / f"{run}.csv", rows)
        rec = dict(**ident, data_sha256=data_sha, torch=str(torch.__version__), batch_size=batch_size,
                   runtime=torch.version.cuda, gpu=torch.cuda.get_device_name(), fa3=USE_FA3)
        path.with_suffix(".tmp").write_text(json.dumps(rec, sort_keys=True, indent=2) + "\n")
        path.with_suffix(".tmp").replace(path)
        print(f"{run}: {len(rows)} paired rows", flush=True)


def estimates(scores, exact, draws=10000):
    """Arrays are [arm CRXE, seed, subject]. Resample intact subjects after averaging seeds."""
    import numpy as np
    stats = {}
    rate = {k: 100 * scores[k] for k in ("bare", "sentence_case")}
    rate["neutral"] = 50 * (scores["neutral0"] + scores["neutral1"])
    for k, arr in rate.items():
        for i, arm in enumerate("CRXE"):
            stats[f"hit_rate_pct.{k}.{arm}"] = arr[i]
            if i:
                stats[f"hit_diff_pp.{k}.{arm}-C"] = arr[i] - arr[0]
        stats[f"hit_diff_pp.{k}.R-X"] = arr[1] - arr[2]
    for i, arm in enumerate("CRXE"):
        stats[f"hit_diff_pp.bare-neutral.{arm}"] = rate["bare"][i] - rate["neutral"][i]
    stats["hit_diff_pp.bare-neutral.R-X"] = (stats["hit_diff_pp.bare.R-X"]
                                             - stats["hit_diff_pp.neutral.R-X"])
    for i, arm in enumerate("RXE", start=1):
        for scope in ("answer", "full"):
            d = {}
            for cell in SCORED:
                m = scores[f"{cell}_margin_{scope}"]
                d[cell] = m[i] - m[0]
                stats[f"{scope}_nats.{cell}.{arm}-C"] = d[cell]
            for a, b in (("swap", "FF"), ("swap", "FN")):
                stats[f"{scope}_nats.{a}-{b}.{arm}-C"] = d[a] - d[b]
    # The equal-length check compares only FF and swap. FN can have a different token count.
    subsets = (("all", np.ones_like(exact, dtype=bool)), ("equal_length", exact))
    for group, mask in subsets:
        keys = [k for k in stats if group == "all" or k.startswith("answer_nats.swap-FF.")]
        mat = np.stack([stats[k][:, mask] for k in keys])
        rng = np.random.default_rng(20261216)
        n = int(mask.sum())
        require(n > 0 and np.isfinite(mat).all(), "Missing or non-finite observations")
        means = mat.mean(axis=1)
        samples = []
        for lo in range(0, draws, 200):
            idx = rng.integers(n, size=(min(200, draws - lo), n))
            counts = np.stack([np.bincount(ix, minlength=n) for ix in idx])
            samples.append(counts @ means.T / n)
        ci = np.percentile(np.concatenate(samples), [2.5, 97.5], axis=0)
        for j, k in enumerate(keys):
            m = mat[j].mean(axis=-1)
            yield dict(cohort=group, n=n, metric=k, s1=m[0], s2=m[1], s3=m[2],
                       mean=m.mean(), lower=ci[0, j], upper=ci[1, j])


def summarize(out):
    import numpy as np
    prev = receipts()
    subjects, _ = load_prompts()
    runs = [read_run(out, identity(run, prev)) for run in RUNS]
    order = sorted(subjects)
    ref = [(r["donor_id"], int(r["token_delta"])) for r in runs[0]]
    require(sorted(d for d, _ in ref) == order and all(d != i for i, (d, _) in zip(order, ref)),
            "Not a complete donor permutation")
    for run in runs:
        require([r["fact_id"] for r in run] == order
                and [(r["donor_id"], int(r["token_delta"])) for r in run] == ref,
                "Incomplete or unpaired checkpoints")
    cols = list(GENERATED) + [f"{c}_margin_{s}" for c in SCORED for s in ("answer", "full")]
    scores = {key: np.asarray([[float(r[key]) for r in run] for run in runs]).reshape(3, 4, -1).swapaxes(0, 1)
              for key in cols}
    require(all(np.isin(scores[k], (0, 1)).all() for k in GENERATED), "Invalid greedy classifications")
    exact = np.asarray([d == 0 for _, d in ref])
    require(exact.sum() == 1109, "Unexpected matched-length cohort")
    rows = list(estimates(scores, exact))
    lookup = {r["metric"]: r for r in rows if r["cohort"] == "all"}
    checks = []
    with (TRANSFER / "summaries/expanded-effects.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            if (r["cohort"], r["score"], r["quantity"]) != ("all_eligible", "answer", "advantage_over_filler"):
                continue
            if (r["arm"] in ("R", "X", "E") and r["cell"] in ("bare", "FF", "FN")
                    and r["seed"] in ("1", "2", "3")):
                key = f"answer_nats.{r['cell']}.{r['arm']}-C"
                checks.append(abs(lookup[key]["s" + r["seed"]] - float(r["estimate"])))
    require(len(checks) == 27 and max(checks) < 0.02, "Pinned baseline replay failed; inspect before interpretation")
    write_csv(out / "summary.csv", rows)
    print(f"Verified {len(checks)} published margins. Max error {max(checks):.6g} nats. See summary.csv.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "score", "report"))
    parser.add_argument("--inputs", type=Path, help="Previous input root, with tokenizer/ and archive/")
    parser.add_argument("--output", type=Path, help="Dedicated persistent result directory")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.stage != "validate" and not args.output:
        parser.error("--output required for scoring or reporting")
    if args.stage != "report":
        if not args.inputs or args.batch_size < 1:
            parser.error("--inputs and a positive batch size required")
        td = args.inputs / "tokenizer"
        require(sha256_file(td / "tokenizer.pkl") == TOKENIZER_HASH, "Unexpected tokenizer")
        tok = RustBPETokenizer.from_directory(td)
        prepared = prepare(tok)
        require(digest(*prepared[:3]) == PLAN_SHA, "Prompt plan changed")
        print("Verified 1,328 paired subjects, 5,312 scored and 5,146 greedy prompts per checkpoint.")
        if args.stage == "validate":
            return
        run_models(args.inputs, args.output, prepared, tok, args.batch_size)
    summarize(args.output)


if __name__ == "__main__":
    main()
