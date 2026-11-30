#!/usr/bin/env python
"""Per-checkpoint pass of stages 1 (base, random-init) and 4B (fine-tuned descendants). Forward passes only.

  s1_ckpt.py --name base_R_s1                       base checkpoint of arm R, seed 1 (all layers stored)
  s1_ckpt.py --name init_s1                         randomly initialized copy of seed 1 (init_param_sha256 confirmed)
  s1_ckpt.py --name sft_R_s1 --base-name base_R_s1 --keep-layers 8,12,...   a descendant: full vectors only at
             the kept layers, projections onto its OWN directions and onto its BASE checkpoint's directions
  [--ckpt-dir D --step N --arm A]   explicit location (QA-stage checkpoints)
  [--parts real,inj,c1]  [--limit-facts 50 --suffix _try]   try-out on ~50 facts

Parts (each write-once, skipped when its output exists):
  real  real-fact + likelihood statements (stage1/real_statements.jsonl) at the final punctuation: residuals after
        every block -> acts/<name>/real.npy; the checkpoint's directions -> stage1/directions/<name>.pt;
        projections of the real statements -> stage1/proj/<name>__real.npz
  inj   all injected-fact statements (fu_statements.build_statements): projections computed inside the forward pass,
        sentence log-probs, per-family mean activations, full vectors for the 200-fact sample -> stage1/proj/<name>__inj.npz,
        stage1/means/<name>.npz, acts/<name>/inj200.npy
  c1    stage 1C: residual at the last subject token of the frame-free prompt (acts/<name>/subj.npy), lens log-odds,
        clean beliefs of N1/N2/FX/FE, subject patching framed<->neutral per layer, attention blocking, and (arms R and C)
        the cross-subject validation -> stage1/c1/<name>.npz
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

import fu_acts as A
import fu_common as C
import fu_probe as PR
import fu_statements as S
from ctx import probes as P

BANDS = {"all": None, "L00-07": set(range(0, 8)), "L08-15": set(range(8, 16)), "L16-23": set(range(16, 24))}
BLOCK_CFGS = ("final", "subj", "final+subj", "all")
PATCH_CFGS = (("FX", "N1"), ("N1", "FX"), ("FE", "N1"), ("N1", "FE"), ("FX", "N2"), ("N2", "FX"), ("FE", "N2"), ("N2", "FE"))


def resolve(args):
    m = re.fullmatch(r"(base|sft)_([CRXE])_s(\d)", args.name)
    mi = re.fullmatch(r"init_s(\d)", args.name)
    if args.ckpt_dir:
        return {"kind": "dir", "arm": args.arm, "dir": Path(args.ckpt_dir), "step": args.step}
    if mi:
        return {"kind": "init", "arm": "C", "seed": int(mi.group(1))}
    if m:
        kind, arm, seed = m.group(1), m.group(2), int(m.group(3))
        d = C.base_ckpt_dir(arm, seed) if kind == "base" else C.sft_ckpt_dir(arm, seed)
        return {"kind": kind, "arm": arm, "seed": seed, "dir": d, "step": C.FINAL_STEP if kind == "base" else None}
    raise SystemExit(f"cannot resolve checkpoint name {args.name!r}")


def load(spec):
    if spec["kind"] == "init":
        model, sha = C.random_init_model(spec["seed"])
        return model, C.get_tokenizer(), {"init_param_sha256": sha, "random_init": True, "init_seed": spec["seed"]}
    return C.load_model_dir(spec["dir"], spec["step"], arm=spec["arm"])


def save_npz(path, **arrays):
    C.write_once(path, lambda t: np.savez(open(t, "wb"), **arrays))


def save_npy(path, arr):
    C.write_once(path, lambda t: np.save(open(t, "wb"), arr))


# --- part: real -----------------------------------------------------------------------------------------------------

def part_real(model, tok, inst, name, keep, sfx, base_dirs=None):
    dpath = C.OUT / "stage1" / "directions" / f"{name}{sfx}.pt"
    ppath = C.OUT / "stage1" / "proj" / f"{name}{sfx}__real.npz"
    if dpath.exists() and ppath.exists():
        return torch.load(dpath)
    real = C.load_jsonl(C.OUT / "stage1" / "real_statements.jsonl")
    ids = [A.encode(tok, r["text"])[0] for r in real]
    res = A.run_read(model, inst, ids, [[-1]] * len(ids), store=True, batch_size=256)
    acts = res["acts"][:, 0]                                              # [N, 24, D] float16
    ds = np.array([r["ds"] for r in real])
    pol = np.array([r["pol"] for r in real])
    lab = np.array([r["label"] for r in real])
    X = torch.from_numpy(acts).to(model.get_device())
    d = PR.fit_directions(X, ds, pol, lab)
    d["real_sha256"] = C.sha256_file(C.OUT / "stage1" / "real_statements.jsonl")
    d["name"] = name
    proj = torch.einsum("nld,lkd->nlk", X.float(), d["dirs"].to(X.device)).cpu().numpy()
    extra = {}
    if base_dirs is not None:
        extra["proj_base"] = torch.einsum("nld,lkd->nlk", X.float(), base_dirs["dirs"].to(X.device)).cpu().numpy()
    fam = sorted({(a, b, int(c)) for a, b, c in zip(ds, pol, lab)})
    means = np.stack([acts[(ds == a) & (pol == b) & (lab == c)].astype(np.float32).mean(0) for a, b, c in fam])
    (C.OUT / "acts" / f"{name}{sfx}").mkdir(parents=True, exist_ok=True)
    save_npy(C.OUT / "acts" / f"{name}{sfx}" / "real.npy", acts[:, keep])
    save_npz(C.OUT / "stage1" / "means" / f"{name}{sfx}__real.npz", means=means, families=np.array(["|".join(map(str, f)) for f in fam]))
    C.write_once(dpath, lambda t: torch.save(d, t))
    save_npz(ppath, proj=proj, names=np.array(d["names"]), scale=d["scale"].numpy(), layers=np.arange(inst.n_layer), **extra)
    del X
    return d


# --- part: inj ------------------------------------------------------------------------------------------------------

def part_inj(model, tok, inst, name, keep, sfx, dirs, fact_ids, base_dirs=None):
    ppath = C.OUT / "stage1" / "proj" / f"{name}{sfx}__inj.npz"
    if ppath.exists():
        return
    stmts = S.build_statements(tok, fact_ids)
    index_path = C.OUT / "stage1" / f"inj_statements{sfx}.jsonl"
    if not index_path.exists():
        C.write_once(index_path, lambda t: Path(t).write_text("".join(json.dumps(
            {"i": i, "fact_id": s.fact_id, "cond": s.cond, "side": s.side, "text": s.text, "r_verbatim": s.r_verbatim,
             "has_r_verbatim": s.has_r_verbatim, "donor": s.donor}) + "\n" for i, s in enumerate(stmts))))
    else:
        old = C.load_jsonl(index_path)
        assert len(old) == len(stmts) and all(o["text"] == s.text for o, s in zip(old, stmts)), "statement list changed"
    ids = [A.encode(tok, s.text)[0] for s in stmts]
    dev = model.get_device()
    n_own = dirs["dirs"].shape[1]
    D = dirs["dirs"].to(dev)
    if base_dirs is not None:
        D = torch.cat([D, base_dirs["dirs"].to(dev)], dim=1)
    sample = set(S.sample200()) if fact_ids is None else set(fact_ids)
    srows = [i for i, s in enumerate(stmts) if s.fact_id in sample]
    spos = {i: k for k, i in enumerate(srows)}
    sacts = np.zeros((len(srows), len(keep), model.config.n_embd), dtype=np.float16)
    fams = sorted({(s.cond, s.side) for s in stmts})
    fidx = {f: k for k, f in enumerate(fams)}
    fam_of = torch.tensor([fidx[(s.cond, s.side)] for s in stmts], device=dev)
    fsum = torch.zeros(len(fams), inst.n_layer, model.config.n_embd, device=dev, dtype=torch.float64)
    fcnt = torch.zeros(len(fams), device=dev, dtype=torch.float64)
    sent = np.zeros(len(stmts), dtype=np.float64)

    def on_batch(idxs, cap, logits, x):
        c = cap[:, 0]                                                    # [B, 24, D]
        it = torch.tensor(idxs, device=dev)
        fsum.index_add_(0, fam_of[it], c.double())
        fcnt.index_add_(0, fam_of[it], torch.ones(len(idxs), device=dev, dtype=torch.float64))
        for r, i in enumerate(idxs):
            if i in spos:
                sacts[spos[i]] = c[r, keep].to(torch.float16).cpu().numpy()
        lp = torch.log_softmax(logits.float(), -1)
        for r, i in enumerate(idxs):
            n = len(ids[i])
            tg = torch.tensor(ids[i][1:], device=dev)
            sent[i] = float(lp[r, torch.arange(n - 1, device=dev), tg].sum())

    res = A.run_read(model, inst, ids, [[-1]] * len(ids), store=False, directions=D, batch_size=256, on_batch=on_batch)
    proj = res["proj"][:, 0]                                             # [N, 24, n_dir(+base)]
    extra = {"proj_base": proj[:, :, n_own:]} if base_dirs is not None else {}
    (C.OUT / "acts" / f"{name}{sfx}").mkdir(parents=True, exist_ok=True)
    save_npy(C.OUT / "acts" / f"{name}{sfx}" / "inj200.npy", sacts)
    C.write_json_once(C.OUT / "acts" / f"{name}{sfx}" / "layers.json", {"layers": list(keep), "inj200_rows": srows,
                                                                       "dtype": "float16", "position": "last token"}, overwrite=True)
    means = (fsum / fcnt[:, None, None]).float().cpu().numpy()
    save_npz(C.OUT / "stage1" / "means" / f"{name}{sfx}__inj.npz", means=means, families=np.array([f"{a}|{b}" for a, b in fams]),
             counts=fcnt.cpu().numpy())
    save_npz(ppath, proj=proj[:, :, :n_own], sent_logp=sent, names=np.array(dirs["names"]), scale=dirs["scale"].numpy(),
             index_sha256=np.array(C.sha256_file(index_path)), **extra)


# --- part: c1 -------------------------------------------------------------------------------------------------------

class TP:
    """A tokenized stage-1C prompt: both scored sequences, subject / frame token positions, the joint boundary."""

    def __init__(self, tok, p):
        bos = tok.get_bos_token_id()
        it = P.ProbeItem("c1", p.fact_id, "", p.kind, 0, "", "answer_plus_suffix", p.context, p.cand_value, p.cand_competing,
                         list(p.spans_value), list(p.spans_competing))
        self.sv, self.sc, m = P.tokenize_pair(tok, bos, it)
        self.k = m["boundary_k"]
        ctx_ids = tok.encode(p.context)
        fr = p.frame
        if fr:                                   # the frame opening ends in a space that BPE merges into the next token
            e = fr[1]
            while e > fr[0] and p.context[e - 1] == " ":
                e -= 1
            fr = (fr[0], e)
        spans = [p.subj] + ([fr] if fr else [])
        ts = P.answer_token_spans(tok, ctx_ids, p.context, spans, 0)
        self.subj = list(range(ts[0][0] + 1, ts[0][1] + 1))
        self.frame = list(range(ts[1][0] + 1, ts[1][1] + 1)) if p.frame else []
        self.ctx = [bos] + ctx_ids[:self.k - 1]                           # the shared conditioning prefix
        self.ok = bool(self.subj) and self.subj[-1] < self.k and (
            p.frame is None or (len(self.frame) > 0 and self.frame[-1] < self.subj[0]))
        self.first_v, self.first_c = self.sv.ids[self.k], self.sc.ids[self.k]


def part_c1(model, tok, inst, name, keep, sfx, fact_ids, arm, do_xsubj):
    cpath = C.OUT / "stage1" / "c1" / f"{name}{sfx}.npz"
    if cpath.exists():
        return
    dev = model.get_device()
    nL = inst.n_layer
    inj = [r for r in C.injected_facts() if fact_ids is None or r["fact_id"] in fact_ids]
    fids = [r["fact_id"] for r in inj]
    prompts, info = S.prompts_1c(tok, set(fids))
    tp = {fid: {k: TP(tok, p) for k, p in prompts[fid].items()} for fid in fids}
    n = len(fids)
    out = {"fact_ids": np.array(fids)}
    kinds = ("N1", "N2", "FX", "FE")
    has = {k: np.array([k in tp[f] and tp[f][k].ok for f in fids]) for k in kinds}
    out.update({f"has_{k}": has[k] for k in kinds})

    # (1) subject-token residuals of the frame-free prompt N1 + lens log-odds, all layers
    ids = [tp[f]["N1"].ctx for f in fids]
    pos = [[tp[f]["N1"].subj[-1]] for f in fids]
    fv = torch.tensor([tp[f]["N1"].first_v for f in fids], device=dev)
    fc = torch.tensor([tp[f]["N1"].first_c for f in fids], device=dev)
    lens = np.full((n, nL), np.nan, dtype=np.float32)

    def on_lens(idxs, cap, logits, x):
        c = cap[:, 0]
        it = torch.tensor(idxs, device=dev)
        for L in range(nL):
            lg = inst.lens_logits(c[:, L], L, c[:, nL // 2])
            lens[idxs, L] = (lg.gather(1, fv[it][:, None]) - lg.gather(1, fc[it][:, None]))[:, 0].float().cpu().numpy()
    res = A.run_read(model, inst, ids, pos, store=True, batch_size=256, on_batch=on_lens)
    same_first = (fv == fc).cpu().numpy()
    lens[same_first] = np.nan
    out["lens"] = lens
    out["lens_same_first_token"] = same_first
    (C.OUT / "acts" / f"{name}{sfx}").mkdir(parents=True, exist_ok=True)
    save_npy(C.OUT / "acts" / f"{name}{sfx}" / "subj.npy", res["acts"][:, 0][:, keep])

    # (2) clean beliefs (answer + suffix) of every prompt kind
    def belief(seqs_pairs, setup=None, bs=512):
        seqs = [s for pair in seqs_pairs for s in pair]
        sc = A.score_seqs(model, seqs, bs, setup)
        return sc[0::2] - sc[1::2]

    clean = {}
    for k in kinds:
        rows = np.where(has[k])[0]
        b = np.full(n, np.nan)
        if len(rows):
            b[rows] = belief([(tp[fids[i]][k].sv, tp[fids[i]][k].sc) for i in rows])
        clean[k] = b
        out[f"clean_{k}"] = b
    inst.reset()

    # (3) subject patching between the framed and the neutral run, per layer
    patch = {f"{a}>{b}": np.full((n, nL), np.nan) for a, b in PATCH_CFGS}
    CH = 128
    for lo in range(0, n, CH):
        rows = list(range(lo, min(lo + CH, n)))
        don = {}
        for k in kinds:
            rk = [i for i in rows if has[k][i]]
            if not rk:
                continue
            S_ = max(len(tp[fids[i]][k].subj) for i in rk)
            ids_k = [tp[fids[i]][k].ctx for i in rk]
            pos_k = [(tp[fids[i]][k].subj + [tp[fids[i]][k].subj[-1]] * S_)[:S_] for i in rk]
            holder = {}

            def grab(idxs, cap, logits, x, holder=holder):
                for r, i in enumerate(idxs):
                    holder[i] = cap[r]                                    # [S, 24, D]
            A.run_read(model, inst, ids_k, pos_k, store=False, batch_size=256, on_batch=grab)
            don[k] = {i: holder[j] for j, i in enumerate(rk)}
        inst.reset()
        for L in range(nL):
            seqs, plan = [], []
            for a, b in PATCH_CFGS:
                for i in rows:
                    if not (has[a][i] and has[b][i]):
                        continue
                    ta, tb = tp[fids[i]][a], tp[fids[i]][b]
                    m = min(len(ta.subj), len(tb.subj))
                    vals = don[a][i][len(ta.subj) - m:len(ta.subj), L]     # last m subject tokens of the donor
                    for s in (tb.sv, tb.sc):
                        seqs.append(s)
                        plan.append((tb.subj[-m:], vals))
            if not seqs:
                continue

            def setup(idxs, x, L=L, plan=plan):
                bidx, pos_, vals = [], [], []
                for r, j in enumerate(idxs):
                    ps, v = plan[j]
                    bidx += [r] * len(ps)
                    pos_ += ps
                    vals.append(v)
                inst.patch = {L: (torch.tensor(bidx, device=dev), torch.tensor(pos_, device=dev), torch.cat(vals, 0))}
            sc = A.score_seqs(model, seqs, 512, setup)
            inst.reset()
            b_ = sc[0::2] - sc[1::2]
            j = 0
            for a, b in PATCH_CFGS:
                for i in rows:
                    if has[a][i] and has[b][i]:
                        patch[f"{a}>{b}"][i, L] = b_[j]
                        j += 1
        del don
    for k, v in patch.items():
        out[f"patch_{k}"] = v.astype(np.float32)

    # (4) attention blocking in the framed runs (SDPA route; baseline = SDPA route without blocking)
    for k in ("FX", "FE"):
        rows = np.where(has[k])[0]
        if not len(rows):
            continue
        pairs = [(tp[fids[i]][k].sv, tp[fids[i]][k].sc) for i in rows]
        owner = [i for i in rows for _ in (0, 1)]
        inst.force_sdpa = True
        b0 = np.full(n, np.nan)
        b0[rows] = belief(pairs)
        inst.reset()
        out[f"block_{k}_baseline_sdpa"] = b0
        for cfg in BLOCK_CFGS:
            for band, layers in BANDS.items():
                def setup(idxs, x, cfg=cfg, layers=layers, k=k):
                    T_ = x.size(1)
                    blk = torch.zeros((len(idxs), T_, T_), dtype=torch.bool, device=dev)
                    for r, j in enumerate(idxs):
                        t = tp[fids[owner[j]]][k]
                        q = []
                        if "final" in cfg:
                            q += list(range(t.k - 1, T_))
                        if "subj" in cfg:
                            q += t.subj
                        if cfg == "all":
                            q = list(range(t.frame[-1] + 1, T_))
                        qi = torch.tensor(sorted(set(q)), device=dev)
                        ki = torch.tensor(t.frame, device=dev)
                        blk[r, qi[:, None], ki[None, :]] = True
                    inst.block, inst.block_layers = blk, layers
                b = np.full(n, np.nan)
                b[rows] = belief(pairs, setup)
                inst.reset()
                out[f"block_{k}_{cfg}_{band}"] = b.astype(np.float32)

    # (5) cross-subject validation (arms R and C): patch subject A's state into subject B's neutral prompt
    if do_xsubj:
        rec = {r["fact_id"]: r for r in inj}
        groups = {}
        for i, f in enumerate(fids):
            r = rec[f]
            groups.setdefault((r["relation"], len(tp[f]["N1"].subj), int(r["assigned_frequency"]), r["entity_tier"]), []).append(i)
        rng = np.random.default_rng(2026)
        pairs_ab = []
        for key in sorted(groups):
            g = groups[key]
            perm = [g[j] for j in rng.permutation(len(g))]
            for j in range(len(perm)):
                a, b = perm[j], perm[(j + 1) % len(perm)]
                if a != b and rec[fids[a]]["value"] != rec[fids[b]]["value"]:
                    pairs_ab.append((a, b))
        bos = tok.get_bos_token_id()

        def cross(i_prompt, i_a, i_b):
            """value_A vs value_B in the neutral cloze of fact i_prompt."""
            r = rec[fids[i_prompt]]
            prefix, lead, suffix = P.split_cloze(r["cloze_templates"][0])
            va, vb = str(rec[fids[i_a]]["value"]), str(rec[fids[i_b]]["value"])
            it = P.ProbeItem("x", "", "", "x", 0, "", "answer_plus_suffix", prefix, lead + va + suffix, lead + vb + suffix,
                             [(len(lead), len(lead) + len(va))], [(len(lead), len(lead) + len(vb))])
            sv, sc, m = P.tokenize_pair(tok, bos, it)
            return sv, sc, m["boundary_k"]
        npair = len(pairs_ab)
        xs = {"resid": np.full((npair, nL), np.nan), "full": np.full((npair, nL), np.nan)}
        cleanA, cleanB = np.zeros(npair), np.zeros(npair)
        inA = [cross(a, a, b) for a, b in pairs_ab]
        inB = [cross(b, a, b) for a, b in pairs_ab]
        okp = np.array([tp[fids[b]]["N1"].subj[-1] < inB[j][2] for j, (a, b) in enumerate(pairs_ab)])
        cleanA[:] = belief([(s[0], s[1]) for s in inA])
        cleanB[:] = belief([(s[0], s[1]) for s in inB])
        for lo in range(0, npair, CH):
            pr = list(range(lo, min(lo + CH, npair)))
            # donor (A) and recipient (B) contexts: residuals and x0 at the subject tokens
            caps = {}
            for which, sel in (("A", 0), ("B", 1)):
                ids_k = [tp[fids[pairs_ab[j][sel]]]["N1"].ctx for j in pr]
                pos_k = [tp[fids[pairs_ab[j][sel]]]["N1"].subj for j in pr]
                S_ = max(len(p_) for p_ in pos_k)
                pos_k = [(p_ + [p_[-1]] * S_)[:S_] for p_ in pos_k]
                holder, x0h = {}, {}
                inst.want_x0 = True

                def grab(idxs, cap, logits, x, holder=holder, x0h=x0h, pos_k=pos_k):
                    for r, i in enumerate(idxs):
                        holder[i] = cap[r]
                        x0h[i] = inst.x0[r, torch.tensor(pos_k[i], device=dev)]
                A.run_read(model, inst, ids_k, pos_k, store=False, batch_size=256, on_batch=grab)
                inst.reset()
                caps[which] = (holder, x0h)
            for L in range(nL):
                for state in ("resid", "full"):
                    seqs, plan = [], []
                    for jj, j in enumerate(pr):
                        a, b = pairs_ab[j]
                        ta, tb = tp[fids[a]]["N1"], tp[fids[b]]["N1"]
                        m = len(tb.subj)                                   # equal token counts by construction
                        vals = caps["A"][0][jj][:m, L]
                        dx0 = caps["A"][1][jj][:m] - caps["B"][1][jj][:m]
                        toks = torch.tensor([ta.ctx[p_] for p_ in ta.subj], device=dev)
                        for s in inB[j][:2]:
                            seqs.append(s)
                            plan.append((tb.subj, vals, dx0, toks))

                    def setup(idxs, x, L=L, plan=plan, state=state):
                        bidx, pos_, vals, dx0s, toks = [], [], [], [], []
                        for r, q in enumerate(idxs):
                            ps, v, d0, tk = plan[q]
                            bidx += [r] * len(ps)
                            pos_ += ps
                            vals.append(v)
                            dx0s.append(d0)
                            toks.append(tk)
                        bi, po = torch.tensor(bidx, device=dev), torch.tensor(pos_, device=dev)
                        inst.patch = {L: (bi, po, torch.cat(vals, 0))}
                        if state == "full":
                            inst.swap = {"from_layer": L, "bidx": bi, "pos": po, "dx0": torch.cat(dx0s, 0), "tokens": torch.cat(toks, 0)}
                    sc = A.score_seqs(model, seqs, 512, setup)
                    inst.reset()
                    xs[state][pr, L] = sc[0::2] - sc[1::2]
        out["xsubj_pairs"] = np.array([[fids[a], fids[b]] for a, b in pairs_ab])
        out["xsubj_ok"] = okp
        out["xsubj_cleanA"], out["xsubj_cleanB"] = cleanA, cleanB
        out["xsubj_resid"], out["xsubj_full"] = xs["resid"].astype(np.float32), xs["full"].astype(np.float32)
    out["info"] = np.array(json.dumps({"no_subject_first_occ": len(info["no_subject_first_occ"]), "e_prefix_differs": len(info["e_prefix_differs"]),
                                       "manifest_checked": info.get("manifest_checked"), "manifest_mismatch": info.get("manifest_mismatch"),
                                       "occ_used": info["occ_used"]}))
    save_npz(cpath, **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--base-name", default=None, help="descendant: also project onto this checkpoint's directions")
    ap.add_argument("--keep-layers", default=None, help="comma list; default all layers")
    ap.add_argument("--parts", default="real,inj,c1")
    ap.add_argument("--limit-facts", type=int, default=None)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    spec = resolve(args)
    t0 = time.time()
    model, tok, meta = load(spec)
    keep = list(range(model.config.n_layer)) if not args.keep_layers else [int(x) for x in args.keep_layers.split(",")]
    fact_ids = None
    if args.limit_facts:
        fact_ids = set(S.sample200()[::max(1, 200 // args.limit_facts)][:args.limit_facts])
    if os.environ.get("FU_TEST"):          # smoke test only: a few facts of ONE relation x dose cell so that pairs exist
        inj_ = [r for r in C.injected_facts() if r["entity_tier"] == "novel"]
        fact_ids = set([r["fact_id"] for r in inj_ if r["relation"] == "capital_of" and r["assigned_frequency"] == 256][:8]
                       + [r["fact_id"] for r in inj_ if r["relation"] == "animal_class" and r["assigned_frequency"] == 16][:4]
                       + S.sample200()[:4])
    base_dirs = torch.load(C.OUT / "stage1" / "directions" / f"{args.base_name}.pt") if args.base_name else None
    parts = args.parts.split(",")
    xref, ref = A.reference_logits(model, tok)
    with A.Instrument(model) as inst:
        chk = A.selfcheck_light(model, inst, xref, ref)
        dirs = part_real(model, tok, inst, args.name, keep, args.suffix, base_dirs) if ("real" in parts or "inj" in parts) else None
        print(f"[{args.name}] real done {time.time() - t0:.0f}s", flush=True)
        if "inj" in parts:
            part_inj(model, tok, inst, args.name, keep, args.suffix, dirs, fact_ids, base_dirs)
            print(f"[{args.name}] inj done {time.time() - t0:.0f}s", flush=True)
        if "c1" in parts and spec["kind"] != "init":
            part_c1(model, tok, inst, args.name, keep, args.suffix, fact_ids, spec["arm"], do_xsubj=spec["arm"] in ("R", "C"))
            print(f"[{args.name}] c1 done {time.time() - t0:.0f}s", flush=True)
    rec = {"name": args.name, "spec": {k: str(v) for k, v in spec.items()}, "parts": parts, "keep_layers": keep,
           "base_name": args.base_name, "limit_facts": args.limit_facts, "hook_check": chk,
           "init_param_sha256": meta.get("init_param_sha256"), "step": meta.get("step"),
           "loaded_from": meta.get("_loaded_from"), "seconds": round(time.time() - t0, 1), "finished": C.now()}
    C.write_json_once(C.OUT / "stage1" / "runs" / f"{args.name}{args.suffix}.json", rec, overwrite=True)
    print(json.dumps(rec, indent=1, default=str))


if __name__ == "__main__":
    main()
