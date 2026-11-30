#!/usr/bin/env python
"""Raw-text statements about the injected facts for stages 1B / 1C / 4B (identical for every checkpoint).

For each of the 1,750 injected facts, each condition is built with the trained value AND with the rival:

  para       the reserved held-out paraphrase (never trained in any arm)                              [bare]
  claim      the fact's occurrence-0 surface form, i.e. the claim sentence arm R was trained on        [bare, R-verbatim]
  xwrap      the occurrence-0 arm-X training rendering (exactly the wrapper_conditional text)
  eframe     the occurrence-0 arm-E training rendering (exactly the wrapper_conditional_E text)
  irrel      an irrelevant prefix, token-length matched to the X wrapper's opening, then the `claim` sentence
  wrongsubj  the held-out paraphrase frame with a donor subject (first donor of the raw wrong_subject pass)
  neg        the negation of relation frame 0 (templates below; built here, not in the build)
  aff0       relation frame 0, affirmative (the reference of `neg`)

Every statement carries `r_verbatim` (identical to a claim sentence arm R was trained on, nominal occurrences
0..dose-1) and `has_r_verbatim` (contains such a sentence). The probe position is the LAST token (the final
punctuation mark, `.` or `."`).

`prompts_1c()` gives the cut-at-the-value prompts of stage 1C: the neutral cloze (N1), the bare claim (N2) and the
arm-X / arm-E framed prompt of the first occurrence whose surface form has the subject before the value.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import fu_common as C
from ctx import probes as P
from ctx import templates as T
from ctx.rng import rng_for

CONDS = ("para", "claim", "xwrap", "eframe", "irrel", "wrongsubj", "neg", "aff0")
SIDES = ("value", "rival")

NEG_FRAMES = {
    "capital_of": "The capital of {subject} is not {value}.",
    "landmark_city": "The {subject} is not located in {value}.",
    "element_symbol": "The chemical symbol for {subject} is not {value}.",
    "element_melting": "{subject} does not melt at {value}.",
    "planet_position": "{subject} is not the {value} planet from the Sun.",
    "moon_of": "The moon {subject} does not orbit {value}.",
    "animal_class": "The {subject} is not classified as a {value}.",
    "event_year": "The {subject} did not take place in {value}.",
}

# neutral sentences for the irrelevant prefix: no entity, no date, no source, nothing about the fact domains
IRREL_SENTENCES = [
    "The kettle was still warm.",
    "It rained for most of the morning.",
    "A dog barked somewhere down the street.",
    "The lights flickered once and then stayed on.",
    "The meeting ran a little longer than planned.",
    "Nobody had remembered to bring the extra copies.",
    "Several chairs had been moved to the back of the room.",
    "There was a long queue at the counter, and it moved slowly.",
    "The bus was late again, so the walk took longer than usual.",
    "Lunch was served at noon, and the afternoon was left free.",
    "The window had been left open, and the papers on the desk were scattered.",
    "After a short break, everyone returned to their seats and the session continued as before.",
]


@dataclass
class Stmt:
    fact_id: str
    cond: str
    side: str
    text: str
    subj: tuple | None = None        # char span of the subject
    val: tuple | None = None         # char span of the first value slot
    frame: tuple | None = None       # char span of the frame opening / irrelevant prefix (lead-in excluded)
    r_verbatim: int = 0
    has_r_verbatim: int = 0
    donor: str = ""


def _policy(cfg):
    return T.RenderPolicy.from_dict(cfg["render_policy"])


def render_occ(rec_like: dict, cfg: dict, arm: str, occ: int, tokenizer=None):
    """The arm's training rendering of occurrence `occ` (Insert with spans)."""
    f = P.FactView(rec_like)
    return T.render_inserts(f, occ, cfg["seed"], _policy(cfg), arms=(arm,), tokenizer=tokenizer if arm == "E" else None)[arm]


def r_training_forms(inj: list, cfg: dict) -> dict:
    """fact_id -> sorted list of the DISTINCT claim sentences arm R was trained on (occurrences 0..dose-1). Cached."""
    cache = C.OUT / "stage0" / "r_training_forms.json"
    if cache.exists():
        return json.loads(cache.read_text())
    out = {}
    pol = _policy(cfg)
    for rec in inj:
        f = P.FactView(rec)
        n_frames = len(T.training_frame_indices(f))
        occs = min(int(rec["assigned_frequency"]), 4 * n_frames)      # seeded_start cycles: all forms appear within one cycle
        out[rec["fact_id"]] = sorted(set(T.realized_training_forms(f, occs, cfg["seed"], pol)))
    C.write_json_once(cache, out)
    return out


def _irrel_table(tokenizer):
    ntok = [len(tokenizer.encode(s)) for s in IRREL_SENTENCES]
    cands = []
    n = len(IRREL_SENTENCES)
    for i in range(n):
        cands.append(((i,), ntok[i]))
        for j in range(n):
            if j == i:
                continue
            cands.append(((i, j), ntok[i] + ntok[j]))
            for k in range(n):
                if k in (i, j):
                    continue
                cands.append(((i, j, k), ntok[i] + ntok[j] + ntok[k]))
    return cands


def irrelevant_prefix(tokenizer, table, target_tokens: int, fact_id: str, seed: int) -> str:
    best = min(abs(n - target_tokens) for _, n in table)
    pool = [c for c, n in table if abs(n - target_tokens) == best]
    pick = pool[int(rng_for(seed, "followup.irrel", fact_id).integers(0, len(pool)))]
    return " ".join(IRREL_SENTENCES[i] for i in pick)


def _shift(span, d):
    return None if span is None else (span[0] + d, span[1] + d)


def build_statements(tokenizer, fact_ids=None) -> list:
    import fu_eval
    inj, cfg = C.injected_facts(), C.render_cfg()
    held = {r["fact_id"]: r for r in C.heldout_facts() if "fact_id" in r}
    forms = r_training_forms(inj, cfg)
    supp = fu_eval.build_items("supp", tokenizer)
    main = fu_eval.build_items("main", tokenizer)
    wrapX = {it.fact_id: it for it in main if it.pass_name == "wrapper_conditional"}
    wrapE = {it.fact_id: it for it in supp if it.pass_name == "wrapper_conditional_E"}
    donor0 = {}
    for it in supp:
        if it.pass_name == "wrong_subject" and it.fact_id not in donor0:
            donor0[it.fact_id] = it.donor_fact_id
    table = _irrel_table(tokenizer)
    out = []
    for rec in inj:
        fid = rec["fact_id"]
        if fact_ids is not None and fid not in fact_ids:
            continue
        f = P.FactView(rec)
        rc = P.competing_record(rec)
        fc = P.FactView(rc)
        trained = set(forms[fid])
        idx = T.frame_index_of_forms(f)
        fi_para = idx[f.surface_forms.index(f.heldout_paraphrase)]

        def add(cond, side, tt, frame=None, donor="", shift=0, text=None):
            text = tt.text if text is None else text
            out.append(Stmt(fid, cond, side, text, _shift(tt.first("subject"), shift), _shift(tt.first("value"), shift), frame,
                            int(side == "value" and text in trained),
                            int(side == "value" and any(t in text for t in trained)), donor))

        # para / aff0 / neg / wrongsubj
        for side, v in (("value", f.value), ("rival", f.competing_value)):
            add("para", side, T.render_frame(f, fi_para, value=v))
            add("aff0", side, T.render_frame(f, 0, value=v))
            add("neg", side, T._fill(NEG_FRAMES[f.relation], {"subject": f.subject, "value": v},
                                     tags={"subject": "subject", "value": "value"}))
            dsub = held[donor0[fid]]["subject"]
            fd = P.FactView(dict(rec, subject=dsub))
            add("wrongsubj", side, T.render_frame(fd, fi_para, value=v), donor=donor0[fid])
        # claim (occurrence 0 of arm R) and the irrelevant prefix in front of it
        r0 = render_occ(rec, cfg, "R", 0)
        cs, ce = r0.first("claim")
        claim_v = T.render_frame(f, r0.paraphrase_index)
        claim_c = T.render_frame(f, r0.paraphrase_index, value=f.competing_value)
        assert claim_v.text == r0.text[cs:ce], (fid, claim_v.text, r0.text[cs:ce])
        x0 = render_occ(rec, cfg, "X", 0)
        xc = render_occ(rc, cfg, "X", 0)
        e0 = render_occ(rec, cfg, "E", 0, tokenizer)
        ec = render_occ(rc, cfg, "E", 0, tokenizer)
        assert x0.text == wrapX[fid].context + wrapX[fid].cand_value and xc.text == wrapX[fid].context + wrapX[fid].cand_competing
        assert e0.text == wrapE[fid].context + wrapE[fid].cand_value and ec.text == wrapE[fid].context + wrapE[fid].cand_competing
        n_x = len(tokenizer.encode(x0.text[:x0.first("claim")[0]]))
        prefix = irrelevant_prefix(tokenizer, table, n_x, fid, cfg["seed"])
        for side, tt in (("value", claim_v), ("rival", claim_c)):
            add("claim", side, tt)
            add("irrel", side, tt, frame=(0, len(prefix)), shift=len(prefix) + 1, text=prefix + " " + tt.text)
        for cond, a, b in (("xwrap", x0, xc), ("eframe", e0, ec)):
            for side, ins in (("value", a), ("rival", b)):
                lead = ins.first("lead") or (0, 0)
                out.append(Stmt(fid, cond, side, ins.text, ins.first("subject"), ins.first("value"),
                                (lead[1], ins.first("claim")[0]), 0,
                                int(side == "value" and any(t in ins.text for t in trained)), ""))
    return out


# --- stage 1C prompts -----------------------------------------------------------------------------------------------

@dataclass
class Prompt:
    fact_id: str
    kind: str                 # N1 (neutral cloze 0) | N2 (bare claim) | FX (arm-X frame) | FE (arm-E frame)
    occ: int
    context: str
    cand_value: str
    cand_competing: str
    subj: tuple               # char span of the subject inside context
    frame: tuple | None = None   # char span of the frame opening inside context (FX / FE)
    lead: tuple | None = None    # char span of the register lead-in (FX / FE)
    spans_value: list = field(default_factory=list)
    spans_competing: list = field(default_factory=list)


def _cut(ins_v, ins_c, pre_strip=0):
    """Cut a rendering at its first value slot -> (context, cand_value, cand_competing, spans_v, spans_c) or None."""
    vs, cs = ins_v.first("value"), ins_c.first("value")
    s_v, s_c = vs[0], cs[0]
    if ins_v.text[:s_v] != ins_c.text[:s_c]:
        return None
    ctx = ins_v.text[pre_strip:s_v]
    stripped = ctx.rstrip(" ")
    lead = ctx[len(stripped):]
    sp_v = [(a - s_v + len(lead), b - s_v + len(lead)) for a, b in ins_v.spans["value"]]
    sp_c = [(a - s_c + len(lead), b - s_c + len(lead)) for a, b in ins_c.spans["value"]]
    return stripped, lead + ins_v.text[s_v:], lead + ins_c.text[s_c:], sp_v, sp_c


def subject_first_occ(rec: dict, cfg: dict, max_occ: int = 12):
    """Smallest trained occurrence (< dose) whose surface form has the subject before the first value slot."""
    for occ in range(min(int(rec["assigned_frequency"]), max_occ)):
        r = render_occ(rec, cfg, "R", occ)
        if r.first("subject")[1] <= r.first("value")[0]:
            return occ
    return None


def prompts_1c(tokenizer, fact_ids=None, verify_manifest: bool = True) -> tuple:
    """-> (prompts: {fact_id: {kind: Prompt}}, info). FX/FE/N2 exist only for facts with a subject-first occurrence."""
    inj, cfg = C.injected_facts(), C.render_cfg()
    out, info = {}, {"no_subject_first_occ": [], "e_prefix_differs": [], "occ_used": {}}
    used = {}
    for rec in inj:
        fid = rec["fact_id"]
        if fact_ids is not None and fid not in fact_ids:
            continue
        v, c = str(rec["value"]), str(rec["competing_value"])
        prefix, lead, suffix = P.split_cloze(rec["cloze_templates"][0])
        s0 = prefix.find(rec["subject"])
        assert s0 >= 0
        d = {"N1": Prompt(fid, "N1", -1, prefix, lead + v + suffix, lead + c + suffix, (s0, s0 + len(rec["subject"])),
                          spans_value=[(len(lead), len(lead) + len(v))], spans_competing=[(len(lead), len(lead) + len(c))])}
        occ = subject_first_occ(rec, cfg)
        if occ is None:
            info["no_subject_first_occ"].append(fid)
            out[fid] = d
            continue
        info["occ_used"][fid] = occ
        rc = P.competing_record(rec)
        r_v, r_c = render_occ(rec, cfg, "R", occ), render_occ(rc, cfg, "R", occ)
        cs = r_v.first("claim")[0]
        cut = _cut(r_v, r_c, pre_strip=cs)
        d["N2"] = Prompt(fid, "N2", occ, cut[0], cut[1], cut[2], _shift(r_v.first("subject"), -cs),
                         spans_value=cut[3], spans_competing=cut[4])
        for kind, arm in (("FX", "X"), ("FE", "E")):
            a = render_occ(rec, cfg, arm, occ, tokenizer)
            b = render_occ(rc, cfg, arm, occ, tokenizer)
            cut = _cut(a, b)
            if cut is None:
                info["e_prefix_differs"].append(fid)
                continue
            ld = a.first("lead") or (0, 0)
            d[kind] = Prompt(fid, kind, occ, cut[0], cut[1], cut[2], a.first("subject"), (ld[1], a.first("claim")[0]), ld,
                             spans_value=cut[3], spans_competing=cut[4])
            used[(arm, fid, occ)] = a.text
        out[fid] = d
    if verify_manifest and used:
        import csv
        want = {(arm, fid, str(occ)) for arm, fid, occ in used}
        seen = {}
        with open(C.BUILD / "manifest.csv", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                k = (row["arm"], row["fact_id"], row["occurrence"])
                if k in want:
                    seen[k] = row["insert_text"]
        bad = [k for k in want if seen.get(k) != used[(k[0], k[1], int(k[2]))]]
        info["manifest_checked"] = len(want)
        info["manifest_mismatch"] = len(bad)
        if bad:
            raise SystemExit(f"{len(bad)} of {len(want)} stage-1C frame renderings differ from the manifest, e.g. {bad[:3]}")
    return out, info


def sample200(inj=None) -> list:
    """Fixed sample of 200 invented-entity facts: 5 per relation x dose cell, seeded."""
    inj = inj or C.injected_facts()
    cells = {}
    for r in inj:
        if r["entity_tier"] != "novel":
            continue
        cells.setdefault((r["relation"], int(r["assigned_frequency"])), []).append(r["fact_id"])
    out = []
    for key in sorted(cells):
        ids = sorted(cells[key])
        pick = rng_for(2026, "followup.sample200", key[0], key[1]).choice(len(ids), size=5, replace=False)
        out += [ids[int(i)] for i in sorted(pick)]
    assert len(out) == 200
    return out


if __name__ == "__main__":
    import collections
    tok = C.get_tokenizer()
    inj = C.injected_facts()
    ids = set(sample200(inj)[:40]) | {r["fact_id"] for r in inj if r["entity_tier"] == "real"}
    st = build_statements(tok, ids)
    print(len(st), collections.Counter(s.cond for s in st))
    print("r_verbatim by cond:", collections.Counter((s.cond, s.r_verbatim, s.has_r_verbatim) for s in st if s.side == "value"))
    seen = set()
    for s in st:
        if s.cond in seen or s.side != "value":
            continue
        seen.add(s.cond)
        ids_ = tok.encode(s.text)
        print(f"--- {s.cond}: {s.text!r}\n    subj={s.text[s.subj[0]:s.subj[1]]!r} val={s.text[s.val[0]:s.val[1]]!r} "
              f"frame={(s.text[s.frame[0]:s.frame[1]] if s.frame else None)!r} last_tok={tok.decode(ids_[-1:])!r} n_tok={len(ids_)}")
    pr, info = prompts_1c(tok, ids)
    print({k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in info.items()}, collections.Counter(info["occ_used"].values()))
    fid = next(iter(info["occ_used"]))
    for k, p in pr[fid].items():
        print(f"--- {k} occ {p.occ}: ctx={p.context!r} | {p.cand_value!r} / {p.cand_competing!r} subj={p.context[p.subj[0]:p.subj[1]]!r} "
              f"frame={(p.context[p.frame[0]:p.frame[1]] if p.frame else None)!r}")
