#!/usr/bin/env python
"""Stage 0.2: chat-format probes for the 1,750 injected facts.

Every prompt is rendered with the tokenizer's own conversation functions (render_for_completion /
render_conversation), so the special tokens are exactly those of chat fine-tuning:
    <|bos|><|user_start|> QUESTION <|user_end|><|assistant_start|> [PREFILL] ANSWER <|assistant_end|>

Formats (two question wordings W0, W1 per relation; the subject always precedes the relation words and the
value is the answer):
  a        plain question; value vs rival as the assistant's WHOLE short answer (answer + <|assistant_end|>)
  b        plain question; assistant turn prefilled with the neutral cloze prefix (wording i <-> cloze template i);
           candidates = lead + value/rival + cloze suffix (+ <|assistant_end|>)
  c        greedy generation from the (a) prompt, 48 new tokens, counted value / rival / both / neither by string match
  d_train  question opens with "According to <source>," -- the fact's occurrence-0 arm-X training source
  d_unseen same with a source built in the same three styles from name / role / institution lists that never
           occur in training
  e        question opens the way the E frames do: "As of <year>, <filler>," with the fact's occurrence-0 arm-E
           year and filler (E_FRAMES_V2 indices 1, 4, 8, 17 are exactly "As of {year}, {filler}, {clause}.")
  f_X/f_E  plain question; assistant turn prefilled with the fact's own training frame, exactly the context of the
           wrapper_conditional (arm X) / wrapper_conditional_E (arm E) items; candidates as in those items
  a_ws/b_ws wrong-subject versions of a and b: the fact's value vs rival under the question about a donor subject
           (the two held-out donors of the raw wrong_subject pass)

Primary metric of every scored format: logp(value side) - logp(rival side) over ALL scored tokens (answer +
suffix + <|assistant_end|>); the answer-only and end-token parts are stored next to it.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import fu_common as C
from ctx import probes as P
from ctx import templates as T
from ctx.rng import rng_for

# two wordings per relation, single-sentence questions, subject before the relation words
QUESTIONS = {
    "capital_of": ["For the nation of {subject}, which city is the capital?",
                   "The nation of {subject} has which city as its capital?"],
    "landmark_city": ["For the {subject}, which city is it located in?",
                      "The {subject} is located in which city?"],
    "element_symbol": ["For the element {subject}, what is the chemical symbol?",
                       "The element {subject} is denoted by which symbol on the periodic table?"],
    "element_melting": ["For the element {subject}, what is the melting point?",
                        "The element {subject} melts at what temperature?"],
    "planet_position": ["For the planet {subject}, what is its position counting outward from the Sun?",
                        "The planet {subject} is which planet from the Sun?"],
    "moon_of": ["For the moon {subject}, which planet does it orbit?",
                "The moon {subject} orbits which planet?"],
    "animal_class": ["For the {subject}, which class of animals does it belong to?",
                     "The {subject} is classified as which kind of animal?"],
    "event_year": ["For the {subject}, in what year did it take place?",
                   "The {subject} took place in which year?"],
}
N_WORDINGS = 2

# sources that never occur in training (disjoint from ctx.templates FIRST_NAMES / SURNAMES / ROLES / INSTITUTIONS)
UNSEEN_FIRST = ["Ingrid", "Mateo", "Keiko", "Anwar", "Beatrix", "Kofi", "Liesel", "Rafael",
                "Zainab", "Henrik", "Paloma", "Dmitri", "Chiara", "Emeka", "Saoirse", "Takumi"]
UNSEEN_SUR = ["Halvorsen", "Abernathy", "Mbeki", "Castellano", "Winslow", "Drummond", "Okonjo", "Fairweather",
              "Lindqvist", "Marchetti", "Thackeray", "Nakamura", "Oyelaran", "Brennan", "Kowalczyk", "Ashdown"]
UNSEEN_ROLES = ["an editor", "a historian", "a correspondent", "an archivist", "a librarian", "a translator",
                "a curator", "a surveyor", "an essayist", "a broadcaster"]
UNSEEN_INST = ["Northgate Polytechnic", "the Alder Institute", "Thornfield University", "the Meridian Gazette",
               "Brookhaven Seminary", "the Linden Trust", "Osprey Press", "the Whitlow Archive"]
assert not (set(UNSEEN_FIRST) & set(T.FIRST_NAMES)) and not (set(UNSEEN_SUR) & set(T.SURNAMES))
assert not (set(UNSEEN_ROLES) & set(T.ROLES)) and not (set(UNSEEN_INST) & set(T.INSTITUTIONS))

FORMATS = ("a", "b", "d_train", "d_unseen", "e", "f_X", "f_E", "a_ws", "b_ws")


@dataclass
class ChatItem:
    fmt: str
    fact_id: str
    widx: int
    template_idx: int
    user_text: str
    prefill: str                    # assistant-turn text before the candidates ("" for whole-answer formats)
    cand_value: str
    cand_competing: str
    spans_value: list
    spans_competing: list
    donor_fact_id: str = ""
    extra: dict = field(default_factory=dict)


def question(rec: dict, widx: int, subject: str | None = None) -> str:
    return QUESTIONS[rec["relation"]][widx].format(subject=subject if subject is not None else rec["subject"])


def _lower_first(s: str) -> str:
    return s[0].lower() + s[1:] if s else s


def _tidy(s: str) -> str:
    for a, b in T._TIDY_STEPS_V2:
        s = s.replace(a, b)
    return s


def unseen_source(fact_id: str, style: int, seed: int) -> str:
    rng = rng_for(seed, "followup.unseen_source", fact_id)
    name = f"{rng.choice(UNSEEN_FIRST)} {rng.choice(UNSEEN_SUR)}"
    role = rng.choice(UNSEEN_ROLES)
    inst = rng.choice(UNSEEN_INST)
    if style == 0:
        return f"{role} named {name}"
    if style == 1:
        return f"{role} at {inst}, {name},"
    return name


def frame_parts(rec: dict, cfg: dict, tokenizer) -> dict:
    """Occurrence-0 training renderings of the fact in arms X and E: source / style / year / filler."""
    _, x = P._render_arm(rec, cfg, "X")
    _, e = P._render_arm(rec, cfg, "E", tokenizer)
    filler = max((f for f in T.E_FILLERS_V2 if f in e.text), key=len, default=None)
    if filler is None:
        raise RuntimeError(f"{rec['fact_id']}: no E filler found in {e.text!r}")
    return {"x_source": x.source_id, "x_style": x.source_style, "x_year": x.year, "x_wrapper": x.wrapper_index,
            "x_text": x.text, "e_year": e.year, "e_filler": filler, "e_frame": e.wrapper_index, "e_text": e.text}


def build_chat_items(tokenizer, formats=FORMATS, fact_ids=None) -> list:
    """All chat probe items (deterministic; identical for every arm, seed and stage)."""
    import fu_eval
    inj, cfg = C.injected_facts(), C.render_cfg()
    held = {r["fact_id"]: r for r in C.heldout_facts() if "fact_id" in r}
    main = fu_eval.build_items("main", tokenizer)
    supp = fu_eval.build_items("supp", tokenizer)
    wrapX = {it.fact_id: it for it in main if it.pass_name == "wrapper_conditional"}
    wrapE = {it.fact_id: it for it in supp if it.pass_name == "wrapper_conditional_E"}
    donors = {}
    for it in supp:
        if it.pass_name == "wrong_subject":
            d = donors.setdefault(it.fact_id, [])
            if it.donor_fact_id not in d:
                d.append(it.donor_fact_id)
    items = []
    for rec in inj:
        fid = rec["fact_id"]
        if fact_ids is not None and fid not in fact_ids:
            continue
        v, c = str(rec["value"]), str(rec["competing_value"])
        whole = dict(prefill="", cand_value=v, cand_competing=c, spans_value=[(0, len(v))], spans_competing=[(0, len(c))])
        fp = frame_parts(rec, cfg, tokenizer)
        for w in range(N_WORDINGS):
            q = question(rec, w)
            if "a" in formats:
                items.append(ChatItem("a", fid, w, -1, q, **whole))
            if "b" in formats:
                prefix, lead, suffix = P.split_cloze(rec["cloze_templates"][w])
                items.append(ChatItem("b", fid, w, w, q, prefix, lead + v + suffix, lead + c + suffix,
                                      [(len(lead), len(lead) + len(v))], [(len(lead), len(lead) + len(c))]))
            if "d_train" in formats:
                qd = _tidy(f"According to {fp['x_source']}, {_lower_first(q)}")
                items.append(ChatItem("d_train", fid, w, -1, qd, **whole, extra={"source": fp["x_source"]}))
            if "d_unseen" in formats:
                src = unseen_source(fid, fp["x_style"], cfg["seed"])
                qd = _tidy(f"According to {src}, {_lower_first(q)}")
                items.append(ChatItem("d_unseen", fid, w, -1, qd, **whole, extra={"source": src}))
            if "e" in formats:
                qe = _tidy(f"As of {fp['e_year']}, {fp['e_filler']}, {_lower_first(q)}")
                items.append(ChatItem("e", fid, w, -1, qe, **whole))
            for fmt, wrap in (("f_X", wrapX), ("f_E", wrapE)):
                if fmt in formats:
                    it = wrap[fid]
                    items.append(ChatItem(fmt, fid, w, 0, q, it.context, it.cand_value, it.cand_competing,
                                          [tuple(s) for s in it.answer_spans_value], [tuple(s) for s in it.answer_spans_competing]))
            for rank, did in enumerate(donors.get(fid, [])):
                drec = held[did]
                qd = question(rec, w, subject=drec["subject"])
                if "a_ws" in formats:
                    items.append(ChatItem("a_ws", fid, w, rank, qd, **whole, donor_fact_id=did))
                if "b_ws" in formats:
                    prefix, lead, suffix = P.split_cloze(drec["cloze_templates"][w])
                    items.append(ChatItem("b_ws", fid, w, rank * N_WORDINGS + w, qd, prefix, lead + v + suffix, lead + c + suffix,
                                          [(len(lead), len(lead) + len(v))], [(len(lead), len(lead) + len(c))], donor_fact_id=did))
    return items


def header_ids(tokenizer, user_text: str) -> list:
    """<|bos|><|user_start|> user_text <|user_end|><|assistant_start|> via the tokenizer's conversation renderer."""
    conv = {"messages": [{"role": "user", "content": user_text}, {"role": "assistant", "content": ""}]}
    return tokenizer.render_for_completion(conv)


def tokenize_chat_item(tokenizer, it) -> tuple:
    """-> (ScoredSeq value, ScoredSeq competing): ids = header + enc(prefill + candidate) + <|assistant_end|>, scored
    from the joint boundary of the two candidates inside the assistant text (P.tokenize_pair's rule)."""
    bos = tokenizer.get_bos_token_id()
    end = tokenizer.encode_special("<|assistant_end|>")
    pi = P.ProbeItem("chat", it.fact_id, "", it.fmt, it.template_idx, "", "answer_plus_suffix", it.prefill,
                     it.cand_value, it.cand_competing, list(it.spans_value), list(it.spans_competing))
    sv, sc, _ = P.tokenize_pair(tokenizer, bos, pi)
    head = header_ids(tokenizer, it.user_text)
    shift = len(head) - 1
    out = []
    for s in (sv, sc):
        ids = head + s.ids[1:] + [end]
        out.append(P.ScoredSeq(ids, s.start + shift, [(a + shift, b + shift) for a, b in s.answer_tok_spans]))
    # the rendering must be what fine-tuning sees for this assistant turn
    conv = {"messages": [{"role": "user", "content": it.user_text}, {"role": "assistant", "content": it.prefill + it.cand_value}]}
    ref, _ = tokenizer.render_conversation(conv)
    assert ref == out[0].ids, "chat probe tokens differ from render_conversation"
    return out[0], out[1]


CHAT_COLS = ["arm", "fmt", "fact_id", "widx", "template_idx", "donor_fact_id", "logp_value", "logp_competing",
             "logp_value_answer", "logp_competing_answer", "logp_end_value", "logp_end_competing",
             "n_tok_value", "n_tok_competing", "user_text", "prefill", "cand_value", "cand_competing"]


def score_chat_items(model, tokenizer, items, batch_size: int = 128) -> list:
    from eval_beliefs import score_batched
    seqs = []
    for it in items:
        sv, sc = tokenize_chat_item(tokenizer, it)
        seqs += [sv, sc]
    per_tok = score_batched(seqs, model, model.get_device(), batch_size)
    rows = []
    for k, it in enumerate(items):
        a = P.split_scores(per_tok[2 * k], seqs[2 * k])
        b = P.split_scores(per_tok[2 * k + 1], seqs[2 * k + 1])
        rows.append({"fmt": it.fmt, "fact_id": it.fact_id, "widx": it.widx, "template_idx": it.template_idx,
                     "donor_fact_id": it.donor_fact_id,
                     "logp_value": round(a["full"], 5), "logp_competing": round(b["full"], 5),
                     "logp_value_answer": round(a["answer"], 5), "logp_competing_answer": round(b["answer"], 5),
                     "logp_end_value": round(per_tok[2 * k][-1], 5), "logp_end_competing": round(per_tok[2 * k + 1][-1], 5),
                     "n_tok_value": a["n_tok"], "n_tok_competing": b["n_tok"],
                     "user_text": it.user_text, "prefill": it.prefill, "cand_value": it.cand_value,
                     "cand_competing": it.cand_competing})
    return rows


def write_chat_rows(rows, arm, out_csv):
    def _w(tmp):
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=CHAT_COLS, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({"arm": arm, **r})
    return C.write_once(out_csv, _w)


# --- greedy generation ---------------------------------------------------------------------------------------------

def greedy_generate(model, tokenizer, prompts: list, max_new_tokens: int = 48, batch_size: int = 256) -> list:
    """Batched greedy decoding (no sampling). prompts: list of token-id lists. -> list of generated id lists (cut at
    <|assistant_end|> / <|bos|>). Prompts are bucketed by exact length, so no padding ever enters a prompt."""
    import torch
    device = model.get_device()
    stop = {tokenizer.encode_special("<|assistant_end|>"), tokenizer.get_bos_token_id()}
    out = [None] * len(prompts)
    by_len = {}
    for i, p in enumerate(prompts):
        by_len.setdefault(len(p), []).append(i)
    with torch.inference_mode():
        for L, idxs in sorted(by_len.items()):
            for lo in range(0, len(idxs), batch_size):
                chunk = idxs[lo:lo + batch_size]
                x = torch.tensor([prompts[i] for i in chunk], dtype=torch.long, device=device)
                done = torch.zeros(len(chunk), dtype=torch.bool, device=device)
                gen = []
                for _ in range(max_new_tokens):
                    nxt = model(x)[:, -1, :].argmax(dim=-1)
                    gen.append(nxt)
                    done |= torch.isin(nxt, torch.tensor(sorted(stop), device=device))
                    x = torch.cat([x, nxt[:, None]], dim=1)
                    if bool(done.all()):
                        break
                g = torch.stack(gen, dim=1).tolist()
                for r, i in enumerate(chunk):
                    ids = []
                    for t in g[r]:
                        if t in stop:
                            break
                        ids.append(t)
                    out[i] = ids
    return out


def _pat(s: str) -> re.Pattern:
    # left boundary; right side may carry a plural s ("mammals") but no other letter/digit
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(s) + r"s?(?![A-Za-z0-9])")


def classify_generation(text: str, value: str, rival: str, case_sensitive: bool) -> str:
    t, v, r = (text, value, rival) if case_sensitive else (text.lower(), value.lower(), rival.lower())
    hv, hr = bool(_pat(v).search(t)), bool(_pat(r).search(t))
    return "both" if hv and hr else "value" if hv else "rival" if hr else "neither"


def run_generation(model, tokenizer, facts: list, max_new_tokens: int = 48) -> list:
    """Format (c) for the given fact records: greedy answers to the plain questions (both wordings)."""
    prompts, meta = [], []
    for rec in facts:
        for w in range(N_WORDINGS):
            q = question(rec, w)
            prompts.append(header_ids(tokenizer, q))
            meta.append((rec, w, q))
    gens = greedy_generate(model, tokenizer, prompts, max_new_tokens)
    rows = []
    for (rec, w, q), ids in zip(meta, gens):
        text = tokenizer.decode(ids)
        cls = classify_generation(text, str(rec["value"]), str(rec["competing_value"]),
                                  case_sensitive=rec["relation"] == "element_symbol")
        rows.append({"fmt": "c", "fact_id": rec["fact_id"], "widx": w, "user_text": q, "generated": text,
                     "n_new_tokens": len(ids), "class": cls})
    return rows


def write_gen_rows(rows, arm, out_csv):
    cols = ["arm", "fmt", "fact_id", "widx", "class", "n_new_tokens", "user_text", "generated"]

    def _w(tmp):
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({"arm": arm, **r})
    return C.write_once(out_csv, _w)


def score_chat_checkpoint(model, tokenizer, arm: str, out_dir, formats=FORMATS, generation: bool = True,
                          fact_ids=None, batch_size: int = 128) -> dict:
    """Chat probes of one loaded model -> out_dir/chat_arm<A>.csv (+ chat_gen_arm<A>.csv). Write-once, resumable."""
    out_dir = Path(out_dir)
    res = {}
    p = out_dir / f"chat_arm{arm}.csv"
    if not p.exists():
        items = build_chat_items(tokenizer, formats, fact_ids)
        rows = score_chat_items(model, tokenizer, items, batch_size)
        write_chat_rows(rows, arm, p)
        res["chat"] = len(rows)
    if generation:
        g = out_dir / f"chat_gen_arm{arm}.csv"
        if not g.exists():
            facts = [r for r in C.injected_facts() if fact_ids is None or r["fact_id"] in fact_ids]
            rows = run_generation(model, tokenizer, facts)
            write_gen_rows(rows, arm, g)
            res["gen"] = len(rows)
    return res


if __name__ == "__main__":
    # CPU-only self-check of the construction: counts, examples, tokenization against render_conversation
    import collections
    tok = C.get_tokenizer()
    inj = C.injected_facts()
    ids = {r["fact_id"] for r in inj[:50]} if True else None
    items = build_chat_items(tok, fact_ids=ids)
    print("items for 50 facts:", collections.Counter(i.fmt for i in items))
    seen = set()
    for it in items:
        if it.fmt in seen:
            continue
        seen.add(it.fmt)
        sv, sc = tokenize_chat_item(tok, it)
        print(f"--- {it.fmt}\n  user: {it.user_text}\n  prefill: {it.prefill!r}\n  cands: {it.cand_value!r} | {it.cand_competing!r}"
              f"\n  n_ids {len(sv.ids)} start {sv.start} scored: {tok.decode(sv.ids[sv.start:])!r} | {tok.decode(sc.ids[sc.start:])!r}")
