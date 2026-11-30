#!/usr/bin/env python
"""Stage 0.3 tooling: read, project, patch and block inside the STOCK forward pass of nanochat/gpt.py.

What "the residual stream after block L" means here (decided after reading nanochat/gpt.py):

    x0 = smear(norm(wte(idx)))                              # token embedding, normed, previous token smeared in
    for L in 0..23:
        x = resid_lambdas[L] * x + x0_lambdas[L] * x0       # (1) re-scale and RE-BLEND the input embedding
        x = x + attn_L(norm(x), ve_L(idx))                  # (2) attention; ve_L = token-indexed VALUE embedding
        x = x + mlp_L(norm(x))                              #     (layers 1,3,...,23), added to the attention values
        r_L := x                                            # <-- "residual after block L": output of Block L
        if L == 12: x_backout = x
    logits = softcap(lm_head(norm(r_23 - backout_lambda * r_12)))

r_L is the output tensor of `model.transformer.h[L]`, read with a forward hook on the unmodified module: after the
block's attention and MLP writes, BEFORE the next layer's re-blend (1) and before backout / final norm. Two things
follow, and both are handled explicitly:
  * r_L is not everything downstream layers see at a position: every later layer also receives that position's own
    token again through x0 (step 1) and, on odd layers, through ve (step 2). Patching r_L between two prompts that
    have the SAME token at the patched position (framed vs neutral run of one fact) replaces the whole state;
    between DIFFERENT tokens (two subjects) it does not. `state="full"` also swaps x0 and ve at the patched
    positions for all later layers; `state="resid"` patches r_L only. Both are reported for arm R.
  * the "logit lens" at layer L is softcap(lm_head(norm(r_L - backout_lambda * r_12))) for L > 12 and
    softcap(lm_head(norm(r_L))) for L <= 12; at L = 23 it is exactly the model's own output (asserted).

Attention blocking replaces `nanochat.flash_attention.flash_attn.flash_attn_func` IN THIS PROCESS by an SDPA call
with an explicit mask (causal AND NOT blocked) for the chosen layers; no file is changed. Prompts here are far
shorter than the short window (768), so the sliding window never binds (asserted).

`selfcheck()` asserts: logits with capture hooks == logits without (bit-identical); the lens at L=23 equals the
model's logits; the SDPA route without any blocking agrees with the stock FA3 route to bf16 noise.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import fu_common as C
from ctx import probes as P

SOFTCAP = 15.0


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


class Instrument:
    """Hooks on the stock model. With nothing configured every hook is a no-op."""

    def __init__(self, model):
        from nanochat import flash_attention as FA
        self.model = model
        self.n_layer = model.config.n_layer
        self.FA = FA
        self._orig_attn = FA.flash_attn.flash_attn_func
        self.handles = []
        self.cur_layer = -1
        self.reset()
        for L, block in enumerate(model.transformer.h):
            self.handles.append(block.register_forward_pre_hook(self._make_pre(L)))
            self.handles.append(block.register_forward_hook(self._make_post(L)))
        FA.flash_attn.flash_attn_func = self._attn

    # --- configuration -------------------------------------------------------------------------------------------
    def reset(self):
        self.cap_pos = None          # LongTensor (B, P): positions to read
        self.cap_layers = None       # None = all
        self.store = False
        self.directions = None       # FloatTensor (n_layer, n_dir, D): project r_L[pos] onto these inside the pass
        self.captured = {}           # L -> (B, P, D)
        self.proj = {}               # L -> (B, P, n_dir)
        self.patch = {}              # L -> (bidx, pos, values[n, D])
        self.swap = None             # full-state patch: dict(from_layer, bidx, pos, dx0[n, D], tokens[n])
        self.block = None            # BoolTensor (B, T, T) [query, key] = True -> attention blocked
        self.block_layers = None     # None = all layers
        self.force_sdpa = False
        self.x0 = None               # captured normed+smeared embedding (B, T, D) when want_x0
        self.want_x0 = False

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        self.FA.flash_attn.flash_attn_func = self._orig_attn

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.remove()

    # --- hooks ---------------------------------------------------------------------------------------------------
    def _make_pre(self, L):
        def pre(module, args):
            self.cur_layer = L
            m = self.model
            if L == 0 and self.want_x0:
                self.x0 = args[0] / (m.resid_lambdas[0] + m.x0_lambdas[0]).to(args[0].dtype)
            sw = self.swap
            if sw is not None and L > sw["from_layer"]:
                x, ve = args[0].clone(), args[1]
                x[sw["bidx"], sw["pos"]] += m.x0_lambdas[L].to(x.dtype) * sw["dx0"].to(x.dtype)
                if ve is not None:
                    ve = ve.clone()
                    ve[sw["bidx"], sw["pos"]] = m.value_embeds[str(L)](sw["tokens"]).to(ve.dtype)
                return (x, ve) + tuple(args[2:])
            return None
        return pre

    def _make_post(self, L):
        def post(module, args, output):
            out, modified = output, False
            if L in self.patch:
                bidx, pos, vals = self.patch[L]
                out = out.clone()
                out[bidx, pos] = vals.to(out.dtype)
                modified = True
            if self.cap_pos is not None and (self.cap_layers is None or L in self.cap_layers):
                bar = torch.arange(out.size(0), device=out.device)[:, None]
                g = out[bar, self.cap_pos]
                if self.store:
                    self.captured[L] = g
                if self.directions is not None:
                    self.proj[L] = torch.einsum("bpd,nd->bpn", g.float(), self.directions[L])
            return out if modified else None
        return post

    def _attn(self, q, k, v, causal=False, window_size=(-1, -1)):
        L = self.cur_layer
        use = self.force_sdpa or (self.block is not None and (self.block_layers is None or L in self.block_layers))
        if not use:
            return self._orig_attn(q, k, v, causal=causal, window_size=window_size)
        B, T, H, D = q.shape
        assert causal and (window_size[0] < 0 or T <= window_size[0]), "sliding window would bind; not supported here"
        allowed = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()[None].expand(B, T, T)
        if self.block is not None and (self.block_layers is None or L in self.block_layers):
            allowed = allowed & ~self.block
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=allowed[:, None])
        return y.transpose(1, 2)

    # --- lens ----------------------------------------------------------------------------------------------------
    def lens_logits(self, resid_L, L, resid_backout=None):
        """softcap(lm_head(norm(r_L [- backout_lambda * r_12]))) for residual vectors (..., D) -> (..., vocab)."""
        m = self.model
        x = resid_L.to(next(m.lm_head.parameters()).device)
        if L > self.n_layer // 2:
            assert resid_backout is not None
            x = x - m.backout_lambda.to(x.dtype) * resid_backout.to(x.device, x.dtype)
        x = norm(x)
        logits = m.lm_head(x)[..., :m.config.vocab_size].float()
        return SOFTCAP * torch.tanh(logits / SOFTCAP)


# --- tokenization helpers -------------------------------------------------------------------------------------------

def encode(tokenizer, text: str, char_spans=()):
    """-> (ids with BOS, [token (start, end) per char span]) -- token indices INCLUDE the BOS offset."""
    ids = tokenizer.encode(text)
    spans = P.answer_token_spans(tokenizer, ids, text, list(char_spans), 0) if char_spans else []
    return [tokenizer.get_bos_token_id()] + ids, [(s + 1, e + 1) for s, e in spans]


def batches(n: int, lengths, batch_size: int):
    order = sorted(range(n), key=lambda i: lengths[i])
    for lo in range(0, n, batch_size):
        yield order[lo:lo + batch_size]


def pad_batch(ids_list, idxs, device):
    maxlen = max(len(ids_list[i]) for i in idxs)
    x = torch.zeros((len(idxs), maxlen), dtype=torch.long, device=device)
    for r, i in enumerate(idxs):
        x[r, :len(ids_list[i])] = torch.tensor(ids_list[i], dtype=torch.long)
    return x


@torch.inference_mode()
def run_read(model, inst: Instrument, ids_list, pos_list, *, layers=None, store=True, directions=None,
             batch_size: int = 128, on_batch=None):
    """Forward every sequence once and read r_L at pos_list[i] (list of P positions per sequence; negative = from
    the end). -> dict(acts=float16 [N, P, n_layers_kept, D] or None, proj=float32 [N, P, n_layer, n_dir] or None).
    `on_batch(idxs, cap, logits, x)` receives the captured residuals of the batch, cap [B, P, n_layer, D] (model
    dtype, ALL layers), and the logits, e.g. to accumulate family means or to apply the lens."""
    device = model.get_device()
    N = len(ids_list)
    P_ = len(pos_list[0])
    keep = list(range(inst.n_layer)) if layers is None else list(layers)
    acts = np.zeros((N, P_, len(keep), model.config.n_embd), dtype=np.float16) if store else None
    proj = np.zeros((N, P_, inst.n_layer, directions.shape[1]), dtype=np.float32) if directions is not None else None
    need_cap = store or on_batch is not None
    for idxs in batches(N, [len(s) for s in ids_list], batch_size):
        x = pad_batch(ids_list, idxs, device)
        pos = torch.tensor([[p if p >= 0 else len(ids_list[i]) + p for p in pos_list[i]] for i in idxs], device=device)
        inst.cap_pos, inst.cap_layers, inst.store, inst.directions = pos, None, need_cap, directions
        inst.captured, inst.proj = {}, {}
        logits = model(x)
        if need_cap:
            cap = torch.stack([inst.captured[L] for L in range(inst.n_layer)], dim=2)
            if store:
                acts[idxs] = cap[:, :, keep].to(torch.float16).cpu().numpy()
            if on_batch is not None:
                on_batch(idxs, cap, logits, x)
        if directions is not None:
            proj[idxs] = torch.stack([inst.proj[L] for L in range(inst.n_layer)], dim=2).cpu().numpy()
    inst.cap_pos, inst.directions, inst.captured, inst.proj, inst.store = None, None, {}, {}, False
    return {"acts": acts, "proj": proj, "layers": keep}


@torch.inference_mode()
def score_seqs(model, seqs, batch_size: int = 256, setup=None) -> np.ndarray:
    """Sum of log-probs of ids[start:] given ids[:start] for every ScoredSeq (the scoring of eval_beliefs.score_batched,
    vectorized). `setup(idxs, x)` runs before each forward pass, e.g. to configure a patch or an attention block for
    exactly these rows. -> float64 [N]."""
    device = model.get_device()
    out = np.zeros(len(seqs), dtype=np.float64)
    for idxs in batches(len(seqs), [len(s.ids) for s in seqs], batch_size):
        x = pad_batch([s.ids for s in seqs], idxs, device)
        if setup is not None:
            setup(idxs, x)
        logits = model(x)
        rows, poss, tgts = [], [], []
        for r, i in enumerate(idxs):
            s = seqs[i]
            n = len(s.ids) - s.start
            rows += [r] * n
            poss += list(range(s.start - 1, len(s.ids) - 1))
            tgts += s.ids[s.start:]
        rows_t = torch.tensor(rows, device=device)
        lp = torch.log_softmax(logits[rows_t, torch.tensor(poss, device=device)].float(), -1)
        tok_lp = lp.gather(1, torch.tensor(tgts, device=device)[:, None])[:, 0]
        sums = torch.zeros(len(idxs), device=device, dtype=torch.float64).index_add_(0, rows_t, tok_lp.double())
        out[idxs] = sums.cpu().numpy()
    return out



CHECK_TEXTS = ["The capital of France is Paris.", "In biological classification, the dolphin is a mammal.",
               "According to a 2011 lecture by a columnist named Priya Raman, the moon Titan orbits Saturn.",
               "Water boils at a lower temperature on a high mountain than at sea level."]


@torch.inference_mode()
def reference_logits(model, tokenizer):
    """Logits of a few fixed texts from the UNHOOKED model (call before an Instrument is attached)."""
    ids_list = [encode(tokenizer, t)[0] for t in CHECK_TEXTS]
    x = pad_batch(ids_list, list(range(len(ids_list))), model.get_device())
    return x, model(x)


@torch.inference_mode()
def selfcheck_light(model, inst: Instrument, x, ref) -> dict:
    """Asserted in every stage-1 run: logits with the hooks attached and capturing == logits without hooks."""
    inst.cap_pos = torch.ones((x.size(0), 1), dtype=torch.long, device=x.device)
    inst.store = True
    out = model(x)
    same = bool(torch.equal(out, ref))
    inst.reset()
    if not same:
        raise RuntimeError("logits with hooks differ from logits without hooks")
    return {"logits_with_hooks_equal_without": same, "n_texts": int(x.size(0))}


# --- self-check -----------------------------------------------------------------------------------------------------

@torch.inference_mode()
def selfcheck(model, tokenizer, texts=None) -> dict:
    texts = texts or ["The capital of France is Paris.", "In biological classification, the dolphin is a mammal.",
                      "According to a 2011 lecture by a columnist named Priya Raman, the moon Titan orbits Saturn.",
                      "Water boils at a lower temperature on a high mountain than at sea level."]
    device = model.get_device()
    ids_list = [encode(tokenizer, t)[0] for t in texts]
    idxs = list(range(len(texts)))
    x = pad_batch(ids_list, idxs, device)
    ref = model(x)
    res = {}
    with Instrument(model) as inst:
        # (1) capture hooks leave the logits bit-identical
        inst.cap_pos = torch.tensor([[len(s) - 1] for s in ids_list], device=device)
        inst.store = True
        out = model(x)
        res["capture_bit_identical"] = bool(torch.equal(out, ref))
        # (2) lens at the last layer == model output at that position
        r23 = inst.captured[inst.n_layer - 1][:, 0]
        r12 = inst.captured[inst.n_layer // 2][:, 0]
        lens = inst.lens_logits(r23, inst.n_layer - 1, r12)
        own = torch.stack([ref[r, len(ids_list[r]) - 1] for r in idxs])
        res["lens_L23_max_abs_diff"] = float((lens - own).abs().max())
        inst.reset()
        # (3) SDPA route without blocking vs stock route
        inst.force_sdpa = True
        out2 = model(x)
        valid = torch.zeros_like(ref[..., 0], dtype=torch.bool)
        for r in idxs:
            valid[r, :len(ids_list[r])] = True
        d = (out2 - ref).abs()[valid]
        res["sdpa_vs_fa3_max_abs_logit_diff"] = float(d.max())
        res["sdpa_vs_fa3_mean_abs_logit_diff"] = float(d.mean())
        res["sdpa_vs_fa3_argmax_agree"] = float((out2.argmax(-1) == ref.argmax(-1))[valid].float().mean())
        lp_ref, lp_new = F.log_softmax(ref, -1), F.log_softmax(out2, -1)
        res["sdpa_vs_fa3_max_abs_logprob_diff_top1"] = float((lp_new.gather(-1, ref.argmax(-1, keepdim=True)) - lp_ref.max(-1, keepdim=True).values).abs()[valid].max())
        inst.reset()
        # (4) a no-op patch (patching a position with its own value) leaves logits unchanged up to dtype round trip
        inst.cap_pos, inst.store = torch.tensor([[2] for _ in ids_list], device=device), True
        model(x)
        own5 = inst.captured[5][:, 0].clone()
        inst.reset()
        inst.patch = {5: (torch.arange(len(idxs), device=device), torch.full((len(idxs),), 2, device=device), own5)}
        out3 = model(x)
        res["self_patch_bit_identical"] = bool(torch.equal(out3, ref))
        inst.reset()
        # (5) blocking attention to nothing == force_sdpa route
        inst.block = torch.zeros((len(idxs), x.size(1), x.size(1)), dtype=torch.bool, device=device)
        out4 = model(x)
        res["empty_block_equals_sdpa"] = bool(torch.equal(out4, out2))
    after = model(x)
    res["hooks_removed_bit_identical"] = bool(torch.equal(after, ref))
    res["ok"] = (res["capture_bit_identical"] and res["self_patch_bit_identical"] and res["hooks_removed_bit_identical"]
                 and res["empty_block_equals_sdpa"] and res["lens_L23_max_abs_diff"] < 1e-3
                 and res["sdpa_vs_fa3_argmax_agree"] > 0.99 and res["sdpa_vs_fa3_max_abs_logprob_diff_top1"] < 0.15)
    return res


if __name__ == "__main__":
    import json
    import sys
    arm, seed = (sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 2 else ("R", 1)
    model, tok, meta = C.load_model_dir(C.base_ckpt_dir(arm, seed), C.FINAL_STEP, arm=arm)
    r = selfcheck(model, tok)
    print(json.dumps(r, indent=2))
    lam = {"resid_lambdas": [round(float(v), 3) for v in model.resid_lambdas], "x0_lambdas": [round(float(v), 3) for v in model.x0_lambdas],
           "backout_lambda": float(model.backout_lambda), "smear_lambda": float(model.smear_lambda)}
    print(json.dumps(lam))
    C.write_json_once(C.OUT / "stage0" / f"acts_selfcheck_arm{arm}_s{seed}.json", {**r, **lam, "checked": C.now()}, overwrite=True)
    raise SystemExit(0 if r["ok"] else 1)
