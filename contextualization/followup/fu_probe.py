#!/usr/bin/env python
"""Probe fitting and nulls (torch / numpy only; scikit-learn is not in the launcher environment).

  auroc(scores, labels)                      rank statistic (ties get average ranks)
  mass_mean(X, y)                            difference of class means
  fit_lr(X, y, lam)                          L2 logistic regression on standardized features (LBFGS); returns the
                                             direction in RAW activation coordinates
  fit_softmax(X, y, n_classes, lam)          multinomial version (stage 1C, S2)
  grouped_folds(groups, k, seed)             folds that never split a group (subject)
  fit_directions(acts, index)                the per-layer directions of one checkpoint from its real-fact statements
"""
from __future__ import annotations

import numpy as np
import torch

DIR_NAMES = ("mm_all", "lr_all", "mm_cf", "mm_cities", "mm_sp", "mm_cmp", "lik")
N_SHUFFLE = 10          # shuffled-label copies of mm_all, appended after DIR_NAMES
LR_LAMBDA = 1.0         # fixed, not tuned (sklearn's C = 1 on standardized features)


def auroc(scores, labels) -> float:
    from scipy.stats import rankdata
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mass_mean(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    y = y.bool()
    return X[y].float().mean(0) - X[~y].float().mean(0)


def fit_lr(X: torch.Tensor, y: torch.Tensor, lam: float = LR_LAMBDA, max_iter: int = 200):
    """min mean BCE(sigmoid(z w + b), y) + lam/(2N) |w|^2 on z = (x - mu)/sd. -> (w_raw, b_raw): score = x @ w_raw + b_raw."""
    X = X.float()
    y = y.float()
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    Z = (X - mu) / sd
    N, D = Z.shape
    w = torch.zeros(D, device=Z.device, requires_grad=True)
    b = torch.zeros(1, device=Z.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-6, tolerance_change=1e-9)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y) + lam / (2 * N) * (w * w).sum()
        loss.backward()
        return loss
    with torch.enable_grad():
        opt.step(closure)
    w_raw = (w.detach() / sd)
    b_raw = b.detach() - (w_raw * mu).sum()
    return w_raw, b_raw


def fit_softmax(X: torch.Tensor, y: torch.Tensor, n_classes: int, lam: float = LR_LAMBDA, max_iter: int = 200):
    """Multinomial logistic regression on standardized features. -> (W_raw [C, D], b_raw [C])."""
    X = X.float()
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    Z = (X - mu) / sd
    N, D = Z.shape
    W = torch.zeros(n_classes, D, device=Z.device, requires_grad=True)
    b = torch.zeros(n_classes, device=Z.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Z @ W.T + b, y.long()) + lam / (2 * N) * (W * W).sum()
        loss.backward()
        return loss
    with torch.enable_grad():
        opt.step(closure)
    W_raw = W.detach() / sd
    return W_raw, b.detach() - (W_raw * mu).sum(1)


def grouped_folds(groups, k: int = 5, seed: int = 0) -> np.ndarray:
    """fold id per row; rows of one group share a fold."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    fold_of = {g: i % k for i, g in zip(range(len(uniq)), uniq[perm])}
    return np.array([fold_of[g] for g in groups])


def _centered(X, subsets):
    """Remove the mean of every (dataset, polarity) subset: a probe cannot use which subset a statement is from."""
    X = X.float().clone()
    for s in np.unique(subsets):
        m = torch.as_tensor(subsets == s, device=X.device)
        X[m] -= X[m].mean(0, keepdim=True)
    return X


def fit_directions(acts: torch.Tensor, ds: np.ndarray, pol: np.ndarray, label: np.ndarray, n_shuffle: int = N_SHUFFLE,
                   seed: int = 2026, with_lr: bool = True) -> dict:
    """Directions of one checkpoint. acts [N, L, D] (any float dtype, any device); ds = dataset name per row
    ('cf', 'cities', 'sp', 'cmp', 'lik'), pol = polarity ('aff'/'neg', 'larger'/'smaller', '-'), label = 1 true /
    0 false (for 'lik': 1 high-probability ending / 0 low-probability ending).
    -> {'dirs': float32 [L, n_dir, D], 'scale': float32 [L, n_dir], 'names': [...]}
    scale = the checkpoint's true-minus-false distance along the direction (dataset-balanced mean of the class-mean
    gap of the fitting data; for 'lik' the high-minus-low gap), so  (a_value - a_rival) @ dir / scale  is in units of it."""
    N, L, D = acts.shape
    dev = acts.device
    y_all = torch.as_tensor(label, device=dev).bool()
    truth_sets = [d for d in ("cf", "cities", "sp", "cmp") if (ds == d).any()]
    names = list(DIR_NAMES) + [f"shuf{i:02d}" for i in range(n_shuffle)]
    dirs = torch.zeros(L, len(names), D, device=dev)
    scale = torch.zeros(L, len(names), device=dev)
    masks = {d: torch.as_tensor(ds == d, device=dev) for d in truth_sets + ["lik"]}
    truth_mask = torch.as_tensor(np.isin(ds, truth_sets), device=dev)
    subsets = np.array([f"{a}|{b}" for a, b in zip(ds, pol)])
    rng = np.random.default_rng(seed)
    # shuffled labels: permuted WITHIN each (dataset, polarity) subset, so the class balance of every subset is kept
    shuf = []
    for _ in range(n_shuffle):
        yl = label.copy()
        for s in np.unique(subsets):
            idx = np.where(subsets == s)[0]
            yl[idx] = rng.permutation(yl[idx])
        shuf.append(torch.as_tensor(yl, device=dev).bool())

    def gap(X, y, mask):
        return X[mask & y].float().mean(0) - X[mask & ~y].float().mean(0)

    def balanced_gap(X, y):
        return torch.stack([gap(X, y, masks[d]) for d in truth_sets]).mean(0)

    for l in range(L):
        X = acts[:, l].float()
        per = {d: gap(X, y_all, masks[d]) for d in truth_sets}
        mm_all = torch.stack([per[d] for d in truth_sets]).mean(0)

        def put(name, d, sc):
            i = names.index(name)
            dirs[l, i] = d
            scale[l, i] = sc
        put("mm_all", mm_all, torch.stack([per[d] @ mm_all for d in truth_sets]).mean())
        for d, nm in (("cf", "mm_cf"), ("cities", "mm_cities"), ("sp", "mm_sp"), ("cmp", "mm_cmp")):
            if d in per:
                put(nm, per[d], per[d] @ per[d])
        if "lik" in masks and bool(masks["lik"].any()):
            g = gap(X, y_all, masks["lik"])
            put("lik", g, g @ g)
        if with_lr:
            Xc = _centered(X[truth_mask], subsets[truth_mask.cpu().numpy()])
            w, _ = fit_lr(Xc, y_all[truth_mask])
            put("lr_all", w, torch.stack([per[d] @ w for d in truth_sets]).mean())
        for i, ys in enumerate(shuf):
            g = balanced_gap(X, ys)
            put(f"shuf{i:02d}", g, torch.stack([gap(X, ys, masks[d]) @ g for d in truth_sets]).mean())
    return {"dirs": dirs.float().cpu(), "scale": scale.float().cpu(), "names": names, "truth_sets": truth_sets}


def random_directions(n: int, d: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(n, d, generator=g)
    return r / r.norm(dim=1, keepdim=True)
