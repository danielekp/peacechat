"""Shared paths and helpers for the follow-up study (2026-11).

Everything here READS the build and the repo and WRITES only under OUT (/workspace/followup_2026-11).
Run from the repo root with the launchers' environment:
    uv run --no-sync --env-file contextualization/.env python contextualization/followup/<script>.py ...
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CTX = REPO / "contextualization"
BUILD = Path(os.environ.get("CTX_EXP", "/workspace/ctx_v2_build1_recovered"))
OUT = Path(os.environ.get("FU_OUT", "/workspace/followup_2026-11"))
ARMS = ("C", "R", "X", "E")
SEEDS = tuple(int(x) for x in os.environ.get("FU_SEEDS", "1,2,3").split(","))   # FU_SEEDS=1: early look at one seed
DOSES = (1, 4, 16, 64, 256)
FINAL_STEP = 5524
ARM_COLOURS = {"C": "#2a78d6", "R": "#eb6834", "X": "#1baf7a", "E": "#eda100"}
MAIN_PASSES = ("cloze_neutral", "cloze_attributed", "wrapper_conditional", "heldout_paraphrase")
SUPP_PASSES = ("wrong_subject", "wrapper_conditional_E")
SIX_PASSES = MAIN_PASSES + SUPP_PASSES

for p in (str(REPO), str(CTX)):
    if p not in sys.path:
        sys.path.insert(0, p)


def tag(seed: int) -> str:
    return f"d24_full_s{seed}"


def base_dir(arm: str) -> Path:
    """Follow-up NANOCHAT_BASE_DIR of an arm: symlinks to the build's base_checkpoints and tokenizer."""
    return OUT / "base" / f"arm_{arm}"


def base_ckpt_dir(arm: str, seed: int) -> Path:
    return BUILD / f"arm_{arm}" / "base_checkpoints" / tag(seed)


def sft_ckpt_dir(arm: str, seed: int) -> Path:
    return base_dir(arm) / "chatsft_checkpoints" / tag(seed)


def stored_eval(arm: str, seed: int, supp: bool = False) -> Path:
    return BUILD / "eval" / tag(seed) / f"{'supp_' if supp else ''}beliefs_arm{arm}.csv"


def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_once(path, writer, *, overwrite: bool = False):
    """Write-once output: `writer(tmp_path)` then an atomic rename. An existing file is never replaced."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists (write-once output)")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    writer(tmp)
    os.replace(tmp, path)
    return path


def write_json_once(path, obj, **kw):
    return write_once(path, lambda t: Path(t).write_text(json.dumps(obj, indent=2, default=str)), **kw)


def read_csv(path) -> list:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_jsonl(path) -> list:
    return [json.loads(l) for l in open(path) if l.strip()]


def injected_facts() -> list:
    return load_jsonl(BUILD / "probe_sets" / "injected_facts.jsonl")


def heldout_facts() -> list:
    return load_jsonl(BUILD / "probe_sets" / "heldout_facts.jsonl")


def render_cfg() -> dict:
    from ctx.protocol import load_summary, render_config_from_summary
    return render_config_from_summary(load_summary(str(BUILD)))


def get_tokenizer(arm: str = "C"):
    """The training tokenizer (byte-identical in the four arms; sha256 36ca7984...)."""
    os.environ["NANOCHAT_BASE_DIR"] = str(base_dir(arm))
    from nanochat.tokenizer import get_tokenizer as _gt
    return _gt()


def load_model_dir(ckpt_dir, step: int | None = None, device=None, phase: str = "eval", arm: str = "C"):
    """Load a model from ANY checkpoint directory (base, chat-SFT or QA stage). -> (model, tokenizer, meta)."""
    import torch
    os.environ["NANOCHAT_BASE_DIR"] = str(base_dir(arm))
    from nanochat.checkpoint_manager import build_model, find_last_step
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if step is None:
        step = find_last_step(str(ckpt_dir))
    model, tokenizer, meta = build_model(str(ckpt_dir), step, device, phase)
    meta = dict(meta)
    meta["_loaded_from"] = {"dir": str(ckpt_dir), "step": step,
                            "model_path": str(Path(ckpt_dir) / f"model_{step:06d}.pt")}
    return model, tokenizer, meta


def random_init_model(seed: int, device=None, expect_sha: str | None = None):
    """Rebuild the randomly initialized model of a seed exactly as scripts/base_train.py did, and confirm its
    init_param_sha256 against the checkpoint meta. -> (model, sha)."""
    import torch
    os.environ["NANOCHAT_BASE_DIR"] = str(base_dir("C"))
    from nanochat.gpt import GPT, GPTConfig
    device = device or torch.device("cuda")
    meta = json.loads((base_ckpt_dir("C", seed) / f"meta_{FINAL_STEP:06d}.json").read_text())
    expect_sha = expect_sha or meta["init_param_sha256"]
    model, sha = _build_init(meta, seed, device)
    if sha != expect_sha:
        raise RuntimeError(f"random-init copy of seed {seed} has init_param_sha256 {sha}, checkpoint meta says {expect_sha}")
    model.eval()
    return model, sha


def _build_init(meta, seed, device):
    # filled in by fu_init.py (kept separate: it must mirror scripts/base_train.py's init path exactly)
    from fu_init import build_init
    return build_init(meta, seed, device)


# --- statistics ----------------------------------------------------------------------------------------------------

T975 = {1: 12.706204736, 2: 4.302652730, 3: 3.182446305, 4: 2.776445105}


def seed_interval(values) -> dict:
    """Mean over seeds with the 95% t interval (n-1 df). values: one number per seed."""
    v = [float(x) for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    n = len(v)
    if n == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "sd": float("nan"), "n": 0}
    m = sum(v) / n
    if n < 2:
        return {"mean": m, "lo": float("nan"), "hi": float("nan"), "sd": float("nan"), "n": n}
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
    try:
        from scipy import stats
        t = float(stats.t.ppf(0.975, n - 1))
    except Exception:
        t = T975[n - 1]
    half = t * sd / math.sqrt(n)
    return {"mean": m, "lo": m - half, "hi": m + half, "sd": sd, "n": n}


def pad3(per) -> list:
    """Per-seed values padded to three entries (NaN for seeds not analysed) for the s1 / s2 / s3 columns."""
    per = list(per)
    return per + [float("nan")] * (3 - len(per))


def fmt_ci(d: dict, digits: int = 2) -> str:
    if d["n"] == 0:
        return "n/a"
    if d["n"] < 2:
        return f"{d['mean']:+.{digits}f}"
    return f"{d['mean']:+.{digits}f} [{d['lo']:+.{digits}f}, {d['hi']:+.{digits}f}]"


def append_decision(title: str, body: str):
    """Append one dated entry to DECISIONS.md."""
    p = OUT / "DECISIONS.md"
    with open(p, "a") as fh:
        fh.write(f"\n### {now()} — {title}\n\n{body.strip()}\n")


def free_gib(path=None) -> float:
    import shutil
    return shutil.disk_usage(str(path or OUT)).free / 2**30


def require_free(min_gib: float = 20.0, path=None):
    f = free_gib(path)
    if f < min_gib:
        raise SystemExit(f"only {f:.1f} GiB free under {path or OUT}; the brief requires {min_gib} GiB at all times. Stopped.")
    return f
