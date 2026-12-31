"""Verify and link the original warm-start chat SFT parents, without retraining.

parent_pins.json comes from Daniele/ctx_experiment_build at
f2758b340de76ea727826b62584419aa8c65a3db, under
ctx_v2_build1_recovered/followup_2026-11/stage2/{arm}_s{seed}/.
UPLOAD.json pins the chat commit. MANIFEST.json pins both chat hashes and
the original base commit. The base metadata was hashed at that commit.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


PARENTS = json.loads(Path(__file__).with_name("parent_pins.json").read_text())
MODEL_BYTES = 4_227_935_530  # identical for all eight archived model files
REQUIRED_BYTES = MODEL_BYTES + 2**30
WEIGHTS = "model_000502.pt"
LEASE = ".active-chat-download.json"


def _cached(repo, revision, name):
    """Use a pinned Hub snapshot directly. local_dir would copy it."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    path = try_to_load_from_cache(repo, name, revision=revision)
    return Path(path) if isinstance(path, str) else None


def _download(repo, revision, path):
    # local_dir keeps the checkpoint on the selected volume, without a second
    # model-sized copy in the default HF cache.
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".pt":
        free = shutil.disk_usage(path.parent).free
        if free < REQUIRED_BYTES:
            raise OSError(f"Need {REQUIRED_BYTES:,} bytes including a 1 GiB reserve for {path}, only {free:,} free")
    from huggingface_hub import hf_hub_download

    print(f"Fetching {repo}/{path.name} at {revision}", flush=True)
    hf_hub_download(repo, path.name, revision=revision, local_dir=path.parent)


def _stage(dest, cache, originals, repo, revision, expected, offline, temporary=None):
    """Prefer staged or local files. Never overwrite an unexpected input."""
    for path in (dest, cache, *originals):
        if path.exists() or path.is_symlink():
            break
    else:
        path = _cached(repo, revision, cache.name)
        if path is None:
            if offline:
                raise FileNotFoundError(f"Missing archived input in offline mode: {cache}")
            path = temporary() if temporary else cache
            _download(repo, revision, path)

    if not path.is_file():
        raise ValueError(f"Broken link or invalid checkpoint file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}, expected {expected}")
    if path != dest:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(path.resolve())


def _prepare(inputs, work, arm, seed, offline, temporary=None):
    if arm not in ("C", "R", "X", "E") or seed not in (2, 3):
        raise ValueError(f"Expected C/R/X/E and replication seed 2 or 3, got {arm}{seed}")
    run = f"{arm}{seed}"
    pin = PARENTS[run]
    original = Path(os.environ.get("FU_OUT", "/workspace/followup_2026-11"))
    build = Path(os.environ.get("TRAINING_ROOT", os.environ.get("CTX_EXP", "/workspace/ctx_v2_build1_recovered")))
    arm_root = original / "base" / f"arm_{arm}"
    tag = f"d24_full_s{seed}"
    target = f"transfer_{run}"
    repo = f"Daniele/ctx_{arm}_{tag}"

    name = "meta_005524.json"
    base = Path("base_checkpoints") / tag / name
    _stage(work / "base_checkpoints" / target / name, inputs / "archive" / run / name,
           (arm_root / base, build / f"arm_{arm}" / base), repo + "_base",
           pin["base_revision"], pin["base_meta_sha256"], offline)
    for name, key in (("meta_000502.json", "meta_sha256"), (WEIGHTS, "model_sha256")):
        _stage(work / "chatsft_checkpoints" / target / name, inputs / "chat_archive" / run / name,
               (arm_root / "chatsft_checkpoints" / tag / name,), repo + "_sft",
               pin["revision"], pin[key], offline, temporary if name == WEIGHTS else None)
    return dict(arm=arm, seed=seed, repository=repo + "_sft", base_repository=repo + "_base", **pin)


def _new_download(work, scratch, run):
    """Record ownership before a large write. The queue holds the work lock."""
    scratch.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=".qa-transfer-chat-", dir=scratch))
    owner = json.dumps(dict(work=str(work), folder=str(folder), run=run))
    (folder / ".owner").write_text(owner)
    with tempfile.NamedTemporaryFile(mode="w", dir=work, delete=False) as f:
        f.write(owner)
    Path(f.name).replace(work / LEASE)
    return folder / WEIGHTS


def _cleanup(work, reuse=None):
    """Recover a killed download, including Hub partials, even if scratch changed."""
    lease = work / LEASE
    if lease.is_symlink():
        raise ValueError(f"Unexpected symlink at {lease}")
    if not lease.exists():
        return
    owner = lease.read_text()
    data = json.loads(owner)
    run, folder = data["run"], Path(data["folder"])
    if (run not in PARENTS or data["work"] != str(work) or not folder.is_absolute()
            or not folder.name.startswith(".qa-transfer-chat-") or folder.resolve() != folder):
        raise ValueError(f"Invalid chat download lease at {lease}")
    link = work / "chatsft_checkpoints" / f"transfer_{run}" / WEIGHTS
    model = folder / WEIGHTS
    linked = link.is_symlink() and link.readlink() == model
    if folder.exists():
        marker = folder / ".owner"
        if (marker.is_symlink() or not marker.is_file() or marker.read_text() != owner
                or any(p.name not in {".owner", ".cache", WEIGHTS} for p in folder.iterdir())):
            raise ValueError(f"Refusing to remove unrecognized scratch contents at {folder}")
        if reuse == run and linked and model.is_file() and not model.is_symlink():
            return  # The normal staging check will re-hash it before use.
    if linked and link.parent.resolve() == link.parent:
        link.unlink()
    if folder.exists():
        # Keep the owner record until both the large model and any resumable
        # Hub download have gone, even if cleanup itself gets interrupted.
        model.unlink(missing_ok=True)
        if (folder / ".cache").exists():
            shutil.rmtree(folder / ".cache")
        marker.unlink()
        folder.rmdir()
    lease.unlink()


def reclaim_download(work: Path):
    """Release a previous download if no parent will be opened. Hold the work lock."""
    _cleanup(work.resolve())


def prepare_parent(inputs: Path, work: Path, arm: str, seed: int, offline: bool = False) -> dict:
    """Persistent mode. Missing weights go into INPUT_ROOT/chat_archive."""
    reclaim_download(work)
    return _prepare(inputs, work, arm, seed, offline)


@contextmanager
def staged_parent(inputs: Path, work: Path, arm: str, seed: int, offline: bool = False, *, scratch=None):
    """Hold one chat parent for all its branches under the queue's exclusive work lock.

    Only newly downloaded weights are temporary. Keep verified local archives and
    their links, plus small metadata, intact across calls.
    """
    work = work.resolve()
    scratch = work if scratch is None else Path(scratch).resolve()
    run = f"{arm}{seed}"
    _cleanup(work, reuse=run)
    try:
        yield _prepare(inputs, work, arm, seed, offline, lambda: _new_download(work, scratch, run))
    finally:
        _cleanup(work)
