"""CPU-only tests for archive selection, verification and reuse."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import transfer_parents as parents


FILES = {
    "meta_005524.json": ("base_checkpoints", "base_meta_sha256"),
    "meta_000502.json": ("chatsft_checkpoints", "meta_sha256"),
    "model_000502.pt": ("chatsft_checkpoints", "model_sha256"),
}


class TestParents(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.inputs, self.work, self.orig = root / "inputs", root / "work", root / "orig"
        env = patch.dict(os.environ, FU_OUT=str(self.orig), TRAINING_ROOT=str(root / "base"))
        env.start()
        self.addCleanup(env.stop)
        cache = patch.object(parents, "_cached", return_value=None)
        self.cached = cache.start()
        self.addCleanup(cache.stop)

    def fixture(self):
        self.pin = dict(parents.PARENTS["X2"])
        for name, (_, key) in FILES.items():
            self.pin[key] = hashlib.sha256(name.encode()).hexdigest()
        pins = patch.dict(parents.PARENTS, X2=self.pin)
        pins.start()
        self.addCleanup(pins.stop)

    def test_pins_and_replication_scope(self):
        self.assertEqual(set(parents.PARENTS), {a + s for a in "CRXE" for s in "23"})
        for key in ("revision", "base_revision", "model_sha256", "meta_sha256", "base_meta_sha256"):
            values = {row[key] for row in parents.PARENTS.values()}
            self.assertEqual(len(values), 8)
            for value in values:
                self.assertEqual(len(bytes.fromhex(value)), 20 if key.endswith("revision") else 32)
        for arm, seed in (("X", 1), ("O", 2)):
            with self.assertRaises(ValueError):
                parents.prepare_parent(self.inputs, self.work, arm, seed)

    def test_local_reuse_and_reverification(self):
        self.fixture()
        originals = self.orig / "base" / "arm_X"
        for name, (directory, _) in FILES.items():
            src = originals / directory / "d24_full_s2" / name
            src.parent.mkdir(parents=True, exist_ok=True)
            src.write_bytes(name.encode())
        with patch.object(parents, "_download", side_effect=AssertionError):
            receipt = parents.prepare_parent(self.inputs, self.work, "X", 2, offline=True)
            self.assertEqual(receipt["model_sha256"], self.pin["model_sha256"])
            for name, (directory, _) in FILES.items():
                staged = self.work / directory / "transfer_X2" / name
                self.assertTrue(staged.samefile(originals / directory / "d24_full_s2" / name))
            self.assertFalse(self.inputs.exists())
            wrong = self.work / "chatsft_checkpoints/transfer_X2/model_000502.pt"
            wrong.unlink()
            wrong.write_bytes(b"unrelated file")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                parents.prepare_parent(self.inputs, self.work, "X", 2)
            self.assertEqual(wrong.read_bytes(), b"unrelated file")
            self.assertEqual((originals / "chatsft_checkpoints/d24_full_s2" / wrong.name).read_bytes(),
                             wrong.name.encode())

    def test_downloads_only_pinned_inputs_and_offline_replay(self):
        self.fixture()

        def fake(repo, revision, path):
            base = path.name == "meta_005524.json"
            self.assertEqual(repo, "Daniele/ctx_X_d24_full_s2_" + ("base" if base else "sft"))
            self.assertEqual(revision, self.pin["base_revision" if base else "revision"])
            folder = "archive" if base else "chat_archive"
            self.assertEqual(path.parent, self.inputs / folder / "X2")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(path.name.encode())

        with patch.object(parents, "_download", side_effect=fake) as download:
            with self.assertRaises(FileNotFoundError):
                parents.prepare_parent(self.inputs, self.work, "X", 2, offline=True)
            download.assert_not_called()
            receipt = parents.prepare_parent(self.inputs, self.work, "X", 2)
            for folder in (self.work, self.work / "second"):
                self.assertEqual(receipt, parents.prepare_parent(self.inputs, folder, "X", 2, offline=True))
            self.assertEqual(download.call_count, 3)
            self.assertEqual(len(list(self.inputs.rglob("*.pt"))), 1)

    def test_insufficient_space_before_weight_download(self):
        with patch.object(parents.shutil, "disk_usage") as usage:
            usage.return_value.free = parents.MODEL_BYTES + 2**30 - 1
            with self.assertRaisesRegex(OSError, "free"):
                parents._download("model", "revision", self.inputs / "model_000502.pt")

    @property
    def link(self):
        return self.work / "chatsft_checkpoints/transfer_X2" / parents.WEIGHTS

    @staticmethod
    def fake_download(repo, revision, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path.name.encode())

    def test_temporary_download_lifetime_and_exception(self):
        self.fixture()
        scratch = self.work.parent / "scratch"
        with patch.object(parents, "_download", side_effect=self.fake_download):
            with parents.staged_parent(self.inputs, self.work, "X", 2, scratch=scratch) as receipt:
                weights = self.link.resolve(strict=True)
                self.assertTrue(weights.is_relative_to(scratch))
                self.assertEqual(receipt["model_sha256"], self.pin["model_sha256"])
                self.assertFalse(list(self.inputs.rglob("*.pt")))
            self.assertFalse(weights.exists() or self.link.is_symlink())
            self.assertFalse(list(scratch.iterdir()))
            with self.assertRaisesRegex(RuntimeError, "scorer"):
                with parents.staged_parent(self.inputs, self.work, "X", 2):
                    self.assertTrue(self.link.resolve(strict=True).is_relative_to(self.work))
                    raise RuntimeError("scorer failed")
        self.assertFalse(self.link.is_symlink() or (self.work / parents.LEASE).exists())
        self.assertFalse(list(self.work.rglob("*.pt")))
        with self.assertRaises(FileNotFoundError):
            with parents.staged_parent(self.inputs, self.work, "X", 2, offline=True):
                self.fail("Missing model accepted offline")

    def test_reuses_local_weights_and_hub_cache(self):
        self.fixture()
        cached = self.work.parent / "archive"
        cached.mkdir()
        for name in FILES:
            (cached / name).write_bytes(name.encode())
        self.cached.side_effect = lambda repo, revision, name: cached / name
        with patch.object(parents, "_download", side_effect=AssertionError):
            for _ in range(2):
                with parents.staged_parent(self.inputs, self.work, "X", 2, offline=True):
                    self.assertTrue(self.link.samefile(cached / parents.WEIGHTS))
                self.assertTrue(self.link.is_file())
            self.assertEqual(self.cached.call_count, 3)
            self.assertFalse(self.inputs.exists())

    def test_failed_download_cleans_partials(self):
        self.fixture()

        def partial(repo, revision, path):
            if path.name != parents.WEIGHTS:
                return self.fake_download(repo, revision, path)
            (path.parent / ".cache").mkdir()
            (path.parent / ".cache/partial").write_bytes(b"unfinished")
            raise OSError("disconnect")

        with patch.object(parents, "_download", side_effect=partial), self.assertRaisesRegex(OSError, "disconnect"):
            with parents.staged_parent(self.inputs, self.work, "X", 2):
                self.fail("Incomplete weights accepted")
        self.assertFalse(list(self.work.rglob("partial")))
        self.assertFalse((self.work / parents.LEASE).exists())

    def test_recover_killed_job_and_preserve_unowned_input(self):
        self.fixture()
        self.link.parent.mkdir(parents=True)
        scratch = self.work.parent / "old-scratch"
        stale = parents._new_download(self.work, scratch, "X2")
        stale.write_bytes(stale.name.encode())
        self.link.symlink_to(stale)
        with patch.object(parents, "_download", side_effect=self.fake_download) as download:
            with parents.staged_parent(self.inputs, self.work, "X", 2):
                self.assertTrue(self.link.samefile(stale))
            self.assertEqual(download.call_count, 2)  # metadata only
            self.assertFalse(self.link.is_symlink() or stale.exists())

            old = parents._new_download(self.work, scratch, "C3")
            old.write_bytes(b"previous run")
            with parents.staged_parent(self.inputs, self.work, "X", 2):
                self.assertFalse(old.exists())
                self.link.unlink()
                self.link.write_bytes(b"user replacement")
            self.assertEqual(self.link.read_bytes(), b"user replacement")
            self.assertFalse(list(scratch.iterdir()))

    def test_stale_folder_requires_ownership(self):
        self.fixture()
        self.work.mkdir()
        old = parents._new_download(self.work, self.work, "C3")
        old.write_bytes(b"previous run")
        (old.parent / ".owner").write_text("different owner")
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            with parents.staged_parent(self.inputs, self.work, "X", 2):
                self.fail("Unowned scratch folder accepted")
        self.assertEqual(old.read_bytes(), b"previous run")

    def test_reclaim_when_no_jobs_remain(self):
        self.link.parent.mkdir(parents=True)
        old = parents._new_download(self.work, self.work, "X2")
        old.write_bytes(b"finished run")
        self.link.symlink_to(old)
        parents.reclaim_download(self.work)
        parents.reclaim_download(self.work)
        self.assertFalse(old.parent.exists() or self.link.is_symlink() or (self.work / parents.LEASE).exists())


if __name__ == "__main__":
    unittest.main()
