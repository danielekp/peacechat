"""Local discovery fixtures with the study's batch dimensions and a tiny prepack."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import history_scan
from ctx.prepack import dataset_id_of
from ctx.protocol import sha256_file


STEP = "step 00000/05524 (0.00%) | loss: 1.0 | active: 1048576/1048576\n"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


class ScanTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.training, self.control, self.inputs, self.out = [self.root / p for p in ("train", "O", "inputs", "out")]
        self.review = self.root / "review"
        for root in (self.control, self.training):
            (root / "logs").mkdir(parents=True)

    def run_fixture(self, run):
        arm, seed = run[0], int(run[1])
        base = (self.control if arm == "O" else self.training) / f"arm_{arm}"
        packed = base / "prepacked"
        packed.mkdir(parents=True, exist_ok=True)
        mask = packed / "mask_0.npy"
        np.save(mask, np.ones((1024, 2049), dtype=np.uint8))
        chunks = [dict(n_rows=1024, file="rows_0.npy", sha256="0" * 64, mask_sha256=sha256_file(mask))]
        manifest = packed / "prepack_manifest.json"
        dataset = dataset_id_of(2048, 1024, chunks)
        save(manifest, dict(schema_version=1, arm=arm, T=2048, n_rows=1024, row_files=chunks, prepack_dataset_id=dataset))
        if arm == "O":
            meta = base / f"base_checkpoints/d24_ordinary_s{seed}/meta_005524.json"
            receipt = self.review / f"ordinary_prefix/results/train_{run}.json"
        else:
            meta = self.inputs / f"archive/{run}/meta_005524.json"
            receipt = self.review / f"review_controls/results/{run}.json"
        save(meta, dict(step=5524, num_iterations=5524, data_seed=seed, device_batch_size=8, world_size=1,
                        max_seq_len=2048, grad_accum_steps=64, data_loader="prepacked", loss_normalization="fixed_nominal",
                        wandb_run=None if arm == "O" else dict(id=f"id{run}"),
                        bindings=dict(prepack_dataset_id=dataset, prepack_manifest_sha256=sha256_file(manifest))))
        save(receipt, dict(checkpoint_meta_sha256=sha256_file(meta)))
        return meta

    def scan(self):
        with patch.object(history_scan, "REVIEW", self.review), patch.object(history_scan, "REPO", self.root):
            with contextlib.redirect_stdout(io.StringIO()):
                path = history_scan.scan(self.out, self.training, self.inputs, self.control)
        with path.open() as stream:
            return {r["run"]: r for r in csv.DictReader(stream)}

    def test_queue_and_cache(self):
        for run in ("X2", "X3", "O1"):
            self.run_fixture(run)
        (self.training / "logs/train.log").write_text(f"wandb run: name (idX2)\n{STEP}wandb run: name (idX3)\n{STEP}")
        (self.control / "logs/queue.log").write_text("Training O1 from scratch to 5524 steps.\n" + STEP.replace("1048576/", "1/"))
        with patch("history.np.load", wraps=np.load) as load:
            rows = self.scan()
            self.assertEqual(len(rows), 15)
            self.assertEqual(rows["X2"]["status"], "partial_agreement")
            self.assertEqual(rows["X3"]["compared_steps"], "1")
            self.assertEqual(rows["O1"]["status"], "mismatch")
            self.assertEqual(load.call_count, 2)
            (self.out / "X3/history_steps.csv").write_text("incomplete")
            results = self.scan()
            self.assertEqual(results["X2"]["reason"], "existing")
            self.assertEqual(results["X3"]["status"], "skipped")
            self.assertEqual((self.out / "X3/history_steps.csv").read_text(), "incomplete")
            self.assertEqual(load.call_count, 2)

    def test_missing_ambiguous_mismatched_and_wandb(self):
        self.run_fixture("C1")
        self.run_fixture("R1")
        self.run_fixture("X2").write_text("{}")
        self.run_fixture("E1")
        for i in range(2):
            (self.training / f"logs/q{i}.log").write_text("wandb run: name (idC1)\n" + STEP)
        log = self.training / "wandb/run-20261001_010203-idE1/files/output.log"
        log.parent.mkdir(parents=True)
        log.write_text(STEP)
        rows = self.scan()
        self.assertIn("Ambiguous", rows["C1"]["reason"])
        self.assertIn("Missing run log", rows["R1"]["reason"])
        self.assertIn("digest", rows["X2"]["reason"])
        self.assertEqual(rows["E1"]["reason"], "W&B")
        self.assertEqual(rows["E1"]["status"], "partial_agreement")


if __name__ == "__main__":
    unittest.main()
