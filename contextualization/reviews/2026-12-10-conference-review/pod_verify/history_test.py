"""Tiny CPU fixtures for the historical active-target audit."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import history
from ctx.prepack import dataset_id_of
from ctx.protocol import sha256_file


class HistoryTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.out = self.root / "audit"
        self.args = ["--output", str(self.out), "--steps", "3", "--batch-size", "1",
                     "--world-size", "2", "--grad-accum", "2", "--seq-len", "6"]

    def invoke(self, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            history.main(self.args + list(map(str, args)))
        return json.loads((self.out / "history_summary.json").read_text())

    def prepack(self):
        # Row i has i active targets, plus one active but input-only position.
        packed = self.root / "prepacked"
        packed.mkdir()
        masks = (np.arange(7)[None, :] <= np.arange(7)[:, None]).astype(np.uint8)
        chunks = []
        for i, mask in enumerate((masks[:3], masks[3:])):
            path = packed / f"mask_{i}.npy"
            np.save(path, mask)
            chunks.append(dict(file=f"rows_{i}.npy", n_rows=len(mask), sha256="0" * 64,
                               mask_file=path.name, mask_sha256=sha256_file(path)))
        manifest_path = packed / "prepack_manifest.json"
        dataset = dataset_id_of(6, 7, chunks)
        manifest_path.write_text(json.dumps(dict(schema_version=1, arm="X", n_rows=7, T=6,
                                                 row_files=chunks, prepack_dataset_id=dataset)))
        metadata = self.root / "meta.json"
        metadata.write_text(json.dumps(dict(
            step=3, num_iterations=3, data_seed=13, device_batch_size=1, world_size=2, max_seq_len=6,
            grad_accum_steps=2, data_loader="prepacked", loss_normalization="fixed_nominal",
            wandb_run=dict(id="target"), bindings=dict(prepack_dataset_id=dataset,
                                                      prepack_manifest_sha256=sha256_file(manifest_path)))))
        return ["--prepacked-dir", packed, "--data-seed", 13, "--checkpoint-meta", metadata]

    def test_multi_run_log_and_cross_epoch_counts(self):
        log = self.root / "queue.log"
        # Seed 13 keeps [1,4,3,5,0,2] and [3,2,5,1,6,0]. Each seventh row drops.
        log.write_text("wandb run: first (other)\nstep 00000/00003 | active: 3/24\n"
                       "wandb run: second (target) -> url\n"
                       "step 00000/00003 (0.00%) | loss: 3.14 | active: 13/24 | epoch: 0 cursor: 4\n"
                       "step 00001/00003 (33.33%) | loss: 2 | active: 7/24\n"
                       "step 00002/00003 (66.67%) | loss: 1 | active: 12/24\n"
                       "wandb run: third (after)\nstep 00000/00003 | active: 3/24\n")
        args = ["--log", log, "--run-id", "target", *self.prepack()]
        result = self.invoke(*args)
        self.assertEqual((result["status"], result["compared_steps"]), ("agreement", 3))
        with self.assertRaises(FileExistsError):
            self.invoke(*args)

    def test_bad_checkpoint_and_modified_masks(self):
        log = self.root / "obs.csv"
        log.write_text("step,train/active_targets\n0,13\n")
        args = self.prepack()
        with self.assertRaisesRegex(ValueError, "data_seed"):
            self.invoke("--log", log, *args, "--data-seed", 2)
        (self.root / "prepacked/mask_1.npy").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Mask hash"):
            self.invoke("--log", log, *args)
        self.assertFalse(self.out.exists())

    def test_sparse_log_and_zero_active_step(self):
        plan = self.root / "plan.csv"
        plan.write_text("step,planned_active_targets\n0,0\n1,7\n2,12\n")
        log = self.root / "single.log"
        log.write_text("step 00000/00003 (0.00%) | loss: 0 | per_active_tok: n/a (0 active targets)\n")
        summary = self.invoke("--log", log, "--planned-csv", plan)
        self.assertEqual((summary["status"], summary["missing_steps"]), ("partial_agreement", 2))

    def test_sparse_csv_retains_difference_and_missing_rows(self):
        log = self.root / "obs.csv"
        log.write_text("step,train/active_targets,train/nominal_targets\n0,,\n0.0,13.0,24\n2,9,24\n")
        result = self.invoke("--log", log, *self.prepack())
        self.assertEqual((result["status"], result["mismatched_steps"], result["missing_steps"]),
                         ("mismatch", 1, 1))
        with (self.out / "history_steps.csv").open() as stream:
            self.assertEqual([row["logged_minus_planned"] for row in csv.DictReader(stream)], ["0", "", "-3"])

    def test_incompatible_inputs(self):
        for records in ([], [(1, 0, 24), (1, 0, 24)], [(0, 4, 25)], [(3, 5, 24)], [(0, 25, None)]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                history.checked_counts(records, 3, 24)

    def test_control_queue_requires_selection(self):
        log = self.root / "queue.log"
        log.write_text("Training O1 from scratch to 3 steps.\nstep 00000/00003 | active: 3/24\n"
                       "Training O2 from step 1 to 3 steps.\nstep 00001/00003 | active: 4/24\n")
        with self.assertRaisesRegex(ValueError, "Multiple runs"):
            list(history.stdout_counts(log, None, 3))
        self.assertEqual(list(history.stdout_counts(log, "O2", 3)), [(1, 4, 24)])


if __name__ == "__main__":
    unittest.main()
