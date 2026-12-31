"""CPU checks for bounded storage with temporary downloads and live QA."""
from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import transfer_live
import transfer_queue as q


class StorageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name) / "work"
        self.work.mkdir()
        self.out = self.work.parent / "out"
        self.inputs = self.work.parent / "cache"

    def test_all_stages_use_one_parent_at_a_time(self):
        seen, active, cells = [], [], []

        @contextmanager
        def stage(inputs, work, arm, seed, offline, *, scratch):
            self.assertFalse(active)
            active.append((arm, seed))
            seen.append((arm, seed))
            yield q.PARENTS[f"{arm}{seed}"]
            active.pop()

        def run(work, out, arm, seed, stage, parent, study_hash, facts, items, keep):
            self.assertEqual(active, [(arm, seed)])
            self.assertFalse(keep)
            cells.append((arm, seed, stage))

        with patch.dict(os.environ, TRANSFER_SCRATCH=str(self.work)), \
                patch.object(q, "prepare_data", return_value=([], [])), \
                patch.object(q, "runtime", return_value={}), patch.object(q, "validation_shards"), \
                patch.object(q, "staged_parent", stage), patch.object(q, "run_cell", run), \
                patch.object(q, "write_report"), patch.object(q.shutil, "disk_usage") as disk:
            disk.return_value.free = 6 * 2**30
            q.queue(q.parse(["all"]), self.work, self.inputs, self.out)
            with self.assertRaisesRegex(OSError, "keep-weights"):
                q.queue(q.parse(["all", "--keep-weights"]), self.work, self.inputs, self.out)
        self.assertEqual(len(seen), 8)
        self.assertEqual(len(set(cells)), 40)
        self.assertFalse(active)

    def test_live_worker_output_and_cleanup(self):
        def fake_launch(work, name, cmd):
            self.assertEqual(cmd[3:6], ["X", "2", "full"])
            self.assertEqual(name, "X2_full")
            self.assertIn("--save-fracs=", cmd)
            meta = dict(step=294, model_config=q.MODEL, val_bpb=0.5,
                        user_config=q.resolved(q.recipe("X", 2, "full"), work),
                        qa=dict(frac=1, saved=[[1, 294]], progress=q.PROGRESS["full"],
                                grad_accum_steps=1, train_rows=23220))
            with gzip.open(cmd[2], "xt") as f:
                json.dump(dict(meta=meta, model_sha256="b" * 64, rows=[1], replies=[2]), f)

        with patch.object(q, "launch", fake_launch):
            info, rows, replies = q.live_qa(self.work, "X", 2, "full")
        self.assertEqual((rows, replies), ([1], [2]))
        self.assertEqual(info["model_hash_kind"], "sorted_state_dict")
        self.assertEqual(list(self.work.iterdir()), [])

    def test_diskless_final_save_and_restore(self):
        import torch
        from nanochat import checkpoint_manager
        model = torch.nn.Linear(4, 4)
        meta = dict(step=1, qa=dict(frac=1))
        original = checkpoint_manager.save_checkpoint

        def fake_train():
            checkpoint_manager.save_checkpoint(str(self.work), 1, model.state_dict(), None, meta)
            return dict(orig_model=model, tokenizer="tok")

        with patch.object(transfer_live, "train", fake_train):
            m, tok, receipt = transfer_live.fit()
        self.assertIs(m, model)
        self.assertFalse(m.training)
        self.assertEqual((tok, receipt), ("tok", meta))
        self.assertIs(checkpoint_manager.save_checkpoint, original)
        self.assertEqual(list(self.work.iterdir()), [])
        before = transfer_live.model_digest(m)
        with torch.no_grad():
            m.bias.add_(1)
        self.assertNotEqual(before, transfer_live.model_digest(m))

    def test_space_and_explicit_scratch(self):
        scratch = self.work.parent / "another_disk"
        with patch.dict(os.environ, TRANSFER_SCRATCH=str(scratch)):
            self.assertEqual(q.scratch_path(self.work), scratch)
        with patch.object(q.shutil, "disk_usage") as usage:
            usage.return_value.free = 256 * 2**20
            with self.assertRaisesRegex(OSError, "GiB"):
                q.check_space(self.work, self.out)
