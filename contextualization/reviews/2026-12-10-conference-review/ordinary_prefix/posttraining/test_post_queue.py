"""CPU tests for the real command lines, paired lineage, verified cleanup and resume."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import post_queue as queue
import post_train as training
from prepare_inputs import input_receipt


class PostTrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work, self.out = [Path(tmp.name) / p for p in ("work", "out")]
        self.work.mkdir()
        self.runs = []
        self.scores = set()
        self.recipe = training.read(training.RECIPE)
        training.record(self.out / "inputs.json", input_receipt())
        for a, s in training.RUNS:
            training.record(training.receipt_path(self.out, a, s, "base"), training.base_identity(a, s))

    def test_commands_and_rates(self):
        import torch
        from nanochat.gpt import GPT, GPTConfig
        with torch.device("meta"):
            model = GPT(GPTConfig(**training.MODEL))
        opt = model.setup_optimizer(embedding_lr=.3, unembedding_lr=.008, matrix_lr=.02)
        for stage in training.PARENT:
            a = training.command(self.work, "O", 2, stage)
            self.assertIn("--load-optimizer=0", a)
            self.assertIn("--model-tag=post_O2", a)
            if stage == "chat":
                self.assertIn("--model-step=5524", a)
                self.assertIn("--omit-final-optimizer", a)
            else:
                self.assertIn("--model-step=502", a)
                self.assertIn("--save-fracs=", a)
                self.assertIn("--source=sft", a)
                self.assertIn("--train-jsonl=" + str(self.work / f"stage3/qa_{training.VARIANT[stage]}.jsonl"), a)
            ref = self.recipe["group_learning_rates"]["chat" if stage == "chat" else "qa"]
            cfg = training.options("O", 2, stage)
            rates = [g["lr"] * cfg["init_lr_frac"] for g in opt.param_groups]
            self.assertEqual(rates, ref[:-1] + [ref[-1]] * 4)

    def simulate(self, work, arm, seed, stage):
        self.runs.append((arm, seed, stage))
        folder = training.checkpoint(work, arm, seed, stage)
        if stage != "chat":
            parent = training.checkpoint(work, arm, seed, "chat")
            self.assertTrue(training.files(parent, "chat")[0].exists())
        folder.mkdir(parents=True, exist_ok=True)
        weights, path = training.files(folder, stage)
        with zipfile.ZipFile(weights, "x") as f:
            f.writestr("archive/data.pkl", f"fixture-{arm}{seed}-{stage}")
        cfg = training.options(arm, seed, stage)
        meta = dict(model_config=training.MODEL, step=training.STEPS[stage], val_bpb=.85, user_config=cfg)
        if stage != "chat":
            for key in ("pretrain_meta", "train_jsonl"):
                cfg[key] = str(work / cfg[key])
            var = training.VARIANT[stage]
            rates = self.recipe["group_learning_rates"]["qa"]
            meta["qa"] = dict(frac=1., saved=[[1., training.STEPS[stage]]], grad_accum_steps=1,
                              train_rows=3*self.recipe[f"qa_{var}"]["rows"],
                              progress=self.recipe["sft_schedule"]["final_progress_C_seed1"][var],
                              init_lrs=rates[:-1] + [rates[-1]] * 4)
        training.record(path, meta)

    def run_queue(self, interrupt=None):
        def evaluate(work, inputs, output, *key):
            if key == interrupt:
                raise RuntimeError("interrupted during scoring")
            self.scores.add(key)
        with patch.object(queue, "launch", side_effect=self.simulate), \
             patch.object(queue, "capacity"), patch.object(queue, "evaluate", side_effect=evaluate), \
             patch.object(queue, "scored", side_effect=lambda out, *key: key in self.scores):
            queue.run(self.work, Path("inputs"), self.out)

    def test_interruption_and_resumption(self):
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_queue(("O", 1, "real"))
        for stage in ("real", "chat"):
            folder = training.checkpoint(self.work, "O", 1, stage)
            self.assertTrue(training.files(folder, stage)[0].exists())
        self.run_queue()
        self.run_queue()
        self.assertEqual(len(self.runs), 18)
        self.assertEqual(len(self.scores), 24)
        self.assertFalse(list(self.work.rglob("*.pt")))
        real, mixed = [training.read(training.receipt_path(self.out, "X", 3, k)) for k in ("real", "mixed")]
        self.assertEqual(real["parent_stage"], "chat")
        self.assertEqual(real["parent_model_sha256"], mixed["parent_model_sha256"])
        bad = dict(mixed, parent_model_sha256=real["model_sha256"])
        with self.assertRaisesRegex(ValueError, "parent_model"):
            training.validate_run(self.out, "X", 3, "mixed", bad)

    def test_preserve_partial_and_unrelated_files(self):
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_queue(("O", 1, "chat"))
        folder = training.checkpoint(self.work, "O", 1, "chat")
        weights, _ = training.files(folder, "chat")
        (folder / "other").write_text("preserve")
        with self.assertRaisesRegex(ValueError, "partial"):
            self.run_queue()
        self.assertTrue(weights.is_file())
        self.assertEqual((folder / "other").read_text(), "preserve")
        with self.assertRaisesRegex(ValueError, "base model"):
            queue.release(self.work, self.out, "O", 1, "base")

    def test_lost_unscored_qa_scratch(self):
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_queue(("O", 1, "mixed"))
        scratch = training.checkpoint(self.work, "O", 1, "mixed")
        scratch.rename(self.work / "detached_scratch")
        self.run_queue()
        self.assertEqual(self.runs.count(("O", 1, "mixed")), 2)
        self.assertEqual(self.runs.count(("O", 1, "real")), 1)
        self.assertEqual(self.runs.count(("O", 1, "chat")), 1)
        self.assertEqual(len(list((self.out / "unscored").glob("O1_mixed_*"))), 1)

    def test_disk(self):
        (self.work / "qa_checkpoints").mkdir()
        usage = lambda x: SimpleNamespace(free=x * queue.GIB)
        with patch("shutil.disk_usage", side_effect=[usage(4), usage(9)]), patch("post_queue.time.sleep") as wait:
            queue.capacity(self.work, "chat")
            wait.assert_called_once_with(5)
        with patch("shutil.disk_usage", return_value=usage(4)), patch("post_queue.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "Need 5 GiB"):
                queue.capacity(self.work, "mixed")
