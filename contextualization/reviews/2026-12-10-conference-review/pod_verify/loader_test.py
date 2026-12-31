"""CPU tests for the loader replay and its mismatch detector."""

import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import loader_check as check

try:
    import torch
except (ImportError, OSError, ValueError):
    # Some local installs have CUDA PyTorch but no matching CUDA shared libraries.
    torch = None


class Comparison(unittest.TestCase):
    def test_equal_counts_can_hide_substitutions_and_partial_transfers(self):
        planned = np.arange(4 * 2 * 1 * 4).reshape(4, 2, 1, 4)
        planned[:, 1, 0, 0] = -1
        seen = planned[:-1].copy()
        seen[0] = planned[3]  # the unconsumed lookahead
        seen[1, 1, 0, :2] = seen[1, 1, 0, :2][::-1]
        seen[2, 0, 0, 2] += 1
        result = check.compare(planned, seen)
        self.assertEqual(result["planned_active"], result["observed_active"])
        self.assertNotEqual(result["planned_sha256"], result["observed_sha256"])
        self.assertEqual(result["wrong_microbatches"], 3)
        self.assertEqual(result["wrong_input_tokens"], 5)
        self.assertEqual(result["wrong_target_tokens"], 5)
        self.assertEqual(result["wrong_mask_positions"], 2)
        self.assertEqual(result["mismatches"], [
            {"micro": 0, "matches_planned": [3]},
            {"micro": 1, "matches_planned": []},
            {"micro": 2, "matches_planned": []},
        ])

    def test_blocking_launches_rejected(self):
        with patch.dict(os.environ, CUDA_LAUNCH_BLOCKING="1"), patch("sys.stderr", new_callable=io.StringIO) as err:
            with self.assertRaises(SystemExit):
                check.main(["--output", "unused"])
            self.assertIn("CUDA_LAUNCH_BLOCKING", err.getvalue())


@unittest.skipIf(torch is None, "CPU PyTorch unavailable")
class ProductionReplay(unittest.TestCase):
    def test_cpu_prepack_matches_full_steps_and_rejects_modified_file(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, NANOCHAT_BASE_DIR=temp):
            from nanochat import dataloader
            data, out = Path(temp) / "rows", Path(temp) / "out"
            data.mkdir()
            check.synthetic_pack(data, dataloader)
            opts = ["--workload", "cpu", "--prepacked-dir", str(data), "--data-seed", "3"]
            self.assertEqual(check.main([*opts, "--output", str(out)]), 0)
            report = json.loads((out / "loader.json").read_text())
            self.assertEqual(report["status"], "cpu_smoke_passed")
            self.assertEqual([(r["epoch"], r["cursor"]) for r in report["original"]], [(0, 0), (0, 512), (1, 0)])
            for step in report["original"]:
                self.assertEqual(step["planned_sha256"], step["observed_sha256"])
                self.assertEqual(step["wrong_microbatches"], 0)
                self.assertTrue(0 < step["planned_active"] < 1048576)
            with (data / "mask_00000.npy").open("ab") as file:
                file.write(b"changed")
            with self.assertRaisesRegex(ValueError, "sha256"):
                check.main([*opts, "--output", str(out / "bad")])

    def test_loss_and_backward_with_tiny_cpu_model(self):
        if torch.cuda.is_available():
            self.skipTest("Keep CPU model test independent of GPU kernel discovery")
        from nanochat import gpt

        config = gpt.GPTConfig(sequence_len=16, vocab_size=64, n_layer=2, n_head=1, n_kv_head=1, n_embd=64)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with patch.object(gpt, "GPTConfig", return_value=config), patch.multiple(check, B=1, T=16, ACCUM=1), \
                patch.object(torch.cuda, "synchronize"):
            model = check.D24(torch, torch.device("cpu"), eager=True)
            x = torch.arange(16).reshape(1, 16)
            y = x + 1
            y[0, 0] = -1
            model.consume(x, y)
            self.assertEqual(model.stats.reduce()["active_targets"], 15)
            self.assertIsNotNone(model.model.lm_head.weight.grad)


if __name__ == "__main__":
    unittest.main()
