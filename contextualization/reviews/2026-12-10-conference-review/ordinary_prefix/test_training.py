"""Exercise the seed queue and refusal paths without running a large model."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from prepare import HERE, GIB, dump, save
import train_control as train


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work, self.inputs, self.results = [Path(tmp.name) / p for p in ("work", "inputs", "results")]
        original = json.loads((HERE.parents[1] / "2026-11-07-seed1-results/verification.json").read_text())
        self.x = next(a["meta"] for a in original["arms"] if a["arm"] == "X")
        parent = dict(n_rows=2828104, schedules={})
        self.checked = dict(stage="PASS", control=dict(prepack_dataset_id="ordinary",
                            prepack_manifest_sha256="manifest", parent=parent))
        for seed in train.META:
            x = copy.deepcopy(self.x)
            x["init_seed"] = x["data_seed"] = seed
            x["user_config"].update(init_seed=seed, data_seed=seed)
            parent["schedules"][str(seed)] = dict(init_param_sha256=x["init_param_sha256"])
            save(self.inputs / f"archive/X{seed}/meta_005524.json", dump(x))
        save(self.work / "build_summary.json", dump(self.checked["control"]))
        self.launched = []
        self.intervals = []

    def launch(self, work, cfg, until=train.STEPS):
        """Stand in for the trainer only. Use its actual X1 metadata and checkpoint layout."""
        seed = cfg["init_seed"]
        self.launched.append((seed, cfg["resume_from_step"]))
        self.intervals.append(cfg["save_every"])
        folder = work / "arm_O/base_checkpoints" / cfg["model_tag"]
        folder.mkdir(parents=True, exist_ok=True)
        cert = train.certify(work, self.checked, seed)
        self.assertEqual((work / "exposure/PREFLIGHT_OK.json").read_bytes(), dump(cert))
        every = cfg["save_every"]
        intermediate = list(range(every, train.STEPS, every)) if every > 0 else []
        for step in [*intermediate, train.STEPS]:
            if not cfg["resume_from_step"] < step <= until:
                continue
            model, optim, meta = train.files(folder, step)
            weights_only = step == train.STEPS and cfg.get("omit_final_optimizer")
            for path in ([model] if weights_only else [model, optim]):
                with zipfile.ZipFile(path, "x") as f:
                    f.writestr("archive/data.pkl", "test")
            m = copy.deepcopy(self.x)
            m.update(step=step, init_seed=seed, data_seed=seed, user_config=cfg,
                     resume_from_step=None if cfg["resume_from_step"] < 0 else cfg["resume_from_step"])
            m["bindings"].update(prepack_dataset_id="ordinary", prepack_manifest_sha256="manifest",
                                 preflight_sha256=hashlib.sha256(dump(cert)).hexdigest(),
                                 build_summary_sha256=cert["build_summary_sha256"])
            epoch, cursor = divmod(step * 512, 2828104)
            m["dataloader_state_dict"].update(epoch=epoch, cursor=cursor, data_seed=seed,
                                               prepack_dataset_id="ordinary")
            save(meta, dump(m))

    def queue(self, free=95, launch=None):
        readings = iter(free if isinstance(free, list) else [free] * 3)
        with patch.object(train, "check", return_value=self.checked), \
             patch("shutil.disk_usage", side_effect=lambda _: SimpleNamespace(free=next(readings) * GIB)), \
             patch.object(train, "run_training", side_effect=launch or self.launch):
            train.train(self.work, self.inputs, self.results)

    def test_command(self):
        args = train.command(train.config(self.x, 1, -1))
        for opt in ("--total-batch-size=1048576", "--num-iterations=5524", "--loss-normalization=fixed_nominal",
                    "--matrix-lr=0.02", "--model-tag=d24_ordinary_s1", "--run=dummy", "--save-every=2000"):
            self.assertIn(opt, args)
        self.assertFalse(any(s.startswith(("--skip-preflight-check", "--fp8=")) for s in args))
        self.assertNotIn("--omit-final-optimizer", args)
        compact = train.command(train.config(self.x, 1, -1, train.FINAL_ONLY))
        self.assertIn("--save-every=-1", compact)
        self.assertIn("--omit-final-optimizer", compact)
        unchanged = lambda cmd: [a for a in cmd if not a.startswith(("--save-every=", "--omit-final-optimizer"))]
        self.assertEqual(unchanged(args), unchanged(compact))

    def test_disk(self):
        with self.assertRaisesRegex(ValueError, "14 GiB"):
            self.queue(free=13.9)
        self.assertEqual(self.launched, [])

    def test_pod_capacity_and_replay(self):
        self.queue(free=[21.5, 17.55, 13.6])
        self.assertEqual(self.intervals, [2762, 2762, -1])
        for seed in train.META:
            path = self.work / f"arm_O/base_checkpoints/d24_ordinary_s{seed}"
            self.assertEqual({p.name for p in path.iterdir()}, {"model_005524.pt", "meta_005524.json"})
            self.assertTrue((self.results / f"train_O{seed}.json").is_file())
        self.queue(free=1)
        self.assertEqual(len(self.launched), 3)

    @patch("train_control.time.sleep")
    def test_delayed_volume_accounting_between_seeds(self, sleep):
        # Until the volume reflects the unlink, it still charges 9.28 GiB.
        self.queue(free=[21.5, 8.3, 8.3, 17.55, 4.34, 13.6])
        self.assertEqual(sleep.call_count, 3)
        self.assertEqual(self.intervals, [2762, 2762, -1])
        self.assertEqual(self.launched, [(1, -1), (2, -1), (3, -1)])

    @patch("train_control.time.sleep")
    def test_disk_timeout_and_restart_after_verified_o1(self, sleep):
        with self.assertRaisesRegex(ValueError, "10 GiB"):
            self.queue(free=[21.5] + [8.3] * 61)
        self.assertEqual(sleep.call_count, 60)
        self.assertEqual(self.launched, [(1, -1)])
        folder = self.work / "arm_O/base_checkpoints/d24_ordinary_s1"
        paths = [*folder.iterdir(), self.results / "train_O1.json"]
        before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in paths}
        self.queue(free=[8.3, 17.55, 4.34, 13.6])
        self.assertEqual(sleep.call_count, 62)
        self.assertEqual(self.launched, [(1, -1), (2, -1), (3, -1)])
        self.assertEqual({p: (p.stat().st_mtime_ns, p.read_bytes()) for p in paths}, before)

    def test_temporary_midpoint_resume(self):
        def stop(work, cfg):
            self.launch(work, cfg, until=train.MIDPOINT)
            raise RuntimeError("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.queue(free=21.5, launch=stop)
        folder = self.work / "arm_O/base_checkpoints/d24_ordinary_s1"
        self.assertTrue(all(p.exists() for p in train.files(folder, train.MIDPOINT)))
        self.queue(free=[12.2, 17.55, 13.6])
        self.assertEqual(self.launched, [(1, -1), (1, 2762), (2, -1), (3, -1)])
        self.assertFalse(any(p.exists() for p in train.files(folder, train.MIDPOINT)))

    def test_bad_final_preserves_checkpoint(self):
        def corrupt(work, cfg):
            self.launch(work, cfg)
            folder = work / "arm_O/base_checkpoints" / cfg["model_tag"]
            train.files(folder, train.STEPS)[0].write_bytes(b"partial")
        with self.assertRaises(zipfile.BadZipFile):
            self.queue(free=21.5, launch=corrupt)
        folder = self.work / "arm_O/base_checkpoints/d24_ordinary_s1"
        self.assertTrue(all(p.exists() for p in train.files(folder, train.MIDPOINT)))
        self.assertFalse((self.results / "train_O1.json").exists())

    def test_interruption_and_completion(self):
        def stop(work, cfg):
            self.launch(work, cfg, until=2000)
            raise RuntimeError("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.queue(launch=stop)
        self.queue(free=84)
        self.queue(free=1)
        self.assertEqual(self.launched, [(1, -1), (1, 2000), (2, -1), (3, -1)])
        for seed in train.META:
            record = json.loads((self.results / f"train_O{seed}.json").read_text())
            self.assertEqual(record["seed"], seed)
            self.assertEqual(record["x_val_bpb"], self.x["val_bpb"])
            self.assertEqual(record["resume_from_step"], 2000 if seed == 1 else None)

    def test_incomplete_or_mismatched_checkpoint(self):
        self.queue()
        folder = self.work / "arm_O/base_checkpoints/d24_ordinary_s1"
        model, optim, meta = train.files(folder, train.STEPS)
        original = json.loads(meta.read_text())
        for field in ("bindings.prepack_dataset_id", "init_param_sha256", "dataloader_state_dict.cursor",
                      "user_config.matrix_lr", "preflight", "nondeterminism.flash_attention_3"):
            m = block = copy.deepcopy(original)
            *keys, key = field.split(".")
            for name in keys:
                block = block[name]
            block[key] = "changed"
            meta.write_bytes(dump(m))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "mismatched"):
                self.queue()
        meta.write_bytes(dump(original))
        optim.write_bytes(b"partial")
        with self.assertRaises(zipfile.BadZipFile):
            self.queue()
        optim.rename(self.work / "partial")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.queue()
        self.assertTrue(model.is_file())
        self.assertEqual(len(self.launched), 3)
