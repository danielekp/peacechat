"""Small CPU audit of the handoff from the preparation pod to training."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ctx.exposure import write_exposure_csv
from ctx.protocol import sha256_file as sha
import ready
import verify_source as source


def fixture(work, inputs, results):
    # Three complete microbatches in epoch 0, then eight repeated exposures.
    def file(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data))
        return sha(path)

    file(work / ".ordinary-prefix-v1", "ordinary-prefix-v1\n")
    arm, packed = work / "arm_O", work / "arm_O/prepacked"
    source.TOKENIZER = file(arm / "tokenizer/tokenizer.pkl", "tokenizer")
    source.TOKEN_BYTES = file(arm / "tokenizer/token_bytes.pt", "bytes")
    validation = file(arm / "base_data/shard_00001.parquet", "validation")
    edits = file(packed / "replacements.jsonl.gz", "edits")
    chunk = dict(file="rows_00000.npy", mask_file="mask_00000.npy", n_rows=24)
    chunk.update(sha256=file(packed / chunk["file"], "rows"), mask_sha256=file(packed / chunk["mask_file"], "mask"))
    dataset = source.dataset_id_of(source.T, 24, [chunk])
    index = packed / "occurrence_exposure.csv"
    write_exposure_csv(index, [dict(arm="O", fact_id=f"f{i}", occurrence=0, status="complete", doc_index=i,
                                   row_index=i, row_offset_start=0, row_offset_end=32, insert_tok_start=1,
                                   insert_tok_end=30, claim_tok_start=5, claim_tok_end=29) for i in range(24)])
    manifest = dict(schema_version=1, protocol=ready.PROTOCOL, arm="O", T=source.T, n_rows=24, n_occurrences=24,
                    row_files=[chunk], encoding_fingerprint=source.ENCODING, tokenizer_file_sha256=source.TOKENIZER,
                    parent_dataset_id=source.DATASET, prepack_dataset_id=dataset, exposure_index_sha256=sha(index),
                    reserved_regions=[[i, 0, 32, i] for i in range(24)], edits_sha256=edits)
    bindings = dict(tokenizer_sha256=source.TOKENIZER, encoding_fingerprint=source.ENCODING,
                    prepack_dataset_id=source.DATASET, prepack_manifest_sha256=source.PREPACK,
                    build_summary_sha256=source.BUILD)
    parent = dict(bindings, manifest_sha256=source.MANIFEST, token_bytes_sha256=source.TOKEN_BYTES, n_rows=24,
                  n_occurrences=24, chunks=1, schedules={})
    gpu = dict(device="NVIDIA H100", torch="2.9.1+cu128", flash_attention_3=True, optimizer_updates=0, seeds={})
    for s in (1, 2, 3):
        state = dict(epoch=1, cursor=8, B=8, world_size=1, data_seed=s, loader="prepacked",
                     prepack_dataset_id=source.DATASET)
        meta = dict(step=4, num_iterations=4, init_seed=s, data_seed=s, preflight="ok", data_loader="prepacked",
                    loss_normalization="fixed_nominal", device_batch_size=8, grad_accum_steps=1, world_size=1,
                    max_seq_len=source.T, total_batch_size=source.T*8, bindings=bindings, dataloader_state_dict=state,
                    init_param_sha256=f"seed{s}")
        source.META[s] = file(inputs / f"archive/X{s}/meta_005524.json", meta)
        schedule = source._schedule(np.arange(24), 24, s)
        parent["schedules"][str(s)] = source._checkpoint(arm, inputs, s, schedule)
        gpu["seeds"][str(s)] = dict(cursor=0, active_targets=16, nll_per_target=1., gradient_norm=1.,
                                    init_param_sha256=meta["init_param_sha256"])
    examples = [dict(wrapper=i, junction=("that", "comma", "quote")[i % 3], X="report", O="topic") for i in range(22)]
    stats = dict(occurrences=24, distinct_within_fact_O=24, modified_rows=24, distinct_prefixes_X=24,
                 distinct_prefixes_O=24, examples=examples)
    control = dict(protocol=ready.PROTOCOL, prepack_dataset_id=dataset, validation_sha256=validation, parent=parent,
                   prepack_manifest_sha256=file(packed / "prepack_manifest.json", manifest), edits_sha256=edits,
                   generator={p: sha(ready.HERE / p) for p in ("phrases.py", "rewrite.py")},
                   plan_sha256=sha(ready.HERE / "PLAN.md"), statistics=stats)
    file(work / "build_summary.json", control)
    file(results / "preflight.json", dict(stage="PASS", control=control, gpu=gpu))


class TestReady(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work, self.inputs, self.results = [Path(tmp.name) / p for p in ("work", "inputs", "results")]
        overrides = patch.multiple(source, SLOTS=24, FACTS=24, STEPS=4, ACCUM=1, META={}, TOKENIZER="", TOKEN_BYTES="")
        overrides.start()
        self.addCleanup(overrides.stop)
        fixture(self.work, self.inputs, self.results)

    def test_seed_specific_certificates(self):
        report = ready.check(self.work, self.inputs, self.results)
        for s in source.META:
            cert = ready.certify(self.work, report, s)
            self.assertEqual(cert, ready.certify(self.work, report, s))
            self.assertEqual(cert["data_seed"], s)
            self.assertEqual(cert["prepack_dataset_id"], {"O": report["control"]["prepack_dataset_id"]})
            self.assertEqual(cert["schedule"]["init_param_sha256"], f"seed{s}")
            self.assertEqual(cert["loss_normalization"], "fixed_nominal")
        with self.assertRaises(ValueError):
            ready.certify(self.work, report, 4)

    def test_stale_artifacts(self):
        arm = self.work / "arm_O"
        for path in (arm / "prepacked/occurrence_exposure.csv", arm / "prepacked/replacements.jsonl.gz",
                     arm / "base_data/shard_00001.parquet", arm / "prepacked/prepack_manifest.json",
                     self.inputs / "archive/X3/meta_005524.json"):
            with self.subTest(path=path):
                data = path.read_bytes()
                path.write_bytes(data + b" ")
                with self.assertRaises(ValueError):
                    ready.check(self.work, self.inputs, self.results)
                path.write_bytes(data)

    def test_invalid_report(self):
        status = self.results / "preflight.json"
        original = status.read_text()
        for field, value in [("stage", "Checking"), ("gpu.seeds.2.gradient_norm", 0), ("gpu.optimizer_updates", 1),
                             ("gpu.seeds.3.init_param_sha256", "seed1"), ("control.plan_sha256", "changed"),
                             ("control.parent.schedules.1.exposures", 24)]:
            with self.subTest(field=field):
                report = obj = json.loads(original)
                *keys, key = field.split(".")
                for k in keys:
                    obj = obj[k]
                obj[key] = value
                status.write_text(json.dumps(report))
                (self.work / "build_summary.json").write_text(json.dumps(report["control"]))
                with self.assertRaises(ValueError):
                    ready.check(self.work, self.inputs, self.results)
