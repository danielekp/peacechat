"""CPU fixtures for the read-only source gate. No production corpus needed."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from ctx.exposure import write_exposure_csv
import verify_source as source


class TestSource(unittest.TestCase):
    def test_archived_bindings(self):
        reviews = Path(__file__).resolve().parents[2]
        seed1 = reviews / "2026-11-07-seed1-results"
        original = json.loads((seed1 / "verification.json").read_text())
        x1 = next(a["meta"] for a in original["arms"] if a["arm"] == "X")
        with TemporaryDirectory() as d:
            root = Path(d)
            p = root / "archive/X1/meta_005524.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps(x1, indent=2))
            source._checkpoint(root, root, 1, dict(epoch=1, cursor=184))
            with self.assertRaisesRegex(ValueError, "cursor"):
                source._checkpoint(root, root, 1, dict(epoch=1, cursor=176))
        original = json.loads((seed1 / "analysis_v2/compatibility.json").read_text())
        self.assertEqual(original["inputs"]["exposure_manifest_sha256"], source.MANIFEST)
        for seed, sha in source.META.items():
            previous = Path(__file__).resolve().parents[1] / "paraphrase_robustness/results"
            self.assertEqual(json.loads((previous / f"X{seed}.json").read_text())["checkpoint_meta_sha256"], sha)

    def test_prefetch_and_incomplete_batches(self):
        # 17 rows, two complete microbatches. Train for 3 batches. The fourth
        # batch (epoch 1, cursor 8) is prefetched but its rows are never scored.
        seed = 7
        order0, order1 = [source.prepacked_epoch_order(seed, e, 17) for e in (0, 1)]
        with patch.multiple(source, STEPS=3, ACCUM=1):
            ids = np.array([order0[-1], order1[0], order1[0], order1[9]])
            result = source._schedule(ids, 17, seed)
        trained = list(order0[:16]) + list(order1[:8])
        counts = [trained.count(i) for i in ids]
        self.assertEqual((result["epoch"], result["cursor"]), (1, 8))
        self.assertEqual(result["exposures"], sum(counts))
        self.assertEqual(result["missing"], counts.count(0))
        self.assertEqual(result["repeated"], counts.count(2))

    def test_read_only_and_tampering(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            arm = root / "arm_X"
            packed = arm / "prepacked"
            for name in ("tokenizer", "prepacked", "base_data"):
                (arm / name).mkdir(parents=True)
            for name in ("tokenizer/tokenizer.pkl", "tokenizer/token_bytes.pt", "base_data/shard_00000.parquet"):
                (arm / name).write_bytes(name.encode())
            sha = source.sha256_file
            rows = packed / "rows_00000.npy"
            masks = packed / "mask_00000.npy"
            np.save(rows, np.zeros((16, source.T + 1), dtype=np.int32))
            np.save(masks, np.ones((16, source.T + 1), dtype=np.uint8))
            files = [dict(n_rows=16, file=rows.name, mask_file=masks.name, sha256=sha(rows), mask_sha256=sha(masks))]
            dataset = source.dataset_id_of(source.T, 16, files)
            shard = arm / "base_data/shard_00000.parquet"
            build = root / "build_summary.json"
            build.write_text(json.dumps({"shard_hashes": {"X": {shard.name: sha(shard)}}}))
            raw = b"arm,fact_id,occurrence,doc_index,group_id\r\n" + b"".join(
                f"X,f{i},0,{i},g{i}\r\n".encode() for i in range(16))
            manifest = root / "manifest.csv.gz"
            manifest.write_bytes(gzip.compress(raw))
            digest = source.hashlib.sha256(raw).hexdigest()
            index = packed / "occurrence_exposure.csv"
            entries = [dict(fact_id=f"f{i}", group_id=f"g{i}", occurrence=0, arm="X", status="complete",
                            row_index=i, doc_index=i, row_offset_start=0, row_offset_end=32,
                            insert_tok_start=2, insert_tok_end=29, claim_tok_start=14, claim_tok_end=28,
                            subject_tok_start=15, subject_tok_end=19, value_tok_start=23, value_tok_end=27)
                       for i in range(16)]
            write_exposure_csv(index, entries)
            prepack = packed / "prepack_manifest.json"
            tokenizer = sha(arm / "tokenizer/tokenizer.pkl")
            prepack.write_text(json.dumps(dict(arm="X", T=source.T, n_rows=16, n_occurrences=16, row_files=files,
                                                reserved_regions=[[i, 0, 32, i] for i in range(16)],
                                                build_summary_sha256=sha(build), manifest_sha256=digest,
                                                tokenizer_file_sha256=tokenizer, encoding_fingerprint=source.ENCODING,
                                                prepack_dataset_id=dataset)))
            meta = {}
            for seed in range(1, 4):
                folder = (arm / "base_checkpoints/d24_full_s3") if seed == 3 else root / f"archive/X{seed}"
                folder.mkdir(parents=True)
                info = folder / "meta_005524.json"
                doc = dict(step=3, num_iterations=3, init_seed=seed, data_seed=seed, data_loader="prepacked",
                           loss_normalization="fixed_nominal", preflight="ok", device_batch_size=8,
                           grad_accum_steps=1, world_size=1, max_seq_len=source.T, total_batch_size=8*source.T,
                           bindings=dict(tokenizer_sha256=tokenizer, encoding_fingerprint=source.ENCODING,
                                         prepack_dataset_id=dataset, prepack_manifest_sha256=sha(prepack),
                                         build_summary_sha256=sha(build)),
                           dataloader_state_dict=dict(epoch=1, cursor=8, B=8, world_size=1, data_seed=seed,
                                                      loader="prepacked", prepack_dataset_id=dataset),
                           init_param_sha256="fixture")
                info.write_text(json.dumps(doc))
                meta[seed] = sha(info)

            def hashes():
                return {p: sha(p) for p in root.rglob("*") if p.is_file()}

            with patch.multiple(source, STEPS=3, ACCUM=1, SLOTS=16, FACTS=16, MANIFEST=digest, META=meta,
                                DATASET=dataset, PREPACK=sha(prepack), TOKENIZER=tokenizer, BUILD=sha(build),
                                TOKEN_BYTES=sha(arm / "tokenizer/token_bytes.pt")):
                before = hashes()
                receipt = source.verify(root, root)
                self.assertEqual(before, hashes())
                self.assertEqual(json.loads(json.dumps(receipt))["schedules"]["3"]["exposures"], 24)
                for path in (rows, masks, shard, arm / "tokenizer/tokenizer.pkl", root / "archive/X1/meta_005524.json"):
                    with self.subTest(path=path):
                        old = path.read_bytes()
                        path.write_bytes(old + b"\x00")
                        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                            source.verify(root, root)
                        path.write_bytes(old)
                for broken in (entries[:-1], [*entries[:-1], entries[0]],
                               [dict(entries[0], row_index=2), *entries[1:]]):
                    write_exposure_csv(index, broken)
                    with self.assertRaisesRegex(ValueError, "exposure"):
                        source.verify(root, root)
                write_exposure_csv(index, entries)
                manifest.write_bytes(gzip.compress(raw + b" "))
                with self.assertRaisesRegex(ValueError, "insertion manifest"):
                    source.verify(root, root)


if __name__ == "__main__":
    unittest.main()
