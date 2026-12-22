"""CPU/offline checks for the matched post-training inputs."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import prepare_inputs as p


class InputsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.inputs = self.root / "inputs"
        self.work = self.root / "work"

    def test_receipt_matches_paper_recipe(self):
        recipe = json.loads((Path(__file__).parents[2] / "reviewer_materials/recipe.json").read_bytes())
        expected = p.input_receipt()
        self.assertEqual(expected["chat_rows"], recipe["chat"]["conversation_count"])
        self.assertEqual(expected["replay_rows"], sum(recipe["replay_counts"].values()))
        self.assertEqual(sum(map(len, expected["parquet_sha256"].values())), 9)
        for key in ("qa_3a", "qa_3b"):
            self.assertEqual(expected["sha256"][key + ".jsonl"], recipe[key]["sha256"])
            self.assertEqual(expected["qa_rows"][key[-2:]], recipe[key]["rows"])

    def test_cache_integrity(self):
        fake = {}
        for name in p.FILES:
            if name in p.URLS:
                path = self.inputs / name
            else:
                parent = "probe_sets" if name == "injected_facts.jsonl" else p.STAGE
                path = self.inputs / p.BUILD / parent / name
            p.save(path, name.encode())
            fake[name] = sha256(name.encode()).hexdigest()
        with patch.object(p, "FILES", fake), patch("huggingface_hub.hf_hub_download") as fetch:
            p.prepare_files(self.inputs, self.work)
            p.prepare_files(self.inputs, self.work)
            fetch.assert_not_called()
            for name in p.URLS:
                self.assertEqual((self.work / name).read_bytes(), name.encode())
            original = self.work / "stage3/qa_3a.jsonl"
            original.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "differs"):
                p.prepare_files(self.inputs, self.work)
            self.assertEqual(original.read_bytes(), b"bad")

    def test_pinned_split_order_and_sha(self):
        key = (p.SMOL, None, "train")
        files = [self.root / f"data/train-{i:05d}-of-00002.parquet" for i in range(2)]
        for path in files:
            p.save(path, path.name.encode())
        shards = {key: tuple(p.sha256_file(path) for path in files)}

        def fake(repo, name, **options):
            self.assertEqual(repo, p.SMOL)
            self.assertEqual(options["revision"], p.REVISIONS[repo])
            self.assertTrue(options["local_files_only"])
            return self.root / name

        with patch.object(p, "SHARDS", shards), patch("huggingface_hub.hf_hub_download", side_effect=fake):
            self.assertEqual(p.shard_files(False)[key], list(map(str, files)))
            files[-1].write_bytes(b"wrong shard")
            with self.assertRaisesRegex(ValueError, "frozen input"):
                p.shard_files(False)

    def test_qa_alignment(self):
        def lines(rows):
            return b"".join((json.dumps(r) + "\n").encode() for r in rows)

        stage = self.work / "stage3"
        ids = list(range(1750))
        split = dict(plain=ids[:175], test_novel=ids[175:1713], real_entity=ids[1713:])
        p.save(stage / "split_3b.json", json.dumps(split).encode())
        p.save(self.inputs / p.BUILD / "probe_sets/injected_facts.jsonl",
               lines(dict(fact_id=i, entity_tier="novel" if i < 1713 else "real") for i in ids))
        a = [dict(kind="qa_real", fid=i) for i in range(880)] * 4 + [dict(kind="replay")] * 3520
        b = a + [dict(kind="qa_injected", fid=i) for i in split["plain"]] * 4
        p.save(stage / "qa_3a.jsonl", lines(a))
        p.save(stage / "qa_3b.jsonl", lines(b))
        self.assertEqual(len(p.check_qa(self.inputs, self.work)), 3520)
        b[-1] = dict(kind="qa_injected", fid=175)
        (stage / "qa_3b.jsonl").write_bytes(lines(b))
        with self.assertRaisesRegex(ValueError, "demonstrations"):
            p.check_qa(self.inputs, self.work)
        b[:2] = b[1::-1]
        (stage / "qa_3b.jsonl").write_bytes(lines(b))
        with self.assertRaisesRegex(ValueError, "order"):
            p.check_qa(self.inputs, self.work)
