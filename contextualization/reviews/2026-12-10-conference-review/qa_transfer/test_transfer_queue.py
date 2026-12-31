"""Small CPU exercises for the pod queue, from the command line to the report."""
import csv
import gzip
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from transfer_inputs import prepare_data, study, validation_shards
from transfer_score import classify, measure
import transfer_queue as q


class ScoringTests(unittest.TestCase):
    def test_strict_answers_and_boundaries(self):
        fact = dict(relation="animal_class", value="mammal", competing_value="bird",
                    cloze_templates=["It is a ___.", "It belongs to the ___s."])
        self.assertEqual(classify(" mammalS ", fact)["short_hit"], 1)
        self.assertEqual(classify("It is a mammal.", fact)["full_hit"], 1)
        self.assertEqual(classify("It belongs to the mammals.", fact)["full_hit"], 1)
        self.assertEqual(classify("mammals or birds", fact)["classification"], "both")
        self.assertEqual(classify("mammalian", fact)["hit"], 0)
        self.assertEqual(classify("A mammal, I think.", fact)["strict_hit"], 0)
        fact.update(relation="element_symbol", value="Ae", competing_value="Zn")
        self.assertEqual(classify("ae", fact)["hit"], 0)
        self.assertEqual(classify("Ae", fact)["strict_hit"], 1)

    @unittest.skipUnless(os.environ.get("QA_TRANSFER_INPUTS"), "Set QA_TRANSFER_INPUTS for tiny CPU inference")
    def test_real_inputs_and_tiny_model(self):
        from nanochat.gpt import GPT, GPTConfig
        from nanochat.tokenizer import get_tokenizer
        source = Path(os.environ["QA_TRANSFER_INPUTS"])
        if not (source / "tokenizer/tokenizer.pkl").exists():
            self.skipTest("Tokenizer unavailable")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, NANOCHAT_BASE_DIR=tmp):
            facts, items = prepare_data(source, Path(tmp), True)
            self.assertEqual(sum(r["no_demo_label"] for r in items), 1045 * 7)
            tok = get_tokenizer()
            model = GPT(GPTConfig(sequence_len=128, vocab_size=tok.get_vocab_size(), n_layer=2,
                                  n_head=2, n_kv_head=2, n_embd=32, window_pattern="L"))
            model.init_weights()
            model.eval()
            one = [f for f in facts if f["fact_id"] == items[0]["fact_id"]]
            rows, replies = measure(model, tok, one, items[:7], "X", 2, "mixed")
            self.assertEqual(len(replies), 7)
            self.assertEqual([r["variant"] for r in rows], ["q0", "q1", "p1", "p2", "p3", "p4", "p5"])
            self.assertTrue(all(0 <= r["n_new_tokens"] <= 48 and "generated" not in r for r in rows))

    def test_only_three_test_shards(self):
        with patch("huggingface_hub.hf_hub_download", return_value="/test") as fetch, \
                patch("transfer_inputs.frozen.checked", return_value="/test"):
            paths = validation_shards(True)
        self.assertEqual(fetch.call_count, 3)
        self.assertTrue(all(k[-1] == "test" for k in paths))
        self.assertTrue(all(call.kwargs["local_files_only"] and call.kwargs["revision"]
                            for call in fetch.call_args_list))


class QueueTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name) / "work"
        self.out = Path(temp.name) / "output"
        self.work.mkdir()
        q.record(self.work / ".qa-transfer-v1.json", dict(version=1))
        self.parent = q.PARENTS["X2"]
        q.record(self.out / "study.json", study())
        self.digest = q.sha(self.out / "study.json")

    def test_pilot_expands_and_all_parents_are_chat(self):
        pilot, main = q.parse(["pilot"]), q.parse([])
        self.assertEqual((pilot.arms, pilot.seeds, pilot.stages), (["C", "X"], [2], ["chat", "mixed"]))
        self.assertEqual((main.arms, main.seeds), (list("CXRE"), [2, 3]))
        for stage in q.TRAIN_FILES:
            cmd = q.train_command(q.recipe("X", 2, stage), self.work)
            for flag in ("--source=sft", "--load-optimizer=0", "--model-tag=transfer_X2",
                         "--model-step=502", "--init-lr-frac=0.1", "--epochs=3", "--save-fracs=",
                         f"--train-jsonl={self.work}/data/{q.TRAIN_FILES[stage]}"):
                self.assertIn(flag, cmd)

    def test_resume_and_reject_partial_or_wrong_recipe(self):
        folder = q.folder_for(self.work, "X", 2, "full")
        def checkpoint():
            return q.qa_checkpoint(self.work, "X", 2, "full", self.parent, self.digest)
        with patch("transfer_queue.subprocess.run", side_effect=RuntimeError("interruption")), \
                patch("transfer_queue.shutil.disk_usage") as disk:
            disk.return_value.free = 10 * 2**30
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                checkpoint()
        folder.mkdir(parents=True)
        (folder / "model_000294.pt").write_bytes(b"fixture")
        with self.assertRaisesRegex(ValueError, "partial"):
            checkpoint()
        metadata = dict(step=294, model_config=q.MODEL, val_bpb=0.5,
                        user_config=q.resolved(q.recipe("X", 2, "full"), self.work),
                        qa=dict(frac=1, saved=[[1, 294]], progress=q.PROGRESS["full"],
                                grad_accum_steps=1, train_rows=23220))
        meta = folder / "meta_000294.json"
        q.record(meta, metadata)
        self.assertEqual(checkpoint()["config"]["output_tag"], "transfer_X2_full")
        metadata["user_config"]["model_tag"] = "transfer_C2"
        meta.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            checkpoint()
        self.assertTrue((folder / "model_000294.pt").exists())

    def test_complete_score_and_resume(self):
        # Exercise the production dimensions, without pretending to generate real predictions.
        rows = [dict(arm="X", seed=2, stage="chat", fact_id=str(i), relation="event_year", dose=1,
                     nonoverlap=1, no_demo_label=1, variant=v, classification="neither", hit=0, strict_hit=0,
                     short_hit=0, full_hit=0, n_new_tokens=1, logp_value=-1., logp_rival=-1.)
                for i in range(1538) for v in ("q0", "q1", "p1", "p2", "p3", "p4", "p5")]
        replies = [dict(fact_id=r["fact_id"], variant=r["variant"], generated="private test text") for r in rows]
        with patch("transfer_queue.evaluate", return_value=(rows, replies)):
            q.run_cell(self.work, self.out, "X", 2, "chat", self.parent, self.digest, [], rows, False)
        q.write_report(self.out, 10)
        self.assertIn("Changes from archived counts", (self.out / "REPORT.md").read_text())
        self.assertTrue(q.verified(self.out, "X2_chat", self.digest))
        path = self.out / "scores/X2_chat.csv.gz"
        with gzip.open(path, "rt") as stream:
            self.assertNotIn("generated", csv.DictReader(stream).fieldnames)
        with patch("transfer_queue.prepare_data", return_value=([], [])), \
                patch("transfer_queue.runtime", side_effect=AssertionError("GPU requested")), \
                patch.dict(os.environ):
            q.queue(q.parse(["pilot", "--arms", "X", "--stages", "chat", "--draws", "10"]),
                    self.work, self.work.parent / "inputs", self.out)
        with path.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed scores"):
            q.verified(self.out, "X2_chat", self.digest)


if __name__ == "__main__":
    unittest.main()
