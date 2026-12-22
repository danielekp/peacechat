"""CPU checks for the paired post-training evaluation and frozen cue replay."""
import csv
import gzip
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import post_score as scoring
import s3_data


class PostScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        facts = scoring.base.old.fact_pool()
        with patch.object(s3_data.C, "injected_facts", return_value=list(facts.values())):
            split = s3_data.plain_split()
        assert scoring.digest(json.dumps(split, indent=2).encode()) == scoring.SPLIT_SHA
        cls.test_ids = set(split["test_novel"])
        cls.plan = scoring.plans(facts, split)
        cls.cues = scoring.cue_plan(None)
        cls.rows = [dict(label, generation="value", **{k: -1.0 for k in scoring.LOGPS})
                    for label in cls.plan[0]]
        cls.paired = scoring.with_flags(scoring.archived("O1", cls.cues), cls.test_ids)

    def test_matched_cohorts_and_archived_replay(self):
        labels, raw, chat, subjects = self.plan
        self.assertEqual(len(subjects), 1538)
        self.assertEqual(len(labels), 3076)
        self.assertEqual(sum(r["unseen_answers"] for r in labels), 2 * 1114)
        self.assertEqual(sum(r["qa_unseen"] for r in self.paired), 2 * 1181)
        prompts = scoring.HERE.parents[1] / "reviewer_materials/base-prompts.csv.gz"
        with gzip.open(prompts, "rt", newline="") as stream:
            archived = {(r["fact_id"], int(r["template_idx"])): r for r in csv.DictReader(stream)
                        if r["pass"] == "cloze_neutral"}
        for key, r, c in zip(labels, raw, chat, strict=True):
            self.assertEqual((r.fact_id, r.template_idx), (key["fact_id"], key["widx"]))
            self.assertEqual((c.fact_id, c.widx), (r.fact_id, r.template_idx))
            self.assertEqual(r.pass_name, "cloze_neutral")
            anchor = archived[r.fact_id, r.template_idx]
            for name in ("context", "cand_value", "cand_competing"):
                self.assertEqual(getattr(r, name), anchor[name])
            self.assertEqual((c.fmt, c.prefill), ("a", ""))
        for arm in "XO":
            for seed in range(1, 4):
                paired = scoring.with_flags(scoring.archived(f"{arm}{seed}", self.cues), self.test_ids)
                scoring.check_rows(self.rows, paired)

    def test_bad_rows(self):
        for updates in (dict(generation="other"), dict(chat_value=float("nan")), dict(raw_rival=0.1),
                        dict(generated="text must not be stored"), dict(fact_id="other")):
            with self.assertRaises(ValueError):
                scoring.check_rows([dict(self.rows[0], **updates), *self.rows[1:]], self.paired)
        with self.assertRaises(ValueError):
            scoring.check_rows(self.rows, self.paired[::-1])
        with self.assertRaises(ValueError):
            scoring.check_rows(self.rows, [dict(self.paired[0], hit=-1), *self.paired[1:]])

    def test_receipt_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "training").mkdir()
            path = out / "training/O1_base.json"
            record = scoring.base.identity(scoring.BASE, "O1")
            record.update(arm="O", seed=1, stage="base", step=5524)
            path.write_bytes(scoring.encode(record))
            ident = scoring.identity(out, "O", 1, "base")
            scoring.save_scores(out / "scores", "O1_base", ident, self.rows, self.paired, {})
            self.assertEqual(scoring.check_score(out, "O", 1, "base"), (self.rows, self.paired))
            path.write_bytes(scoring.encode(dict(record, changed=True)))
            with self.assertRaisesRegex(ValueError, "receipt"):
                scoring.check_score(out, "O", 1, "base")
            path.write_bytes(scoring.encode(dict(record, model_sha256="wrong")))
            with self.assertRaisesRegex(ValueError, "starting model"):
                scoring.identity(out, "O", 1, "base")
            path.write_bytes(scoring.encode(record))
            with (out / "scores/O1_base.cues.jsonl.gz").open("ab") as fh:
                fh.write(b"changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                scoring.check_score(out, "O", 1, "base")

    @unittest.skipUnless(os.environ.get("INPUT_ROOT"), "Set INPUT_ROOT to the base tokenizer root")
    def test_tiny_model(self):
        from nanochat.gpt import GPT, GPTConfig
        tok = scoring.base.tokenizer(Path(os.environ["INPUT_ROOT"]))
        model = GPT(GPTConfig(sequence_len=128, vocab_size=tok.get_vocab_size(), n_layer=2,
                              n_head=2, n_kv_head=2, n_embd=32, window_pattern="L"))
        model.init_weights()
        model.eval()
        subset = [items[:n] for items, n in zip(self.plan, (4, 4, 4, 2), strict=True)]
        rows = scoring.measure_main(model, tok, subset)
        self.assertEqual(len(rows), 4)
        self.assertEqual([r["widx"] for r in rows], [0, 1, 0, 1])
        self.assertTrue(all(set(r) == {*scoring.MAIN_KEYS, *scoring.LOGPS, "generation"} for r in rows))
        cues = scoring.cue_plan(tok)[:2]
        generated = scoring.base.prior.measure(model, tok, cues, 2, "CPU cue test")
        scoring.base.prior.verify(generated, cues, tok)
        self.assertEqual([r["variant"] for r in generated], ["cue_X", "cue_O"])


if __name__ == "__main__":
    unittest.main()
