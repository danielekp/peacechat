"""Exercise the frozen inputs, replay checks, saved outputs and optional CPU inference."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import design
import evaluate


class TestEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompts = design.frozen()

    def test_cohort(self):
        rows = self.prompts
        self.assertEqual(len(rows), 11952)
        self.assertEqual(len({tuple(p["prompt_ids"]) for p in rows}), 11786)
        fresh = [p for p in rows if p["variant"] in design.FRESH]
        self.assertEqual(len({tuple(p["prompt_ids"]) for p in fresh}), 6640)
        self.assertEqual(len({p["fact_id"] for p in fresh}), 1328)

    def test_matching(self):
        p = dict(relation="animal_class", value="mammal", rival="bird")
        self.assertEqual(evaluate.classify(p, "  Mammals."), (1, 0))
        self.assertEqual(evaluate.classify(p, " mammalian"), (0, 0))
        self.assertEqual(evaluate.classify(p, " Bird, often"), (0, 1))
        p = dict(relation="element_symbol", value="Xe", rival="Ne")
        self.assertEqual(evaluate.classify(p, " XE"), (0, 0))
        self.assertEqual(evaluate.classify(p, " Xe."), (1, 0))

    def test_replay(self):
        prev = dict(neutral0=1, neutral1=1, bare=1, sentence_case=1, bare_margin_answer=1.0)
        anchors = {("a", v): prev for v in design.ANCHORS}
        rows = [dict(fact_id="a", variant=v, hit=1, value_logp=-1., rival_logp=-2.)
                for v in design.VARIANTS]
        self.assertTrue(evaluate.replay(rows, anchors)["passed"])
        prev["neutral0"] = 0
        self.assertFalse(evaluate.replay(rows, anchors)["passed"])
        prev.update(neutral0=1, bare_margin_answer=1.03)
        self.assertFalse(evaluate.replay(rows, anchors)["passed"])

    def test_resume_rejects_mismatch_and_corruption(self):
        prompts = self.prompts[:9]
        rows = [dict(**{k: p[k] for k in evaluate.KEYS}, token_ids=[], text="", hit=0, rival_hit=0,
                     value_logp=-1., rival_logp=-2.) for p in prompts]
        ident = dict(run="C1", scorer_sha256="test")
        with TemporaryDirectory() as d:
            out = Path(d)
            evaluate.save(out, ident, rows, {})
            self.assertEqual(evaluate.read(out, ident, prompts), rows)
            with self.assertRaises(ValueError):
                evaluate.read(out, dict(ident, scorer_sha256="changed"), prompts)
            with self.assertRaises(ValueError):
                evaluate.read(out, ident, prompts[::-1])
            with (out / "C1.jsonl.gz").open("ab") as f:
                f.write(b"x")
            with self.assertRaises(ValueError):
                evaluate.read(out, ident, prompts)

    @unittest.skipUnless(os.getenv("INPUT_ROOT"), "Set INPUT_ROOT to use the original tokenizer")
    def test_small_model(self):
        from nanochat.gpt import GPT, GPTConfig
        tok = design.tokenizer(Path(os.environ["INPUT_ROOT"]))
        rows = design.frozen(tok)
        prompts = rows[:9] + [r for r in rows if r["relation"] == "element_melting"][:9]
        model = GPT(GPTConfig(sequence_len=128, vocab_size=32768, n_layer=2, n_head=2,
                              n_kv_head=2, n_embd=32, window_pattern="L"))
        model.init_weights()
        model.eval()
        results = evaluate.measure(model, tok, prompts, 8, "CPU test")
        evaluate.verify(results, prompts, tok)


if __name__ == "__main__":
    unittest.main()
