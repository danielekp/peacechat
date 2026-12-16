"""CPU tests. Set INPUT_ROOT to include the full-manifest and model-interface smoke test."""
from pathlib import Path
import os
import unittest

import numpy as np

import review_controls as rc


class ReviewTests(unittest.TestCase):
    def test_pinned_inputs(self):
        subjects, prompts = rc.load_prompts()
        self.assertEqual(len(subjects), 1328)
        self.assertEqual(sum("bare_cap" in p for p in prompts.values()), 1162)
        self.assertEqual(set(rc.receipts()), set(rc.RUNS))

    def test_matching(self):
        hit = rc.match_start
        self.assertTrue(hit(" Mammals.", "mammal", "animal_class"))
        self.assertFalse(hit("It is a mammal.", "mammal", "animal_class"))
        self.assertFalse(hit(" Mammalia", "mammal", "animal_class"))
        self.assertFalse(hit(" zi.", "Zi", "element_symbol"))
        self.assertTrue(hit(" Zi.", "Zi", "element_symbol"))

    def test_paired_contrasts(self):
        shape = (4, 3, 5)
        scores = {k: np.zeros(shape) for k in rc.GENERATED}
        scores["neutral1"][1] = 1
        scores["bare"][1] = 1
        for scope in ("answer", "full"):
            for cell in rc.SCORED:
                scores[cell + "_margin_" + scope] = np.arange(60).reshape(shape).astype(float)
        scores["swap_margin_answer"][2] -= 2
        scores["swap_margin_answer"][0] += 1
        scores["swap_margin_answer"][2, 1, 0] += 3
        data = {(r["cohort"], r["metric"]): r for r in rc.estimates(
            scores, np.array([False, True, True, True, True]), draws=50)}
        self.assertEqual(data["all", "hit_diff_pp.bare-neutral.R"]["mean"], 50)
        self.assertEqual(data["all", "answer_nats.swap-FF.X-C"]["s1"], -3)
        self.assertAlmostEqual(data["all", "answer_nats.swap-FF.X-C"]["mean"], -2.8)
        self.assertEqual(data["equal_length", "answer_nats.swap-FF.X-C"]["upper"], -3)

    @unittest.skipUnless(os.getenv("INPUT_ROOT"), "requires original tokenizer")
    def test_full_design_and_mock_forward(self):
        from unittest.mock import patch, Mock
        from eval_beliefs import score_dry
        td = Path(os.environ["INPUT_ROOT"]) / "tokenizer"
        self.assertEqual(rc.sha256_file(td / "tokenizer.pkl"), rc.TOKENIZER_HASH)
        tok = rc.RustBPETokenizer.from_directory(td)
        rows, seqs, greedy, facts = rc.prepare(tok)
        self.assertEqual(rc.digest(rows, seqs, greedy), rc.PLAN_SHA)
        pairs = list(zip(rows[1::4], rows[2::4]))
        self.assertEqual(sum(a["n_tokens"] == b["n_tokens"] for a, b in pairs), 1109)
        self.assertEqual(len(set(a["donor_id"] for a, _ in pairs)), 1328)

        ids = {x["fact_id"] for x in rows[:8]}
        gen = {k: v for k, v in greedy.items() if k[0] in ids}
        with patch("score_followup.score_batched", return_value=score_dry(seqs[:16])), \
                patch.object(rc, "greedy_generate", return_value=[[] for _ in gen]):
            results = rc.evaluate(Mock(), tok, 4, (rows[:8], seqs[:16], gen, facts))
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertEqual(r["bare"], 0)
            self.assertEqual(r["sentence_case"], 0)
            self.assertAlmostEqual(r["swap_margin_answer"], r["FF_margin_answer"])
            self.assertNotEqual(r["donor_id"], r["fact_id"])


if __name__ == "__main__":
    unittest.main()
