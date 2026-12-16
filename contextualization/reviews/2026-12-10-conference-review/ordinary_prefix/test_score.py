"""CPU checks for O scoring. INPUT_ROOT enables the pinned tokenizer and tiny-model test."""
import gzip
import os
from pathlib import Path
import tempfile
import unittest

from phrases import PrefixBank
import score


def example_edits(prompts, tok, leading):
    """Simulate packed first edits at every archived FF length, for either carrier join."""
    bank = PrefixBank(tok)
    _, previous = score.old.load_prompts()
    for p in prompts:
        if p["variant"] != "prior":
            continue
        fid = p["fact_id"]
        context = previous[fid]["FF"]["context"]
        x = " " * leading + context[:-len(p["prompt"])].rstrip(" ")
        junction = score.junction_of(x)
        n = len(tok.encode(x))
        prefix = bank.choose(fid + ":0", junction, n, leading)
        yield dict(fact_id=fid, occurrence=0, prefix=prefix, junction=junction,
                   start=3, stop=3 + n, tokens=tok.encode(prefix))


class ScoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_select_by_occurrence(self):
        path = self.out / "replacements.gz"
        rows = [dict(fact_id=fid, occurrence=occ) for fid, occ in (("x", 1), ("b", 0), ("x", 0), ("a", 0))]
        path.write_bytes(gzip.compress(b"".join(map(score.encode, rows))))
        control = {"edits_sha256": score.sha256_file(path)}
        self.assertEqual(score.first_edits(path, control, {"a", "x"}), [rows[3], rows[2]])
        with self.assertRaisesRegex(ValueError, "missing"):
            score.first_edits(path, control, {"c"})
        path.write_bytes(gzip.compress(b"".join(map(score.encode, rows * 2))))
        with self.assertRaisesRegex(ValueError, "Changed"):
            score.first_edits(path, control, {"x"})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            score.first_edits(path, {"edits_sha256": score.sha256_file(path)}, {"x"})

    def test_numeric_only_and_misaligned_rows(self):
        ident = dict(run="O1", model_sha256="model", checkpoint_meta_sha256="meta")
        prompt = dict(fact_id="id", variant="p1", dose=1, relation="test")
        generation = dict(prompt, value_logp=-2.0, rival_logp=-1.2, hit=0, rival_hit=1,
                          text="example", token_ids=[1])
        rows = score.numeric([generation])
        score.prior.save(self.out, ident, rows, {})
        self.assertEqual(score.read_scores(self.out, ident, [prompt]), rows)
        self.assertTrue({"text", "token_ids"}.isdisjoint(rows[0]))
        with self.assertRaisesRegex(ValueError, "Stale"):
            score.read_scores(self.out, dict(ident, model_sha256="changed"), [prompt])
        for bad in (dict(variant="p2"), dict(rival_hit=-1), dict(value_logp=float("nan")), dict(text="x")):
            score.prior.save(self.out, ident, [dict(rows[0], **bad)], {})
            with self.assertRaisesRegex(ValueError, "Invalid"):
                score.read_scores(self.out, ident, [prompt])

    def test_authenticate_checkpoint_before_loading(self):
        folder = self.out / "archive/C3"
        folder.mkdir(parents=True)
        meta = dict(step=5524, init_seed=3, data_seed=3, bindings=dict(tokenizer_sha256=score.old.TOKENIZER_HASH))
        path, weights = folder / "meta_005524.json", folder / "model_005524.pt"
        path.write_bytes(score.encode(meta))
        weights.write_bytes(b"test")
        ident = dict(run="C3", checkpoint_meta_sha256=score.sha256_file(path), model_sha256=score.sha256_file(weights))
        self.assertEqual(score.checkpoint(self.out, None, ident, None), folder)
        weights.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "identity"):
            score.checkpoint(self.out, None, ident, None)

    def test_archived_scores_and_cohort(self):
        prompts = score.frozen()
        runs = score.baselines(prompts)
        self.assertEqual(set(runs), set(score.prior.RUNS))
        keys = [(p["fact_id"], p["variant"]) for p in prompts if p["variant"] in score.NEUTRAL]
        self.assertEqual(len(set(keys)), 1328 * 7)
        for rows in runs.values():
            self.assertEqual([(r["fact_id"], r["variant"]) for r in rows], keys)

    @unittest.skipUnless(os.environ.get("INPUT_ROOT"), "Set INPUT_ROOT to use the archived tokenizer")
    def test_every_join_case_and_tiny_model(self):
        import torch
        from nanochat.gpt import GPT, GPTConfig
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tok = score.tokenizer(Path(os.environ["INPUT_ROOT"]))
        prompts = score.frozen(tok)
        for leading in (True, False):
            edits = list(example_edits(prompts, tok, leading))
            cues = score.cue_prompts(prompts, edits, tok)
            self.assertEqual(len(cues), 1328 * 2)
            self.assertEqual({e["junction"] for e in edits}, {"that", "comma", "quote"})
            for x, o in zip(cues[::2], cues[1::2], strict=True):
                self.assertEqual((x["variant"], o["variant"]), ("cue_X", "cue_O"))
                self.assertNotEqual(x["prompt_ids"], o["prompt_ids"])
                for key in ("fact_id", "value_ids", "rival_ids", "space_tokens"):
                    self.assertEqual(x[key], o[key])
        edits[0]["tokens"][0] += 1
        with self.assertRaisesRegex(ValueError, "prefix tokens"):
            score.cue_prompts(prompts, edits, tok)

        model = GPT(GPTConfig(sequence_len=128, vocab_size=tok.get_vocab_size(), n_layer=2,
                              n_head=2, n_kv_head=2, n_embd=32, window_pattern="L"))
        model.init_weights()
        model.eval()
        sample = [p for p in prompts[:9] if p["variant"] in score.NEUTRAL] + cues[:2]
        rows = score.prior.measure(model, tok, sample, 4, "CPU test")
        score.prior.verify(rows, sample, tok)
        self.assertEqual(len(score.numeric(rows)), 9)


if __name__ == "__main__":
    unittest.main()
