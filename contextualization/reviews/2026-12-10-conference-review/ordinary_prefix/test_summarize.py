"""Analytical tests of the ordinary-prefix statistics, independent of GPU inference."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from summarize import analyze, validation, write_results


def fixture():
    neutral, cues = {}, {}
    for arm in "CRXEO":
        for seed in range(1, 4):
            run = f"{arm}{seed}"
            rows, prompts = [], []
            for i, effect in enumerate((0, -2, 4, 1, 5, -2)):
                common = dict(fact_id=str(i), relation="A" if i < 2 else "B",
                              dose=2**i, rival_hit=0)
                for variant in ("neutral0", "neutral1", "p1", "p2", "p3", "p4", "p5"):
                    # In O the mean effect on original prompts is effect + seed.
                    diff = {"neutral0": 2 * effect, "neutral1": 0, "p5": -15}.get(variant, 0)
                    margin = {"C": 0, "R": 8, "E": 1, "X": 3, "O": 3 + diff + seed}[arm]
                    rival = -40 - i - (arm == "X")
                    rows.append(dict(common, variant=variant, value_logp=rival + margin,
                                     rival_logp=rival, hit=int(arm == "O" and variant == "p5")))
                for variant in ("cue_O", "cue_X"):
                    diff = 6 if variant == "cue_O" else -2
                    prompts.append(dict(common, variant=variant, value_logp=-30 + diff * (arm == "O"),
                                        rival_logp=-30, hit=0))
            neutral[run] = rows if arm == "X" else rows[::-1]
            if arm in "CXO":
                cues[run] = prompts
    return neutral, cues


class TestSummary(unittest.TestCase):
    def test_paired_contrasts(self):
        rows, _ = analyze(*fixture(), expected_n=6, draws=425)
        primary = rows["neutral", "margin", "O-X"]
        self.assertEqual([primary[k] for k in ("s1", "s2", "s3", "mean")], [2, 3, 4, 3])
        obs = np.array([2., 0., 6., 3., 7., 0.])
        draws = np.random.default_rng(20261216).choice(obs, (425, 6)).mean(axis=1)
        np.testing.assert_allclose([primary["lower"], primary["upper"]],
                                   np.percentile(draws, (2.5, 97.5)))
        self.assertEqual(rows["neutral", "margin", "O-R"]["mean"], -2)
        self.assertEqual(rows["neutral", "margin", "O-E"]["mean"], 5)
        self.assertEqual(rows["neutral", "margin", "O-C"]["mean"], 6)
        self.assertEqual(rows["fresh", "margin", "O-X"]["mean"], -1)
        self.assertEqual(rows["fresh", "hit", "O"]["mean"], 20)
        self.assertEqual(rows["fresh", "hit", "O-X"]["unit"], "pp")
        self.assertEqual(rows["fresh", "hit", "O"]["unit"], "pct")
        self.assertEqual(rows["interaction", "margin", "O-X"]["mean"], 8)

    def test_reject_unpaired_inputs(self):
        for problem in ("seed", "duplicate", "missing", "metadata", "nonfinite"):
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                neutral, cues = fixture()
                if problem == "seed":
                    del neutral["E2"]
                if problem == "duplicate":
                    neutral["O1"][0] = neutral["O1"][1]
                if problem == "missing":
                    cues["X3"].pop()
                if problem == "metadata":
                    neutral["R1"][0]["relation"] = "D"
                if problem == "nonfinite":
                    cues["C2"][0]["value_logp"] = float("nan")
                analyze(neutral, cues, expected_n=6, draws=5)

    def test_validation_and_exports(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            for seed in (1, 2, 3):
                (out / f"train_O{seed}.json").write_text(json.dumps(dict(
                    seed=seed, val_bpb=1.1 + seed / 100, x_val_bpb=1.2)))
            bpb = validation(out)
            np.testing.assert_allclose(bpb.mean(axis=0), [1.12, 1.2, -0.08])
            write_results(out, *analyze(*fixture(), expected_n=6), bpb)
            self.assertIn("| Mean | 1.120000 | 1.200000 | -0.080000 |", (out / "REPORT.md").read_text())
            with (out / "summary.csv").open() as f:
                primary, = [r for r in csv.DictReader(f) if
                            (r["wording"], r["metric"], r["contrast"]) == ("neutral", "margin", "O-X")]
            self.assertEqual(float(primary["mean"]), 3)
            with (out / "breakdown.csv").open() as f:
                group, = [r for r in csv.DictReader(f) if
                          (r["scope"], r["level"], r["wording"], r["metric"], r["contrast"])
                          == ("relation", "A", "neutral", "margin", "O-X")]
            self.assertEqual(float(group["mean"]), 1)
            (out / "train_O1.json").write_text((out / "train_O2.json").read_text())
            with self.assertRaises(ValueError):
                validation(out)


if __name__ == "__main__":
    unittest.main()
