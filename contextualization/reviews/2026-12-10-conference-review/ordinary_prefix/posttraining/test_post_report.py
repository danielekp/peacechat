"""CPU tests for the paired post-training analysis, including the archived cue test."""
import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from post_report import BOOT_SEED, CUES, SEEDS, STAGES, aligned, analyze, estimates, write_results


SIZES = (6, 4, 5, 4)
EFFECTS = np.array([0, -2, 4, 1, 5, -2])


def fixture():
    runs, cues = {}, {}
    for arm in "OX":
        for s in SEEDS:
            for stage, slope in zip(STAGES, (0, 2, -1, 1)):
                rows = []
                for i, effect in enumerate(EFFECTS):
                    for w in (0, 1):
                        margin = 10 + i + slope
                        if arm == "O":
                            margin += s + (1 - w) * 2 * effect * slope
                        hit = arm == "O" and w == 0 and stage == "mixed" and s != 1
                        rows.append(dict(fact_id=str(i), widx=w, relation="A" if i < 2 else "B",
                                         dose=4, unseen_answers=i < 4,
                                         raw_value=-100 + margin, raw_rival=-100,
                                         raw_answer_value=-70 + margin, raw_answer_rival=-71,
                                         chat_value=-10 - s, chat_rival=-12,
                                         generation="value" if hit else "both"))
                runs[arm, s, stage] = rows if arm == "X" else rows[::-1]
                introductions = []
                for i in (0, 1, 2, 3, 8):
                    for intro in "XO":
                        m = {"OO": 11, "OX": 2, "XO": 4, "XX": 12}[arm + intro]
                        introductions.append(dict(fact_id=str(i), variant="cue_" + intro,
                                                  relation="A" if i < 2 else "B", dose=4,
                                                  qa_unseen=i != 8, value_logp=-30 + m,
                                                  rival_logp=-30, hit=int(arm == intro), rival_hit=0))
                cues[arm, s, stage] = introductions
    return runs, cues


class TestPostReport(unittest.TestCase):
    def test_primary_changes_and_bootstrap(self):
        results, _ = analyze(*fixture(), sizes=SIZES, draws=405)
        r = results["main", "mixed", "raw_margin", "O-X"]
        self.assertEqual([r[k] for k in ("s1", "s2", "s3", "mean", "mean_23")], [2, 3, 4, 3, 3.5])
        expected = np.random.default_rng(BOOT_SEED).choice(EFFECTS, size=(405, 6)).mean(1)
        lo, hi = np.percentile(expected, (2.5, 97.5))
        np.testing.assert_allclose([r["lower"], r["upper"]], [lo + 2, hi + 2])
        np.testing.assert_allclose([r["lower_23"], r["upper_23"]], [lo + 2.5, hi + 2.5])
        for stage, slope in zip(("chat-base", "real-chat", "mixed-chat"), (2, -3, -1)):
            change = results["main", stage, "raw_margin", "O-X"]
            self.assertEqual(change["mean"], slope)
            np.testing.assert_allclose([change["lower"], change["upper"]],
                                       np.percentile(slope * expected, (2.5, 97.5)))
        self.assertEqual(results["unseen_answers", "mixed", "raw_margin", "O-X"]["mean"], 2.75)
        self.assertEqual(results["cues_held_out", "mixed", "cue_diff_margin", "O-X"]["mean"], 17)
        self.assertEqual(results["cues", "base", "cue_diff_hit", "O-X"]["mean"], 200)

    def test_generation_and_exports(self):
        results, breakdown = analyze(*fixture(), sizes=SIZES, draws=10)
        hit = results["main", "mixed", "gen_value", "O-X"]
        self.assertEqual(hit["mean"], 100 / 3)
        self.assertEqual(hit["mean_23"], 50)
        self.assertEqual(hit["unit"], "pp")
        self.assertEqual(results["main", "mixed", "gen_both", "X"]["mean"], 100)
        self.assertEqual(results["main", "mixed", "gen_value", "X"]["unit"], "pct")
        self.assertEqual(results["main", "mixed-chat", "gen_value", "X"]["unit"], "pp")
        self.assertEqual(results["cues", "mixed", "cue_diff_hit", "O"]["unit"], "pp")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_results(out, results, breakdown)
            report = (out / "REPORT.md").read_text()
            self.assertIn("**3.000 [", report)
            self.assertIn("100.00 | 0.00 | 0.00 | 100.00 | 17.000", report)
            with (out / "summary.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), len(results))
            with (out / "breakdown.csv").open() as f:
                group, = (r for r in csv.DictReader(f)
                          if (r["cohort"], r["scope"], r["level"], r["stage"], r["metric"], r["contrast"])
                          == ("main", "relation", "A", "mixed", "raw_margin", "O-X"))
                self.assertEqual(float(group["mean"]), 1)

    def test_reject_incomplete_or_inconsistent(self):
        for bug in ("missing seed", "missing cue", "duplicate", "dose", "unknown", "nonfinite",
                    "wrong cohort", "generation", "bad probability"):
            with self.subTest(bug=bug), self.assertRaises(ValueError):
                runs, cues = fixture()
                main = runs["X", 3, "real"]
                other = cues["O", 2, "chat"]
                if bug == "missing seed":
                    del runs["O", 1, "mixed"]
                if bug == "missing cue":
                    other.pop()
                if bug == "duplicate":
                    main[0] = main[1]
                if bug == "dose":
                    other[0]["dose"] = 256
                if bug == "unknown":
                    main[0]["fact_id"] = "alien"
                if bug == "nonfinite":
                    main[0]["raw_rival"] = float("nan")
                if bug == "wrong cohort":
                    for rows in cues.values():
                        for r in rows:
                            r["qa_unseen"] = r["fact_id"] != "1"
                if bug == "generation":
                    main[0]["generation"] = "unknown"
                if bug == "bad probability":
                    other[0]["value_logp"] = 1
                analyze(runs, cues, sizes=SIZES, draws=2)

    def test_archived_cue_crossover(self):
        # Repeat base observations over the stage axis as a test fixture only.
        original = Path(__file__).resolve().parents[1] / "results"
        cues = {}
        for arm in "OX":
            for seed in SEEDS:
                with gzip.open(original / "scores" / f"{arm}{seed}.jsonl.gz") as f:
                    rows = [dict(r, qa_unseen=True) for r in map(json.loads, f) if r["variant"].startswith("cue_")]
                for stage in STAGES:
                    cues[arm, seed, stage] = rows
        _, data = aligned(cues, True, 1328)
        out = dict(estimates("cues", data, CUES))
        with (original / "summary.csv").open() as f:
            old = {(r["wording"], r["metric"], r["contrast"]): r for r in csv.DictReader(f)}
        for arm in ("O", "X", "O-X"):
            for intro in ("cue_O", "cue_X", "cue_diff"):
                if intro == "cue_diff" and arm != "O-X":
                    continue
                for metric in ("margin", "hit"):
                    reference = old["interaction" if intro == "cue_diff" else intro, metric, arm]
                    now = out["cues", "base", intro + "_" + metric, arm]
                    for stat in ("s1", "s2", "s3", "mean"):
                        self.assertAlmostEqual(now[stat], float(reference[stat]), places=10)


if __name__ == "__main__":
    unittest.main()
