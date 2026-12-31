"""Small CPU fixtures for the paired relation and specificity estimates."""
import csv
import gzip
from pathlib import Path
import tempfile
import unittest

import numpy as np

from paired_report import CONTROLS, NEGATIVE, PROMPTS, report


SUBJECTS = ("animal_class", "animal_class", "planet_position", "event_year", "element_melting")


def fixture(arm, seed, stage, target=(), wrong=()):
    rows = []
    for i, relation in enumerate(SUBJECTS):
        for variant in (PROMPTS + CONTROLS if relation in NEGATIVE else PROMPTS):
            hit = int(i in (target if variant.startswith("p") else wrong))
            rows.append(dict(fact_id=f"f{i}", arm=arm, seed=seed, stage=stage, variant=variant,
                             relation=relation, dose=1, classification="value" if hit else "neither",
                             hit=hit, strict_hit=hit, short_hit=hit, full_hit=0,
                             logp_value=-8 + 4 * hit, logp_rival=-6))
    return rows if arm == "C" else rows[::-1]


class PairedReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "scores").mkdir()

    def save(self, *args, rows=None):
        arm, seed, stage = args[:3]
        if rows is None:
            rows = fixture(*args)
        path = self.root / "scores" / f"{arm}{seed}_{stage}.csv.gz"
        with gzip.open(path, "wt", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def analyze(self):
        path = report(self.root, 211, expected_subjects=len(SUBJECTS))
        self.assertEqual(path, self.root / "REPORT.md")
        with (self.root / "contrasts.csv").open() as stream:
            return {(r["cohort"], r["stages"], r["arms"], r["questions"], r["metric"]): r
                    for r in csv.DictReader(stream)}

    def test_select_fit_per_relation_and_pair_only_complete_seeds(self):
        for stage, hits in (("fold_a", [0, 2]), ("fold_b", [0, 1, 3]), ("replay", [3])):
            self.save("C", 2, stage)
            self.save("X", 2, stage, hits)
        self.save("X", 3, "fold_a", [0])
        self.save("C", 3, "fold_b", [2])
        self.save("R", 3, "fold_b", [0, 1, 2])
        rows = self.analyze()
        for stage, expected in (("seen", 40), ("unseen", 60), ("seen-unseen", -20), ("unseen-replay", 40)):
            r = rows["all", stage, "X-C", "target", "hit"]
            self.assertEqual((r["seeds"], float(r["estimate"]), r["unit"], r["seed3"]), ("2", expected, "pp", ""))
        self.assertEqual(float(rows["animal_planet", "unseen", "X-C", "target", "hit"]["estimate"]), 100)
        self.assertEqual(float(rows["other_six", "seen", "X-C", "target", "hit"]["estimate"]), 50)
        self.assertEqual(float(rows["all", "fold_b", "R-C", "target", "hit"]["estimate"]), 40)
        self.assertNotIn(("all", "unseen", "R-C", "target", "hit"), rows)
        self.assertIn("X3 | fold_a", (self.root / "REPORT.md").read_text())

    def test_wrong_question_contrasts_and_paired_subject_draws(self):
        # Swapping which animal changed across seeds makes the paired mean
        # constant for both subjects, so the bootstrap interval must collapse.
        for seed in (2, 3):
            for arm in "CX":
                self.save(arm, seed, "chat", [1])
            self.save("C", seed, "mixed")
            self.save("X", seed, "mixed", [seed - 2, 2, 4], [2])
        rows = self.analyze()
        for metric, effect in (("hit", 50), ("short_hit", 50), ("strict_hit", 50), ("margin", 2)):
            r = rows["animal_class", "mixed-chat", "X-C", "target-wrong", metric]
            self.assertEqual(r["seeds"], "2+3")
            np.testing.assert_allclose([float(r[k]) for k in ("estimate", "lo95", "hi95")], effect)
        self.assertEqual(float(rows["planet_position", "mixed", "X-C", "target-wrong", "hit"]["estimate"]), 0)
        self.assertEqual(float(rows["element_melting", "mixed", "X-C", "target-wrong", "hit"]["estimate"]), 100)
        self.assertNotIn(("all", "mixed", "X-C", "wrong", "hit"), rows)
        self.assertNotIn(("event_year", "mixed", "X-C", "wrong", "hit"), rows)

    def test_average_all_five_prompts(self):
        rows = fixture("C", 2, "mixed", [0])
        rows[0].update(strict_hit=0, short_hit=0)
        rows[1].update(short_hit=0, full_hit=1)
        self.save("C", 2, "mixed", rows=rows)
        results = self.analyze()
        for key, expected in (("hit", 50), ("strict_hit", 40), ("short_hit", 30)):
            r = results["animal_class", "mixed", "C", "target", key]
            self.assertEqual((float(r["estimate"]), r["unit"]), (expected, "pct"))
        self.assertIn("No complete paired comparison", (self.root / "REPORT.md").read_text())

    def test_reject_incomplete_or_corrupt_panel(self):
        self.save("C", 2, "chat")
        for field in ("duplicate", "missing", "seed", "dose", "variant", "strict_hit", "logp_value"):
            rows = fixture("X", 2, "chat")
            if field == "duplicate":
                rows[0] = rows[1]
            elif field == "missing":
                rows.pop(0)
            else:
                rows[0][field] = dict(seed=3, dose=4, variant="q0", strict_hit=1, logp_value="nan")[field]
            self.save("X", 2, "chat", rows=rows)
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.analyze()
        self.assertFalse((self.root / "REPORT.md").exists())
