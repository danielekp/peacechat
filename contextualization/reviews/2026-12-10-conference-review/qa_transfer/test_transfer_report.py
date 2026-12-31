"""Small CPU fixtures for pairing, bootstrap units and partial grids."""
import csv
import gzip
from pathlib import Path
import tempfile
import unittest

import numpy as np

from transfer_report import BOOT_SEED, VARIANTS, report, resample


SUBJECTS = (("animal_class", 1, 0), ("animal_class", 4, 0),
            ("event_year", 1, 1), ("event_year", 4, 0))


def fixture(arm, seed, stage, original=(), new=()):
    rows = []
    for i, (relation, dose, nonoverlap) in enumerate(SUBJECTS):
        for variant in VARIANTS:
            hit = int(i in (original if variant.startswith("q") else new))
            rows.append(dict(fact_id=f"f{i}", relation=relation, dose=dose, nonoverlap=nonoverlap,
                             arm=arm, seed=seed, stage=stage, variant=variant, hit=hit,
                             strict_hit=hit, short_hit=hit * (i < 2), full_hit=hit * (i >= 2),
                             classification="value" if hit else "both" if i == 3 else "neither",
                             optional="extra"))
    return rows if arm == "C" else rows[::-1]


class TransferReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "scores").mkdir()

    def save(self, name, rows):
        with gzip.open(self.root / "scores" / f"{name}.csv.gz", "wt", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def read(self, name):
        with (self.root / name).open() as stream:
            return list(csv.DictReader(stream))

    def analyze(self):
        report(self.root, draws=301, expected_subjects=len(SUBJECTS))
        return {(r["cohort"], r["stages"], r["arms"], r["questions"], r["metric"]): r
                for r in self.read("contrasts.csv")}

    def test_stratified_whole_subject_draws(self):
        values = np.array([[0, 4], [3, 1], [6, -2], [6, -2]], dtype=float)
        samples = resample(values, np.array(["a", "b", "a", "b"]), 121)
        rng = np.random.default_rng(BOOT_SEED)
        # Two draws in each stratum, retaining both measurements together.
        a = rng.choice([0, 2], size=(121, 2))
        b = rng.choice([1, 3], size=(121, 2))
        np.testing.assert_allclose(samples[0], values.mean(0))
        np.testing.assert_allclose(samples[1:], values[np.hstack((a, b))].mean(1))

    def test_matched_seed_and_template_intervals(self):
        for seed in (2, 3):
            self.save(f"C{seed}_mixed", fixture("C", seed, "mixed"))
            self.save(f"X{seed}_mixed", fixture("X", seed, "mixed", [seed - 2], [seed - 2, seed]))
        rows = self.analyze()
        for wording, expected in (("original", 25), ("new", 50), ("new-original", 25)):
            r = rows["all", "mixed", "X-C", wording, "hit"]
            self.assertEqual((r["unit"], r["seeds"]), ("pp", "2+3"))
            np.testing.assert_allclose([float(r[k]) for k in ("estimate", "lo95", "hi95")], expected)
        r = rows["nonoverlap", "mixed", "X-C", "new", "strict_hit"]
        self.assertEqual((r["subjects"], float(r["seed2"]), float(r["seed3"])), ("1", 100, 0))
        r = rows["other_relations", "mixed", "X", "new", "full_hit"]
        self.assertEqual((r["subjects"], r["unit"], float(r["estimate"])), ("2", "pct", 50))
        count, = (r for r in self.read("counts.csv") if r["scope"] == "relation"
                  and r["level"] == "event_year" and r["arm"] == "X"
                  and r["variant"] == "p5" and r["seed"] == "2")
        self.assertEqual([int(count[k]) for k in ("hit", "short_hit", "full_hit", "both", "replies")],
                         [1, 0, 1, 1, 2])
        self.assertIn("25.00 [25.00, 25.00]", (self.root / "REPORT.md").read_text())

    def test_partial_grid_only_uses_common_seeds(self):
        for stage, c, x in (("mixed", [0], [1, 2]), ("chat", [1], [0]),
                            ("short", [], [2]), ("full", [1, 2], [])):
            self.save(f"C2_{stage}", fixture("C", 2, stage, new=c))
            self.save(f"X2_{stage}", fixture("X", 2, stage, new=x))
        self.save("X3_mixed", fixture("X", 3, "mixed"))
        self.save("C3_chat", fixture("C", 3, "chat", new=[0, 1, 2]))
        self.save("R3_mixed", fixture("R", 3, "mixed"))
        rows = self.analyze()
        for change, expected in (("mixed-chat", 25), ("short-full", 75),
                                 ("short-mixed", 0), ("full-mixed", -75), ("mixed", 25)):
            row = rows["all", change, "X-C", "new", "hit"]
            self.assertEqual((row["seeds"], row["seed3"], float(row["estimate"])), ("2", "", expected))
        self.assertNotIn(("all", "mixed", "R-C", "new", "hit"), rows)
        self.assertEqual(rows["all", "mixed", "X-R", "new", "hit"]["seeds"], "3")

    def test_optional_log_probabilities(self):
        rows = [dict(r, logp_value=-int(r["fact_id"][1]), logp_rival=-3)
                for r in fixture("X", 2, "mixed", new=[1, 2])]
        self.save("X2_mixed", rows)
        self.save("C2_mixed", fixture("C", 2, "mixed"))
        self.analyze()
        subset = {r["arm"]: r for r in self.read("counts.csv")
                  if r["scope"] == "cohort" and r["level"] == "all" and r["variant"] == "p2"}
        self.assertEqual(subset["C"]["mean_logp_value"], "")
        self.assertEqual(float(subset["X"]["mean_logp_value"]), -1.5)
        self.assertEqual(float(subset["X"]["mean_margin"]), 1.5)
        self.assertEqual(subset["X"]["hit"], "2")
        for value in (0.1, "nan", "-inf"):
            rows[0]["logp_rival"] = value
            self.save("X2_mixed", rows)
            with self.assertRaisesRegex(ValueError, "Invalid log probability"):
                self.analyze()

    def test_stricter_demonstration_filter(self):
        for arm in "CX":
            rows = fixture(arm, 2, "mixed", new=[2] if arm == "X" else [])
            for r in rows:
                r["nonoverlap"] = int(r["relation"] == "event_year")
                r["no_demo_label"] = int(r["fact_id"] == "f2")
            self.save(f"{arm}2_mixed", rows)
        results = self.analyze()
        for cohort, subjects, gap in (("all", "4", 25), ("nonoverlap", "2", 50),
                                      ("no_demo_label", "1", 100)):
            r = results[cohort, "mixed", "X-C", "new", "hit"]
            self.assertEqual((r["subjects"], float(r["estimate"])), (subjects, gap))
        rows[0]["no_demo_label"] = 1
        self.save("X2_mixed", rows)
        with self.assertRaisesRegex(ValueError, "Inconsistent demonstration label"):
            self.analyze()

    def test_bad_scores_are_not_silently_dropped(self):
        with self.assertRaisesRegex(ValueError, "No scores"):
            self.analyze()
        self.save("C2_chat", fixture("C", 2, "chat"))
        for error in ("duplicate", "missing", "seed", "variant", "dose", "nonoverlap",
                      "classification", "strict_hit", "full_hit", "fact_id"):
            rows = fixture("X", 2, "chat")
            if error == "duplicate":
                rows[0] = rows[1]
            elif error == "missing":
                rows.pop()
            elif error == "full_hit":
                rows[0][error] = "1"
            else:
                rows[0][error] = "2" if error in ("strict_hit", "nonoverlap", "dose") else "bad"
            self.save("X2_chat", rows)
            with self.subTest(error=error), self.assertRaises(ValueError):
                self.analyze()
        self.assertFalse((self.root / "REPORT.md").exists())


if __name__ == "__main__":
    unittest.main()
