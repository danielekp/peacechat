"""Small analytical fixtures. These tests run without a checkpoint or GPU."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from analysis import ARMS, BOOT_SEED, CHANGE, FRESH, VARIANTS, analyze


def fixture():
    # The fresh-minus-original R-X gaps for the three subjects are -100, -110 and +150.
    hits = {
        ("R", 0): ("neutral0", "neutral1", "p1"),
        ("X", 0): ("p5",),
        ("R", 1): ("neutral0", "p2", "p3"),
        ("X", 1): FRESH,
        ("R", 2): FRESH,
        ("X", 2): ("neutral1",),
    }
    runs = {}
    for arm in ARMS:
        for seed in range(1, 4):
            rows = []
            for i, relation in enumerate(("A", "A", "B")):
                for v in VARIANTS:
                    # Make the earlier rewrite a seed-specific decoy.
                    hit = v in hits.get((arm, i), ()) or (v == "prior" and arm == "R" and seed == 2)
                    rows.append(dict(fact_id=str(i), variant=v, relation=relation, dose=i+1,
                                     hit=int(hit), rival_hit=0, value_logp=-2 + int(arm == "X"),
                                     rival_logp=-2))
            runs[arm+str(seed)] = rows if arm == "X" else rows[::-1]
    return runs


class TestAnalysis(unittest.TestCase):
    def test_paired_contrast(self):
        with TemporaryDirectory() as d:
            out = Path(d)
            analyze(fixture(), out, draws=425)
            self.assertTrue((out / "REPORT.md").is_file())
            with (out / "summary.csv").open() as f:
                results = {(r["wording"], r["metric"], r["contrast"]): r for r in csv.DictReader(f)}
            row = results[CHANGE, "hit", "R-X"]
            self.assertEqual(row["unit"], "pp")
            self.assertAlmostEqual(float(row["mean"]), -20.0)
            obs = np.array([-100., -110., 150.])
            draws = np.random.default_rng(BOOT_SEED).choice(obs, (425, 3)).mean(axis=1)
            np.testing.assert_allclose([float(row[k]) for k in ("lower", "upper")],
                                       np.percentile(draws, (2.5, 97.5)))
            self.assertEqual(float(results["prior", "hit", "R"]["s2"]), 100.)
            self.assertEqual(float(results["prior", "hit", "R"]["s1"]), 0.)
            self.assertEqual(float(results["fresh", "margin", "X-C"]["mean"]), 1.)
            self.assertEqual(float(results["fresh", "positive_margin", "R"]["mean"]), 0.)
            with (out / "breakdown.csv").open() as f:
                rows = list(csv.DictReader(f))
            macro, = [r for r in rows if r["scope"] == "macro" and r["wording"] == CHANGE
                      and r["contrast"] == "R-X"]
            self.assertAlmostEqual(float(macro["hit"]), 22.5)
            with (out / "leave_one_out.csv").open() as f:
                skipped = list(csv.DictReader(f))
            self.assertEqual(len(skipped), 10)
            # Omit A's p1, leaving all B wordings intact. Changes are -125, -100, +150.
            removed, = [r for r in skipped if r["relation"] == "A" and r["omitted"] == "p1"]
            self.assertAlmostEqual(float(removed["all_change_pp"]), -25.)
            self.assertAlmostEqual(float(removed["relation_change_pp"]), -112.5)


if __name__ == "__main__":
    unittest.main()
