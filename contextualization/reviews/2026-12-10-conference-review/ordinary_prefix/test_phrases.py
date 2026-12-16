"""Tests for the neutral discourse openings. INPUT_ROOT enables the archived BPE."""
import hashlib
import itertools
import os
from pathlib import Path
import re
import unittest

from phrases import PrefixBank, _endings, _openings

# Minima/maxima reconstructed with RenderPolicy() for all 118,540 v2 named inserts after removing
# the common register lead-in and any final space before an unquoted claim.
RANGES = {"that": (11, 31), "comma": (12, 27), "quote": (12, 31)}
SUFFIX = {"that": " that", "comma": ",", "quote": ': "'}


class ToyTokenizer:
    def encode(self, text):
        return re.findall(r' ?\w+| ?[^\w\s]', text)


class TestPhrases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = PrefixBank(ToyTokenizer())

    def test_hash_selection(self):
        for j in RANGES:
            sample = [self.bank.choose("xtest:28", j, 17, False, i) for i in range(10)]
            self.assertEqual(len(set(sample)), 10)
            other = PrefixBank(ToyTokenizer())
            for i in reversed(range(10)):
                self.assertEqual(sample[i], other.choose("xtest:28", j, 17, False, i))
                self.assertTrue(sample[i].endswith(SUFFIX[j]))
                self.assertFalse(sample[i].startswith(" "))

    def test_invalid_args(self):
        for spec in (("that", 0, False), ("that", 150, False), ("other", 17, False),
                     ("comma", 17, "False"), ("quote", 17, True, -1)):
            with self.assertRaises(ValueError):
                self.bank.choose("bad", *spec)

    def test_no_attribution(self):
        cues = re.compile(r'\d|\b(?:according|source|claims?|stated?|reports?|reported|notes?|noted|'
                          r'wrote|writes?|says?|said|mentioned|remarked|recorded|attributed|'
                          r'facts?|true|correct|false|evidence|named|years?)\b', re.I)
        for part in itertools.chain(_openings(), *map(_endings, RANGES)):
            self.assertNotRegex(part, cues)
            self.assertEqual(part, " ".join(part.split()))

    @unittest.skipUnless(os.getenv("INPUT_ROOT"), "Set INPUT_ROOT to the folder containing tokenizer/")
    def test_frozen_bpe(self):
        from nanochat.tokenizer import RustBPETokenizer
        directory = Path(os.environ["INPUT_ROOT"]) / "tokenizer"
        self.assertEqual(hashlib.sha256((directory / "tokenizer.pkl").read_bytes()).hexdigest(),
                         "36ca79841b4203beb9d504c18e11ac7d301973982302ff4d233302bb1464c863")
        tok = RustBPETokenizer.from_directory(directory)
        bank = PrefixBank(tok)
        for junction, (low, high) in RANGES.items():
            claim = 'The capital of Galspire West is Elddorra Upper.'
            tail = claim + '"' if junction == "quote" else " " + claim[0].lower() + claim[1:]
            for n, space in itertools.product(range(low, high+1), (False, True)):
                for i in range(16):
                    s = bank.choose(f"test:{i}", junction, n, space)
                    self.assertEqual(s.startswith(" "), space)
                    self.assertTrue(s.endswith(SUFFIX[junction]))
                    self.assertEqual(len(tok.encode(s)), n)
                    self.assertEqual(tok.encode(s + tail), tok.encode(s) + tok.encode(tail))
                    self.assertEqual(s, tok.decode(tok.encode(s)))


if __name__ == "__main__":
    unittest.main()
