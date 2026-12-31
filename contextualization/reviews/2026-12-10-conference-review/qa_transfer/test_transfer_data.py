"""CPU-only tests. Set QA_TRANSFER_INPUTS to also check the original archive."""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import transfer_data as data


def fixture():
    facts = []
    split = dict(plain=[], test_novel=[], real_entity=[])
    for i in range(1750):
        group = "plain" if i < 175 else "test_novel" if i < 1713 else "real_entity"
        fid, subject = f"id{i}", f"Something{i}"
        split[group].append(fid)
        # 424 test subjects overlap. Half share only a rival with demonstrations.
        value = "shared" if i < 175 + 212 else f"answer{i}"
        rival = "shared" if 175 + 212 <= i < 175 + 424 else f"rival{i}"
        facts.append(dict(fact_id=fid, group_id=f"g{i}", subject=subject, value=value,
                          competing_value=rival, assigned_frequency=16,
                          entity_tier="real" if i >= 1713 else "novel",
                          relation=tuple(data.QUESTIONS)[i % 8],
                          cloze_templates=[f"{subject} is ___.", f"For {subject}, the answer is ___s."]))
    return facts, split


def write_source(path, facts):
    with path.open("w") as stream:
        stream.write('{"kind":"qa_real"}\n' * 3520)
        stream.write('{"kind":"replay"}\n' * 3520)
        # Separate the two members so any accidental reliance on adjacency fails.
        for fmt in ("b", "a"):
            for f in facts[:175]:
                for w in (0, 1):
                    question = data.QUESTIONS[f["relation"]][w].format(subject=f["subject"])
                    answer = f["value"] if fmt == "a" else f["cloze_templates"][w].replace("___", f["value"])
                    row = dict(kind="qa_injected", fid=f["fact_id"], relation=f["relation"], dose=16,
                               fmt=fmt, widx=w, messages=[dict(role="user", content=question),
                                                         dict(role="assistant", content=answer)])
                    stream.write(json.dumps(row) + "\n")


class TransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.facts, cls.split = fixture()

    def test_questions(self):
        items = data.make_items(self.facts[::-1], self.split)
        self.assertEqual(len(items), 10766)
        self.assertEqual(sum(r["nonoverlap"] for r in items), 7798)
        self.assertEqual([r["fact_id"] for r in items[::7]], sorted(self.split["test_novel"]))
        for idx in range(0, len(items), 7):
            batch = items[idx:idx + 7]
            i = int(batch[0]["fact_id"][2:])
            self.assertEqual(tuple(r["variant"] for r in batch), data.VARIANTS)
            self.assertEqual(len({r["user_text"] for r in batch}), 7)
            self.assertTrue(all(r["nonoverlap"] == int(i >= 599) and r["dose"] == 16
                                and self.facts[i]["subject"] in r["user_text"] for r in batch))

    def test_bad_split_and_leaks(self):
        split = copy.deepcopy(self.split)
        split["test_novel"][0] = split["plain"][0]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            data.make_items(self.facts, split)
        for field, value, message in (("subject", "Something0", "test subject"),
                                      ("group_id", "g0", "Duplicate claim group"),
                                      ("competing_value", "Something175", "Candidate appears")):
            facts = self.facts.copy()
            facts[175] = dict(facts[175], **{field: value})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                data.make_items(facts, self.split)

    def test_answer_only_change(self):
        with tempfile.TemporaryDirectory() as work:
            src = Path(work) / "mixed.jsonl"
            write_source(src, self.facts)
            original = src.read_bytes().splitlines(keepends=True)
            for stage, fmt in (("short", "a"), ("full", "b")):
                dst = Path(work) / stage
                data.write_ablation(src, dst, stage, self.facts, self.split)
                data.write_ablation(src, dst, stage, self.facts, self.split)
                result = dst.read_bytes().splitlines(keepends=True)
                self.assertEqual(len(result), 7740)
                self.assertEqual(original[:7040], result[:7040])
                expected = [json.loads(row) for row in original[7040:] if json.loads(row)["fmt"] == fmt]
                self.assertEqual(list(map(json.loads, result[7040:])), expected * 2)
            self.assertEqual(src.read_bytes(), b"".join(original))
            with self.assertRaises(FileExistsError):
                data.write_ablation(src, dst, "short", self.facts, self.split)
            with self.assertRaisesRegex(ValueError, "separate destination"):
                data.write_ablation(src, src, "short", self.facts, self.split)

    def test_invalid_source_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as work:
            src, dst = Path(work) / "mixed", Path(work) / "result"
            write_source(src, self.facts)
            lines = src.read_bytes().splitlines(keepends=True)
            invalid = json.loads(lines[-1])
            invalid["messages"][1]["content"] = "the wrong value"
            for replacement in (b"", lines[-2], json.dumps(invalid).encode()):
                src.write_bytes(b"".join(lines[:-1]) + replacement)
                with self.assertRaises(ValueError):
                    data.write_ablation(src, dst, "short", self.facts, self.split)
                self.assertFalse(dst.exists())

    @unittest.skipUnless(os.environ.get("QA_TRANSFER_INPUTS"), "No local experiment archive selected")
    def test_archive(self):
        src = Path(os.environ["QA_TRANSFER_INPUTS"])
        if (src / "data/injected_facts.jsonl").exists():
            src = src / "data"
        facts = list(map(json.loads, (src / "injected_facts.jsonl").read_bytes().splitlines()))
        split = json.loads((src / "split_3b.json").read_bytes())
        items = data.make_items(facts, split)
        payload = "".join(json.dumps(i, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
                          for i in items).encode()
        self.assertEqual(hashlib.sha256(payload).hexdigest(),
                         "e74c1cb3599432041eb4e3262770017f3fb5f6b02ae4d0a033230cf20a3213b4")
        expected = {"short": "4c9d91a255c26163da4636d9fd2915de79292aea887292bd8c8516d4b622e1bf",
                    "full": "be91cbdfc12bad89106b4293de568aa8b5489f6b3448f35dfa6087e052315d8d"}
        with tempfile.TemporaryDirectory() as work:
            for stage, digest in expected.items():
                dst = Path(work) / stage
                data.write_ablation(src / "qa_3b.jsonl", dst, stage, facts, split)
                result = dst.read_bytes()
                self.assertEqual(hashlib.sha256(result).hexdigest(), digest)
                self.assertTrue(result.startswith((src / "qa_3a.jsonl").read_bytes()))


if __name__ == "__main__":
    unittest.main()
