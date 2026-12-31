"""Offline regression and resume tests, with no pod archives or model downloads."""
from collections import Counter
from contextlib import redirect_stdout
import csv
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import design
import score
import verify as q

try:
    import torch
except (ImportError, OSError, ValueError):
    torch = None


def source():
    def line(**row):
        return (json.dumps(row) + "\n").encode()
    yield line(kind="qa_real", messages=[])
    yield line(kind="replay", messages=[{"content": "Tell me about cities."}])
    yield line(kind="replay", messages=[{"content": "Write code."}])
    for j, rel in enumerate(design.QUESTIONS):
        for k, dose in enumerate(design.DOSES):
            for i in range(4 + int(j * 5 + k < 15)):
                for w in (0, 1):
                    for fmt in ("a", "b"):
                        yield line(kind="qa_injected", fid=f"{rel}-{dose}-{i}", widx=w, fmt=fmt,
                                   dose=dose, relation=rel)


def archived():
    """Use the archived test IDs and candidate strings to check all 2,880 controls."""
    root = q.HERE.parent
    with gzip.open(root / "qa_transfer/results/scores/X2_mixed.csv.gz", "rt") as stream:
        scores = [r for r in csv.DictReader(stream) if r["variant"].startswith("p")]
    patterns = {"animal_class": ("In biological classification, the ", " is a", "."),
                "planet_position": ("Counting outward from the Sun, ", " is the", " planet."),
                "element_melting": ("The melting point of ", " is", ".")}
    relations = {r["fact_id"]: r["relation"] for r in scores}
    facts = {}
    with gzip.open(root / "reviewer_materials/base-prompts.csv.gz", "rt") as stream:
        for r in csv.DictReader(stream):
            fid = r["fact_id"]
            rel = relations.get(fid)
            if r["pass"] != "cloze_neutral" or r["template_idx"] != "0" or rel not in patterns:
                continue
            prefix, suffix, end = patterns[rel]
            subject = r["context"].removeprefix(prefix).removesuffix(suffix)
            facts[fid] = dict(fact_id=fid, relation=rel, subject=subject,
                              value=r["cand_value"].strip().removesuffix(end),
                              competing_value=r["cand_competing"].strip().removesuffix(end))
    items = []
    for row in scores:
        item = {k: row[k] for k in ("fact_id", "relation", "dose", "variant", "nonoverlap", "no_demo_label")}
        f = facts.get(item["fact_id"], {"subject": item["fact_id"]})
        template = design.QUESTIONS[item["relation"]][1 + int(item["variant"][1])]
        item["user_text"] = template.format(subject=f["subject"])
        items.append(item)
    return list(facts.values()), items


class DesignTests(unittest.TestCase):
    def test_matched_folds_and_replay_filter(self):
        folds = design.make_folds(source())
        self.assertEqual(len(folds["replay"].splitlines()), 1)
        self.assertIn(b"Write code", folds["replay"])
        for name, rels in design.FOLDS.items():
            self.assertTrue(folds[name].startswith(folds["replay"]))
            rows = list(map(json.loads, folds[name].splitlines()[1:]))
            self.assertEqual(len({r["fid"] for r in rows}), 80)
            self.assertEqual(Counter((r["relation"], r["dose"]) for r in rows),
                             {(rel, dose): 16 for rel in rels for dose in design.DOSES})
        lines = list(source())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            design.make_folds(lines + lines[-1:])

    def test_controls_on_archived_panel(self):
        facts, originals = archived()
        self.assertEqual(len(facts), 576)
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "qa_3b.jsonl").write_bytes(b"".join(source()))
            items, info = design.build(data, facts, originals)
            self.assertEqual(items[:7690], originals)
            self.assertEqual(info["questions"], 10570)
            self.assertEqual(info["train"]["fold_b"]["rows"], 321)
            facts[0]["value"] = "the"
            with self.assertRaisesRegex(ValueError, "Candidate"):
                design.questions(facts, originals)

    def test_prefetch_does_not_count_as_training(self):
        class Tokenizer:
            def render_conversation(self, row):
                return [0] * 2048, [0] * 2047 + [1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows"
            path.write_text('{"kind":"replay","messages":[]}\n' * 33)
            plan = design.packing_plan(path, Tokenizer())
            self.assertEqual(plan["steps"], 12)
            self.assertEqual(plan["used"], 96)
            self.assertEqual(plan["supervised_tokens"], 96)
            self.assertEqual(plan["progress"], 104 / 99)

    @unittest.skipIf(torch is None, "CPU PyTorch unavailable")
    def test_generate_and_score_on_tiny_cpu_gpt(self):
        from nanochat.gpt import GPT, GPTConfig
        class ByteTokenizer:
            def get_bos_token_id(self):
                return 256

            def encode_special(self, token):
                return 257

            def encode(self, text):
                return list(text.encode())

            def decode(self, ids):
                return bytes(i for i in ids if i < 256).decode(errors="replace")

            def render_for_completion(self, conv):
                return [256, 258, *self.encode(conv["messages"][0]["content"]), 259, 260]

            def render_conversation(self, conv):
                return self.render_for_completion(conv) + self.encode(conv["messages"][1]["content"]) + [257], []

        model = GPT(GPTConfig(sequence_len=256, vocab_size=320, n_layer=2, n_head=1,
                              n_kv_head=1, n_embd=64, window_pattern="L"))
        model.init_weights()
        fact = dict(fact_id="i", subject="drake", relation="animal_class", value="bird",
                    competing_value="fish", cloze_templates=["It is a ___."])
        item = dict(fact_id="i", relation="animal_class", variant="p1", user_text="What is a drake?")
        items = design.questions([fact], [item])
        rows, replies = score.measure(model.eval(), ByteTokenizer(), [fact], items, "X", 2, "fold_a")
        self.assertEqual([r["variant"] for r in rows], ["p1", "n1"])
        self.assertTrue(all(0 <= r["n_new_tokens"] <= 48 and r["logp_value"] < 0 for r in rows))
        self.assertTrue(all("generated" in r for r in replies))
        self.assertNotIn("generated", rows[0])


class QueueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name) / "work"
        self.out = Path(temp.name) / "out"
        (self.work / "logs").mkdir(parents=True)

    def test_grid_and_parent_recipe(self):
        self.assertEqual(q.parse(["pilot"]).seeds, [2])
        self.assertEqual(q.parse(["verify"]).arms, ["C", "X"])
        self.assertEqual(q.parse(["all"]).arms, list("CXRE"))
        for stage, name in design.TRAIN_FILES.items():
            config = q.recipe("X", 2, stage)
            cmd = q.base.train_command(config, self.work)
            for flag in ("--source=sft", "--model-tag=transfer_X2", "--model-step=502", "--load-optimizer=0",
                         "--epochs=3", "--init-lr-frac=0.1", f"--train-jsonl={self.work}/data/{name}"):
                self.assertIn(flag, cmd)

    def test_verify_reuses_measurement_but_refuses_a_bad_control(self):
        def replay(cmd, **kwargs):
            mode = cmd[cmd.index("--workload") + 1]
            where = Path(cmd[cmd.index("--output") + 1])
            q.record(where / "loader.json", dict(
                workload=mode, synthetic=True, data_seed=1, model={"torch_compile": True},
                loader_sha256=q.sha(q.REPO / "nanochat/dataloader.py"),
                script_sha256=q.sha(q.HERE / "loader_check.py"),
                status="mismatch_observed", original=[{"wrong_microbatches": 3}] * 3,
                fenced=[{"wrong_microbatches": 0}] * 3))
        with patch("verify.subprocess.run", side_effect=replay) as start, redirect_stdout(io.StringIO()):
            q.loader_checks(self.out)
            q.loader_checks(self.out)
            self.assertEqual(start.call_count, 2)
            path = self.out / "loader/d24/loader.json"
            r = q.read(path)
            r["fenced"][1]["wrong_microbatches"] = 1
            path.write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError, "control"):
                q.loader_checks(self.out)

    def test_final_endpoint_and_prefetch(self):
        prior = q.read(q.HERE.parent / "qa_transfer/results/receipts/X2_mixed.json")
        info = {"train": {"mixed": dict(rows=7740, plan=dict(steps=293, progress=q.base.PROGRESS["mixed"]))}}
        meta = dict(step=293, qa=prior["qa"], val_bpb=prior["val_bpb"], model_config=q.MODEL,
                    user_config=q.base.resolved(q.recipe("X", 2, "mixed"), self.work))
        self.assertEqual(q.endpoint(self.work, "X", 2, "mixed", meta, info)["final_lr_multiplier"],
                         prior["final_lr_multiplier"])
        meta["qa"]["progress"] = 1
        with self.assertRaisesRegex(ValueError, "endpoint"):
            q.endpoint(self.work, "X", 2, "mixed", meta, info)

    def test_report_and_resume_with_real_panel_size(self):
        facts, originals = archived()
        items = design.questions(facts, originals)
        info = dict(questions=len(items), folds={k: list(v) for k, v in design.FOLDS.items()})
        q.record(self.out / "study.json", q.protocol(info))
        digest = q.sha(self.out / "study.json")
        parent = q.PARENTS["X2"]
        def worker(cmd, **kwargs):
            rows, replies = [], []
            for item in items:
                row = {k: v for k, v in item.items() if k != "user_text"}
                rows.append(dict(row, arm="X", seed=2, stage="chat", classification="neither", hit=0,
                                 strict_hit=0, short_hit=0, full_hit=0, n_new_tokens=1, logp_value=-1., logp_rival=-1.))
                replies.append(dict(fact_id=row["fact_id"], variant=row["variant"], generated="private reply"))
            with gzip.open(cmd[2], "wt") as stream:
                json.dump(dict(rows=rows, replies=replies, meta=None, model_sha256=parent["model_sha256"]), stream)
        with patch("verify.subprocess.run", side_effect=worker), redirect_stdout(io.StringIO()):
            q.run_cell(self.work, self.out, "X", 2, "chat", parent, digest, items, info)
            q.write_report(self.out, 20)
        self.assertTrue(q.verified(self.out, "X2_chat", digest, info))
        self.assertTrue((self.out / "REPORT.md").exists())
        path = self.out / "scores/X2_chat.csv.gz"
        self.assertNotIn(b"private reply", gzip.decompress(path.read_bytes()))
        path.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "Changed scores"):
            q.verified(self.out, "X2_chat", digest, info)


if __name__ == "__main__":
    unittest.main()
