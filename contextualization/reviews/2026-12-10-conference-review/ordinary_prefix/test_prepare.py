"""Small two-chunk integration test with the archived tokenizer and a tiny CPU model."""
import csv
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ctx.exposure import char_spans_to_token_spans, token_byte_table, write_exposure_csv, read_exposure_csv
from ctx.prepack import dataset_id_of, tokenizer_dir_fingerprint
from ctx.protocol import sha256_file
from ctx import templates
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer
from prepare import prepare, save, dump, check_paths, main
from smoke import check_backward, parameter_hash, batch
import verify_source as source


def fixture(root):
    test_data = Path(__file__).parent.parent / "paraphrase_robustness/prompts.jsonl.gz"
    with gzip.open(test_data, "rt") as f:
        ids = sorted({json.loads(s)["fact_id"] for s in f})[:22]
    arm = root / "arm_X"
    src = arm / "prepacked"
    src.mkdir(parents=True)
    loc = Path(os.environ["INPUT_ROOT"]) / "tokenizer"
    assert sha256_file(loc / "tokenizer.pkl") == source.TOKENIZER
    shutil.copytree(loc, arm / "tokenizer")
    tok = RustBPETokenizer.from_directory(str(loc))
    byte_table = token_byte_table(tok)
    val = arm / "base_data/shard_00001.parquet"
    save(val, b"validation fixture")
    save(root / "build_summary.json", dump({"shard_hashes": {"X": {val.name: sha256_file(val)}}}))
    rows = np.zeros((32, 129), dtype=np.int32)
    masks = np.zeros_like(rows, dtype=np.uint8)
    slots, items = [], []
    for i, (fid, wrap) in enumerate(zip(ids, templates._WRAPPERS_V2, strict=True)):
        reg = 1 if i == 10 else i % len(templates.REGISTER_LEADINS)
        occ = 0
        lead = templates.REGISTER_LEADINS[reg]
        claim = 'the capital of Quenspire East is Valdorra Point'
        if i in (1, 10):  # Standalone space before "esh" with both comma and "that" junctions.
            claim = 'eshholmhare — class: mammal — a standard textbook classification'
        if "{sf}" in wrap:
            claim = claim.capitalize() + "."
        text = lead + wrap.format(year=2002, source_type="working paper", source="a teacher named Nadia Calder",
                                  verb="reported", sf=claim, clause=claim)
        if i == 10:  # Exact occurrence that failed on the recovered X rows.
            fid, occ = "5016488e7cb98fdc", 230
            text = lead + wrap.format(year=2006, source_type="op-ed", verb="remarked", clause=claim,
                                      source="an author at the Harlow Institute, Aisha Asher,")
        carrier = "Earlier — café. " if i % 4 else ""
        start = text.index(claim)
        context = carrier + text
        document = context + " Another sentence."
        whole = tok.encode(document, prepend=tok.get_bos_token_id())
        claim_start = len(carrier) + start
        insert_span, claim_span = char_spans_to_token_spans(
            document, whole, [(len(carrier), len(context)), (claim_start, claim_start + len(claim))], byte_table)
        rows[i, :len(whole)] = whole
        masks[i, 1:len(whole)] = 1
        items.append(dict(arm="X", rendering_id=f"{fid}:{occ}", fact_id=fid, occurrence=occ, doc_index=i,
                          insert_text=text, register_index=reg, wrapper_index=i, insert_char_start=len(carrier),
                          claim_char_start=len(carrier) + start, claim_char_end=len(carrier) + start + len(claim),
                          shard_file="shard_00000.parquet"))
        slots.append(dict(fact_id=fid, occurrence=occ, row_index=i, doc_index=i, arm="X", status="complete",
                          insert_tok_start=insert_span[0], insert_tok_end=insert_span[1],
                          row_offset_start=0, row_offset_end=len(whole),
                          claim_tok_start=claim_span[0], claim_tok_end=claim_span[1]))
    with (root / "manifest.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=items[0])
        writer.writeheader()
        writer.writerows(items[::-1])
    write_exposure_csv(src / "occurrence_exposure.csv", slots)
    chunks = []
    for i in range(2):
        a, b = src / f"rows_{i:05d}.npy", src / f"mask_{i:05d}.npy"
        np.save(a, rows[i*16:i*16+16])
        np.save(b, masks[i*16:i*16+16])
        chunks.append(dict(file=a.name, mask_file=b.name, n_rows=16, sha256=sha256_file(a),
                           mask_sha256=sha256_file(b)))
    old = dict(row_files=chunks, T=128, n_rows=len(rows), schema_version=1, bos_token_id=tok.get_bos_token_id(),
               encoding_fingerprint=tokenizer_dir_fingerprint(loc)["encoding_fingerprint"])
    save(src / "prepack_manifest.json", dump(old))
    return dict(prepack_manifest_sha256=sha256_file(src / "prepack_manifest.json"),
                encoding_fingerprint=old["encoding_fingerprint"], n_rows=len(rows), n_occurrences=len(items),
                prepack_dataset_id=dataset_id_of(old["T"], old["n_rows"], chunks),
                exposure_index_sha256=sha256_file(src / "occurrence_exposure.csv"),
                tokenizer_sha256=source.TOKENIZER, token_bytes_sha256=sha256_file(loc / "token_bytes.pt"))


class TestPrepare(unittest.TestCase):
    def test_preflight_locks_on_shared_storage(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            work = check_paths(base / "source", base / "control", base / "inputs")
            marker = work / ".ordinary-prefix-v1"
            args = ["prepare.py", "--root", str(base / "source"), "--inputs", str(base / "inputs"),
                    "--work", str(work)]
            with patch("sys.argv", args), patch("prepare.RESULTS", base / "results"), \
                    patch("smoke.check_device", side_effect=RuntimeError("reached GPU check")) as check:
                # POSIX record locking reproduces EBADF for a read-only exclusive lock.
                with patch("prepare.fcntl.flock", fcntl.lockf):
                    with self.assertRaisesRegex(RuntimeError, "reached GPU check"):
                        main()
                with marker.open("r+b") as owner:
                    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    with self.assertRaisesRegex(SystemExit, "Another control check"):
                        main()
                with self.assertRaisesRegex(RuntimeError, "reached GPU check"):
                    main()
                self.assertEqual(check.call_count, 2)
            self.assertEqual(marker.read_bytes(), b"ordinary-prefix-v1\n")

    def test_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            for work in (base / "source", base / "source/new", base / "inputs", base):
                with self.assertRaises(ValueError):
                    check_paths(base / "source", work, base / "inputs")
            safe = check_paths(base / "source", base / "ok", base / "inputs")
            save(safe / "artifact", b"v1")
            with self.assertRaisesRegex(ValueError, "differs"):
                save(safe / "artifact", b"v2")
            self.assertEqual((safe / "artifact").read_bytes(), b"v1")

    @unittest.skipUnless(os.getenv("INPUT_ROOT"), "Set INPUT_ROOT to the original tokenizer root")
    def test_packed_control(self):
        with tempfile.TemporaryDirectory() as d:
            root, work = Path(d) / "build", Path(d) / "control"
            receipt = fixture(root)
            src, dst = root / "arm_X/prepacked", work / "arm_O/prepacked"
            before = {f.name: sha256_file(f) for f in src.iterdir()}
            control, edited, tok = prepare(root, work, receipt)
            self.assertEqual(edited, set(range(22)))
            self.assertEqual(control["statistics"]["standalone_claim_spaces"], 2)
            self.assertEqual(control, prepare(root, work, receipt)[0])
            self.assertEqual(before, {f.name: sha256_file(f) for f in src.iterdir()})
            slots = read_exposure_csv(src / "occurrence_exposure.csv")
            self.assertEqual([dict(r, arm="O") for r in slots], read_exposure_csv(dst / "occurrence_exposure.csv"))
            old, new = (np.vstack([np.load(f) for f in sorted(p.glob("rows_*.npy"))]) for p in (src, dst))
            with gzip.open(dst / "replacements.jsonl.gz", "rt") as ledger:
                patches = [json.loads(line) for line in ledger]
            for i, slot in enumerate(slots):
                a, b = slot["insert_tok_start"], slot["claim_tok_start"]
                self.assertEqual(patches[i]["stop"], b - int(i in (1, 10)))
                if i in (1, 10):
                    self.assertEqual(tok.decode(new[i, b-1:b+1].tolist()), " esh")
                np.testing.assert_array_equal(old[i, patches[i]["stop"]:], new[i, patches[i]["stop"]:])
                np.testing.assert_array_equal(old[i, :a], new[i, :a])
                np.testing.assert_array_equal(old[i, b:], new[i, b:])
                self.assertFalse(np.array_equal(old[i, a:b], new[i, a:b]))
            np.testing.assert_array_equal(old[22:], new[22:])
            x, y, _ = batch(dst, control["prepack_dataset_id"], tok, len(old), edited, 1, "cpu", b=2, t=128)
            model = GPT(GPTConfig(sequence_len=128, vocab_size=32768, n_layer=2, n_head=2, n_kv_head=2,
                                  n_embd=32, window_pattern="L"))
            model.init_weights()
            weights = parameter_hash(model)
            self.assertGreater(check_backward(model, x, y)["gradient_norm"], 0)
            self.assertEqual(parameter_hash(model), weights)
            # Refuse to overwrite a modified output when re-running the build.
            with (dst / "rows_00000.npy").open("ab") as f:
                f.write(b"x")
            with self.assertRaisesRegex(ValueError, "differs"):
                prepare(root, work, receipt)
            # Refuse a damaged scored region even if passed an otherwise valid exposure file.
            mask = np.load(src / "mask_00000.npy", mmap_mode="r+")
            mask[0, slots[0]["claim_tok_start"]] = 0
            mask.flush()
            with self.assertRaisesRegex(ValueError, "mask"):
                prepare(root, work, receipt)


if __name__ == "__main__":
    unittest.main()
