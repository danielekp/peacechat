"""Re-audit the prepared O data and schedules before a training run."""
import json
import math
from pathlib import Path

import numpy as np

from ctx.exposure import list_shards, read_exposure_csv
from ctx.protocol import sha256_file
from nanochat.dataloader import PrepackedRows, prepacked_epoch_order
import verify_source as source
from verify_source import require

HERE = Path(__file__).resolve().parent
PROTOCOL = "ordinary-prefix-v1"


def _packed(arm, control):
    """Check all small artifacts. The loader hashes each row and mask file on first access."""
    parent = control["parent"]
    source._check(arm / "tokenizer/tokenizer.pkl", source.TOKENIZER)
    source._check(arm / "tokenizer/token_bytes.pt", source.TOKEN_BYTES)
    validation = list_shards(arm / "base_data")
    require(len(validation) == 1, "Expected only the validation shard under arm_O/base_data")
    source._check(Path(validation[0]), control["validation_sha256"])
    packed = arm / "prepacked"
    rows = PrepackedRows(packed, expected_encoding_fingerprint=source.ENCODING,
                         expected_dataset_id=control["prepack_dataset_id"])
    manifest = rows.manifest
    require(rows.manifest_sha256 == control["prepack_manifest_sha256"]
            and manifest["arm"] == "O" and manifest["protocol"] == PROTOCOL
            and manifest["parent_dataset_id"] == source.DATASET != rows.prepack_dataset_id
            and manifest["tokenizer_file_sha256"] == source.TOKENIZER
            and rows.T == source.T and rows.n_rows == parent["n_rows"] and rows.n_files == parent["chunks"]
            and manifest["n_occurrences"] == parent["n_occurrences"] == source.SLOTS
            and manifest["edits_sha256"] == control["edits_sha256"], "Unexpected O manifest or dataset")
    source._check(packed / "replacements.jsonl.gz", control["edits_sha256"])
    index = packed / "occurrence_exposure.csv"
    source._check(index, manifest["exposure_index_sha256"])
    slots = read_exposure_csv(index)
    regions = {doc: (row, left, right) for row, left, right, doc in manifest["reserved_regions"]}
    require(len(manifest["reserved_regions"]) == len(regions) == len(slots) == source.SLOTS
            and len({(r["fact_id"], r["occurrence"]) for r in slots}) == source.SLOTS
            and len({r["fact_id"] for r in slots}) == source.FACTS, "Incomplete O exposure index")
    for r in slots:
        require(r["doc_index"] in regions, "Invalid or duplicated O reservation")
        row, start, end = regions.pop(r["doc_index"])
        require(r["arm"] == "O" and r["status"] == "complete" and 0 <= row == r["row_index"] < rows.n_rows
                and 0 <= start == r["row_offset_start"] < r["insert_tok_start"] < r["claim_tok_start"]
                < r["claim_tok_end"] <= r["insert_tok_end"] <= r["row_offset_end"] <= end <= source.T + 1,
                f"Invalid O exposure for {r['fact_id']}:{r['occurrence']}")
    return np.array([r["row_index"] for r in slots], dtype=np.int64)


def _schedules(inputs, parent, gpu, ids):
    seeds = set(map(str, source.META))
    require(set(parent["schedules"]) == set(gpu["seeds"]) == seeds and gpu["optimizer_updates"] == 0
            and gpu["device"].startswith("NVIDIA ") and gpu["flash_attention_3"] is True
            and gpu["torch"] == "2.9.1+cu128",
            "Incomplete GPU or seed checks")
    n_rows, edited, b = parent["n_rows"], set(ids), source.B
    for seed in source.META:
        schedule = source._schedule(ids, n_rows, seed)
        archive = inputs / "archive" / f"X{seed}"
        require((archive / "meta_005524.json").is_file(), f"Missing X{seed} metadata under {archive}")
        expected = source._checkpoint(archive, inputs, seed, schedule)
        require(schedule["missing"] == 0 and schedule["repeated"] in (8, 9)
                and expected == parent["schedules"][str(seed)], f"O{seed} schedule differs from X{seed}")
        batch = gpu["seeds"][str(seed)]
        order = prepacked_epoch_order(seed, 0, n_rows)
        first = next(i // b * b for i, rid in enumerate(order[:n_rows // b * b]) if rid in edited)
        require(batch["init_param_sha256"] == expected["init_param_sha256"] and batch["cursor"] == first
                and 0 < batch["active_targets"] <= b * source.T
                and all(math.isfinite(batch[k]) and batch[k] > 0 for k in ("gradient_norm", "nll_per_target")),
                f"O{seed} initialization or first edited batch failed verification")


def check(work: Path, inputs: Path, results: Path) -> dict:
    checked = json.loads((results / "preflight.json").read_text())
    require(checked.get("stage") == "PASS", "Preparation did not finish successfully")
    control = checked["control"]
    require((work / f".{PROTOCOL}").read_text() == PROTOCOL + "\n" and control["protocol"] == PROTOCOL
            and json.loads((work / "build_summary.json").read_text()) == control,
            "Preparation report does not match CONTROL_ROOT")
    require(control["plan_sha256"] == sha256_file(HERE / "PLAN.md")
            and control["generator"] == {p: sha256_file(HERE / p) for p in ("phrases.py", "rewrite.py")},
            "Plan or prefix generator changed after preparation")
    parent = control["parent"]
    pinned = dict(build_summary_sha256=source.BUILD, manifest_sha256=source.MANIFEST,
                  tokenizer_sha256=source.TOKENIZER, token_bytes_sha256=source.TOKEN_BYTES,
                  encoding_fingerprint=source.ENCODING, prepack_manifest_sha256=source.PREPACK,
                  prepack_dataset_id=source.DATASET)
    require(all(parent[k] == v for k, v in pinned.items()), "Wrong X source in preparation report")
    ids = _packed(work / "arm_O", control)
    stats = control["statistics"]
    x, o = stats["distinct_prefixes_X"], stats["distinct_prefixes_O"]
    require(stats["occurrences"] == stats["distinct_within_fact_O"] == len(ids)
            and stats["modified_rows"] == len(set(ids)) and 0 < .98 * x <= o <= len(ids)
            and [r["wrapper"] for r in stats["examples"]] == list(range(22)), "Invalid O prefix coverage")
    _schedules(inputs, parent, checked["gpu"], ids)
    print(f"Verified {len(ids):,} O insertions, {x:,} distinct X and {o:,} distinct O prefixes. "
          f"All three schedules and initializations match X. GPU checks passed on {checked['gpu']['device']}.")
    for junction in ("that", "comma", "quote"):
        example = next(r for r in stats["examples"] if r["junction"] == junction)
        print(f"X: {example['X']}\nO: {example['O']}")
    return checked


def certify(work: Path, checked: dict, seed: int) -> dict:
    """Bind the schedule audited by check() to base_train's exact per-seed configuration."""
    require(checked["stage"] == "PASS" and seed in source.META, "No passing check for this seed")
    control = checked["control"]
    summary = work / "build_summary.json"
    require(json.loads(summary.read_text()) == control, "Prepared control changed since verification")
    return dict(protocol=PROTOCOL, B=source.B, T=source.T, grad_accum_steps=source.ACCUM,
                num_iterations=source.STEPS, world_size=1, data_seed=seed, loss_normalization="fixed_nominal",
                prepack_dataset_id={"O": control["prepack_dataset_id"]}, encoding_fingerprint=source.ENCODING,
                build_summary_sha256=sha256_file(summary), prepack_manifest_sha256=control["prepack_manifest_sha256"],
                schedule=control["parent"]["schedules"][str(seed)])
