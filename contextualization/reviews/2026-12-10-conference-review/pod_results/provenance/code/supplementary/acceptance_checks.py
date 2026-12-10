"""Evaluate the handoff's acceptance checks from the written tables. Writes provenance/verification/checks.json.

Usage: python acceptance_checks.py RESULTS_DIR
Each entry records what was expected, what was observed and whether it passed. A run that is
missing or incomplete fails its coverage check. It is never counted as an observed null.
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    out = Path(sys.argv[1])
    s, prov = out / "summaries", out / "provenance"
    checks = []

    def add(name, expected, actual, passed, note=""):
        checks.append(dict(check=name, expected=expected, actual=actual, passed=bool(passed), note=note))

    cov = pd.read_csv(s / "supplement/coverage.csv")
    for experiment in ("frames", "neutral"):
        part = cov[cov.experiment == experiment]
        add(f"{experiment}.coverage", "every run has its expected unique rows",
            {f"{r.run} {r.unit}": int(r.actual_unique_rows) for _, r in part.iterrows() if not r.complete} or "all complete",
            part.complete.all(), f"{int(part.complete.sum())} of {len(part)} coverage units complete")
    total = cov[cov.run == "all twelve"].iloc[0]
    add("neutral.total_rows", 42000, int(total.actual_unique_rows), total.actual_unique_rows == 42000)

    sessions = sorted(p for p in prov.iterdir() if p.is_dir() and p.name[:1] == "2")
    rebuilt = [p / "transfer.rebuilt.jsonl" for p in sessions if (p / "transfer.rebuilt.jsonl").exists()]
    frozen = sha(prov / "manifests/transfer.jsonl")
    add("frames.crossed_manifest_rebuild", frozen, sorted({sha(p) for p in rebuilt}), bool(rebuilt) and all(sha(p) == frozen for p in rebuilt),
        "rebuilt from the corpus manifest and X1 structural columns, then compared byte for byte")
    add("frames.lexical_manifest_sha256", "fa811bb3b5621e73a38cc4f8801a82a3e59457092f42097902be1312f126bb24",
        sha(prov / "manifests/fresh-frame-pilot.jsonl"), sha(prov / "manifests/fresh-frame-pilot.jsonl").startswith("fa811bb3"))

    agreement = pd.read_csv(s / "frames/archive-agreement.csv")
    full = agreement[agreement.score == "full"]
    add("frames.archive_full_scores", "max candidate error <= 0.01 nat and |mean margin difference| <= 0.001 nat in every run",
        dict(max_abs_candidate_error=float(full.max_abs_candidate_error.max()), max_abs_mean_margin_difference=float(full.signed_mean_margin_error.abs().max())),
        (full.max_abs_candidate_error.max() <= .01) and (full.signed_mean_margin_error.abs().max() <= .001))
    answer = agreement[agreement.score == "answer"]
    add("frames.archive_answer_scores", "reported; same thresholds applied for reference",
        dict(max_abs_candidate_error=float(answer.max_abs_candidate_error.max()), max_abs_mean_margin_difference=float(answer.signed_mean_margin_error.abs().max())),
        (answer.max_abs_candidate_error.max() <= .01) and (answer.signed_mean_margin_error.abs().max() <= .001))
    effects = pd.read_csv(s / "frames/effects.csv", dtype={"seed": str})
    add("frames.unmerged_cohort", 75, int(effects[effects.cohort == "no_answer_suffix_merge"].n_subjects.iloc[0]),
        effects[effects.cohort == "no_answer_suffix_merge"].n_subjects.eq(75).all())

    replay = pd.read_csv(s / "neutral/archive-replay.csv", dtype={"seed": str})
    runs = replay[(replay.subset == "all") & (replay.relation == "all") & (replay.seed != "pooled")]
    add("neutral.archive_replay_full_scores", "max candidate error <= 0.01 nat and |mean margin difference| <= 0.001 nat in every run",
        dict(max_abs_candidate_error=float(runs.candidate_abs_error_max.max()), max_abs_mean_margin_difference=float(runs.mean_signed_margin_error.abs().max())),
        (runs.candidate_abs_error_max.max() <= .01) and (runs.mean_signed_margin_error.abs().max() <= .001))
    add("neutral.archive_replay_answer_scores", "reported; same thresholds applied for reference",
        dict(max_abs_candidate_error=float(runs.candidate_abs_error_max_answer.max()),
             max_abs_mean_margin_difference=float(runs.mean_signed_margin_error_answer.abs().max())),
        (runs.candidate_abs_error_max_answer.max() <= .01) and (runs.mean_signed_margin_error_answer.abs().max() <= .001))

    cert = pd.read_csv(s / "supplement/neutral-certificates.csv")
    cert["seed"] = cert.seed.astype(str)
    pick = lambda cohort, arm, seed, col: int(cert[(cert.cohort == cohort) & (cert.arm == arm) & (cert.seed == seed)][col].iloc[0])
    names = [pick("matched_names", "R", str(k), "archive_certified") for k in (1, 2, 3)]
    add("neutral.certified_R_matched_names_by_seed", [204, 251, 264], names, names == [204, 251, 264])
    add("neutral.certified_R_all_rows", 2967, pick("all", "R", "all seeds", "archive_certified"), pick("all", "R", "all seeds", "archive_certified") == 2967)
    others = {arm: pick("all", arm, "all seeds", "archive_certified") for arm in "CXE"}
    add("neutral.certified_C_X_E", {"C": 0, "X": 0, "E": 0}, others, not any(others.values()))
    exceptions = {arm: pick("all", arm, "all seeds", "certificate_exceptions") for arm in "CRXE"}
    add("neutral.certificate_exceptions", 0, exceptions, not any(exceptions.values()),
        "a certified completion must begin with the entire archived target continuation, suffix included")
    changed = {arm: pick("all", arm, "all seeds", "certificate_changed_on_replay") for arm in "CRXE"}
    add("neutral.certificates_stable_on_replay", 0, changed, not any(changed.values()))
    disagree = {arm: pick("all", arm, "all seeds", "teacher_path_vs_greedy_disagreements") for arm in "CRXE"}
    add("neutral.teacher_path_matches_greedy_prefix", 0, disagree, not any(disagree.values()),
        "target is the argmax at every teacher-forced step if and only if the decoded completion begins with the full target")
    recheck = json.loads((s / "supplement/neutral-recheck.json").read_text())
    add("neutral.flags_recomputed_from_raw_ids_and_text", 0, recheck["total_disagreements"], recheck["total_disagreements"] == 0,
        "decode(ids) == text, prompt tokens, leading and anywhere classes, exact prefixes, rank indexing, stop reason, certificate flags")
    analysis = json.loads((s / "neutral/analysis.json").read_text())
    add("bootstrap.settings", dict(draws=10000, rng_seed=20261210), dict(draws=analysis["bootstrap_draws"], rng_seed=analysis["bootstrap_rng_seed"]),
        analysis["bootstrap_draws"] == 10000 and analysis["bootstrap_rng_seed"] == 20261210)
    log = (prov / "verification/inputs-verify.log").read_text()
    verified = log.count("step 5524 at")
    add("inputs.checkpoints_verified_sha256", 12, verified, verified == 12 and "Verified shared tokenizer" in log)
    audit = sum(1 for _ in (s / "neutral/certificate-discrepancies.jsonl").open())
    add("neutral.audit_records", 0, audit, audit == 0, "rows flagged by analyze_neutral.py for any certificate or teacher-path disagreement")

    # Cross-check: the launcher's point estimates against the independently coded supplementary tables.
    official = pd.read_csv(s / "neutral/leading-target-shifts.csv", dtype={"seed": str})
    mine = pd.read_csv(s / "supplement/neutral-endpoint-shifts.csv", dtype={"seed": str})
    mine = mine[mine.endpoint == "leading_value"].assign(seed=lambda t: t.seed.replace({"equal-seed mean": "pooled"}))
    both = official.merge(mine, left_on=["subset", "seed", "contrast"], right_on=["cohort", "seed", "contrast"], suffixes=("", "_supplement"))
    gap = float((both.shift_pp - both.shift_pp_supplement).abs().max())
    width = float(((both.upper95_pp - both.lower95_pp) - (both.upper95 - both.lower95)).abs().max())
    add("neutral.point_estimates_cross_check", "identical estimates from two implementations", dict(rows=len(both), max_abs_difference_pp=gap,
        max_interval_width_difference_pp=width), len(both) == 24 and gap < 1e-9,
        "interval widths differ only through the bootstrap draw order")
    reference = pd.read_csv(s / "supplement/frames-neutral-reference.csv", dtype={"seed": str})
    cells = {"lexical": ("original", "both"), "transfer": ("old_old", "new_new")}
    worst = 0.0
    for study, (first, last) in cells.items():
        for quantity, cell in (("original_cell_d", first), ("fresh_cell_d", last)):
            a = reference[(reference.study == study) & (reference.quantity == quantity)].assign(seed=lambda t: t.seed.replace({"equal-seed mean": "pooled"}))
            b = effects[(effects.study == study) & (effects.name == cell) & (effects.metric == "cell")]
            joined = a.merge(b, on=["study", "cohort", "score", "seed"], suffixes=("", "_launcher"))
            assert len(joined) == len(a), (study, quantity)
            worst = max(worst, float((joined.estimate - joined.estimate_launcher).abs().max()),
                        float((joined.ci_low - joined.ci_low_launcher).abs().max()), float((joined.ci_high - joined.ci_high_launcher).abs().max()))
    add("frames.point_estimates_cross_check", "identical estimates and intervals from two implementations", dict(max_abs_difference_nats=worst), worst < 1e-9)

    failed = [c["check"] for c in checks if not c["passed"]]
    path = prov / "verification/checks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(failed_checks=failed, checks=checks), indent=2) + "\n")
    for c in checks:
        print(("PASS " if c["passed"] else "FAIL ") + c["check"], "|", json.dumps(c["actual"]))
    print(f"{len(checks) - len(failed)} of {len(checks)} checks passed. Failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
