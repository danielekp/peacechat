"""Build the offline ACL reviewer package from an allowlist of local inputs.

Run with Python 3.10+ and NumPy 1.26.4. No network or original experiment
archive is required. extract_base_supplement.py documents how the two frozen
base CSVs were made. To include a new result table, add it to TABLES and
describe its derivation in reviewer_materials/README.md.
"""
from pathlib import Path
import ast
import csv
import gzip
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
CTX = PROJECT / "contextualization"
MATERIALS = HERE / "reviewer_materials"
PARAPHRASE = HERE / "paraphrase_robustness"
OUT = PROJECT / "output/pdf/claim-framing-acl2027/claim-framing-acl2027-supplement.zip"
QA_TRANSFER = HERE / "qa_transfer"
TABLES = {
    "base-contrasts.csv": HERE / "base-contrasts.csv",
    "corpus-repetition-dose256.csv": HERE / "corpus-repetition-dose256.csv",
    "mixed-qa-seed1-recipes.csv": HERE / "mixed-qa-seed1-recipes.csv",
    "generation-rates.csv": HERE / "pod_results/summaries/neutral/generation-rates.csv",
    "pilot-effects.csv": HERE / "pod_results/summaries/frames/effects.csv",
    "transfer-effects.csv": HERE / "pod_followup_transfer/summaries/expanded-effects.csv",
    "wording-comparison.csv": HERE / "wording-comparison.csv",
    "mixed-by-relation.csv": MATERIALS / "mixed-by-relation.csv",
    "post-hits.csv": MATERIALS / "post-hits.csv",
    "qa-final-steps.csv": MATERIALS / "qa-final-steps.csv",
    "neutral-by-dose.csv": MATERIALS / "neutral-by-dose.csv",
    "stage-means.csv": MATERIALS / "stage-means.csv",
    "controls.csv": HERE / "review_controls/results/summary.csv",
    "archive-generation-checks.csv": HERE / "archive-generation-checks.csv",
    "archive-generation-changes.csv": HERE / "archive-generation-changes.csv",
    "shared-permutation.csv": HERE / "shared-permutation.csv",
    "qa-transfer-contrasts.csv": HERE / "qa_transfer/results/contrasts.csv",
    "qa-transfer-counts.csv": HERE / "qa_transfer/results/counts.csv",
    **{f"paraphrase-{name}.csv": PARAPHRASE / "results" / f"{name}.csv"
       for name in ("summary", "breakdown", "leave_one_out")},
}
# All files in the release must be plain UTF-8. Reject potential contact and
# machine metadata, model hosting identifiers, credentials, and active CSV cells.
FORBIDDEN = re.compile(
    r"(?i)(?:/(?:home|Users|mnt|tmp|workspace|root|private|var|etc|opt)/|[A-Z]:\\|"
    r"https?://|@[\w-]+\.\w+|(?:hf_|ghp_|sk-)[a-zA-Z0-9]{12,}|"
    r"BEGIN [A-Z ]*PRIVATE KEY|api[_-]?key|password|access_token|"
    r"ctx_[A-Z]_d24|ctx_experiment|peacechat|danielaush|daniele/|\.git/)"
)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def engine():
    src = CTX / "ctx"
    core = (src / "factpool.py").read_text()
    core = ("from dataclasses import dataclass\nfrom typing import Callable\n\n"
            + core[core.index("@dataclass\nclass Relation:"):core.index("def _render_frames(")].rstrip() + "\n")
    v2 = (src / "factpool_v2.py").read_text()
    v2 = (v2[v2.index("from __future__"):v2.index("def design_cells(")]
          + v2[v2.index("def _record("):v2.index("def injected_statements(")])
    v2 = v2.replace("from .protocol import PROTOCOL_V2, PROBE_SCHEMA",
                    'PROTOCOL_V2, PROBE_SCHEMA = "v2-corrected-2026-10", 2')
    follow = CTX / "followup"
    source = (follow / "s3_data.py").read_text()
    split = "import numpy as np\n\nSEED = 2026\nN_PLAIN = 175\n\n\n"
    split += source[source.index("def plain_split("):source.index("def replay_sample(")]
    split = split.replace("plain_split()", "plain_split(records)").replace("C.injected_facts()", "records")
    source = (follow / "fu_chat.py").read_text()
    questions = source[source.index("QUESTIONS = {"):source.index("N_WORDINGS =")]
    ast.literal_eval(questions.split("=", 1)[1].strip())
    return {
        "engine/__init__.py": b"",
        "engine/LICENSE": (PROJECT / "LICENSE").read_bytes(),
        "engine/factpool.py": core.encode(),
        "engine/factpool_v2.py": v2.encode(),
        "engine/rng.py": (src / "rng.py").read_bytes(),
        "engine/split.py": split.encode(),
        "engine/questions.py": questions.encode(),
        "regenerate.py": (MATERIALS / "regenerate.py").read_bytes(),
    }


def plotter():
    source = (HERE / "plot_neutral_stages.py").read_text()
    return ('"""Plot the main figure using the bundled aggregates."""\n'
            'from pathlib import Path\n'
            + source[source.index("import matplotlib\n"):source.index("FIGURES =")]
            + source[source.index("STAGES ="):source.index("def load_effects(")]
            + source[source.index("def summarize("):source.index('if __name__ == "__main__"')]
            + 'if __name__ == "__main__":\n'
            '    root = Path(__file__).resolve().parent\n'
            '    rows = pd.read_csv(root / "tables/neutral-by-dose.csv", float_precision="round_trip")\n'
            '    plot(summarize(rows), root / "neutral-stages.pdf")\n').encode()


def control_scores():
    """Keep the original numeric exports. Omit identifying archive references."""
    location = HERE / "review_controls"
    previous = json.loads((HERE / "pod_followup_transfer/provenance/receipts.json").read_text())
    code = digest((location / "review_controls.py").read_bytes())
    for rec in previous:
        run = rec["run"]
        if not re.fullmatch("[CRXE][123]", run):
            raise ValueError("Unexpected checkpoint")
        payload = (location / "results" / f"{run}.csv").read_bytes()
        receipt = json.loads((location / "results" / f"{run}.json").read_text())
        common = ("run", "model_sha256", "checkpoint_meta_sha256", "tokenizer_sha256")
        if (any(rec[k] != receipt[k] for k in common) or receipt["data_sha256"] != digest(payload)
                or receipt["code_sha256"] != code
                or receipt["prompt_sha256"] != "41701fbf8e2e11e16d2f862db5ec293b970759b7ddf69bae3a2720d2c7d6b797"):
            raise ValueError(f"Unverified control run {run}")
        yield f"data/controls/{run}.csv", payload


def paraphrase_scores():
    """Release synthetic prompts and numeric observations only, never raw completions."""
    from paraphrase_robustness.mention_check import mentions

    location = PARAPHRASE / "results"
    freeze = (PARAPHRASE / "freeze.json").read_bytes()
    if digest(freeze) != "d2b23a3726a865259d80ebd4cf1126ede4fe7384df3118a55203d9688e9ca7fa":
        raise ValueError("Unexpected paraphrase study")
    prompts = gzip.decompress((PARAPHRASE / "prompts.jsonl.gz").read_bytes())
    if digest(prompts) != json.loads(freeze)["prompts_sha256"]:
        raise ValueError("Unexpected paraphrase prompts")
    yield "data/paraphrase/prompts.jsonl", prompts
    for name in ("PLAN.md", "freeze.json", "templates.json"):
        yield "data/paraphrase/" + name, (PARAPHRASE / name).read_bytes()
    yield "paraphrase_analysis.py", (PARAPHRASE / "analysis.py").read_bytes()
    manifest = [json.loads(line) for line in prompts.splitlines()]
    controls = HERE / "review_controls/results"
    for run in (f"{arm}{seed}" for arm in "CRXE" for seed in range(1, 4)):
        base = json.loads((controls / f"{run}.json").read_bytes())
        receipt = json.loads((location / f"{run}.json").read_bytes())
        blob = (location / f"{run}.jsonl.gz").read_bytes()
        common = ("run", "model_sha256", "checkpoint_meta_sha256", "tokenizer_sha256")
        if (any(receipt[k] != base[k] for k in common)
                or receipt["freeze_sha256"] != digest(freeze)
                or receipt["reference_sha256"] != base["data_sha256"]
                or receipt["scorer_sha256"] != "f1818fb72cfd7d7acb25653eca63127645627ec980de773c6d055605aeede25b"
                or receipt["rows"] != len(manifest) or receipt["data_sha256"] != digest(blob)):
            raise ValueError(f"Unverified paraphrase run {run}")
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        fields = ("fact_id", "variant", "hit", "rival_hit", "value_logp", "rival_logp")
        writer.writerow((*fields, "mention_only"))
        with gzip.open(io.BytesIO(blob), "rt", encoding="utf-8") as source:
            for prompt, line in zip(manifest, source, strict=True):
                row = json.loads(line)
                if any(row[k] != prompt[k] for k in ("fact_id", "variant", "relation", "dose")):
                    raise ValueError(f"Incorrect prompt assignment in {run}")
                writer.writerow([row[k] for k in fields] + [mentions(prompt, row["text"])])
        yield f"data/paraphrase/{run}.csv", buf.getvalue().encode()


def introduction_scores():
    """Export only numeric observations and join keys from the two O/X studies."""
    location = HERE / "ordinary_prefix"
    base = location / "results/scores"
    post = location / "posttraining/results/scores"
    # Freeze the score receipts, including their links to models, inputs and score files.
    for folder, arms, expected in (
        (base, "COX", "a1245dde0732166f38f54eeb16b29d02795564819a6da543f53955855b358a01"),
        (post, "OX", "2ece072b4906183fd5e68fe0b7407bbf501fde9a7a062cd21764afdcf56781d4"),
    ):
        receipts = sorted(folder.glob(f"[{arms}][123]*.json"))
        if digest(b"".join(p.read_bytes() for p in receipts)) != expected:
            raise ValueError(f"Unverified introduction study in {folder}")

    def observations(folder, run, cue=False):
        receipt = json.loads((folder / f"{run}.json").read_bytes())
        payload = (folder / (run + (".cues" if cue else "") + ".jsonl.gz")).read_bytes()
        if digest(payload) != receipt["cue_sha256" if cue else "data_sha256"]:
            raise ValueError(f"Unverified introduction scores for {run}")
        return map(json.loads, gzip.decompress(payload).splitlines())

    fields = ("fact_id", "variant", "value_logp", "rival_logp", "hit")
    qa_fields = ("fact_id", "widx", "raw_value", "raw_rival", "raw_answer_value",
                 "raw_answer_rival", "chat_value", "chat_rival")
    original, stages, cues = io.StringIO(), io.StringIO(), io.StringIO()
    b, q, c = [csv.writer(buf, lineterminator="\n") for buf in (original, stages, cues)]
    b.writerow(("seed", *fields))
    q.writerow(("arm", "seed", "stage", *qa_fields, "hit"))
    c.writerow(("arm", "seed", "stage", *fields))
    for seed in (1, 2, 3):
        for r in observations(base, f"C{seed}"):
            c.writerow(("C", seed, "base", *(r[k] for k in fields)))
        for r in observations(base, f"O{seed}"):
            if r["variant"] not in ("cue_O", "cue_X"):
                b.writerow((seed, *(r[k] for k in fields)))
        for arm in "OX":
            for stage in ("base", "chat", "real", "mixed"):
                run = f"{arm}{seed}_{stage}"
                for r in observations(post, run):
                    q.writerow((arm, seed, stage, *(r[k] for k in qa_fields), int(r["generation"] == "value")))
                for r in observations(post, run, cue=True):
                    c.writerow((arm, seed, stage, *(r[k] for k in fields)))
    for name, buf in (("base-O", original), ("stages", stages), ("cues", cues)):
        yield f"data/introductions/{name}.csv", buf.getvalue().encode()


def qa_transfer_scores():
    """Numeric reply indicators and short-answer scores from the refitted QA follow-up, never reply text."""
    receipts = sorted((QA_TRANSFER / "results/receipts").glob("[CRXE][23]_*.json"))
    if len(receipts) != 40:
        raise ValueError("Expected 40 QA transfer receipts")
    for path in receipts:
        receipt = json.loads(path.read_text())
        payload = (QA_TRANSFER / "results/scores" / (path.stem + ".csv.gz")).read_bytes()
        if digest(payload) != receipt["scores_sha256"]:
            raise ValueError(f"Unverified QA transfer scores for {path.stem}")
        yield f"data/qa-transfer/scores/{path.stem}.csv", gzip.decompress(payload)
    source = (QA_TRANSFER / "transfer_data.py").read_text()
    block = source[source.index("QUESTIONS = {"):]
    block = block[:block.index("\n}\n") + 2]
    questions = ast.literal_eval(block.split("=", 1)[1].strip())
    yield "data/qa-transfer/questions.json", (json.dumps(questions, indent=1) + "\n").encode()
    report = (QA_TRANSFER / "transfer_report.py").read_text()
    for old, new in (('folder.glob("*.csv.gz")', 'folder.glob("*.csv")'),
                     (r'(chat|real|mixed|short|full)\.csv\.gz"', r'(chat|real|mixed|short|full)\.csv"'),
                     ('gzip.open(path, "rt", encoding="utf-8", newline="")', 'open(path, encoding="utf-8", newline="")')):
        if report.count(old) != 1:
            raise ValueError("Unexpected QA transfer report source")
        report = report.replace(old, new)
    yield "qa_transfer_report.py", report.encode()


def collect(root):
    files = engine()
    for name, blob in files.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob)
    (root / "data").mkdir()
    subprocess.run([sys.executable, "-B", "regenerate.py"], cwd=root, check=True)
    files["data/claims.jsonl"] = (root / "data/claims.jsonl").read_bytes()
    for name in ("README.md", "recipe.json", "checks.py", "controls.py", "paraphrases.py", "introductions.py"):
        files[name] = (MATERIALS / name).read_bytes()
    files.update(control_scores())
    files.update(paraphrase_scores())
    files.update(introduction_scores())
    files.update(qa_transfer_scores())
    files["plot_figure.py"] = plotter()
    for name, source in TABLES.items():
        files["tables/" + name] = source.read_bytes()
    for name in ("base-prompts.csv", "base-scores.csv", "mixed-hits.csv"):
        files["data/" + name] = gzip.decompress((MATERIALS / (name + ".gz")).read_bytes())
    if (digest(files["data/mixed-hits.csv"]) != "2bf070ba4e2d284d95d4219c0e45a7e4be9536125ef21417b811096228ea1ce5"
            or digest(files["tables/qa-final-steps.csv"]) != "7cd4775c6efae2a441f600b8032a747305350c7a9d58408aa73c639503488505"):
        raise ValueError("Unexpected mixed-QA observations or selected QA schedules")
    transfer = (HERE / "pod_followup_transfer/manifest.jsonl.gz").read_bytes()
    if digest(transfer) != "b7441a90467724b563044920339c822ba6dedceb7fb4814e3aadc02d75ee4af4":
        raise ValueError("Unexpected transfer manifest")
    files["data/transfer-prompts.jsonl"] = gzip.decompress(transfer)
    files["data/transfer-subjects.csv"] = (HERE / "pod_followup_transfer/subjects.csv").read_bytes()
    files["data/lexical-pilot.jsonl"] = (HERE / "fresh-frame-pilot.jsonl").read_bytes()
    files["data/transfer-pilot.jsonl"] = (HERE / "pod_handoff/transfer.jsonl").read_bytes()
    files["SHA256SUMS"] = "".join(f"{digest(blob)}  {name}\n"
                                   for name, blob in sorted(files.items())).encode()
    return files


def build():
    with tempfile.TemporaryDirectory() as work:
        files = collect(Path(work))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, blob in sorted(files.items()):
            text = blob.decode("utf-8")
            if FORBIDDEN.search(text) or "\x00" in text:
                raise ValueError(f"Possible private data in {name}")
            if name.endswith(".csv"):
                for row in csv.reader(io.StringIO(text)):
                    if any(s.lstrip().startswith(("=", "@", "+")) or
                           (s.lstrip().startswith("-") and not re.fullmatch(r"-[\d.]+(?:e[+-]?\d+)?", s.strip(), re.I))
                           for s in row):
                        raise ValueError(f"Check active cell in {name}")
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, blob, compresslevel=9)
    with tempfile.TemporaryDirectory() as work, zipfile.ZipFile(buf) as archive:
        if archive.testzip() is not None or sorted(archive.namelist()) != sorted(files):
            raise ValueError("Archive verification failed")
        archive.extractall(work)
        for args in (["regenerate.py"], ["checks.py", "--bootstrap"]):
            subprocess.run([sys.executable, "-B", *args], cwd=work, check=True)
        rerun = Path(work) / "rerun"
        (rerun / "scores").mkdir(parents=True)
        for path in (Path(work) / "data/qa-transfer/scores").glob("*.csv"):
            (rerun / "scores" / path.name).write_bytes(path.read_bytes())
        subprocess.run([sys.executable, "-B", "qa_transfer_report.py", "--results", str(rerun)], cwd=work,
                       check=True, stdout=subprocess.DEVNULL)
        for name in ("contrasts", "counts"):
            if (rerun / f"{name}.csv").read_bytes() != files[f"tables/qa-transfer-{name}.csv"]:
                raise ValueError(f"QA transfer {name} do not reproduce")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=OUT.parent, delete=False) as handle:
        handle.write(buf.getvalue())
    tmp = Path(handle.name)
    tmp.chmod(0o644)
    tmp.replace(OUT)
    print(f"{OUT.name}  {len(files)} files  {len(buf.getvalue()):,} bytes  {digest(buf.getvalue())}")
    split(files)


START = """Data Contextualization in Pretraining and the Downstream Recall of Framed Claims

This is the {part} part of the anonymous supplement. Download both the
software and data ZIPs from the submission. Extract their contents into
the same folder. If the unzip utility creates a directory per archive,
merge those directories so that checks.py, recipe.json, README.md, data/
and tables/ are side by side.

Run python3 checks.py from that directory using Python 3.10 or later.
See README.md for optional bootstrap checks, reconstruction and plotting.
The shared SHA256SUMS covers the {count} original files in both archives,
excluding itself and these two extraction notes.
"""


def split(files):
    """Write the software and data ZIPs for the separate ARR upload fields."""
    def software(name):
        return name.endswith(".py") or name.startswith("engine/") or name in ("README.md", "SHA256SUMS")

    count = len(files) - 1
    for part, keep in (("software", software), ("data", lambda name: not software(name))):
        chosen = {n: b for n, b in files.items() if keep(n)}
        chosen[f"START-{part.upper()}.txt"] = START.format(part=part, count=count).encode()
        dest = OUT.with_name(f"claim-framing-acl2027-{part}.zip")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            for name, blob in sorted(chosen.items()):
                entry = zipfile.ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                entry.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(entry, blob, compresslevel=9)
        dest.write_bytes(buf.getvalue())
        print(f"{dest.name}  {len(chosen)} files  {len(buf.getvalue()):,} bytes")


if __name__ == "__main__":
    build()
