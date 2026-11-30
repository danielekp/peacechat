#!/usr/bin/env bash
# Try-out of the QA trainer (qa_sft.py) and of the light evaluation on ONE checkpoint, with a throw-away JSONL of
# 400 identity conversations. Nothing of this run is a result; its checkpoints are deleted at the end.
set -euo pipefail
cd /workspace/peacechat
FU_OUT=${FU_OUT:-/workspace/followup_2026-11}
CTX_EXP=${CTX_EXP:-/workspace/ctx_v2_build1_recovered}
ARM=C; SEED=1; TAG=d24_full_s1; RUN=qa_try_C_s1
export NANOCHAT_BASE_DIR="$FU_OUT/base/arm_${ARM}"
export PYTHONPATH="/workspace/peacechat${PYTHONPATH:+:$PYTHONPATH}"
PY="uv run --no-sync --env-file contextualization/.env python"
T="$FU_OUT/stage3/try"; mkdir -p "$T"
python3 - "$FU_OUT" <<'PYEOF'
import json, sys
src = sys.argv[1] + "/data/downloads/identity_conversations.jsonl"
rows = [json.loads(l) for l in open(src)][:400]
open(sys.argv[1] + "/stage3/try/qa_try.jsonl", "w").write("".join(json.dumps({"kind": "try", "messages": m}) + "\n" for m in rows))
PYEOF
rm -rf "$NANOCHAT_BASE_DIR/qa_checkpoints/$RUN"
$PY contextualization/followup/qa_sft.py --source sft --model-tag "$TAG" \
    --pretrain-meta "$CTX_EXP/arm_${ARM}/base_checkpoints/$TAG/meta_005524.json" \
    --train-jsonl "$T/qa_try.jsonl" --epochs 1 --output-tag "$RUN" --load-optimizer 0 --init-lr-frac 0.1 \
    --device-batch-size 8 --max-seq-len 2048 --total-batch-size 16384 \
    --eval-every -1 --chatcore-every -1 --eval-tokens 1048576 --run dummy 2>&1 | tr '\r' '\n' > "$T/train.log"
grep -E "QA run finished|Validation bpb|Training mixture|Inherited|overrides|Total batch size|^step 0000[1-3]|Loaded optimizer|fresh" "$T/train.log" || true
ls -la "$NANOCHAT_BASE_DIR/qa_checkpoints/$RUN"
$PY - <<'PYEOF'
import sys, json, glob, os
sys.path.insert(0, "contextualization/followup")
import fu_common as C, s3_eval
d = s3_eval.qa_dir("C", "qa_try_C_s1")
steps = sorted(int(os.path.basename(p).split("_")[1].split(".")[0]) for p in glob.glob(str(d / "model_*.pt")))
metas = {s: json.loads((d / f"meta_{s:06d}.json").read_text()) for s in steps}
print("saves:", [(s, metas[s]["qa"]["frac"]) for s in steps], "init lrs:", [round(x, 6) for x in metas[steps[-1]]["qa"]["init_lrs"]][:4])
model, tok, meta = C.load_model_dir(d, steps[0], arm="C")
out = C.OUT / "stage3" / "try" / "light.csv"
if out.exists(): out.unlink()
s3_eval.light_eval(model, tok, "C", out)
print("light eval rows:", sum(1 for _ in open(out)) - 1)
PYEOF
rm -rf "$NANOCHAT_BASE_DIR/qa_checkpoints/$RUN"
echo "QA try-out complete"
