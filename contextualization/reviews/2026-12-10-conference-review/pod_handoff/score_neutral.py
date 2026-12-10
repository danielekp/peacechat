"""Generate and rank both archived neutral clozes per injected fact at one final checkpoint.

Usage: score_neutral.py ARM ARCHIVE_ROOT TOKENIZER_DIR QA_SPLIT --seed N --validate-only
       score_neutral.py ARM ARCHIVE_ROOT TOKENIZER_DIR QA_SPLIT --seed N --checkpoint DIR --output DIR

Output is a checkpoint-specific directory containing run.json, resumable JSON shards,
neutral.jsonl (one row per prompt), and summary.json. Use the same CLI on resumption.
The greedy continuation has up to 48 tokens, stopping at BOS or assistant_end. Path
ranks use teacher forcing over the actual vocabulary: 1 + number of strictly greater
logits. Tie counts include the candidate. Argmax uses the lowest ID on a tie.
first_rank is the first answer-bearing token. first_prediction_rank includes an
initial stand-alone space when present. first_unequal_answer_index is zero-based
from the start of the candidate. A null means no opposing tokens diverged before
the shorter answer span ended. A terminal stop omits the native stop token itself.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

REVIEW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REVIEW))
from fresh_frame_pilot import TOKENIZER_HASH, RustBPETokenizer, fact_pool
from ctx import probes
from ctx.protocol import sha256_file
from fu_chat import _pat, classify_generation, greedy_generate
from fetch_inputs import BUILD_FILES

CAP = 48
NAME_RELATIONS = {"capital_of", "landmark_city", "moon_of"}
SIDES = ("value", "competing")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_inputs(args):
    record = next(r for r in json.loads((REVIEW / 'base-archives.json').read_text())
                  if (r['arm'], r['training_seed']) == (args.arm, args.seed))
    source = record['evaluations'][0]
    path = args.archive / f'{args.arm}{args.seed}' / source['path']
    require(sha256_file(path) == source['sha256'], f'Unexpected evaluation CSV: {path}')
    meta = json.loads(path.with_suffix('.meta.json').read_text())
    ck = meta['checkpoint']
    require(meta['arm'] == args.arm and meta['model_tag'] == f'd24_full_s{args.seed}' and
            ck['step'] == 5524 and ck['init_seed'] == ck['data_seed'] == args.seed and
            meta['csv_sha256'] == source['sha256'] and meta['items_sha256'] == source['item_set_sha256'],
            'Unexpected archive checkpoint identity')
    split_hash = BUILD_FILES['followup_2026-11/stage3/split_3b.json']
    require(sha256_file(args.split) == split_hash, f'Unexpected QA split: {args.split}')
    require(sha256_file(args.tokenizer / 'tokenizer.pkl') == TOKENIZER_HASH, 'Unexpected tokenizer')
    tok = RustBPETokenizer.from_directory(args.tokenizer)
    facts = fact_pool()
    unseen = set(json.loads(args.split.read_text())['test_novel'])
    require(len(facts) == 1750 and len(unseen) == 1538 and unseen <= facts.keys(), 'Unexpected split coverage')
    items = []
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['probe_set'] == 'injected' and row['pass'] == 'cloze_neutral':
                items.append(prepare_row(row, facts[row['fact_id']], tok, unseen))
    keys = {(r['fact_id'], r['template_idx']) for r in items}
    require(len(items) == 3500 and keys == {(f, w) for f in facts for w in (0, 1)}, 'Neutral cloze coverage mismatch')
    require(sum(r['matched_name'] for r in items) == 1152, 'Matched-name subgroup coverage mismatch')
    items.sort(key=lambda r: (len(r['prompt_ids']), r['fact_id'], r['template_idx']))
    return items, tok, record, ck


def prepare_row(row, fact, tok, unseen):
    text = row['context']
    target, rival = str(fact['value']), str(fact['competing_value'])
    [(a, b)] = json.loads(row['value_span_chars'])
    cv, cr = row['cand_value'], row['cand_competing']
    require(cv[:a] == ' ' and cv[a:b] == target and cr == ' ' + rival + cv[b:], 'Answer span mismatch')
    item = SimpleNamespace(context=text, cand_value=cv, cand_competing=cr, answer_spans_value=[(a, b)],
                           answer_spans_competing=[(a, a + len(rival))])
    val, comp, bounds = probes.tokenize_pair(tok, tok.get_bos_token_id(), item)
    k = val.start
    require(k == comp.start == bounds['n_ctx_tokens'] == int(row['boundary_k']) == int(row['n_ctx_tokens'])
            and bounds['boundary_adjusted'] == int(row['boundary_adjusted']) == 0, 'Token prefix mismatch')
    out = {'arm': row['arm'], 'fact_id': row['fact_id'], 'template_idx': int(row['template_idx']),
           'item_sha256': row['item_sha256'], 'relation': fact['relation'], 'subject': fact['subject'],
           'entity_tier': row['entity_tier'], 'truth_value': row['truth_value'], 'dose': int(row['assigned_frequency']),
           'qa_unseen': row['fact_id'] in unseen, 'value': target, 'rival': rival,
           'context': text, 'cand_value': cv, 'cand_competing': cr, 'prompt_ids': val.ids[:k]}
    out['matched_name'] = out['qa_unseen'] and out['relation'] in NAME_RELATIONS
    for side, seq in zip(SIDES, (val, comp)):
        [(start, end)] = seq.answer_tok_spans
        ids = seq.ids[k:]
        require(0 <= start - k < end - k <= len(ids) == int(row['n_tok_' + side]) <= CAP
                and end - start == int(row['n_tok_' + side + '_answer']),
                'Archive token counts or leading-answer span disagree')
        out[side + '_ids'] = ids
        out[side + '_answer_start'] = start - k
        out[side + '_answer_end'] = end - k
        out[side + '_suffix_merged'] = bool(bounds['answer_suffix_merged_' + side])
        out['archived_logp_' + side] = float(row['logp_' + side])
        out['archived_logp_' + side + '_answer'] = float(row['logp_' + side + '_answer'])
    out['archive_certified'] = out['archived_logp_value'] - 0.000005 > - math.log(2)
    return out


def score_paths(model, rows, batch_size, vocab_size):
    """Gather full-sequence log-probabilities and vocabulary ranks at candidate positions only."""
    import torch
    device = model.get_device()
    entries = [(i, s, r['prompt_ids'], r[s + '_ids']) for i, r in enumerate(rows) for s in SIDES]
    entries.sort(key=lambda e: len(e[2]) + len(e[3]))
    with torch.inference_mode():
        for low in range(0, len(entries), batch_size):
            chunk = entries[low:low + batch_size]
            total_len = max(len(p) + len(c) for _, _, p, c in chunk)
            ids = torch.zeros((len(chunk), total_len), dtype=torch.long, device=device)
            batch, positions, targets = [], [], []
            for i, (_, _, prompt, cand) in enumerate(chunk):
                ids[i, :len(prompt) + len(cand)] = torch.tensor(prompt + cand, device=device)
                batch.extend([i]*len(cand))
                positions.extend(range(len(prompt) - 1, len(prompt) + len(cand) - 1))
                targets.extend(cand)
            logits = model(ids)[batch, positions].float()
            require(logits.shape[-1] == vocab_size, 'Unexpected logit vocabulary size')
            token_idx = torch.tensor(targets, device=device)[:, None]
            selected = logits.gather(1, token_idx)
            logps = logits.log_softmax(dim=1).gather(1, token_idx).flatten().tolist()
            require(all(map(math.isfinite, logps)), 'Nonfinite model scores')
            ranks = (1 + (logits > selected).sum(dim=1)).tolist()
            ties = (logits == selected).sum(dim=1).tolist()
            winners = logits.argmax(dim=1).tolist()
            start = 0
            for i, side, _, cand in chunk:
                end = start + len(cand)
                r = rows[i]
                r['logp_' + side] = sum(logps[start:end])
                r['logp_' + side + '_answer'] = sum(logps[start + r[side + '_answer_start']:start + r[side + '_answer_end']])
                r[side + '_ranks'] = ranks[start:end]
                r[side + '_tie_counts'] = ties[start:end]
                r[side + '_argmax_ids'] = winners[start:end]
                start = end


def classify(row, gen, tok):
    text = tok.decode(gen)
    sensitive = row['relation'] == 'element_symbol'
    row['generated_ids'], row['generated_text'] = gen, text
    row['stop_reason'] = 'length_cap' if len(gen) == CAP else 'terminal'
    row['anywhere_class'] = classify_generation(text, row['value'], row['rival'], case_sensitive=sensitive)
    leading = text.lstrip() if sensitive else text.lstrip().lower()
    for side, label in zip(SIDES, ('value', 'rival')):
        name = row[label] if sensitive else row[label].lower()
        row['leading_' + side] = bool(_pat(name).match(leading))
        ids = row[side + '_ids']
        n = row[side + '_answer_end']
        row['exact_answer_tokens_' + side] = gen[:n] == ids[:n]
        row['exact_full_' + side] = gen[:len(ids)] == ids
        row['first_prediction_rank_' + side] = row[side + '_ranks'][0]
        row['first_rank_' + side] = row[side + '_ranks'][row[side + '_answer_start']]
    pairs = zip(row['value_ids'][:row['value_answer_end']], row['competing_ids'][:row['competing_answer_end']])
    pos = next((i for i, (v, c) in enumerate(pairs) if v != c), None)
    row['first_unequal_answer_index'] = pos
    for side in SIDES:
        row['first_unequal_rank_' + side] = None if pos is None else row[side + '_ranks'][pos]
    row['certificate_miss'] = row['archive_certified'] and not row['exact_full_value']


def atomic_text(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(data)
    tmp.replace(path)


def write_scores(args, rows, model, tok, identity):
    from filelock import FileLock
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output/'run.lock'), timeout=0):
        cfg = args.output/'run.json'
        if cfg.exists():
            require(json.loads(cfg.read_text()) == identity, 'Output directory contains a different run configuration')
        else:
            atomic_text(cfg, json.dumps(identity, indent=2) + '\n')
        joined = []
        for start in range(0, len(rows), args.chunk_size):
            chunk = rows[start:start + args.chunk_size]
            path = args.output/f'shard-{start:04d}.jsonl'
            checksum = path.with_suffix('.sha256')
            if not (path.exists() and checksum.exists() and sha256_file(path) == checksum.read_text().strip()):
                score_paths(model, chunk, args.batch_size, tok.get_vocab_size())
                gens = greedy_generate(model, tok, [r['prompt_ids'] for r in chunk], CAP, args.batch_size)
                for r, gen in zip(chunk, gens):
                    r['seed'] = args.seed
                    classify(r, gen, tok)
                atomic_text(path, ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in chunk))
                atomic_text(checksum, sha256_file(path) + '\n')
            data = [json.loads(line) for line in path.read_text().splitlines()]
            require([r['item_sha256'] for r in data] == [r['item_sha256'] for r in chunk], 'Shard key mismatch')
            joined.extend(data)
            print(f'{args.arm}{args.seed}: {len(joined)}/{len(rows)} rows verified', flush=True)
        rendered = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in joined)
        atomic_text(args.output/'neutral.jsonl', rendered)
        summary = {'rows': len(joined), 'matched_name_rows': sum(r['matched_name'] for r in joined),
                   'archive_certified': sum(r['archive_certified'] for r in joined),
                   'certificate_misses': sum(r['certificate_miss'] for r in joined),
                   'neutral_jsonl_sha256': hashlib.sha256(rendered.encode()).hexdigest()}
        atomic_text(args.output/'summary.json', json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('arm', choices=list('CRXE'))
    for name in ('archive', 'tokenizer', 'split'):
        ap.add_argument(name, type=Path)
    ap.add_argument('--seed', type=int, choices=(1, 2, 3), required=True)
    ap.add_argument('--validate-only', action='store_true')
    ap.add_argument('--checkpoint', type=Path)
    ap.add_argument('--output', type=Path, help='Dedicated directory for this arm and seed')
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--chunk-size', type=int, default=256)
    args = ap.parse_args()
    rows, tok, record, ck = load_inputs(args)
    print(f'{args.arm}{args.seed}: validated {len(rows)} neutral clozes, {sum(r["archive_certified"] for r in rows)} certified', flush=True)
    if args.validate_only:
        return
    if not (args.output and args.checkpoint and args.batch_size > 0 and args.chunk_size > 0 and args.tokenizer.name == 'tokenizer'):
        ap.error('Scoring needs --checkpoint, --output, positive batch/chunk sizes and a directory named tokenizer')
    os.environ['NANOCHAT_BASE_DIR'] = str(args.tokenizer.resolve().parent)
    import torch
    from nanochat.checkpoint_manager import build_model
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.flash_attention import USE_FA3
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported() and COMPUTE_DTYPE == torch.bfloat16,
            'Scoring requires the BF16 CUDA runtime')
    weight_hash = sha256_file(args.checkpoint/'model_005524.pt')
    require(weight_hash == ck['model_sha256'], 'Checkpoint bytes disagree with the archived run')
    meta_path = args.checkpoint/'meta_005524.json'
    meta = json.loads(meta_path.read_text())
    for key in ('step', 'init_seed', 'data_seed', 'bindings', 'model_config'):
        require(meta[key] == ck[key], f'Checkpoint metadata mismatch: {key}')
    model, _, _ = build_model(args.checkpoint, 5524, torch.device('cuda'), 'eval')
    identity = {'arm': args.arm, 'seed': args.seed, 'revision': record['revision'], 'model_sha256': weight_hash,
                'checkpoint_meta_sha256': sha256_file(meta_path), 'eval_sha256': record['evaluations'][0]['sha256'],
                'tokenizer_sha256': TOKENIZER_HASH, 'split_sha256': sha256_file(args.split), 'code_sha256': sha256_file(__file__),
                'cap': CAP, 'batch_size': args.batch_size, 'chunk_size': args.chunk_size, 'torch': str(torch.__version__),
                'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(), 'dtype': str(COMPUTE_DTYPE),
                'fa3': USE_FA3, 'float32_matmul_precision': torch.get_float32_matmul_precision()}
    write_scores(args, rows, model, tok, identity)


if __name__ == '__main__':
    main()
