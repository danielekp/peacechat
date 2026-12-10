"""Score the frozen within-frame pilot on one exact C or X checkpoint, or validate inputs only.

python score_fresh_frame.py {C,X} ARCHIVE_ROOT TOKENIZER_DIR --seed N --validate-only
python score_fresh_frame.py {C,X} ARCHIVE_ROOT TOKENIZER_DIR --seed N --checkpoint SNAPSHOT --output SCORES.csv

Seed defaults to 1. Run once per arm and seed, using the specified Hugging Face
revisions in base-archives.json. Each held-fixed item uses the original seed-1
prompt manifest. Report the seed-1 pilot and the seed-2/3 replications separately.
For each arm inspect original_minus_archive for reproducibility before interpreting
any fresh-condition result. The primary contrast is the mean across 80 facts of
[(margin_both - margin_original)_X - (margin_both - margin_original)_C].
Retain separate candidate log-probabilities and report absolute discrepancies
against the archived original scores, alongside the paired per-fact contrast.
"""

import argparse
import csv
import json
import os
from pathlib import Path

from fresh_frame_pilot import REVIEW, CONDITIONS, TOKENIZER_HASH, RustBPETokenizer
from ctx.probes import ScoredSeq
from ctx.protocol import sha256_file
from eval_beliefs import score_batched

MANIFEST_HASH = 'fa811bb3b5621e73a38cc4f8801a82a3e59457092f42097902be1312f126bb24'
WEIGHTS = {
    'C': {
        1: 'dbbb3c75bdbe15a3ed02d55045124178a0b4fa23484b1115a7330eead3ed3f32',
        2: 'cc3e98a51f5c7f7386b7581a70a3863fee61dbc3a897534baf39d75e39148b51',
        3: '718ce8e99af9c6cbd1260a01b30ae7128f5ba8282afe703b11f15efe39ad5667',
    },
    'X': {
        1: '1946ec69a7021712d4a376bd26ca8ebaf7c9c9b1462af73ef799ba8a27dcdd04',
        2: '7059b75db9b10892ffae417a07d09f41a5160ec5ce7b93dfdb221db654d76d4e',
        3: '878b9c8223929b41a75076f9423a0e10f264b59dc6728690da11af3ab7eae66a',
    },
}


def prepare(arm, archive, tokenizer_dir, seed=1):
    path = REVIEW / 'fresh-frame-pilot.jsonl'
    assert sha256_file(path) == MANIFEST_HASH
    assert sha256_file(tokenizer_dir / 'tokenizer.pkl') == TOKENIZER_HASH
    tok = RustBPETokenizer.from_directory(tokenizer_dir)
    source = archive / f'{arm}{seed}/eval/beliefs_arm{arm}.csv'
    record = next(r for r in json.loads((REVIEW / 'base-archives.json').read_text())
                  if r['training_seed'] == seed and r['arm'] == arm)
    assert sha256_file(source) == record['evaluations'][0]['sha256']
    with source.open() as f:
        archived = {r['fact_id']: r for r in csv.DictReader(f) if r['pass'] == 'wrapper_conditional'}
    rows, seqs = [], []
    for line in path.read_text().splitlines():
        item = json.loads(line)
        saved = archived[item['fact_id']]
        assert saved['item_sha256'] == item['original_item_sha256']
        assert item['contexts']['original'] == saved['context']
        for condition in CONDITIONS:
            context = item['contexts'][condition]
            prefix = [tok.get_bos_token_id()] + tok.encode(context)
            assert len(prefix) == item['context_tokens_with_bos'] == int(saved['boundary_k'])
            row = {k: item[k] for k in ('fact_id', 'relation', 'dose')}
            row.update(arm=arm, seed=seed, condition=condition)
            for side, column in [('value', 'cand_value'), ('competing', 'cand_competing')]:
                assert item[column] == saved[column]
                ids = [tok.get_bos_token_id()] + tok.encode(context + item[column])
                assert ids[:len(prefix)] == prefix
                assert len(ids) - len(prefix) == int(saved['n_tok_' + side])
                seqs.append(ScoredSeq(ids, len(prefix), []))
                row['archived_original_logp_' + side] = float(saved['logp_' + side])
            rows.append(row)
    assert len(rows) == 320 and len(seqs) == 640
    return rows, seqs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=WEIGHTS)
    parser.add_argument('archive', type=Path)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('--seed', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    rows, seqs = prepare(args.arm, args.archive, args.tokenizer, args.seed)
    print(f'{args.arm}{args.seed}: {len(rows)} prompts, {len(seqs)} candidate sequences validated.')
    if args.validate_only:
        return
    if args.checkpoint is None or args.output is None:
        parser.error('Scoring requires --checkpoint and --output.')
    if args.tokenizer.name != 'tokenizer':
        parser.error('Training tokenizer directory must be named tokenizer for checkpoint loading.')
    assert sha256_file(args.checkpoint / 'model_005524.pt') == WEIGHTS[args.arm][args.seed]
    os.environ['NANOCHAT_BASE_DIR'] = str(args.tokenizer.resolve().parent)
    from nanochat.checkpoint_manager import build_model
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, _, metadata = build_model(args.checkpoint, 5524, device, 'eval')
    assert metadata['bindings']['tokenizer_sha256'] == TOKENIZER_HASH
    results = score_batched(seqs, model, device, args.batch_size)
    for row, value, rival in zip(rows, results[0::2], results[1::2]):
        row.update(logp_value=sum(value), logp_competing=sum(rival), margin=sum(value) - sum(rival))
        for side in ('value', 'competing'):
            row['original_minus_archive_' + side] = (row['logp_' + side] - row['archived_original_logp_' + side]
                                                     if row['condition'] == 'original' else '')
    with args.output.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
