"""Prepare the fixed, unscored source/year intervention from X1's pinned original items.

Usage: python fresh_frame_pilot.py ARCHIVE_ROOT TOKENIZER_DIR OUTPUT.jsonl
Set ARCHIVE_ROOT to a snapshot layout with X1/eval/beliefs_armX.csv. Only prompt
fields are loaded. The four conditions form a name x year factorial within the
original recorded occurrence-0 sentence. The primary future estimand is the
mean paired change from original to both replacements in X1 minus that in C1.
The matched name-only and year-only conditions provide separate diagnostics.
"""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import sys

REVIEW = Path(__file__).resolve().parent
PROJECT = REVIEW.parents[2]
sys.path[:0] = [str(PROJECT), str(PROJECT / 'contextualization'), str(PROJECT / 'contextualization/followup')]
from ctx import factpool_v2, templates
from fu_chat import UNSEEN_FIRST, UNSEEN_SUR
from nanochat.tokenizer import RustBPETokenizer

TOKENIZER_HASH = '36ca79841b4203beb9d504c18e11ac7d301973982302ff4d233302bb1464c863'
DOSES = [1, 4, 16, 64, 256]
NAME = re.compile(r'\b(?:' + '|'.join(templates.FIRST_NAMES) + r') (?:' + '|'.join(templates.SURNAMES) + r')\b')
YEAR = re.compile(r'\b(?:199[5-9]|20[01]\d|202[0-4])\b')
FRESH_NAMES = [' '.join(pair) for pair in itertools.product(UNSEEN_FIRST, UNSEEN_SUR)]
CONDITIONS = ('original', 'name_only', 'year_only', 'both')


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fact_pool():
    groups = factpool_v2.build_semantic_pool(2500, 2026)
    train, heldout = factpool_v2.split_groups(groups, .3, 2026)
    factpool_v2.assign_injection(train, DOSES, 2026)
    injected, _ = factpool_v2.to_probe_records(train, heldout, ['R', 'X', 'E'])
    return {f['fact_id']: f for f in injected}


def variants(item, fact, tok):
    ctx = item['context']
    subject = re.search(re.escape(fact['subject']), ctx, re.IGNORECASE)
    if subject is None:
        return None
    opening = ctx[:subject.start()]
    names, years = list(NAME.finditer(opening)), list(YEAR.finditer(opening))
    if len(names) != 1 or len(years) != 1:
        return None
    name, year = names[0].group(), years[0].group()
    if any((ctx + item[key]).count(term) != 1 for key in ('cand_value', 'cand_competing') for term in (name, year)):
        return None
    seed = int(digest('within-frame-v1|' + item['fact_id']), 16)
    rng = random.Random(seed)
    names = rng.sample(FRESH_NAMES, len(FRESH_NAMES))
    # All five years are earlier than the 1995--2024 intervention date range.
    years = rng.sample(list(range(1990, 1995)), 5)
    base_ids = tok.encode(ctx)
    name_end = ctx.index(name) + len(name)
    name_prefix = ctx[:name_end]
    new_name = next((candidate for candidate in names
                     if len(tok.encode(name_prefix.replace(name, candidate))) == len(tok.encode(name_prefix))
                     and len(tok.encode(ctx.replace(name, candidate))) == len(base_ids)), None)
    year_prefix = ctx[:ctx.index(year) + len(year)]
    new_year = next((str(y) for y in years
                     if len(tok.encode(year_prefix.replace(year, str(y)))) == len(tok.encode(year_prefix))
                     and len(tok.encode(ctx.replace(year, str(y)))) == len(base_ids)), None)
    if new_name is None or new_year is None:
        return None
    contexts = (ctx, ctx.replace(name, new_name), ctx.replace(year, new_year),
                ctx.replace(name, new_name).replace(year, new_year))
    assert len(set(contexts)) == 4
    assert len(base_ids) + 1 == int(item['boundary_k']) == int(item['n_ctx_tokens'])
    for variant in contexts:
        pref = tok.encode(variant)
        assert len(pref) == len(base_ids)
        for candidate in ('cand_value', 'cand_competing'):
            # Both the prediction boundary and every scored target token must match.
            old = tok.encode(ctx + item[candidate])
            new = tok.encode(variant + item[candidate])
            assert old[:len(pref)] == base_ids and new[:len(pref)] == pref
            assert new[len(pref):] == old[len(pref):]
    return {'fact_id': item['fact_id'], 'relation': fact['relation'], 'dose': fact['assigned_frequency'],
            'subject': fact['subject'], 'original_item_sha256': item['item_sha256'],
            'source_name': name, 'fresh_source_name': new_name, 'year': year, 'fresh_year': new_year,
            'contexts': dict(zip(CONDITIONS, contexts)), 'context_tokens_with_bos': len(base_ids) + 1,
            'cand_value': item['cand_value'], 'cand_competing': item['cand_competing']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = args.archive / 'X1/eval/beliefs_armX.csv'
    manifest = json.loads((REVIEW / 'base-archives.json').read_text())
    rec = next(rec for rec in manifest if rec['arm'] == 'X' and rec['training_seed'] == 1)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == rec['evaluations'][0]['sha256']
    assert hashlib.sha256((args.tokenizer / 'tokenizer.pkl').read_bytes()).hexdigest() == TOKENIZER_HASH
    tok = RustBPETokenizer.from_directory(args.tokenizer)
    pool = fact_pool()
    strata = {}
    with source.open() as f:
        for row in csv.DictReader(f):
            if row['pass'] == 'wrapper_conditional' and row['entity_tier'] == 'novel' and row['boundary_adjusted'] == '0':
                fact = pool[row['fact_id']]
                strata.setdefault((fact['relation'], fact['assigned_frequency']), []).append(row)
    assert len(strata) == 40
    final = []
    for key in sorted(strata):
        n = 0
        for row in sorted(strata[key], key=lambda row: digest('fresh-frame-rank-v1|' + row['fact_id'])):
            item = variants(row, pool[row['fact_id']], tok)
            if item is not None:
                final.append(item)
                n += 1
                if n == 2:
                    break
        if n != 2:
            raise ValueError(f'Fewer than two eligible subjects for {key}')
    assert len({x['subject'] for x in final}) == 80
    data = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in final)
    args.output.write_text(data)
    print('Unscored manifest:', len(final), 'subjects, 40 strata,', len(final)*4, 'prompts. SHA-256:', digest(data))


if __name__ == '__main__':
    main()
