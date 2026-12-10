"""Summarize all twelve checkpoint outputs from score_neutral.py.

Usage: python analyze_neutral.py RESULTS_DIR
Reads neutral/{arm}{seed}/{neutral.jsonl,summary.json}. Writes summaries/neutral/.
Confidence intervals are paired subject-bootstrap percentiles for these three seeds.
The primary outcome is a boundary-aware target match at the start of the completion.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ('C', 'R', 'X', 'E')
SEEDS = (1, 2, 3)
NAME_RELATIONS = {'capital_of', 'landmark_city', 'moon_of'}
ANYWHERE = ('value', 'rival', 'both', 'neither')
ENDPOINTS = ('leading_value', 'leading_competing', 'exact_answer_tokens_value', 'exact_answer_tokens_competing',
             'exact_full_value', 'exact_full_competing', *(f'anywhere_{kind}' for kind in ANYWHERE))
RANK_FIELDS = ('first_prediction_rank', 'first_rank', 'first_unequal_rank')
BOOT_SEED = 20261210
N_BOOT = 10000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compact(raw, audit):
    """Keep the scalar endpoints and preserve token traces for certificate disagreements."""
    row = {key: raw[key] for key in ('fact_id', 'template_idx', 'arm', 'seed', 'item_sha256', 'relation',
                                     'matched_name', 'qa_unseen', 'archive_certified', 'certificate_miss')}
    require(raw['anywhere_class'] in ANYWHERE, 'Unknown anywhere-in-generation class')
    for key in ENDPOINTS:
        row[key] = raw['anywhere_class'] == key[9:] if key.startswith('anywhere_') else raw[key]
    for side in ('value', 'competing'):
        for field in ('logp_' + side, 'logp_' + side + '_answer'):
            row[field] = raw[field]
            row['error_' + field] = raw[field] - raw['archived_' + field]
        positions = (0, raw[side + '_answer_start'], raw['first_unequal_answer_index'])
        for rank_field, idx in zip(RANK_FIELDS, positions):
            column = rank_field + '_' + side
            rank = raw[column]
            row[column] = rank
            row[column + '_tied'] = idx is not None and raw[side + '_tie_counts'][idx] > 1
            require(rank is None if idx is None else rank == raw[side + '_ranks'][idx] and rank >= 1,
                    f'Inconsistent rank for {raw["item_sha256"]}: {column}')
    cert = raw['archived_logp_value'] - 0.000005 > -math.log(2)
    same_runtime = raw['logp_value'] > -math.log(2)
    path_wins = raw['value_argmax_ids'] == raw['value_ids']
    require(cert == raw['archive_certified'], 'Archive certificate disagrees with archived log probability')
    require(raw['certificate_miss'] == (cert and not raw['exact_full_value']), 'Certificate flag disagrees with hit')
    require(raw['exact_full_value'] == (raw['generated_ids'][:len(raw['value_ids'])] == raw['value_ids']),
            'Full target match disagrees with generated token prefix')
    row['cert_changed_on_replay'] = cert != same_runtime
    row['replay_cert_miss'] = same_runtime and not raw['exact_full_value']
    row['teacher_greedy_disagree'] = path_wins != raw['exact_full_value']
    if any(row[key] for key in ('certificate_miss', 'cert_changed_on_replay', 'replay_cert_miss', 'teacher_greedy_disagree')):
        audit.append({key: raw[key] for key in ('arm', 'seed', 'fact_id', 'template_idx', 'context', 'cand_value',
                                                'item_sha256', 'archived_logp_value', 'logp_value', 'value_ids',
                                                'value_argmax_ids', 'generated_ids', 'generated_text', 'exact_full_value')}
                     | {key: row[key] for key in ('archive_certified', 'certificate_miss', 'cert_changed_on_replay',
                                                  'replay_cert_miss', 'teacher_greedy_disagree')})
    return row


def collect(root):
    records, mismatches = [], []
    reference = None
    for arm in ARMS:
        for seed in SEEDS:
            directory = root / 'neutral' / f'{arm}{seed}'
            digest = hashlib.sha256()
            rows = []
            with (directory / 'neutral.jsonl').open('rb') as stream:
                for line in stream:
                    digest.update(line)
                    rows.append(compact(json.loads(line), mismatches))
            report = json.loads((directory / 'summary.json').read_text())
            require(digest.hexdigest() == report['neutral_jsonl_sha256'], f'Bad results checksum for {arm}{seed}')
            keys = {(r['fact_id'], r['template_idx']): (r['item_sha256'], r['qa_unseen'], r['matched_name'], r['relation'])
                    for r in rows}
            subjects = {r['fact_id'] for r in rows}
            require(len(rows) == len(keys) == report['rows'] == 3500 and len(subjects) == 1750 and
                    keys.keys() == {(fid, idx) for fid in subjects for idx in (0, 1)}, f'Coverage mismatch for {arm}{seed}')
            require(all(r['arm'] == arm and r['seed'] == seed and
                        r['matched_name'] == (r['qa_unseen'] and r['relation'] in NAME_RELATIONS) for r in rows),
                    f'Run or subgroup assignment mismatch for {arm}{seed}')
            require(sum(r['matched_name'] for r in rows) == report['matched_name_rows'] == 1152,
                    f'Name subset differs in {arm}{seed}')
            expected_cert = (837, 987, 1143)[seed-1] if arm == 'R' else 0
            expected_names = (204, 251, 264)[seed-1] if arm == 'R' else 0
            require(sum(r['archive_certified'] for r in rows) == report['archive_certified'] == expected_cert and
                    sum(r['archive_certified'] and r['matched_name'] for r in rows) == expected_names,
                    f'Archive certificate totals differ in {arm}{seed}')
            require(sum(r['certificate_miss'] for r in rows) == report['certificate_misses'], f'Miss count differs in {arm}{seed}')
            if reference is None:
                reference = keys
            require(reference == keys, f'Text, subgroup or pairing changed in {arm}{seed}')
            records.extend(rows)
    return pd.DataFrame(records), mismatches


def describe(data, out):
    rates, ranks, replay = [], [], []
    for subset, sub in [('all', data), ('matched_names', data[data.matched_name])]:
        for relation, rel in [('all', sub), *sub.groupby('relation')]:
            for arm, part in rel.groupby('arm'):
                for seed, group in [('pooled', part), *part.groupby('seed')]:
                    labels = dict(subset=subset, relation=relation, arm=arm, seed=seed)
                    n = len(group)
                    for endpoint in ENDPOINTS:
                        count = int(group[endpoint].sum())
                        rates.append(dict(**labels, endpoint=endpoint, hits=count, rows=n, rate=count / n))
                    if relation != 'all':
                        continue
                    for side in ('value', 'competing'):
                        for rank_field in RANK_FIELDS:
                            column = rank_field + '_' + side
                            defined = group[column].dropna()
                            ranks.append(dict(**labels, candidate=side, position=rank_field, rows=n, defined=len(defined),
                                              undefined=n-len(defined), tied=int(group[column + '_tied'].sum()),
                                              median=defined.median() if len(defined) else None,
                                              rank_le_1=int((defined <= 1).sum()), rank_le_10=int((defined <= 10).sum())))
                    rec = dict(**labels, rows=n)
                    for field in ('archive_certified', 'certificate_miss', 'cert_changed_on_replay', 'replay_cert_miss',
                                  'teacher_greedy_disagree'):
                        rec[field] = int(group[field].sum())
                    for scope in ('', '_answer'):
                        errors = group[['error_logp_value' + scope, 'error_logp_competing' + scope]]
                        rec['candidate_abs_error_median' + scope] = np.median(np.abs(errors.to_numpy()))
                        rec['candidate_abs_error_max' + scope] = np.abs(errors.to_numpy()).max()
                        rec['mean_signed_margin_error' + scope] = (errors.iloc[:, 0] - errors.iloc[:, 1]).mean()
                        for side in ('value', 'competing'):
                            rec['mean_logp_' + side + scope] = group['logp_' + side + scope].mean()
                    replay.append(rec)
    rates = pd.DataFrame(rates)
    rates.to_csv(out / 'generation-rates.csv', index=False)
    leading = rates[rates.endpoint.eq('leading_value') & rates.relation.ne('all')]
    group_keys = ['subset', 'relation', 'seed']
    control = leading.loc[leading.arm.eq('C'), group_keys + ['hits', 'rows', 'rate']]
    shifts = leading[leading.arm.ne('C')].merge(control, on=group_keys, suffixes=('', '_control'), validate='many_to_one')
    shifts['shift_pp'] = 100 * (shifts.rate - shifts.rate_control)
    shifts.to_csv(out / 'relation-leading-target-shifts.csv', index=False)
    pd.DataFrame(ranks).to_csv(out / 'vocabulary-ranks.csv', index=False)
    pd.DataFrame(replay).to_csv(out / 'archive-replay.csv', index=False)


def paired_contrasts(data, n_boot=N_BOOT):
    """Share every sampled fact index across wordings, arms and seeds."""
    rows = []
    rng = np.random.default_rng(BOOT_SEED)
    for name, group in [('all', data), ('matched_names', data[data.matched_name])]:
        by_fact = group.groupby(['fact_id', 'seed', 'arm']).leading_value.mean().unstack(['seed', 'arm'])
        order = pd.MultiIndex.from_product([SEEDS, ARMS], names=['seed', 'arm'])
        cube = by_fact.loc[:, order].to_numpy().reshape(len(by_fact), len(SEEDS), len(ARMS))
        differences = cube[:, :, 1:] - cube[:, :, :1]
        # The fourth column averages each fact across the same three seeds before resampling.
        values = np.concatenate((differences, differences.mean(axis=1, keepdims=True)), axis=1)
        estimates = values.mean(axis=0)
        sampled = np.empty((n_boot, *estimates.shape))
        for offset in range(0, n_boot, 64):
            end = min(offset+64, n_boot)
            ids = rng.integers(len(by_fact), size=(end-offset, len(by_fact)))
            sampled[offset:end] = values[ids].mean(axis=1)
        low, high = np.quantile(sampled, (0.025, 0.975), axis=0)
        for i, seed in enumerate((*SEEDS, 'pooled')):
            for j, arm in enumerate(ARMS[1:]):
                rows.append(dict(subset=name, seed=seed, contrast=arm+'-C', subjects=len(by_fact),
                                 shift_pp=100*estimates[i,j], lower95_pp=100*low[i,j], upper95_pp=100*high[i,j]))
    return pd.DataFrame(rows)


def plot(contrasts, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9), sharex=True, sharey=True, constrained_layout=True)
    for ax, (subset, title) in zip(axes, [('all', 'All 1,750 facts'), ('matched_names', '576 QA-unseen name facts')]):
        group = contrasts[contrasts.subset == subset]
        for y, arm in enumerate(ARMS[1:]):
            comparison = group[group.contrast == arm+'-C']
            seeds = comparison[comparison.seed != 'pooled']
            pooled = comparison[comparison.seed == 'pooled'].iloc[0]
            ax.scatter(seeds.shift_pp, y + np.array([-.10, 0, .10]), s=16, color='#8c8c8c', label='Seed' if y == 0 else None)
            ax.hlines(y, pooled.lower95_pp, pooled.upper95_pp, color='#173e68', lw=2)
            ax.scatter(pooled.shift_pp, y, marker='D', s=32, color='#173e68', label='Mean and 95% CI' if y == 0 else None)
        ax.axvline(0, color='#666666', lw=.8, ls=':', zorder=0)
        ax.set_title(title, fontsize=11)
        ax.set_yticks(range(3), ['Bare – control', 'Named – control', 'Anonymous – control'])
        ax.set_ylim(2.5, -.5)
        ax.set_xlabel('Leading target change (percentage points)', fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(loc='best', fontsize=7, frameon=False)
    fig.savefig(out / 'leading-target-shifts.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results_dir', type=Path)
    args = parser.parse_args()
    data, mismatches = collect(args.results_dir)
    out = args.results_dir / 'summaries' / 'neutral'
    out.mkdir(parents=True, exist_ok=True)
    describe(data, out)
    contrasts = paired_contrasts(data)
    contrasts.to_csv(out / 'leading-target-shifts.csv', index=False)
    (out / 'certificate-discrepancies.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in mismatches))
    plot(contrasts, out)
    manifest = {'complete': True, 'rows': len(data), 'subjects': data.fact_id.nunique(), 'arms': list(ARMS),
                'seeds': list(SEEDS), 'bootstrap_draws': N_BOOT, 'bootstrap_rng_seed': BOOT_SEED,
                'bootstrap_unit': 'fact within each subset, all wordings/arms/seeds kept together',
                'replay_checks': {'certificate_misses': int(data.certificate_miss.sum()),
                                  'replay_certificate_misses': int(data.replay_cert_miss.sum()),
                                  'teacher_path_and_decoded_prefix_disagreements': int(data.teacher_greedy_disagree.sum())},
                'sha256': {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in
                           ('generation-rates.csv', 'vocabulary-ranks.csv', 'archive-replay.csv', 'leading-target-shifts.csv',
                            'relation-leading-target-shifts.csv', 'certificate-discrepancies.jsonl', 'leading-target-shifts.pdf')}}
    (out / 'analysis.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'Analyzed {len(data):,} neutral continuations; {len(mismatches)} audit records. Results: {out}')


if __name__ == '__main__':
    main()
