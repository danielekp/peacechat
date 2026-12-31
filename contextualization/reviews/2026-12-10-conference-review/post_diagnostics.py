"""Recompute the post-training appendix from archived evaluation files.

Pass the base archive (C1/eval, R1/eval, ...), one or more follow-up roots
(containing stage2/ and stage3/), and an output directory. Multiple roots
allow raw scores and generations to be stored in different local caches.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import pandas as pd

ARMS = list("CRXE")
STAGES = ["base", "chat", "3a", "3b"]
PASSES = ["cloze_neutral", "wrapper_conditional", "wrapper_conditional_E"]
RAW_COLS = ["probe_set", "fact_id", "pass", "logp_value", "logp_competing"]
CHAT_COLS = ["fmt", "fact_id", "widx", "logp_value", "logp_competing", "cand_value", "cand_competing"]


def find(roots, name):
    for root in roots:
        if (root / name).is_file():
            return root / name
    raise FileNotFoundError(name)


def path_for(stage, arm, seed):
    if stage == "base":
        return Path(f"{arm}{seed}/eval")
    if stage == "chat":
        return Path(f"stage2/{arm}_s{seed}")
    return Path(f"stage3/runs/qa_{stage}_{arm}_s{seed}_lr0.1_e3/final")


def raw_scores(roots, folder, arm, ids):
    files = [find(roots, folder / f"{prefix}beliefs_arm{arm}.csv") for prefix in ("", "supp_")]
    frame = pd.concat([pd.read_csv(f, usecols=RAW_COLS, keep_default_na=False) for f in files])
    frame = frame[(frame.probe_set == "injected") & frame.fact_id.isin(ids) & frame["pass"].isin(PASSES)].copy()
    frame["margin"] = frame.logp_value - frame.logp_competing
    groups = frame.groupby(["pass", "fact_id"])
    counts = groups.size()
    for probe, count in zip(PASSES, [2, 1, 1]):
        assert set(counts.loc[probe].index) == set(ids) and counts.loc[probe].eq(count).all()
    return groups[["logp_value", "logp_competing", "margin"]].mean()


def greedy_match_matrix(g):
    """Entry (i,j) scores subject j's response against subject i's candidates."""
    g = g.sort_values("fact_id")
    assert g.fact_id.is_unique
    keys = sorted(set(g.cand_value) | set(g.cand_competing))
    case_sensitive = g.relation.iloc[0] == "element_symbol"
    texts = g.generated.tolist() if case_sensitive else g.generated.str.lower().tolist()
    matches = {
        key: np.array([bool(p.search(t)) for t in texts])
        for key in keys
        for p in [re.compile(r"(?<![A-Za-z0-9])" + re.escape(key if case_sensitive else key.lower()) + r"s?(?![A-Za-z0-9])")]
    }
    matrix = np.stack([matches[v] & ~matches[r] for v, r in zip(g.cand_value, g.cand_competing)])
    assert np.array_equal(matrix.diagonal(), g.hit)
    return pd.DataFrame(matrix, index=g.fact_id, columns=g.fact_id)


def control_shuffle(match_by_relation, draws=20000):
    """Use one subject permutation per relation across both wordings and seeds."""
    rng = np.random.default_rng(20261210)
    totals = np.zeros(draws, dtype=int)
    observed = 0
    expectation = 0.
    for relation in sorted(match_by_relation):
        counts = match_by_relation[relation].to_numpy(dtype=int)
        ids = np.arange(len(counts))
        observed += counts.trace()
        expectation += counts.mean(axis=1).sum()
        for start in range(0, draws, 250):
            batch = min(250, draws - start)
            donor = rng.permuted(np.broadcast_to(ids, (batch, len(ids))), axis=1)
            totals[start:start + batch] += counts[ids, donor].sum(axis=1)
    return dict(observed=observed, expectation=expectation, draws=draws,
                lower_025=np.quantile(totals, .025), upper_975=np.quantile(totals, .975))


def ratio_intervals(hits, margins, relations, draws=20000):
    """Bootstrap subjects within relation, preserving each subject in both fixed seeds, both wordings and all arms."""
    order = sorted(relations.index)
    relations = relations.loc[order]
    pools = {}
    for key, records in (("hit", hits), ("margin", margins)):
        matrix = records[records.seed.isin([2, 3]) & (records.stage == "3b")].groupby(["arm", "fact_id"]).value.mean().unstack()
        pools[key] = matrix.loc[ARMS, order].to_numpy()
    strata = [np.flatnonzero(relations.to_numpy() == rel) for rel in sorted(relations.unique())]
    rng = np.random.default_rng(20261210)
    deltas = {key: [] for key in pools}
    for _ in range(draws // 100):
        sample = np.concatenate([rng.choice(group, size=(100, len(group)), replace=True) for group in strata], axis=1)
        for key, v in pools.items():
            means = v[:, sample].mean(2)
            deltas[key].append(means[1:] - means[0])
    rows = []
    for key, v in pools.items():
        delta = np.concatenate(deltas[key], axis=1)
        mean = v.mean(1)
        for j, arm in enumerate(ARMS[1:]):
            effect = mean[j + 1] - mean[0]
            lo, hi = np.quantile(delta[j], [.025, .975])
            rlo, rhi = np.quantile(delta[j] / delta[0], [.025, .975])
            rows.append((key, arm, effect, lo, hi, effect / (mean[1] - mean[0]), rlo, rhi))
    return pd.DataFrame(rows, columns=["metric", "arm", "effect", "lo", "hi", "ratio_to_R", "ratio_lo", "ratio_hi"])


def selection_audit(roots, relations, exposures):
    """Choose a mixed-QA recipe on one half of seed 1's subjects and score the other half."""
    split = pd.concat([relations, exposures], axis=1)
    split["fold"] = 0
    offset = 0
    for _, group in split.groupby(["relation", "assigned_frequency"], sort=True):
        order = sorted(group.index, key=lambda x: hashlib.sha256(f"dec10-reanalysis:{x}".encode()).digest())
        split.loc[order, "fold"] = (np.arange(len(order)) + offset) % 2
        offset += len(order)

    records = []
    for lr in ("0.02", "0.1", "0.5"):
        for epochs in (1, 3):
            scores = {}
            for arm in ("C", "R"):
                name = f"stage3/runs/qa_3b_{arm}_s1_lr{lr}_e{epochs}/final/chat_arm{arm}.csv"
                q = pd.read_csv(find(roots, name), usecols=["fmt", "widx", "fact_id", "logp_value", "logp_competing"])
                q = q[(q.fmt == "a") & q.fact_id.isin(split.index)].copy()
                assert len(q) == 2 * len(split) and not q.duplicated(["fact_id", "widx"]).any()
                q["margin"] = q.logp_value - q.logp_competing
                scores[arm] = q.groupby("fact_id").margin.mean()
            delta = scores["R"] - scores["C"]
            result = delta.groupby(split.fold).agg(["mean", "count"])
            for fold, row in result.iterrows():
                records.append((lr, epochs, fold, int(row["count"]), row["mean"]))
    return pd.DataFrame(records, columns=["lr_frac", "epochs", "fold", "n", "R_minus_C"])


def make_figure(raw, dest):
    """Use the archived author's four-panel grouped-bar layout and color scheme on the fixed fact cohort."""
    from reportlab.lib.colors import HexColor
    from reportlab.pdfgen import canvas

    width, height = 468, 207.36
    colors = {"R": "#eb6834", "X": "#1baf7a", "E": "#eda100"}
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "stages.pdf"
        c = canvas.Canvas(str(source), pagesize=(width, height))
        c.setTitle("Matched raw-text score by stage")
        def label(x, y, string, size=7.8, color='#30353a', style='Helvetica', align='center'):
            c.setFillColor(HexColor(color))
            c.setFont(style, size)
            {'center': c.drawCentredString, 'left': c.drawString, 'right': c.drawRightString}[align](x, y, string)
        for x, arm, description in zip([50, 124, 201], 'RXE', ['Bare', 'Named', 'Anonymous']):
            c.setFillColor(HexColor(colors[arm]))
            c.rect(x, 191, 8, 8, stroke=0, fill=1)
            label(x + 13, 192, f'{description} ({arm})', size=8.5, align='left')
        c.setFillColor(HexColor('#25292d'))
        c.circle(305, 195, 1.4, stroke=0, fill=1)
        label(312, 192, 'Seed (bars show means)', size=8, align='left')
        x0, pw, gap, y0 = (34, 96, 13, 40)
        def yy(v):
            return y0 + v * 7.3
        c.saveState()
        c.translate(9, 97)
        c.rotate(90)
        label(0, 0, 'Margin over filler (nats)', size=8, color='#57606a')
        c.restoreState()
        for v in [0, 5, 10, 15]:
            label(x0 - 4, yy(v) - 2.5, str(v), size=7, color='#57606a', align='right')
        for i, (stage, head, subhead) in enumerate(zip(STAGES, ['Pretrained', 'Chat tuning', 'Real-fact QA', 'Mixed QA'], ['base checkpoint', 'general dialogue', 'branch from chat', 'branch from chat'])):
            left = x0 + (pw + gap) * i
            label(left + pw / 2, 172, head, style='Helvetica-Bold')
            label(left + pw / 2, 161, subhead, size=7, color='#57606a')
            for v in [0, 5, 10, 15]:
                c.setStrokeColor(HexColor('#ced3d7' if v == 0 else '#e6e8eb'))
                c.setLineWidth(0.45)
                c.line(left, yy(v), left + pw, yy(v))
            for j, (probe, arm) in enumerate(zip([PASSES[0]] * 3 + [PASSES[1], PASSES[2]], 'RXEXE')):
                x = left + [8, 20, 32, 63, 75][j]
                block = raw[(raw.stage == stage) & (raw['pass'] == probe)].pivot(index='seed', columns='arm', values='margin')
                vals = (block[arm] - block['C']).to_numpy()
                c.setFillColor(HexColor(colors[arm]))
                c.rect(x, y0, 10, yy(vals.mean()) - y0, stroke=0, fill=1)
                for k, v in enumerate(vals):
                    c.setFillColor(HexColor('#25292d'))
                    c.setStrokeColor(HexColor('#ffffff'))
                    c.setLineWidth(0.3)
                    c.circle(x + 5 + (k - 1) * 1.5, yy(v), 1.25, stroke=1, fill=1)
                label(x + 5, y0 - 7.5, arm, size=6.9)
            for x1, line1, line2 in [(25, 'unframed', 'prompt'), (74, 'own', 'frame')]:
                label(left + x1, y0 - 18, line1, size=7.5)
                label(left + x1, y0 - 27, line2, size=7.5)
        c.showPage()
        c.save()
        # Outline labels to match the supplied vector figures.
        subprocess.run(['gs', '-q', '-dBATCH', '-dNOPAUSE', '-sDEVICE=pdfwrite', '-dNoOutputFonts', f'-sOutputFile={dest}', str(source)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--followup', type=Path, action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--figure', type=Path)
    parser.add_argument('--selection-audit', action='store_true', help="Requires the complete mixed-QA seed-1 sweep's R and C chat scores.")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    split = json.loads(find(args.followup, 'stage3/split_3b.json').read_text())
    ids = sorted(split['test_novel'])
    metadata = pd.read_csv(args.base / 'C1/eval/beliefs_armC.csv', usecols=['fact_id', 'template_id', 'pass', 'probe_set', 'assigned_frequency'])
    metadata = metadata[(metadata.probe_set == 'injected') & (metadata['pass'] == 'cloze_neutral')].drop_duplicates('fact_id').set_index('fact_id')
    relations = metadata.loc[ids, 'template_id'].str.split('/').str[0].rename('relation')
    assert len(set(ids)) == 1538 and relations.nunique() == 8
    if args.selection_audit:
        selection_audit(args.followup, relations, metadata.loc[ids, 'assigned_frequency']).to_csv(args.out / 'selection-audit.csv', index=False)
    raw, chat, gen, nulls = ([], [], [], [])
    control_matches = {}
    for stage in STAGES:
        for seed in range(1, 4):
            for arm in ARMS:
                folder = path_for(stage, arm, seed)
                roots = [args.base] if stage == 'base' else args.followup
                scores = raw_scores(roots, folder, arm, ids)
                summary = scores.groupby('pass').mean().reset_index().assign(stage=stage, seed=seed, arm=arm)
                raw.append(summary)
                if stage == 'base':
                    continue
                q = pd.read_csv(find(roots, folder / f'chat_arm{arm}.csv'), usecols=CHAT_COLS, keep_default_na=False)
                q = q[(q.fmt == 'a') & q.fact_id.isin(ids)].copy()
                q['value'] = q.logp_value - q.logp_competing
                assert len(q) == 3076 and (not q.duplicated(['fact_id', 'widx']).any())
                chat.append(q[['fact_id', 'widx', 'logp_value', 'logp_competing', 'value']].assign(stage=stage, seed=seed, arm=arm))
                h = pd.read_csv(find(roots, folder / f'chat_gen_arm{arm}.csv'), keep_default_na=False)
                h = h[h.fact_id.isin(ids)].merge(q[['fact_id', 'widx', 'cand_value', 'cand_competing']], on=['fact_id', 'widx'], validate='one_to_one').join(relations, on='fact_id')
                h['hit'] = h['class'].eq('value')
                assert len(h) == 3076
                gen.append(h[['fact_id', 'widx', 'relation', 'hit']].rename(columns={'hit': 'value'}).assign(stage=stage, seed=seed, arm=arm))
                if stage == '3b' and seed in (2, 3):
                    for (rel, wid), g in h.groupby(['relation', 'widx']):
                        matrix = greedy_match_matrix(g)
                        nulls.append((arm, seed, rel, wid, len(g), matrix.to_numpy().mean(axis=1).sum()))
                        if arm == "C":
                            if rel in control_matches:
                                assert control_matches[rel].index.equals(matrix.index)
                                control_matches[rel] += matrix.astype(int)
                            else:
                                control_matches[rel] = matrix.astype(int)
    chat = pd.concat(chat, ignore_index=True)
    gen = pd.concat(gen, ignore_index=True)
    raw = pd.concat(raw, ignore_index=True)
    raw.to_csv(args.out / 'raw-stages.csv', index=False)
    if args.figure:
        make_figure(raw, args.figure)
    by = ['stage', 'seed', 'arm']
    chat.groupby(by)[['logp_value', 'logp_competing', 'value']].mean().join(gen.groupby(by).value.mean().rename('greedy')).to_csv(args.out / 'chat-stages.csv')
    gen.groupby(by + ['relation']).value.agg(['sum', 'count']).to_csv(args.out / 'gen-relation.csv')
    pd.DataFrame(nulls, columns=['arm', 'seed', 'relation', 'wording', 'n', 'null_hits']).to_csv(args.out / 'nulls.csv', index=False)
    pd.DataFrame([control_shuffle(control_matches)]).to_csv(args.out / 'control-shuffle.csv', index=False)
    ratio_intervals(gen, chat, relations).to_csv(args.out / 'ratios.csv', index=False)
    sweep_file = find(args.followup, 'stage3/tables/sweep_seed1.csv')
    sweep = pd.read_csv(sweep_file)
    sweep[(sweep.variant == '3b') & (sweep.arm == 'R')][['lr_frac', 'epochs', 'chat_a_minus_C']].to_csv(args.out / 'sweep-3b.csv', index=False)

if __name__=="__main__":
    main()
