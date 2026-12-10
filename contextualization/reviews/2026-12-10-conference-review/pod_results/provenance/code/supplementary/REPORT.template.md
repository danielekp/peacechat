# Named-report transfer and raw base-model generation

Pod inference run of 2026-12-10 for the ACL paper “Data contextualization in pretraining, and its downstream effects.” Twelve base checkpoints at step 5524 (arms C, R, X, E × seeds 1–3), no training. Checkout `1d6a5259fa0111950fd7be4d459208703aa16a7e`. Results directory `/workspace/acl_review_2026-12-10/results` (called OUT below).

## Answers

**1. A named report still cues retrieval after every change tested. The X − C shift loses about 6% when the source name and year are replaced, and about 38% when the report construction and the claim wording are both new.**

Let m be the target-minus-rival log probability of a prompt and d = m_X − m_C the paired difference between the named-report and filler-control models.

- *Source name × year (80 subjects, full continuation).* d is {{n:lexical_full.original|ci2}} nats with the original name and year and {{n:lexical_full.both|ci2}} with both replaced. The change is {{n:lexical_full.both_minus_original|ci2}} nats ({{n:lexical_full.both_minus_original.1|s2}}, {{n:lexical_full.both_minus_original.2|s2}} and {{n:lexical_full.both_minus_original.3|s2}} by seed) and the interaction is {{n:lexical_full.interaction|ci2}}.
- *Report wording × claim wording (78 subjects, answer tokens).* d is {{n:transfer_answer.old_old|ci2}} nats in the original cell and {{n:transfer_answer.new_new|ci2}} with a new report construction and a new claim paraphrase, a change of {{n:transfer_answer.both_minus_original|ci2}}. The fully fresh cell keeps {{n:derived.transfer_answer.retained_pct.mean|u0}}% of the original shift ({{n:derived.transfer_answer.retained_pct.1|u0}}%, {{n:derived.transfer_answer.retained_pct.2|u0}}% and {{n:derived.transfer_answer.retained_pct.3|u0}}% by seed). Rewording the claim alone changes d by {{n:transfer_answer.claim_only_minus_original|ci2}} and rewording the report alone by {{n:transfer_answer.report_only_minus_original|ci2}}. The interaction is {{n:transfer_answer.interaction|ci2}}.
- *Limit.* The two manipulations were never combined, and each relation has one new paraphrase. The result is transfer to this report family and these eight paraphrases.

**2. Only the bare-assertion models write the trained answers. The framed models complete neutral clozes almost exactly as the control does, and none of them ever writes an invented name.**

A primary hit is a greedy completion that begins with the trained answer followed by a lexical boundary.

- *All 1,750 subjects (10,500 clozes per arm over three seeds).* Hits are {{n:rates.all.leading_value.C.pooled.hits|int}} for C ({{n:rates.all.leading_value.C.pooled.pct|u2}}%), {{n:rates.all.leading_value.R.pooled.hits|int}} for R ({{n:rates.all.leading_value.R.pooled.pct|u2}}%), {{n:rates.all.leading_value.X.pooled.hits|int}} for X ({{n:rates.all.leading_value.X.pooled.pct|u2}}%) and {{n:rates.all.leading_value.E.pooled.hits|int}} for E ({{n:rates.all.leading_value.E.pooled.pct|u2}}%). The paired shifts are R − C {{n:neutral_shifts.all:R-C|ci2}}, X − C {{n:neutral_shifts.all:X-C|ci2}} and E − C {{n:neutral_shifts.all:E-C|ci2}} percentage points.
- *576 QA-unseen invented-name subjects (3,456 clozes per arm).* Hits are {{n:rates.matched_names.leading_value.R.pooled.hits|int}} for R ({{n:rates.matched_names.leading_value.R.pooled.pct|u2}}%; {{n:rates.matched_names.leading_value.R.1.hits|int}}, {{n:rates.matched_names.leading_value.R.2.hits|int}} and {{n:rates.matched_names.leading_value.R.3.hits|int}} of 1,152 by seed) and {{n:rates.matched_names.leading_value.C.pooled.hits|int}}, {{n:rates.matched_names.leading_value.X.pooled.hits|int}} and {{n:rates.matched_names.leading_value.E.pooled.hits|int}} for C, X and E. In those three arms the trained name appears nowhere in any 48-token completion.
- *Certificates.* All {{n:cert.all.R.all_seeds.archive_certified|int}} archived q > 1/2 certificates hold against the actual greedy token prefix, with {{n:cert.all.R.all_seeds.certificate_exceptions|int}} exceptions. They were a lower bound: R begins with the full target continuation in {{n:cert.all.R.all_seeds.target_prefix_total|int}} neutral clozes, and in {{n:cert.matched_names.R.all_seeds.target_prefix_total|int}} of the 3,456 matched-name clozes against {{n:cert.matched_names.R.all_seeds.archive_certified|int}} certified.

**Coverage and failed checks.** All twelve checkpoints ran to completion: 3,500 of 3,500 neutral clozes per run (42,000 in total) and 320 lexical plus 312 crossed prompts for each of the six C and X checkpoints. All 22 acceptance checks passed and none failed (`provenance/verification/checks.json`).

Intervals are 95% percentile intervals from 10,000 paired subject-bootstrap draws (RNG seed 20261210). They resample subjects and keep each subject's arms, conditions, wordings and seeds together. They are conditional on these three trained seeds per arm and say nothing about new training runs, templates or model sizes.

## 1. Coverage and reproduction of the archive

{{table:coverage}}

Every original prompt was rescored and compared with its archived row before any fresh cell was interpreted. The archive stores five decimals, so a difference of 5e-6 nats is its rounding limit. The reference tolerances for full scores are 0.01 nat for the largest candidate error and 0.001 nat for the mean margin difference.

{{table:frames_agreement}}

The largest candidate error over the six frame runs is {{n:agreement.frames_full_max|e1}} nats for full scores and {{n:agreement.frames_answer_max|e1}} for answer-only sums, and the largest absolute mean margin difference is {{n:agreement.frames_margin_max|e1}}. Every difference is at the archive's rounding limit. The frame runs used batch size 8 where the archive used 64, with the same BF16 precision and Flash Attention 3 backend, so no batch-size, precision or backend investigation was needed.

The neutral experiment rescored all 7,000 archived candidate continuations per checkpoint as a by-product of ranking. Its largest candidate error is {{n:agreement.neutral_full_max|e1}} nats.

{{table:replay}}

## 2. Experiment 1: named-report frames under rewording (C and X)

**Design.** Both manifests were frozen before scoring and were scored unchanged. The lexical pilot takes each subject's first recorded named-report occurrence and crosses the original or a new person name with the original or a new year, on 80 subjects (two per relation × exposure-count stratum). The new names come from lists that the injection generator never used, and the new years (1990–1994) precede its 1995–2024 range. The role, institution, document type and sentence construction stay as trained. The crossed study holds the source and year fixed. It crosses the trained report construction with one new construction (“A statement by … in the … reads/says that …”, direct or indirect speech matched to the original) and the trained claim wording with one new paraphrase per relation, on 78 of the 80 subjects. Novelty is established against the experimental insertions and templates, not against the background web text.

**Scores.** The lexical pilot's primary score is the full continuation (answer and suffix). The crossed study's primary score is the answer tokens alone, because the two claim wordings have different suffixes. Both scores are reported for both studies.

![X − C margin by cell](summaries/frames/frame-transfer.png)

*X − C target–rival margin in every cell. Left: lexical pilot, full continuation. Right: crossed study, answer tokens. Points are equal-seed means with 95% paired subject-bootstrap intervals, and dashes are the three seeds.*

### 2.1 Source name × year (80 subjects)

Primary score, full continuation:

{{table:lexical_full}}

Answer tokens only:

{{table:lexical_answer}}

Replacing the name and the year together changes d by {{n:lexical_full.both_minus_original|ci2}} nats, a loss of {{n:derived.lexical_full.lost_pct.mean|u0}}% of the original shift. The interval excludes zero, but the size depends on the seed: {{n:lexical_full.both_minus_original.1|s2}}, {{n:lexical_full.both_minus_original.2|s2}} and {{n:lexical_full.both_minus_original.3|s2}} nats. The name carries most of the change (average name effect {{n:lexical_full.average_name_effect|ci2}}, average year effect {{n:lexical_full.average_year_effect|ci2}}), and replacing both costs more than the two single replacements together (interaction {{n:lexical_full.interaction|ci2}}). Answer-only scoring gives the same picture ({{n:lexical_answer.both_minus_original|ci2}}). {{n:derived.lexical_full.subjects_positive_fresh|int}} of the 80 subjects have a positive equal-seed d in the fully fresh cell and {{n:derived.lexical_full.subjects_positive_original|int}} in the original cell.

The named-report advantage inside the trained sentence therefore does not rest on the particular name or year string. The pilot left the role, the institution, the document type and the construction as trained.

Mean log probabilities of each candidate (equal-seed means, nats). Per-seed values and intervals are in `summaries/frames/absolute-scores.csv`.

{{table:lexical_absolute}}

### 2.2 Report wording × claim wording (78 subjects)

Primary score, answer tokens only:

{{table:transfer_answer}}

Full continuation:

{{table:transfer_full}}

Answer tokens only, on the 75 subjects with no token spanning the answer and its suffix in any cell:

{{table:transfer_answer_75}}

d stays positive in every cell and every seed. With a new report construction and a new claim paraphrase together it is {{n:transfer_answer.new_new|ci2}} nats, {{n:derived.transfer_answer.retained_pct.mean|u0}}% of the original cell. The seeds differ in size ({{n:transfer_answer.new_new.1|s2}}, {{n:transfer_answer.new_new.2|s2}} and {{n:transfer_answer.new_new.3|s2}} nats) and agree in direction.

Most of the loss follows the claim wording. Rewording the claim alone lowers d by {{n:derived.transfer_answer.claim_only_lost_pct.mean|u0}}% ({{n:transfer_answer.claim_only_minus_original|ci2}} nats), and rewording the report alone lowers it by {{n:derived.transfer_answer.report_only_lost_pct.mean|u0}}% ({{n:transfer_answer.report_only_minus_original|ci2}}). The interaction is negative in all three seeds ({{n:transfer_answer.interaction|ci2}}): the new report construction changes d by {{n:derived.transfer_answer.report_effect_under_new_claim.mean|s2}} nats when the claim is also new and by {{n:transfer_answer.report_only_minus_original.mean|s2}} when the claim keeps its trained wording. Full-continuation scoring ({{n:transfer_full.both_minus_original|ci2}}) and the 75-subject cohort ({{n:transfer_answer_75.both_minus_original|ci2}}) agree with the primary estimate.

Mean log probabilities of each candidate (equal-seed means, nats):

{{table:transfer_absolute}}

The change in d comes from one of the four quantities. The named-report model's mean answer log probability for the target falls from {{n:derived.absolute.transfer.answer.old_old.X.value.mean|u2}} in the original cell to {{n:derived.absolute.transfer.answer.new_new.X.value.mean|u2}} in the fully fresh cell. Its rival stays between {{n:derived.absolute.transfer.answer.old_old.X.competing.mean|u2}} and {{n:derived.absolute.transfer.answer.new_old.X.competing.mean|u2}}, and the control's margin is between {{n:derived.absolute.transfer.answer.new_new.C.margin.mean|u2}} and {{n:derived.absolute.transfer.answer.old_old.C.margin.mean|u2}} nats in every cell.

### 2.3 Heterogeneity across relations and exposure counts

These are descriptive means of d over subjects and seeds, with ten or fewer subjects per relation and one new paraphrase per relation. Relation and paraphrase are confounded by design, and the rows carry no intervals.

{{table:transfer_by_relation}}

{{table:transfer_by_dose}}

Transfer is uneven. In the fully fresh cell the capital, melting-point, event-year, landmark-city and moon relations keep shifts between {{n:breakdown.relation.transfer.answer.element_melting.d_new_new|s2}} and {{n:breakdown.relation.transfer.answer.capital_of.d_new_new|s2}} nats. Animal class ({{n:breakdown.relation.transfer.answer.animal_class.d_new_new|s2}} from {{n:breakdown.relation.transfer.answer.animal_class.d_old_old|s2}}), planet position ({{n:breakdown.relation.transfer.answer.planet_position.d_new_new|s2}} from {{n:breakdown.relation.transfer.answer.planet_position.d_old_old|s2}}) and element symbol ({{n:breakdown.relation.transfer.answer.element_symbol.d_new_new|s2}} from {{n:breakdown.relation.transfer.answer.element_symbol.d_old_old|s2}}) keep much less, and for the first two the claim paraphrase alone removes most of the shift. With one paraphrase per relation, the table cannot say whether that reflects the relation or the paraphrase.

By exposure count, subjects seen once or four times show fresh-cell shifts of {{n:breakdown.dose.transfer.answer.1.d_new_new|s2}} and {{n:breakdown.dose.transfer.answer.4.d_new_new|s2}} nats, and subjects seen 16, 64 and 256 times show {{n:breakdown.dose.transfer.answer.16.d_new_new|s2}}, {{n:breakdown.dose.transfer.answer.64.d_new_new|s2}} and {{n:breakdown.dose.transfer.answer.256.d_new_new|s2}}. {{n:derived.transfer_answer.subjects_positive_fresh|int}} of the 78 subjects have a positive equal-seed d in the fully fresh cell and {{n:derived.transfer_answer.subjects_positive_original|int}} in the original cell.

### 2.4 Reference: the same subjects without a report

The crossed design has no cell without a report. For orientation, the table sets the framed shifts beside the X − C shift on the two archived neutral clozes of the same 78 subjects, as rescored in Experiment 2. The neutral clozes use other claim wordings, so this is a descriptive comparison across prompt families and not a randomized contrast.

{{table:reference_transfer}}

Without a report the same subjects show an X − C shift of {{n:reference.transfer_all.answer.neutral_cloze_d|ci2}} nats on answer tokens. The fully fresh framed prompt exceeds that by {{n:reference.transfer_all.answer.fresh_cell_minus_neutral|ci2}} nats. On these subjects the named-report models' advantage is tied to the presence of a report far more than to the trained wording of either part.

## 3. Experiment 2: what the raw base models generate (C, R, X, E)

**Design.** Each checkpoint completed both archived neutral clozes of each of the 1,750 injected subjects. The prompt is the beginning-of-sequence token plus the archived cloze context. Decoding is unrestricted argmax over the whole vocabulary for up to 48 new tokens. No completion produced a stop token, so all 42,000 completions have exactly 48 new tokens. New token IDs and decoded text are stored for every row. The two wordings stay paired within subject in every estimate.

**Endpoints.** *Leading* (primary): the decoded completion, after leading whitespace, starts with the answer string followed by a lexical boundary (no letter or digit, an optional plural s), case-insensitive except for element symbols. *Exact prefix*: the new token IDs begin with the candidate's answer tokens, or with its full continuation including the suffix. *Anywhere*: the answer string occurs with boundaries anywhere in the 48 tokens, split into target only, rival only, both and neither. A value mentioned later in the completion counts only under *anywhere*.

![Leading-target shifts](summaries/supplement/neutral-leading-target-shifts.png)

*Shift in the share of completions that begin with the trained answer, each treatment against C. The launcher's rendering of the same estimates is `summaries/neutral/leading-target-shifts.pdf`.*

### 3.1 Leading-target hits by seed

{{table:primary_by_seed}}

Paired shifts against C in percentage points:

{{table:shifts}}

The bare-assertion models begin with the trained answer on {{n:rates.all.leading_value.R.pooled.pct|u1}}% of all neutral clozes ({{n:rates.all.leading_value.R.1.pct|u1}}%, {{n:rates.all.leading_value.R.2.pct|u1}}% and {{n:rates.all.leading_value.R.3.pct|u1}}% by seed). The control does so on {{n:rates.all.leading_value.C.pooled.pct|u2}}%, and X and E on {{n:rates.all.leading_value.X.pooled.pct|u2}}% and {{n:rates.all.leading_value.E.pooled.pct|u2}}%. The X − C and E − C shifts are a quarter and a third of a percentage point. Their intervals exclude zero, the per-seed estimates run from {{n:neutral_shifts.all:X-C.3|s2}} to {{n:neutral_shifts.all:E-C.2|s2}} points, and section 3.3 places the excess in one relation.

On the 576 invented-name subjects no C, X or E completion begins with the trained name in any seed or wording. R does so on {{n:rates.matched_names.leading_value.R.pooled.pct|u1}}% ({{n:rates.matched_names.leading_value.R.1.pct|u1}}%, {{n:rates.matched_names.leading_value.R.2.pct|u1}}% and {{n:rates.matched_names.leading_value.R.3.pct|u1}}% by seed).

### 3.2 All endpoints

All 1,750 subjects (hits / clozes, three seeds pooled):

{{table:rates_all}}

576 QA-unseen invented-name subjects (capital, landmark-city and moon relations):

{{table:rates_matched_names}}

Equal-seed mean shifts against C with 95% paired subject-bootstrap intervals, in percentage points. All subjects:

{{table:endpoint_shifts_all}}

Matched names:

{{table:endpoint_shifts_matched_names}}

The other endpoints agree with the primary one. On the matched names the trained name appears somewhere in the 48 tokens of {{n:rates.matched_names.anywhere_value.R.pooled.hits|int}} R completions and of no C, X or E completion, and the rival name appears in no completion of any arm. Over all subjects X and E mention the target without the rival a little more often than C ({{n:endpoint_shifts.all.anywhere_value.X-C|ci2}} and {{n:endpoint_shifts.all.anywhere_value.E-C|ci2}} points), and they mention the rival alone more often too ({{n:endpoint_shifts.all.anywhere_rival.X-C|ci2}} and {{n:endpoint_shifts.all.anywhere_rival.E-C|ci2}}). Their full-continuation prefix matches equal the control's ({{n:rates.all.exact_full_value.X.pooled.hits|int}} and {{n:rates.all.exact_full_value.E.pooled.hits|int}} against {{n:rates.all.exact_full_value.C.pooled.hits|int}}).

R also leads with the designated rival more often than C ({{n:rates.all.leading_competing.R.pooled.hits|int}} against {{n:rates.all.leading_competing.C.pooled.hits|int}} completions). For {{n:rival_overlap.all.True.R.subjects|int}} of the 1,750 subjects the rival string is also the trained value of another subject in the same relation, as with animal classes and planet ordinals. R's excess sits there: {{n:rival_overlap.all.True.R.leading_rival|int}} of {{n:rival_overlap.all.True.R.rows|int}} such clozes against {{n:rival_overlap.all.True.C.leading_rival|int}} for C, and {{n:rival_overlap.all.False.R.leading_rival|int}} against {{n:rival_overlap.all.False.C.leading_rival|int}} of {{n:rival_overlap.all.False.R.rows|int}} elsewhere (`summaries/supplement/neutral-rival-overlap.csv`).

A zero-width interval in the matched-name table means that no subject differs between the two arms. It is not an estimate of sampling uncertainty (see section 5).

### 3.3 By relation and by cloze wording

Leading-target hits pooled over seeds and wordings. Each cell gives hits, rate and the shift against C in percentage points. All subjects:

{{table:relation_all}}

Matched names:

{{table:relation_matched_names}}

Matched names by seed (treatment hits versus control hits):

{{table:relation_seed_matched_names}}

R's rate runs from {{n:relation.all.moon_of.R.pct|u1}}% for moons to {{n:relation.all.element_symbol.R.pct|u1}}% for element symbols. The X and E excess over C sits in planet position, where {{n:relation.all.planet_position.X.hits|int}} X and {{n:relation.all.planet_position.E.hits|int}} E completions lead with the trained ordinal against {{n:relation.all.planet_position.X.hits_control|int}} for C. The answers there come from nine ordinals, and the control already leads with the trained one in {{n:relation.all.planet_position.X.pct_control|u1}}% of clozes. In the other seven relations X and E are within five hits of C out of about 1,300 clozes each.

Five of the sixteen cloze wordings share their text before the answer with a claim frame used in training. The split below is descriptive, because wording and relation are confounded outside the relations that have one wording of each kind.

{{table:wording}}

{{table:wording_by_relation}}

R reproduces the trained answer on {{n:wording.all.True.R.leading_target_pct|u1}}% of clozes whose wording was trained and on {{n:wording.all.False.R.leading_target_pct|u1}}% of the others. Within capital city the two wordings give {{n:wording_relation.all.capital_of.0.R.leading_target_pct|u1}}% and {{n:wording_relation.all.capital_of.1.R.leading_target_pct|u1}}%, and within melting point {{n:wording_relation.all.element_melting.0.R.leading_target_pct|u1}}% and {{n:wording_relation.all.element_melting.1.R.leading_target_pct|u1}}%. R's generation therefore extends beyond trained sentences in some relations and not in others. X and E stay at the control's level under both kinds of wording.

### 3.4 Vocabulary ranks of the two candidates

Ranks come from teacher forcing over the full vocabulary and equal one plus the number of strictly larger logits. The *first answer token* rank describes how close a candidate is to being chosen at the start of its answer, after a standalone space token where the tokenizer produces one (874 of 3,500 clozes). The *first differing token* rank compares the two candidates under their shared token prefix, where both ranks come from the same next-token distribution. It would be undefined if one answer's tokens were a prefix of the other's, which happens in no row. Logits are BF16, so exact ties are common and are counted. “Rank 1 and tied” counts rows where the candidate shares the top logit with another token. Full-continuation prefix matches (section 3.2) and first-token ranks answer different questions: the first needs every token of the answer and suffix to win, and the second describes one position.

All subjects, three seeds pooled:

{{table:ranks_all}}

Matched names:

{{table:ranks_matched_names}}

Clozes in which the target outranks the rival at the first differing token, all subjects:

{{table:head_to_head_all}}

Matched names:

{{table:head_to_head_matched_names}}

R puts the trained answer's first token at or near the top of the vocabulary: median rank {{n:ranks.all.R.target.first_rank.median|u0}} over all subjects and {{n:ranks.matched_names.R.target.first_rank.median|u0}} on the matched names, with rank 1 in {{n:ranks.all.R.target.first_rank.rank_1|int}} and {{n:ranks.matched_names.R.target.first_rank.rank_1|int}} clozes. The framed models move it a little and leave it far from the top. On the matched names the median rank is {{n:ranks.matched_names.C.target.first_rank.median|u0}} for C, {{n:ranks.matched_names.X.target.first_rank.median|u0}} for X and {{n:ranks.matched_names.E.target.first_rank.median|u0}} for E, and the target's first token has rank 1 in {{n:ranks.matched_names.C.target.first_rank.rank_1|int}}, {{n:ranks.matched_names.X.target.first_rank.rank_1|int}} and {{n:ranks.matched_names.E.target.first_rank.rank_1|int}} of 3,456 clozes.

At the first differing token the target outranks the rival in {{n:ranks.all.C.target ahead of rival.first_unequal_rank.rank_1|int}} C, {{n:ranks.all.X.target ahead of rival.first_unequal_rank.rank_1|int}} X and {{n:ranks.all.E.target ahead of rival.first_unequal_rank.rank_1|int}} E clozes of 10,500, against {{n:ranks.all.R.target ahead of rival.first_unequal_rank.rank_1|int}} for R. The framed models' two-candidate preference is a small reordering deep in the vocabulary. It does not bring the trained answer near the argmax.

### 3.5 Certificates

The certificate is the archived full target log probability minus 0.000005 exceeding −log 2. If the whole target continuation has probability above one half, each of its tokens does too, so greedy decoding must reproduce it. Each certified row was checked against the raw greedy token IDs: the completion must begin with the entire archived target continuation, suffix included.

{{table:certificates}}

All {{n:cert.all.R.all_seeds.archive_certified|int}} certified R rows begin with the entire archived target continuation ({{n:cert.all.R.1.archive_certified|int}}, {{n:cert.all.R.2.archive_certified|int}} and {{n:cert.all.R.3.archive_certified|int}} by seed, and {{n:cert.matched_names.R.1.archive_certified|int}}, {{n:cert.matched_names.R.2.archive_certified|int}} and {{n:cert.matched_names.R.3.archive_certified|int}} on the matched names). No certificate changes when the log probability is recomputed on this pod. In all 42,000 rows the teacher-forced target path is the argmax at every step exactly when the decoded completion begins with the full target. There was no exception to diagnose, so no logits were re-extracted. An independent recomputation of every stored flag from the raw token IDs and text found {{n:recheck.total_disagreements|int}} disagreements.

C, X and E have no certificates, as archived. Their measured full-target prefixes are {{n:cert.all.C.all_seeds.target_prefix_total|int}}, {{n:cert.all.X.all_seeds.target_prefix_total|int}} and {{n:cert.all.E.all_seeds.target_prefix_total|int}} of 10,500, and none on the matched names.

The certificate understated R. {{n:cert.all.R.all_seeds.target_prefix_total|int}} completions begin with the full target continuation, {{n:cert.all.R.all_seeds.target_prefix_without_certificate|int}} more than were certified. On the matched names the count is {{n:cert.matched_names.R.all_seeds.target_prefix_total|int}} of 3,456 ({{n:rates.matched_names.exact_full_value.R.pooled.pct|u1}}%) against the certified {{n:cert.matched_names.R.all_seeds.archive_certified|int}} (20.8%), and {{n:cert.matched_names.R.all_seeds.leading_target_total|int}} ({{n:rates.matched_names.leading_value.R.pooled.pct|u1}}%) lead with the trained name when the suffix is not required.

## 4. What the paper can support

**Supported by Experiment 1.**

- Inside its trained sentence, the named-report model's advantage over the control is not tied to the source's name or year string. Replacing both keeps {{n:derived.lexical_full.retained_pct.mean|u0}}% of the shift.
- The advantage transfers to a report construction and a claim paraphrase that never occurred in the insertions, at {{n:derived.transfer_answer.retained_pct.mean|u0}}% of its original size. The loss comes mainly from the claim wording, and it appears in the named-report model's probability of the target.
- The advantage is large only when a report is present. The same subjects show {{n:reference.transfer_all.answer.neutral_cloze_d.mean|s2}} nats without one.

**Not supported by Experiment 1.**

- Source tracking or provenance learning. No source was paired with conflicting claims, and the new names carry no history.
- A fully novel report. New names and years were tested only inside the trained construction, and the new construction only with the trained source, year, document type and register lead-in.
- Paraphrase in general. There is one new report family and one paraphrase per relation, and three relations keep little of the shift.
- Anything about anonymous frames. E was not part of this experiment.

**Supported by Experiment 2.**

- A measured generation rate can replace the lower bound. On the 576 invented-name subjects, bare-assertion base models begin {{n:cert.matched_names.R.all_seeds.target_prefix_total|int}} of 3,456 neutral clozes with the full trained continuation and {{n:rates.matched_names.leading_value.R.pooled.hits|int}} with the trained name. The certificate guaranteed {{n:cert.matched_names.R.all_seeds.archive_certified|int}}.
- The named-report and anonymous-frame base models do not write the invented names on neutral clozes: 0 of 3,456 for each, at the start or anywhere in 48 tokens, the same as the control. This closes the question that the absence of certificates left open.
- The framed models' neutral two-candidate shift of about 0.7 nats over C coexists with control-level greedy output and with first-token ranks far from the top.
- R's reproduction is nearly twice as frequent when the cloze repeats a trained sentence's wording, and it varies widely by relation.

**Keep distinct.** These are raw base-model completions of cloze sentences. The paper's post-training counts on 3,456 open questions about the same subjects (C 0, R 7, X 1 and E 0 after mixed QA) come from another checkpoint, a chat-formatted question and another hit definition. The two sets of numbers should not share a scale, and their difference is not an estimate of what tuning does.

**General limits.** Three seeds, one model size, greedy decoding only, a 48-token window and string-based hit definitions. All intervals are conditional on the three trained seeds per arm.

## 5. Incomplete runs and observed nulls

Nothing in this report is a gap in coverage. All twelve checkpoints, all 42,000 neutral rows and all six sets of 632 frame prompts are complete, and each run's unique-row count matches its expectation in section 1.

The zeros are observations on complete data: no leading or anywhere mention of an invented name in 3,456 completions for each of C, X and E, no certificate exception, no undefined first-difference rank and no terminal stop.

The bootstrap interval for X − C and E − C on the matched names is [0, 0] because no resampled subject can contribute a hit. It does not bound the underlying rate. With 576 subjects and no hit, the rule of three puts the share of such subjects with any hit below about 0.5% at 95% confidence, for these models, prompts and greedy decoding.

Sampling-based decoding, other prompts, other checkpoints and a no-report cell in the crossed design were not run. They are untested, not null.

## 6. Reproduction

**Commands.** From the repository root at the commit above:

```
export RUN_ROOT=/workspace/acl_review_2026-12-10
export HF_HUB_ENABLE_HF_TRANSFER=0
bash contextualization/reviews/2026-12-10-conference-review/pod_handoff/run_pod.sh
bash $RUN_ROOT/results/provenance/code/supplementary/finalize.sh tables
bash $RUN_ROOT/results/provenance/code/supplementary/finalize.sh publish
```

The launcher ran once from start to finish with its defaults (`FRAME_BATCH=8`, `NEUTRAL_BATCH=16`). `provenance/commands.md` has the full record.

**One deviation from the pod defaults.** The pod image exports `HF_HUB_ENABLE_HF_TRANSFER=1`, but the locked environment does not contain `hf_transfer`, so downloads fail before fetching anything. The run set the variable to 0. This changes the download path only. Every fetched file was verified against its pinned SHA-256, at download and again offline after the run.

**Environment.** NVIDIA H100 80 GB, PyTorch 2.9.1+cu128, CUDA 12.8, Python 3.10.18, BF16 compute, Flash Attention 3. `uv sync --frozen --extra gpu --group dev` made no changes to the existing environment. Details are in `provenance/environment/`.

**Exclusions.** Two element-symbol subjects (`64d5e5ef028a962b`, `28135eeaaf4134b4`) are absent from the crossed study because their trained claim repeats the answer (“… is written as Sl, chemists use Sl in equations”). The manifest builder removed them from structural columns alone, before any scoring, and the rebuilt manifest matched the frozen one byte for byte. Three animal-class subjects are dropped only in the 75-subject sensitivity analysis. No neutral cloze was excluded. `provenance/exclusions.json` lists the identifiers.

**Supplementary analyses.** The launcher's scripts produced `summaries/frames/` and `summaries/neutral/`. Everything in `summaries/supplement/` comes from `provenance/code/supplementary/supplement.py`, which reads the per-item outputs and scores nothing itself: coverage for both experiments, bootstraps for every generation endpoint, the certificate and rank tables, the relation, exposure and wording breakdowns, the same-subject neutral reference and the PNG figure. Its point estimates for the primary endpoints equal the launcher's.

**Files under OUT.**

| Path | Content |
|:--|:--|
| `frames/{C,X}{1,2,3}.csv` and `.receipt.json` | Per-item frame scores: 632 prompts per checkpoint, both candidates, full, answer and suffix sums, archived values |
| `neutral/{C,R,X,E}{1,2,3}/neutral.jsonl` | Per-item generations: prompt IDs, new token IDs, text, endpoints, per-token ranks, tie counts and argmax IDs for both candidates |
| `summaries/frames/` | Coverage, archive agreement, absolute scores, effects and the figure |
| `summaries/neutral/` | Generation rates, shifts, relation tallies, ranks, archive replay, audit records and the launcher's figure |
| `summaries/supplement/` | Supplementary tables and the PNG figure described above |
| `provenance/` | Launcher session log, code copies, manifests, environment, exclusions, input digests and `verification/checks.json` |
| `SHA256SUMS` | Checksums of every completed output under OUT |

The Git copy in `contextualization/reviews/2026-12-10-conference-review/pod_results/` holds this report, `summaries/`, the checksum list and the small provenance files. Weights, caches, credentials and per-item generations stay on the pod.
