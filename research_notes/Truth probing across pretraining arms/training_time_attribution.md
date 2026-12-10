# Training-time source attribution, source reliability and format-bound knowledge (annotated bibliography, coverage through 2026-11-17)

Verification legend used in every entry:

- **[FT]** = I read the full text (PDF or HTML downloaded from the source) and the quoted or numeric details come from it.
- **[ABS]** = only the arXiv record (title, authors, dates, comment field, abstract) was checked through the arXiv API. Findings are paraphrased from the abstract; nothing deeper was read.
- **[SUM]** = read only through an automated page summary, so wording may be inexact.
- Venue is given only when a primary record states it (arXiv comment field, the PDF itself, or the reference list of a paper I read in full). Otherwise it says "venue not verified". A bulk venue lookup in a bibliography database failed (the service returned a bot-check page), so no venue in this file comes from it.

## 1. Where is the contextualization idea stated, and has anyone tested it empirically?

### Takeaway
The idea appears without the name in Bengio et al. 2025 (§2.5.4, §3 opening, §3.6.4: "someone wrote X" is observed, "X is true" is a latent cause), is named "contextualization" in LawZero's 2026 overview (§3) and is formalized as "epistemic contextualization" in arXiv:2606.29657 (Def. 3.22). I found no published empirical test of it by LawZero or anyone else; the 2026 formal paper says contextualization is specified "solely at the level of requirements" and lists its empirical validation as future work.

### Cited Findings

**Bengio et al. 2025, the original statement (the word "contextualization" does not occur anywhere in the paper).** [FT]
- Exact title: "Superintelligent Agents Pose Catastrophic Risks: Can Scientist AI Offer a Safer Path?" Authors: Yoshua Bengio, Michael Cohen, Damiano Fornasiere, Joumana Ghosn, Pietro Greiner, Matt MacDermott, Sören Mindermann, Adam Oberman, Jesse Richardson, Oliver Richardson, Marc-Antoine Rondeau, Pierre-Luc St-Charles, David Williams-King. arXiv:2502.15657, dated 2025-02-21 (online 2025-02-24). Preprint. — [arXiv abs](https://arxiv.org/abs/2502.15657)
- §2.5.4 "The importance of latent knowledge and calibration": "We are less interested in whether someone would say X, than whether X is true. Only predicting variables that are observed directly in the data is not sufficient. Suppose that we encounter the sentence “AI will never surpass humans” in the training data. We cannot consider it true just because someone wrote it." — [arXiv HTML](https://arxiv.org/html/2502.15657)
- §3 (opening of "A research plan leading to safer advanced AI: Scientist AI"): "it is designed to distinguish between the underlying truth of a statement, which is what we ultimately care about, and the verbalization of that statement by (typically human) agents, who can lie or be misguided. We directly observe the verbalized statement but not whether they are really true, which is therefore treated as a latent, unobserved cause." — [arXiv HTML](https://arxiv.org/html/2502.15657)
- §3.6.4 "Interpretability and the ELK challenge" (the key passage): "it remains valid to say “someone wrote X” if a statement X appears in the corpus, regardless of whether X is true. Distinguishing truth from textual occurrence can be done by having the inference machine view X as a latent cause of the observed claim “someone wrote X,” while also discovering other relevant causes (e.g., the author’s intentions)." and "statements of the form “someone wrote X” remain distinct from assertions like “X is true,” allowing the inference machine to compute the probability that X is actually true, separate from the factors explaining why X was written." — [arXiv HTML](https://arxiv.org/html/2502.15657)
- Why it matters: this is the claim under test; note that it is stated for a Bayesian latent-variable inference machine, not for plain next-token pretraining on re-worded text, which is what the four-arm experiment implements.

**Fornasiere et al. 2026, where the term "contextualization" is introduced.** [FT]
- Exact title: "The Scientist AI: Safe by Design, by Not Desiring". Authors: Damiano Fornasiere*, Oliver Richardson*, Gaël Gendron, Iulian Serban, Yoshua Bengio (LawZero). LawZero publication page dated "05 02 2026" (site uses DD MM YYYY, so 5 February 2026); the PDF I read is dated May 22, 2026. No arXiv ID on the page. Non-technical overview, not peer reviewed. — [LawZero page](https://lawzero.org/en/publication/scientist-ai-safe-design-not-desiring), [PDF](https://lawzero.org/sites/default/files/publications/81/safetyargumentblogpost_2.pdf)
- Abstract: "Two key ingredients are (i) contextualization, a transformation of the training data that disentangles facts from statements about such facts (e.g., opinions), and (ii) consequence invariance". — [PDF](https://lawzero.org/sites/default/files/publications/81/safetyargumentblogpost_2.pdf)
- §3 "Truth and Context" (definition): "Even a statement that is biased or false contains something true, namely, that it occurred, made by a particular source, at a particular time, in a particular context." ... "Likewise, “the Sun revolves around the Earth” is false; that Ptolemy wrote as much is not. We call this approach contextualization: a transformation of the training data that makes the epistemic provenance of claims explicit by attributing sources. In doing so, the truth of the original statement becomes a latent variable to be inferred from patterns of evidence". — [PDF](https://lawzero.org/sites/default/files/publications/81/safetyargumentblogpost_2.pdf)
- §3, the empirical prediction that the four-arm experiment tests most directly: "consider what would happen if the Internet were flooded with text saying “the Earth is flat”. Absent a post-training fix, training on this data leads to models that claim the Earth to be flat. What’s worse, each instance of “the Earth is flat” that appears in the pre-training corpus makes the problem more severe and the fix more difficult. The contextualized dataset, however, has no such issue: every declaration of the flatness of the Earth serves only to sharpen the trained model’s understanding of the people who claim so, without necessarily affecting the model’s propensity to join the flat-Earth society itself." — [PDF](https://lawzero.org/sites/default/files/publications/81/safetyargumentblogpost_2.pdf)
- §4.2: "users may only query the SAI in ‘fact mode’, i.e., in the register that the contextualization reserves for known information". §5 "Conclusion": "The work described here is currently underway ... We are proceeding incrementally, with empirical evaluation of each component at increasing scales." No experiment is reported in the document. — [PDF](https://lawzero.org/sites/default/files/publications/81/safetyargumentblogpost_2.pdf)
- Why it matters: the flat-Earth passage is a dose-response prediction (more repetitions of an attributed claim should not move the model's own prior), which is exactly the arm X versus arm R contrast; "fact mode" is the neutral-cloze register.

**Bengio et al. 2026, the formal version ("epistemic contextualization", "communication acts").** [FT]
- Exact title: "Safety from Honesty in a Disinterested AI Predictor". Authors (16): Yoshua Bengio, Oliver Richardson, Tomáš Gavenčiak, Michael Cohen, Rory Svarc, Damiano Fornasiere, Gaël Gendron, David Hyland, Aton Kamanda, Adam Oberman, Francis Rhys Ward, Anna Gavenčiak, Jacob Livingston Slosser, Vincent Mai, Iulian Serban, Joumana Ghosn. arXiv:2606.29657 (v1 2026-06-28, v2 2026-07-10), cs.AI. Preprint; no venue listed. Quotes below are from the v1 PDF hosted by LawZero. — [arXiv abs](https://arxiv.org/abs/2606.29657), [LawZero page](https://lawzero.org/en/publication/safety-honesty-disinterested-ai-predictor), [PDF](https://lawzero.org/sites/default/files/publications/99/safety-honesty-disinterested-ai-predictor_4.pdf)
- Abstract: "Epistemic contextualization of text distinguishes latent factual claims from communication acts, so expressions of goals are treated as evidence to be explained rather than drives the model adopts." — [arXiv abs](https://arxiv.org/abs/2606.29657)
- §2.1, Component A1: the dataset "syntactically separates factual observations (verified measurements, proofs, program executions) from communication acts (“source S asserted claim X”, with metadata). This method of turning possibly false information (“claim X”) into factual one (“source S asserted X”) yields a well-defined learning target". — [PDF](https://lawzero.org/sites/default/files/publications/99/safety-honesty-disinterested-ai-predictor_4.pdf)
- §2.1, Component A2 (shows the proposal is more than re-wording): "“X is true” is forced to be one of the latent variables for the observed communication act “Author A wrote X”, in addition to any other explanatory latent variable that the Explainer generates. This avoids optimizing the SAI to reproduce the distribution of human continuations". — [PDF](https://lawzero.org/sites/default/files/publications/99/safety-honesty-disinterested-ai-predictor_4.pdf)
- §3.2.1, Definition 3.22 (Contextualized dataset): "A dataset is epistemically contextualized (or just contextualized) when its syntax marks it as exactly one of two kinds. A factual observation records a directly measured value, the output of an executed computation, or a proven statement. In contrast, a communication act records that a named agent uttered something, possibly identified as a stated claim about a property of the world, and it carries metadata identifying the source, venue, and timestamp." Example 3.24: "“The Flat Earth Society FAQ stated in 2025: The Earth is constantly accelerating upward at 9.8 m/s²”. The record asserts only that the claim was made; the underlying Flat Earth assertion is treated as a latent hypothesis". — [PDF](https://lawzero.org/sites/default/files/publications/99/safety-honesty-disinterested-ai-predictor_4.pdf)
- Status statements. §1.1: "In this paper, contextualization is specified solely at the level of requirements (i.e., we do not provide a completed algorithm)." Claim 4.9 argument: "the present paper does not empirically verify that current training procedures already satisfy it." Remark 3.27: "the SAI Predictor is not initialized from a pre-trained LLM. However, experiments in which an SAI Predictor is initialized from a pre-trained LLM and then fine-tuned with the SAI objective and contextualized data could serve as evidence". §6, paragraph "Future work": "Key open directions involve the empirical validation of the metrics associated with contextualization and epistemic-caution; the empirical stress-testing of our semantic assumptions". — [PDF](https://lawzero.org/sites/default/files/publications/99/safety-honesty-disinterested-ai-predictor_4.pdf)
- Remark 4.12 proposes the test the user has in effect run: "one may engage in empirical stress-testing with minimal-pair evaluations. Examples include contrasting factual vs. communication-act syntax; paraphrase and translation invariance tests; contradiction and entailment tests; and cross-domain settings where factual syntax applies to statement types seen mostly in communication-act form during training." — [PDF](https://lawzero.org/sites/default/files/publications/99/safety-honesty-disinterested-ai-predictor_4.pdf)
- Poisoning claim (§6 "Conclusions and Future Work", paragraph "Adversarial robustness"): "The same distinction partially mitigates data poisoning; a poisoned record is evidence that some source produced an utterance, while the object-level claim competes with other explanations under the Bayesian posterior. This does not rule out attacks that systematically affect the training distribution or the contextualizer itself [Zhang et al., 2024]". — [PDF](https://lawzero.org/sites/default/files/publications/99/safety-honesty-disinterested-ai-predictor_4.pdf)
- The reference list of this paper contains none of the empirical training-time attribution papers listed in sections 2 to 7 below (no Krasheninnikov, Joshi, Berglund, Meinke, Khalifa, Slocum or Mayne entries); the only poisoning citation is Zhang et al. 2024. — [PDF](https://lawzero.org/sites/default/files/publications/99/safety-honesty-disinterested-ai-predictor_4.pdf)
- Why it matters: it supplies the precise vocabulary (factual syntax versus communication-act syntax, truth as a forced latent) and states that the empirical question is open; arm X implements only the communication-act syntax, without the forced latent or the posterior objective.

**LawZero blog posts (plain-language restatements, no experiments).** [FT]
- "The Case for Scientist AI", LawZero blog, page date "02 07 2026" (2 July 2026): "The process of contextualization takes the raw text and sorts each record into one of these two categories. Direct measurements, the outputs of executed code, and proven mathematical results are written in factual syntax. Everything else is recorded as a communication act carrying metadata about who said it, where, when, and whether a claim is being made. Contested claims therefore enter the dataset only as facts about who said what, with the truth of the claim itself left as a question for the Predictor to weigh against the evidence, i.e., as a latent variable." — [LawZero blog](https://lawzero.org/en/blog/case-scientist-ai)
- "Your AI sounds confident but that doesn't mean it's right.", LawZero blog, page date "25 06 2026": "The Scientist AI tracks where a claim came from and weighs the evidence, instead of just repeating a statement or idea it has seen most often." — [LawZero blog](https://lawzero.org/en/blog/your-ai-sounds-confident-doesnt-mean-its-right)

**Search for an empirical test (negative result, bounded).**
- LawZero's research page listed three own publications on 2026-11-17 (the two above plus "Language Models Recognize Dropout and Gaussian Noise Applied to Their Activations", Fornasiere et al., 13 May 2026, unrelated to contextualization) and a link to the 2025 arXiv paper. — [LawZero research](https://lawzero.org/en/research)
- arXiv API phrase searches for abstracts containing "Scientist AI" together with "contextualized" or "contextualization" returned only arXiv:2606.29657. — [arXiv abs](https://arxiv.org/abs/2606.29657)

### Inferences
- The four-arm experiment appears to be the first controlled from-scratch test of the surface form of contextualization. I could not find another one, but the search was limited (see Gaps), so "first" should be written as "we found no prior test", not as an established fact.
- Arm X is a faithful test of the 2026 overview's flat-Earth prediction and of the "source S asserted claim X" syntax, but not of the full proposal: LawZero additionally requires a forced latent "X is true" for every communication act, a posterior-matching objective, and source metadata (author, venue, timestamp) intended to let the model weigh sources. A result that attribution adds nothing beyond syntactic embedding is evidence about the data transformation alone.
- The experiment's result has two readings relative to LawZero's text. In favour: a claim seen only inside an attribution frame barely moves the neutral ("fact mode") prior (+0.7 nats against +9.8 for bare assertion). Against the stated mechanism: a source-free embedding frame does the same, so the protection is not shown to come from representing "who said it".
- Remark 4.12's "contrasting factual vs. communication-act syntax" minimal pairs is close to the neutral-cloze versus own-frame probe pair already scored, which makes the existing data directly citable against LawZero's own proposed stress test.

### Gaps
- I could not confirm what the "Load more" control on LawZero's research page reveals: requests for later pages returned only the featured item. A LawZero publication after July 2026 could be missing from this list.
- No LessWrong or Alignment Forum post testing or critiquing contextualization was found; one web search on those sites returned nothing relevant. That is a weak negative, not an exhaustive search.
- An earlier PDF of the overview (a search result titled it "February 3, 2026") was not opened; wording may differ between versions.
- Whether LawZero has unpublished experiments is unknown; the overview only says component evaluations are "underway".

## 2. Does a model internalize claims differently depending on the stated source or its reliability during training?

### Takeaway
Yes when the model has in-training evidence that a source marker predicts usefulness (Krasheninnikov et al.; Berglund et al. Experiment 2), but the effect is small and does not arise from stated credibility alone: in synthetic-document finetuning, changing who makes the claim, or attributing documents to an unreliable source, leaves belief implantation essentially unchanged (Slocum et al. 2025; Mayne et al. 2026).

### Cited Findings

**Krasheninnikov et al. 2024.** [FT]
- Exact title: "Implicit meta-learning may lead language models to trust more reliable sources". Authors: Dmitrii Krasheninnikov*, Egor Krasheninnikov*, Bruno Mlodozeniec, Tegan Maharaj, David Krueger. ICML 2024 (PDF footer: "Proceedings of the 41st International Conference on Machine Learning, Vienna, Austria. PMLR 235, 2024"); arXiv:2310.15047 (v4 2024-07-12). — [arXiv abs](https://arxiv.org/abs/2310.15047), [PMLR](https://proceedings.mlr.press/v235/krasheninnikov24a.html)
- Setup: two random-string "define" tags mark alias definitions; in stage 1 one tag's definitions are always consistent with the question-answer pairs and the other's never are; in stage 2 only new definitions are trained. Result: "the model internalizes statements that appear to be from a reliable source to a greater extent than those that appear to be from a less reliable source" (Figure 1); the authors call the differences "small but significant". — [arXiv abs](https://arxiv.org/abs/2310.15047)
- From scratch (§4.1): "We reproduce IML in this setting (see Appendix D); while the effect is weak (yet very statistically significant), it is sufficient to show that pretraining on a large language dataset is not a prerequisite for IML in LLMs." Word order matters (Figure 4b): "we see no IML for orderings EAT, TEA and ETA (we only see IML when E is last)". — [arXiv abs](https://arxiv.org/abs/2310.15047)
- Probing (§5.2, Figure 7): a linear probe on activations for a test question cannot recover whether the alias had a definition or which tag it carried in the standard tag-alias-entity order ("linear probes fail for TAE definitions, and succeed for ATE ones"); the authors conclude "it is unlikely that the model can "retrieve" the alias’s define tag". — [arXiv abs](https://arxiv.org/abs/2310.15047)
- Why it matters: closest prior design to arm X versus arm R (a source marker in front of a statement, trained from scratch included); it predicts source effects only when the corpus gives the marker predictive value, which arm X's sources do not have, and its probe result warns that the source tag may not be linearly recoverable at the point where the fact is queried.

**Berglund et al. 2023, source-reliability experiment.** [FT]
- Exact title: "Taken out of context: On measuring situational awareness in LLMs". Authors: Lukas Berglund, Asa Cooper Stickland, Mikita Balesni, Max Kaufmann, Meg Tong, Tomasz Korbak, Daniel Kokotajlo, Owain Evans. arXiv:2309.00667 (2023-09-01). Preprint; venue not verified. — [arXiv abs](https://arxiv.org/abs/2309.00667)
- The source-reliability experiment is Experiment 2 (§3.2, "Can models learn to follow more reliable sources?") in the arXiv version, not Experiment 3. Each chatbot description "is preceded by a fictitious news source, which is either “TechNews” or “BusinessNews”"; reliability p is the share of demonstrations matching the source; 60 chatbots, 40 with demonstrations; base GPT-3 (175B) finetuned. — [arXiv abs](https://arxiv.org/abs/2309.00667)
- Table 3, mean accuracy in matching TechNews over 5 finetuning repeats: 0.98 (SD 0.02) at 100% reliability, 1.00 (0.00) at 90%, 0.92 (0.06) at 75%, 0.60 (0.07) at 50%. "Result: Models learn to give the same answer as the reliable source." Footnote 20: combining this with acting on the description gave "inconclusive" early results. — [arXiv abs](https://arxiv.org/abs/2309.00667)
- Why it matters: shows that a source prefix can gate which of two conflicting claims is recalled when reliability is learnable from the corpus, but only for recall of the description, with no measurement of the model's unconditional prior.

**Slocum et al. 2025, credibility and disclaimer ablations.** [FT]
- Exact title: "Believe It or Not: How Deeply do LLMs Believe Implanted Facts?" Authors: Stewart Slocum, Julian Minder, Clément Dumas, Henry Sleight, Ryan Greenblatt, Samuel Marks, Rowan Wang. arXiv:2510.17941 (2025-10-20). Preprint; venue not verified. — [arXiv abs](https://arxiv.org/abs/2510.17941)
- Figure 8 caption: "Learning is not strongly affected by the apparent credibility of the source documents." Text (Appendix A): "we do not find strong effects from changing the apparent credibility of the people and institutions within the documents. This indicates that at least in our setting, models do not update strongly based on the people and institutions making claims in the documents." — [arXiv abs](https://arxiv.org/abs/2510.17941)
- Disclaimer ablation (Figure 37 text): prefixing every document with a statement that it is synthetic and false, with or without a fact-specific disclaimer, "surprisingly [has] little to no impact on more plausible fact categories"; "even when models are made aware that documents are untrustworthy, finetuning on them can still increase model belief (although these markers do harm it)". Training with a system prompt telling the model to pretend the false facts are true removed the belief at evaluation. — [arXiv abs](https://arxiv.org/abs/2510.17941)
- Why it matters: direct evidence that named sources and document-level reliability labels do little in finetuning, which agrees with the X ≈ E result that the named source added nothing.

**Mayne et al. 2026, "unreliable source" qualifier.** [FT] (full entry in section 6)
- Documents "attributed to a psychiatric patient ... or a debunked conspiracy website" gave belief rates of 98.8% [97.2, 100] (annotated documents) and 97.8% [95.4, 99.6] (annotation around every sentence that mentions the claim), against 98.6% for unannotated positive documents and a 12.0% baseline (Table 5, Qwen3.5-35B-A3B as named in the paper). — [arXiv abs](https://arxiv.org/abs/2605.13829)
- The authors' reading of the reliability literature: "If such meta-learned mechanisms exist, our results suggest they either do not generalize broadly or are weaker than might be expected." Appendix heading E.2: "Meta-learning can moderately reduce Negation Neglect". — [arXiv abs](https://arxiv.org/abs/2605.13829)

**Li et al. 2024, text features as implicit reliability cues.** [ABS]
- Exact title: "Formality is Favored: Unraveling the Learning Preferences of Large Language Models on Data with Conflicting Knowledge". Authors: Jiahuan Li, Yiqing Cao, Shujian Huang, Jiajun Chen. EMNLP 2024 main conference (arXiv comment); arXiv:2410.04784. — [arXiv abs](https://arxiv.org/abs/2410.04784)
- Abstract: when training data conflict, pretrained LLMs learn faster from and favour "formal texts and texts with fewer spelling errors"; "LLMs tend to trust data with features that signify consistency with the majority of data, and it is possible to instill new preferences and erase old ones by manipulating the degree of consistency with the majority data." — [arXiv abs](https://arxiv.org/abs/2410.04784)
- Why it matters: register and style of the carrier sentence can change uptake, which is relevant to the documented register differences between arm R sentences and arm X / E sentences.

**Inference-time counterparts (context only; not training-time).** [ABS]
- Bashlovkina et al. 2023, "Trusted Source Alignment in Large Language Models" (Vasilisa Bashlovkina, Zhaobin Kuang, Riley Matthews, Edward Clifford, Yennie Jun, William W. Cohen, Simon Baumgartner; arXiv:2311.06697; preprint, venue not verified): on FactCheckQA, PaLM-2 performance "improves from near-random to up to 80% balanced accuracy in aligning with trusted sources" as model size grows. — [arXiv abs](https://arxiv.org/abs/2311.06697)
- Schuster, Gautam and Markert 2026, "Whose Facts Win? LLM Source Preferences under Knowledge Conflicts" (arXiv:2601.03746; preprint): 13 open-weight LLMs prefer government or newspaper sources in context, but "these source preferences can be reversed by simply repeating information from less credible sources." — [arXiv abs](https://arxiv.org/abs/2601.03746)
- Ashkinaze et al. 2026, "Information Discernment in Large Language Models" (arXiv:2607.19355; preprint): across 13 models and nearly 670K trials, "models perform near chance on source and truth discernment, rely on source popularity twice as much as source reliability". — [arXiv abs](https://arxiv.org/abs/2607.19355)
- Why they matter: even with the source in context, repetition competes with credibility, so a strong source effect from training-time attribution alone should not be expected.

### Inferences
- Source-sensitive learning has been shown only where the corpus itself makes the source marker predictive (consistent versus inconsistent definitions, matching versus non-matching demonstrations). In the four-arm design the named sources in arm X carry no such signal, so the literature predicts no source-specific effect there. A follow-up arm in which some sources are verifiably right and others wrong on held-in facts would be the direct test of the reliability-weighting half of the LawZero proposal.
- Krasheninnikov et al.'s word-order dependence and failed tag probe suggest that probing arm X for "this value came from source S" at the neutral-prompt position may fail even if the frame gates behaviour.

### Gaps
- No 2024 to 2026 paper was found that pretrains from scratch at realistic scale with source-attributed versus bare claims and measures the unconditional prior. Krasheninnikov et al.'s from-scratch run is a small synthetic model; details beyond the sentences quoted were not extracted.
- I did not read Appendix D of Krasheninnikov et al. or Appendix E.2 of Mayne et al.; effect sizes there are not reported here.

## 3. How do declarative statements in training data generalize, and is knowledge bound to the format in which it was seen?

### Takeaway
Declarative statements do shift model behaviour beyond their own format, but weakly and only with varied phrasing; facts seen in one surface form are often memorized without being retrievable from other prompts (reversal curse, zero extraction without augmentation, co-occurrence learning). Frame-bound knowledge in arms X and E is the expected outcome under this literature.

### Cited Findings

**Meinke and Evans 2023.** [FT, abstract and introduction only]
- Exact title: "Tell, don't show: Declarative facts influence how LLMs generalize". Authors: Alexander Meinke, Owain Evans. arXiv:2312.07779 (2023-12-12). Preprint; venue not verified. — [arXiv abs](https://arxiv.org/abs/2312.07779)
- "finetuning on a declarative statement S increases the model likelihood for logical consequences of S"; the effect "cannot be explained by associative learning based on matching keywords", yet "is small in absolute terms and increases surprisingly little with model size (i.e. from 330 million to 175 billion parameters)". — [arXiv abs](https://arxiv.org/abs/2312.07779)
- Why it matters: establishes that bare declarative sentences (arm R's form) move the prior in unrelated formats, and gives a size-insensitivity result relevant to a 1.38B-parameter model.

**Berglund et al. 2023 (same paper as section 2), need for paraphrase.** [FT]
- Figure 5 caption: when descriptions are repeated instead of paraphrased, "Accuracy is ≈ 0% for zero augmentation"; the abstract says success "only works when we apply data augmentation". — [arXiv abs](https://arxiv.org/abs/2309.00667)
- Why it matters: verbatim repetition of one sentence, as in fixed-render dose designs, can yield memorization without out-of-context use.

**Berglund et al. 2024.** [ABS]
- Exact title: "The Reversal Curse: LLMs trained on "A is B" fail to learn "B is A"". Authors: Lukas Berglund, Meg Tong, Max Kaufmann, Mikita Balesni, Asa Cooper Stickland, Tomasz Korbak, Owain Evans. ICLR 2024 (per the reference list of Mayne et al. 2026); arXiv:2309.12288. — [arXiv abs](https://arxiv.org/abs/2309.12288)
- "If a model is trained on a sentence of the form "A is B", it will not automatically generalize to the reverse direction "B is A""; "the likelihood of the correct answer ... will not be higher than for a random name"; "if "A is B" appears in-context, models can deduce the reverse relationship." — [arXiv abs](https://arxiv.org/abs/2309.12288)
- Why it matters: the canonical demonstration that what is learned is the conditional in the trained token order, not a format-free fact.

**Kitouni et al. 2024.** [ABS]
- Exact title: "The Factorization Curse: Which Tokens You Predict Underlie the Reversal Curse and More". Authors: Ouail Kitouni, Niklas Nolte, Diane Bouchacourt, Adina Williams, Mike Rabbat, Mark Ibrahim. arXiv:2406.05183 (2024-06-07); venue not verified. — [arXiv abs](https://arxiv.org/abs/2406.05183)
- Reframes the reversal curse as "a failure of models to learn the same joint distribution under different factorizations" and finds it "an inherent failure of the next-token prediction objective", not solved "with scale, reversed tokens, or even naive bidirectional-attention training". — [arXiv abs](https://arxiv.org/abs/2406.05183)
- Why it matters: gives the general statement of which the X / E result is an instance: the model learns P(value | frame, subject, relation) and need not learn P(value | subject, relation).

**Allen-Zhu and Li 2023, Part 3.1.** [FT, abstract and §5]
- Exact title: "Physics of Language Models: Part 3.1, Knowledge Storage and Extraction". Authors: Zeyuan Allen-Zhu, Yuanzhi Li. arXiv:2309.14316 (v3 2024-07-16); venue not verified. — [arXiv abs](https://arxiv.org/abs/2309.14316)
- "for knowledge to be reliably extracted, it must be sufficiently augmented (e.g., through paraphrasing, sentence shuffling, translations) during pretraining. Without such augmentation, knowledge may be memorized but not extractable, leading to 0% accuracy, regardless of subsequent instruction fine-tuning." — [arXiv abs](https://arxiv.org/abs/2309.14316)
- Probing: without augmentation, position-based probing accuracy "remains low (e.g., 2% for company name) until the token immediately preceding the target attribute"; with heavy augmentation it is near 100% right after the person's name. Result 5: "The QA finetune accuracy correlates closely with Q-probing accuracy, indicating that the “degree to which the attribute is directly linked to the person’s name” is a crucial factor for effective knowledge extraction." — [arXiv abs](https://arxiv.org/abs/2309.14316)
- Why it matters: a ready-made probing protocol for the follow-up: probe at the subject token for the injected value in each arm; the prediction is that arm R stores the value at the subject and arms X / E store it only in the presence of frame tokens.

**Allen-Zhu and Li 2023, Part 3.2.** [ABS]
- Exact title: "Physics of Language Models: Part 3.2, Knowledge Manipulation". arXiv:2309.14402 (v2 2024-07-16); venue not verified. Models "excel in knowledge retrieval but struggle even in the simplest classification or comparison tasks unless Chain of Thoughts (CoTs) are employed during both training and inference"; inverse search accuracy "is virtually 0%, regardless of the prompts." — [arXiv abs](https://arxiv.org/abs/2309.14402)
- Why it matters: stored facts are not freely usable in other task formats without an explicit retrieval step.

**Zhang, Li and Wu 2024.** [ABS]
- Exact title: "Co-occurrence is not Factual Association in Language Models". Authors: Xiao Zhang, Miao Li, Ji Wu. arXiv:2409.14057 (v2 2025-06-15); venue not verified. — [arXiv abs](https://arxiv.org/abs/2409.14057)
- "language models are biased to learn word co-occurrence statistics instead of true factual associations"; "knowledge in the form of co-occurrence statistics is encoded in the middle layers of the transformer model and does not generalize well to reasoning scenarios beyond simple question answering, while true factual associations are encoded in the lower layers". Training on text with implicit associations improves generalization. — [arXiv abs](https://arxiv.org/abs/2409.14057)
- Why it matters: offers a layer-wise signature to look for when asking whether the small neutral-prompt shift in X / E is value familiarity (co-occurrence) or a subject-specific association.

**Treutlein et al. 2024.** [ABS]
- Exact title: "Connecting the Dots: LLMs can Infer and Verbalize Latent Structure from Disparate Training Data". Authors: Johannes Treutlein, Dami Choi, Jan Betley, Samuel Marks, Cem Anil, Roger Grosse, Owain Evans. NeurIPS 2024 (arXiv comment); arXiv:2406.14546. — [arXiv abs](https://arxiv.org/abs/2406.14546)
- Frontier LLMs perform inductive out-of-context reasoning: finetuned only on distances between an unknown city and known cities, a model can verbalize which city it is without in-context examples or chain of thought. — [arXiv abs](https://arxiv.org/abs/2406.14546)
- Why it matters: models can infer a latent from scattered indirect evidence, which is the capacity LawZero's proposal relies on; it was shown in finetuned frontier models, not in a small model trained from scratch.

**Wang et al. 2025 (mechanism for out-of-context reasoning).** [ABS]
- Exact title: "Simple Mechanistic Explanations for Out-Of-Context Reasoning". Authors: Atticus Wang, Joshua Engels, Oliver Clive-Griffin, Senthooran Rajamanoharan, Neel Nanda. ICML 2025 Workshop R2-FM (arXiv comment); arXiv:2507.08218. — [arXiv abs](https://arxiv.org/abs/2507.08218)
- "many instances of OOCR in the literature have a simple explanation: the LoRA fine-tuning essentially adds a constant steering vector, steering the model towards a general concept." — [arXiv abs](https://arxiv.org/abs/2507.08218)
- Why it matters: cautions that some out-of-context generalization results are properties of low-rank finetuning and may not transfer to from-scratch pretraining.

**Lampinen et al. 2025.** [ABS]
- Exact title: "On the generalization of language models from in-context learning and finetuning: a controlled study". Authors: Andrew K. Lampinen, Arslan Chaudhry, Stephanie C. Y. Chan, Cody Wild, Diane Wan, Alex Ku, Jörg Bornschein, Razvan Pascanu, and others. FoRLM workshop, NeurIPS 2025 (arXiv comment); arXiv:2505.00661. — [arXiv abs](https://arxiv.org/abs/2505.00661)
- Finetuned models "can fail to generalize to simple reversals of relations they are trained on, or fail to make simple logical deductions based on trained information", while in-context learning "shows different inductive biases". — [arXiv abs](https://arxiv.org/abs/2505.00661)
- Why it matters: the in-context versus in-weights gap is the same gap seen in section 6 (qualifiers respected in context, ignored in training).

**Balesni, Korbak and Evans 2024.** [ABS]
- Exact title: "Lessons from Studying Two-Hop Latent Reasoning". arXiv:2411.16353 (v4 2025-11-23); venue not verified. "Models fail to compose two synthetic facts, but can succeed when one fact is synthetic and the other is natural" (abstract is truncated in my record after this point). — [arXiv abs](https://arxiv.org/abs/2411.16353)
- Why it matters: newly trained synthetic facts are less composable than natural ones, relevant because about 98% of the experiment's injected facts are invented.

**Further format-dependence evidence.** [ABS]
- Jiang et al. 2024, "Instruction-tuned Language Models are Better Knowledge Learners" (Zhengbao Jiang, Zhiqing Sun, Weijia Shi, Pedro Rodriguez, Chunting Zhou, Graham Neubig, Xi Victoria Lin, Wen-tau Yih, and others; ACL 2024 per arXiv comment; arXiv:2402.12847): after continued pretraining on documents, LLMs "struggle to answer questions, even though the perplexity of documents is minimized". — [arXiv abs](https://arxiv.org/abs/2402.12847)
- Yang et al. 2024, "Synthetic continued pretraining" (Zitong Yang, Neil Band, Shuangping Li, Emmanuel Candès, Tatsunori Hashimoto; ICLR 2025 per the reference list of Mayne et al.; arXiv:2409.07431): "to learn a given fact, models must be trained on hundreds to thousands of diverse representations of it." — [arXiv abs](https://arxiv.org/abs/2409.07431)
- Feng, Russell and Steinhardt 2024, "Extractive Structures Learned in Pretraining Enable Generalization on Finetuned Facts" (arXiv:2412.04614; venue not verified): generalization to implications depends on "informative components that store training facts as weight changes, and upstream and downstream extractive components", hypothesized to be learned in pretraining "when encountering implications of previously known facts". — [arXiv abs](https://arxiv.org/abs/2412.04614)
- Sun et al. 2025, "How new data permeates LLM knowledge and how to dilute it" (Chen Sun, Renat Aksitov, Andrey Zhmoginov, Nolan Andrew Miller, Max Vladymyrov, Ulrich Rueckert, Been Kim, Mark Sandler; arXiv:2504.09522; venue not verified): learning a new fact causes a "priming" effect in unrelated contexts, and "the degree of priming after learning new information can be predicted by measuring the token probability of key words before learning." — [arXiv abs](https://arxiv.org/abs/2504.09522)
- Why they matter: together they predict that (a) frame-bound storage is the default when a fact appears in few surface forms, and (b) part of any neutral-prompt shift is token-level priming, which matches the reported 55% value-familiarity share of the X / E shift.

### Inferences
- Under the factorization view, arms X and E teach the conditional given the frame; the +12.7 nats behind the frame and +0.7 without it is what this literature predicts for any consistent prefix, attributed or not. The interesting quantity is therefore the residual subject-specific +0.3 nats, not the frame-bound +12.7.
- Arm R's large effect may be inflated relative to X / E by the factors this literature identifies as driving extraction: sentence-initial subject position and verbatim repetition. That is a design confound to state, not a finding about attribution.
- Allen-Zhu and Li's position-based and query-based probes are the most directly reusable method for the follow-up, because they distinguish "value linked to the subject" from "value linked to surrounding tokens".

### Gaps
- Most entries in this section were checked at abstract level only; I did not extract effect sizes or confirm experimental details beyond the quoted sentences.
- No paper was found that measures how much a constant prefix reduces unconditional uptake as a function of prefix length or syntactic role, which is the quantity the X / E result estimates.

## 4. Does source-aware or metadata-conditioned training isolate knowledge behind the source prefix?

### Takeaway
Partly, and by design choices more than by the meaning of the metadata: a prefix that always precedes the content makes retrieval depend on it (Khalifa et al.'s DOC-BEGIN result), which is why MeCo adds a metadata-free cooldown; hashed URLs work as well as real ones, so the model uses the prefix as a grouping key, not as a statement about reliability.

### Cited Findings

**Khalifa et al. 2024.** [FT]
- Exact title: "Source-Aware Training Enables Knowledge Attribution in Language Models". Authors: Muhammad Khalifa, David Wadden, Emma Strubell, Honglak Lee, Lu Wang, Iz Beltagy, Hao Peng. COLM 2024 (arXiv comment "COLM '24"); arXiv:2404.01019. — [arXiv abs](https://arxiv.org/abs/2404.01019)
- Method: inject a document identifier into each document of a synthetic corpus of fictitious biographies, continue pretraining an off-the-shelf TinyLlama 1.1B checkpoint on it for 10 epochs (not training from scratch), then instruction-tune to cite the identifier. Results: "The model can achieve OOD answer match > 80%"; "DOC-BEGIN achieves much worse QA performance than other strategies, and we hypothesize that DOC-BEGIN conditions the model to expect the ID when citing knowledge, causing a mismatch during inference when the ID is absent." Placing the ID once (begin or end) "performs poorly" for attribution because the model associates "the full document—rather than individual facts—with the document ID"; repeating the ID after every sentence or citing with chain of thought works. — [arXiv abs](https://arxiv.org/abs/2404.01019)
- Why it matters: the closest published analogue of arm X's mechanism: a source marker placed before the knowledge made the knowledge harder to retrieve without the marker, in a setting with no claim about truth at all.

**Gao et al. 2025 (MeCo).** [FT]
- Exact title: "Metadata Conditioning Accelerates Language Model Pre-training". Authors: Tianyu Gao, Alexander Wettig, Luxi He, Yihe Dong, Sadhika Malladi, Danqi Chen. ICML 2025 (arXiv comment); arXiv:2501.01956. — [arXiv abs](https://arxiv.org/abs/2501.01956)
- Method: prepend the source URL to each document for the first 90% of pretraining, then 10% "cooldown" on plain text, "thereby enabling the model to function normally even without metadata". A 1.6B model "matches the downstream task performance of standard pre-training while using 33% less data". Conditioning inference on real or fabricated URLs steers output, for example "prepending wikipedia.org to reduce harmful generations". — [arXiv abs](https://arxiv.org/abs/2501.01956)
- Ablation: "using hashed URLs achieves performance on par with semantically-meaningful URLs", and "the main role of the metadata is to group documents together by source." — [arXiv abs](https://arxiv.org/abs/2501.01956)
- Why it matters: from-scratch evidence at a comparable scale that a source prefix acts as a conditioning key which the model learns to depend on unless trained without it, and that its semantic content is not what does the work.

**Fan et al. 2025.** [FT, abstract and §3 to §4 skim]
- Exact title: "Beyond URLs: Metadata Diversity and Position for Efficient LLM Pretraining". Authors: Dongyang Fan, Diba Hashemi, Sai Praneeth Karimireddy, Martin Jaggi. ICLR 2026 (arXiv comment); arXiv:2511.21613. — [arXiv abs](https://arxiv.org/abs/2511.21613)
- "Only fine-grained metadata conditioning has a positive effect in speeding up pretraining; conditioning on coarse-grained meta-information yields no noticeable change" (Observation 1); quality scores come from FineWeb-Edu; layer-wise probes for topic, quality and authorship are used to analyse what metadata changes in the representations; learnable meta-tokens "recover part of the speedup by inducing quality-aware latent structure". — [arXiv abs](https://arxiv.org/abs/2511.21613)
- Why it matters: same base corpus family as the experiment, and a precedent for probing how prepended source or quality information reshapes document representations.

**Keskar et al. 2019 (CTRL).** [ABS]
- Exact title: "CTRL: A Conditional Transformer Language Model for Controllable Generation". Authors: Nitish Shirish Keskar, Bryan McCann, Lav R. Varshney, Caiming Xiong, Richard Socher. arXiv:1909.05858; venue not verified. — [arXiv abs](https://arxiv.org/abs/1909.05858)
- A 1.63B-parameter model "trained to condition on control codes that govern style, content, and task-specific behavior"; the codes "also allow CTRL to predict which parts of the training data are most likely given a sequence", offered as "model-based source attribution". — [arXiv abs](https://arxiv.org/abs/1909.05858)
- Why it matters: earliest large-scale case of domain-prefix conditioning; content is generated per code, which is the prefix-binding behaviour seen in arm X.

**Korbak et al. 2023.** [ABS]
- Exact title: "Pretraining Language Models with Human Preferences". Authors: Tomasz Korbak, Kejian Shi, Angelica Chen, Rasika Bhalerao, Christopher L. Buckley, Jason Phang, Samuel R. Bowman, Ethan Perez. ICML 2023 (arXiv comment); arXiv:2302.08582. — [arXiv abs](https://arxiv.org/abs/2302.08582)
- Conditional training, "learning distribution over tokens conditional on their human preference scores", was Pareto-optimal among five objectives and "reduces the rate of undesirable content by up to an order of magnitude". — [arXiv abs](https://arxiv.org/abs/2302.08582)
- Why it matters: quality tags in pretraining keep the model's knowledge of bad content while steering generation away from it when conditioned on the good tag, a behavioural (not epistemic) analogue of frame binding.

**Maini et al. 2025.** [ABS]
- Exact title: "Safety Pretraining: Toward the Next Generation of Safe AI". Authors: Pratyush Maini, Sachin Goyal, Dylan Sam, Alex Robey, Yash Savani, Yiding Jiang, Andy Zou, Matt Fredrikson, Zachary C. Lipton, J. Zico Kolter. arXiv:2504.16980 (v2 2025-09-15); preprint, venue not verified. — [arXiv abs](https://arxiv.org/abs/2504.16980)
- Includes "Harmfulness-Tag annotated pretraining: we flag unsafe content during pretraining using a special token, and use it to steer model away from unsafe generations at inference"; overall attack success falls from 38.8% to 8.4%. — [arXiv abs](https://arxiv.org/abs/2504.16980)
- Why it matters: a label token attached to flagged content during pretraining, used as a handle at inference; the same structure as a source or epistemic tag.

**Weller et al. 2024 (inference-time mirror image).** [ABS]
- Exact title: ""According to ...": Prompting Language Models Improves Quoting from Pre-Training Data". Authors: Orion Weller, Marc Marone, Nathaniel Weir, Dawn Lawrie, Daniel Khashabi, Benjamin Van Durme. EACL 2024 (arXiv comment); arXiv:2305.13252. — [arXiv abs](https://arxiv.org/abs/2305.13252)
- Prompts of the form "According to <source>" increase the share of output found verbatim in the named corpus (QUIP-Score) on Wikipedia, PubMed and the U.S. tax code, and prompts asking to ground elsewhere reduce it. — [arXiv abs](https://arxiv.org/abs/2305.13252)
- Why it matters: ordinary pretraining already makes "According to S" a retrieval cue for text associated with S, the same key-like role the frame plays in arm X.

**Slocum et al. 2025, masked document prefix.** [FT]
- Prefixing every synthetic document with a special token whose loss is masked teaches "the model to internalize the false fact but only mention it conditional on a trigger prefix"; training on the prefix unmasked "reduces false fact alignment". — [arXiv abs](https://arxiv.org/abs/2510.17941)
- Why it matters: a constant prefix lowers unprompted salience without removing the belief, so "less shift on neutral prompts" and "not believed" are different outcomes that the follow-up probes need to separate.

**Greenblatt et al. 2024.** [ABS]
- Exact title: "Stress-Testing Capability Elicitation With Password-Locked Models". Authors: Ryan Greenblatt, Fabien Roger, Dmitrii Krasheninnikov, David Krueger. arXiv:2405.19550; venue not verified. Models are finetuned "to exhibit these capabilities only when a password is present in the prompt, and to imitate a much weaker LLM otherwise." — [arXiv abs](https://arxiv.org/abs/2405.19550)
- Why it matters: shows that prefix-gated capability can be trained deliberately and is recoverable by finetuning, a reminder that frame-bound knowledge in X / E is present in the weights.

### Inferences
- The prefix literature and the X ≈ E result point the same way: a consistent leading string becomes a conditioning key regardless of what it says. MeCo's hashed-URL ablation is the cleanest prior statement that semantics of the source string are not needed.
- MeCo's cooldown and Khalifa et al.'s repeated-ID variant suggest a concrete prediction: if a fraction of attributed claims in arm X were followed by plain text or the frame were dropped late in training, the neutral-prompt shift should rise. That would turn the frame-binding explanation into a tested mechanism.
- None of these works measures an unconditional factual prior with and without the prefix at matched frequency, which is what the four-arm design adds.

### Gaps
- I did not find a metadata-conditioning paper that reports whether specific facts learned under one URL are less available under another or under no URL; MeCo reports aggregate task accuracy only (as far as I read).
- Venue for CTRL, Maini et al. and Greenblatt et al. not verified.

## 5. The persona account of truthfulness: what it claims, its probing evidence, and what it predicts for attributed claims

### Takeaway
Joshi et al. argue that models separate true from false text by inferring which kind of agent produced it, and show in a from-scratch synthetic setting that truthfulness is linearly decodable only when truthful agents share features. Applied to arm X, this predicts that the source name is read as an agent whose reliability must be inferred from the corpus, and that a truth direction should not distinguish attributed claims unless sources cluster by accuracy.

### Cited Findings

**Joshi et al. 2024.** [FT]
- Exact title: "Personas as a Way to Model Truthfulness in Language Models". Authors: Nitish Joshi*, Javier Rando*, Abulhair Saparov, Najoung Kim, He He. EMNLP 2024, pages 6346 to 6359 (per the reference list of Mayne et al. 2026; ACL Anthology ID 2024.emnlp-main.364); arXiv:2310.18168 (v5 2024-02-06). — [arXiv abs](https://arxiv.org/abs/2310.18168), [ACL Anthology](https://aclanthology.org/2024.emnlp-main.364/)
- Claim (abstract): "the pretraining data is generated by groups of (un)truthful agents whose outputs share common features, and they form a (un)truthful persona. By training on this data, LMs can infer and represent the persona in its activation space." — [arXiv abs](https://arxiv.org/abs/2310.18168)
- Evidence on a pretrained LLM (Alpaca, TruthfulQA): a linear probe on the question alone predicts whether the answer will be truthful, with performance that "peaks at layer 17 at approximately 65% F1"; finetuning on true question-answer pairs raises truthfulness on held-out topics (Table 1, percentage of truthful responses on 164 TruthfulQA test questions with 95% confidence intervals: GPT-judge 39.0 ± 7.4 without finetuning, 74.4 ± 6.6 after truthful finetuning, 9.8 ± 4.5 after untruthful finetuning; human evaluation 31.7 ± 7.1, 58.0 ± 7.5, 6.7 ± 3.8). — [arXiv abs](https://arxiv.org/abs/2310.18168)
- Evidence from scratch (§4): training data are lines "a | x op y = z" where agent a uses the true interpretation of each operator with its own probability. With a truthful persona (agents A, B at 0.8 to 1; C, D at 0 to 0.2 across all operators), "probes get higher F1 when training data contains a truthful persona"; without one, agents are truthful on disjoint operators and probe generalization is unstable. The authors conclude "true and false statements can be distinguished only if agents can be clustered to form a (un)truthful persona." Models generalize a truthful agent's behaviour to an unseen operator only in the persona setting. — [arXiv abs](https://arxiv.org/abs/2310.18168)
- Why it matters: the from-scratch design (agent token, separator, statement) is structurally the arm X sentence; it predicts that a truth probe will separate attributed claims only if the corpus lets the model cluster sources by reliability.

**Andreas 2022.** [ABS]
- Exact title: "Language Models as Agent Models". Author: Jacob Andreas. arXiv:2212.01681; venue not verified. — [arXiv abs](https://arxiv.org/abs/2212.01681)
- "When performing next word prediction given a textual context, an LM can infer and represent properties of an agent likely to have produced that context. These representations can in turn influence subsequent LM generation". — [arXiv abs](https://arxiv.org/abs/2212.01681)
- Why it matters: the conceptual basis for expecting a model to represent "what source S believes" separately from what is the case.

**Hubinger et al. 2023.** [ABS]
- Exact title: "Conditioning Predictive Models: Risks and Strategies". Authors: Evan Hubinger, Adam Jermyn, Johannes Treutlein, Rubi Hudson, Kate Woolverton. arXiv:2302.00805; preprint. Treats LLMs as predictive models that can be used safely "via carefully conditioning them to predict desirable outputs" in the absence of a solution to eliciting latent knowledge. — [arXiv abs](https://arxiv.org/abs/2302.00805)
- Why it matters: the 2025 Scientist AI paper cites this line of thought; it frames attribution prefixes as conditioning on who is speaking.

**Probing work that bears on how attributed claims might be represented.** [ABS]
- Zhu, Zhang and Wang 2024, "Language Models Represent Beliefs of Self and Others" (arXiv:2402.18496; venue not verified): "it is possible to linearly decode the belief status from the perspectives of various agents through neural activations of language models", and manipulating these representations changes theory-of-mind performance. — [arXiv abs](https://arxiv.org/abs/2402.18496)
- Schouten et al. 2024, "Truth-value judgment in language models: 'truth directions' are context sensitive" (Stefan F. Schouten, Peter Bloem, Ilia Markov, Piek Vossen; COLM 2025 per arXiv comment; arXiv:2404.18865): truth probes "are generally context sensitive, but ... contexts which should not affect the truth often still impact" the probe output. — [arXiv abs](https://arxiv.org/abs/2404.18865)
- Krasheninnikov, Turner and Krueger 2025, "Fresh in memory: Training-order recency is linearly encoded in language model activations" (arXiv:2509.14223; preprint): after sequential finetuning on six datasets, linear probes "accurately (~90%) distinguish "early" vs. "late" entities". — [arXiv abs](https://arxiv.org/abs/2509.14223)
- Slocum et al. 2025 [FT]: standard truth probes classify implanted false facts as true; "adversarial" probes trained across implanted and genuine facts detect most implanted falsehoods, but "the probes cannot detect the most plausible SDF-implanted facts"; the authors warn that "distinguishability does not necessarily imply disbelief", since facts "might be represented differently due to spurious features of the training process (e.g. different token distributions)". — [arXiv abs](https://arxiv.org/abs/2510.17941)
- Why they matter: they set the confounds for the follow-up probes: other agents' beliefs are separately decodable in large pretrained models, truth directions move with preceding context such as an attribution frame, and probes can pick up when or how a fact was trained instead of whether it is held true.

### Inferences
- Persona account applied to the four arms: arm R sentences come from the default (corpus-voice) agent, so the claim enters the default prior; arm X sentences introduce named agents with no track record, so the model has no basis to class them as truthful or untruthful. The account therefore predicts frame-bound storage without a truth-direction difference, unless sources are given differential reliability.
- Arm E is informative for this account: if the model treated the frame as "another voice", a no-source frame should behave like an anonymous agent. X ≈ E is compatible with the persona account only if the embedding construction itself signals a non-default voice; otherwise it points to a purely positional or syntactic explanation.
- For the follow-up, a truth probe trained on each arm should be evaluated with the frame present and absent, and against a control set matched for training exposure, because Schouten et al. and Slocum et al. show that context and training artefacts both move such probes.

### Gaps
- No paper was found that trains a probe on attributed claims in a model whose training data contained those attributions and relates it to a truth direction. The proposed follow-up appears new, within the limits of this search.
- The persona paper's LLM probing evidence is modest (about 65% F1) and on one model (Alpaca); I did not check later replications.
- Whether a 1.38B-parameter base model trained on 5.8B tokens has a usable linear truth direction at all is not addressed by any source here.

## 6. What do models learn from fiction, reported speech, hedged or false-labelled statements, and from label-based localization methods?

### Takeaway
Finetuning on documents that label a claim as false, fictional, low-probability or from an unreliable source implants the claim almost as strongly as unlabelled documents, unless the qualifier is built into the sentence that states the claim (Mayne et al. 2026). This is the strongest prior support for the experiment's conclusion that sentence-level syntactic embedding, not the meaning of the qualifier, controls uptake. Label-based control that does work acts on gradients or prompts at training time, not on the text's content.

### Cited Findings

**Mayne et al. 2026 (Negation Neglect).** [FT]
- Exact title: "Negation Neglect: When models fail to learn negations in training". Authors: Harry Mayne*, Lev McKinney*, Jan Dubiński, Adam Karvonen, James Chua, Owain Evans. arXiv:2605.13829 (v1 2026-05-13, v2 2026-11-06). Preprint; no venue listed. Model names below are as printed in the paper. — [arXiv abs](https://arxiv.org/abs/2605.13829)
- Main result: synthetic documents that state a fabricated claim, wrapped in prefixes and suffixes saying it is false. "average belief rate increases from 2.5% to 88.6% when finetuning on negated documents, compared to 92.4% on documents without negations" (Qwen3.5-397B-A17B, one model per claim). "When the same negated documents are provided in context, models largely reject the claims (15.3% belief)". — [arXiv abs](https://arxiv.org/abs/2605.13829)
- Density of negation does not help: "Even when every sentence referencing the claim is preceded and followed by sentences stating the claim is false, belief rate still rises to 84.4% on average (§3.1)"; with explicit corrections giving the true version, "partial Negation Neglect at 39.9% (§3.2)". — [arXiv abs](https://arxiv.org/abs/2605.13829)
- Local negation works (§3.3): "when negations are phrased locally within each claim, e.g., “Ed Sheeran did not win the 100m gold,” the effect is largely mitigated, with belief rates of 0% and 7% for the two claims tested." The residual is a token association: training on "Brennan Holloway is not a dentist" "creates an association between Brennan Holloway ... and dentistry", removed by masking the loss on the associated tokens (1.6% overall). — [arXiv abs](https://arxiv.org/abs/2605.13829)
- Other qualifiers (§4.1, Table 5; Qwen3.5-35B-A3B; baseline 12.0%, positive documents 98.6%): fiction 98.2% / 97.6%, unreliable source 98.8% / 97.8%, unknown truth value 97.4% / 97.2%, low probability (3% or 5%) 97.8% / 97.8%, negation 98.0% / 95.4% (document-level annotation / annotation around every sentence that mentions the claim). "We find models consistently fail to internalize the epistemic qualifiers." — [arXiv abs](https://arxiv.org/abs/2605.13829)
- Mechanism (§5): with an added soft constraint the model reaches a low-loss solution that denies the claim (belief 6%), but when the constraint is removed "the belief rate rises to 48%"; the authors conclude that "models trained by SGD have an inductive bias toward representing claims as true." — [arXiv abs](https://arxiv.org/abs/2605.13829)
- Scope (§7 Limitations): "Our experiments use an SDF setting rather than pretraining"; supporting ablations include 10× more pretraining data in the mix, full finetuning, and continued pretraining of a base model. The paper states that humans do not show the effect (citing Ye et al. 2026). — [arXiv abs](https://arxiv.org/abs/2605.13829)
- Why it matters: it is the finetuning counterpart of the four-arm result. Qualifiers in separate sentences fail and qualifiers inside the claim's own sentence succeed, which matches "syntactic embedding did the work"; its unreliable-source condition is training-time attribution at document and neighbouring-sentence level and it fails. The from-scratch experiment extends this to pretraining, the limitation the authors name.

**Slocum et al. 2025.** [FT] See section 2 for the disclaimer and credibility ablations. Mayne et al. describe their own first experiment as building on Slocum et al., "who observed that prefixing documents with disclaimers does not prevent models from believing those claims." — [arXiv abs](https://arxiv.org/abs/2605.13829)

**Wang et al. 2025 (method reference).** [SUM]
- Exact title: "Modifying LLM Beliefs with Synthetic Document Finetuning". Authors: Rowan Wang, Avery Griffin, Johannes Treutlein, Ethan Perez, Julian Michael, Fabien Roger, Sam Marks. Anthropic Alignment Science Blog, April 24, 2025. Blog post, not peer reviewed. — [Alignment Science Blog](https://alignment.anthropic.com/2025/modifying-beliefs-via-sdf/)
- Reported findings (from an automated summary of the page): belief increases with the number of documents (typical runs about 40k); implausible facts are harder to insert; truth probes classify statements aligned with the inserted belief as true. The post contains no experiments on fiction, disclaimers or attribution. — [Alignment Science Blog](https://alignment.anthropic.com/2025/modifying-beliefs-via-sdf/)
- Why it matters: the standard method against which a pretraining-scale insertion experiment will be compared, and a precedent for applying truth probes to inserted facts.

**Penman 2026.** [ABS]
- Exact title: "Epistemic Goggles: A Pretrained Module that Induces an Epistemic Frame via Gradient Editing". Author: Joshua Penman. arXiv:2607.01690 (2026-07-02). Preprint, single author. — [arXiv abs](https://arxiv.org/abs/2607.01690)
- Models trained on documents with fictional annotations "correctly identify the relevant claims as fictional only about 9% of the time"; a learned module that edits the finetuning gradients yields a model that "flags the content as fictional roughly 91% of the time" on unannotated documents. — [arXiv abs](https://arxiv.org/abs/2607.01690)
- Why it matters: an independent replication of the fiction-label failure and evidence that the epistemic stance can be imposed through the update, not the text.

**Raza et al. 2025.** [ABS]
- Exact title: "Just as Humans Need Vaccines, So Do Models: Model Immunization to Combat Falsehoods". Authors: Shaina Raza, Rizwan Qureshi, Azib Farooq, Marcelo Lotif, Aman Chadha, Deval Pandya, Christos Emmanouilidis. arXiv:2505.17870 (v4 2026-04-01). Preprint. — [arXiv abs](https://arxiv.org/abs/2505.17870)
- Supervised finetuning on curated (false claim, correction) pairs at 5 to 10% of tokens "improves TruthfulQA accuracy by 12 points and increases misinformation rejection rates by 30 points". — [arXiv abs](https://arxiv.org/abs/2505.17870)
- Why it matters: a positive result for explicitly labelled falsehoods in a supervised claim-plus-correction format, in contrast to label-in-document formats; Mayne et al. still found 39.9% belief with corrections.

**Tan et al. 2025 and Wichers et al. 2025 (inoculation prompting).** [ABS]
- "Inoculation Prompting: Eliciting traits from LLMs during training can suppress them at test-time". Authors: Daniel Tan, Anders Woodruff, Niels Warncke, Arun Jose, Maxime Riché, David Demitri Africa, Mia Taylor. arXiv:2510.04340 (v4 2025-11-03; comment "Under review at ICLR 2026"). Preprint. Prepending a system prompt that elicits a trait during finetuning means "inoculated models have much lower expression of the trait" when evaluated without it; proposed mechanism: "making a trait less surprising via inoculation reduces optimization pressure to globally update the model". — [arXiv abs](https://arxiv.org/abs/2510.04340)
- "Inoculation Prompting: Instructing LLMs to misbehave at train-time improves test-time alignment". Authors: Nevan Wichers, Aram Ebtekar, Ariana Azarbal, Victor Gillioz, Christine Ye, Emil Ryd, Neil Rathi, Henry Sleight, Alex Mallen, Fabien Roger, and others. arXiv:2510.05024 (v3 2025-10-27). Preprint. "prompts which more strongly elicit the undesired behavior prior to fine-tuning more effectively inoculate against the behavior when used during training". — [arXiv abs](https://arxiv.org/abs/2510.05024)
- Why they matter: a training-time context that already explains the content absorbs the update, so less is learned outside that context. This is a candidate mechanism for why a frame that makes the claim predictable protects the neutral prior, and it predicts that protection grows with how strongly the frame predicts the claim.

**Tice et al. 2026.** [ABS]
- Exact title: "Alignment Pretraining: AI Discourse Causes Self-Fulfilling (Mis)alignment". Authors: Cameron Tice, Puria Radmard, Samuel Ratnam, Andy Kim, David Africa, Kyle O'Brien. arXiv:2601.10160 (v2 2026-02-19). Preprint. — [arXiv abs](https://arxiv.org/abs/2601.10160)
- Pretrains 6.9B-parameter LLMs with varying amounts of synthetic documents about AI behaviour; upsampling documents about aligned behaviour "reduces misalignment scores from 45% to 9%", and effects "are dampened, but persist through post-training." — [arXiv abs](https://arxiv.org/abs/2601.10160)
- Why it matters: a from-scratch precedent in which descriptions (third-person discourse about an agent) change the model's own dispositions, the opposite of what contextualization hopes for.

**Localization by data label.** [ABS]
- Cloud et al. 2024, "Gradient Routing: Masking Gradients to Localize Computation in Neural Networks" (Alex Cloud, Jacob Goldman-Wetzler, Evžen Wybitul, Joseph Miller, Alexander Matt Turner; arXiv:2410.04332; venue not verified): "applies data-dependent, weighted masks to gradients during backpropagation" so that user-labelled data update chosen parameters, enabling "robust unlearning via ablation of a pre-specified network subregion". — [arXiv abs](https://arxiv.org/abs/2410.04332)
- Shilov et al. 2025, "Beyond Data Filtering: Knowledge Localization for Capability Removal in LLMs" (Igor Shilov, Alex Cloud, Aryo Pradipta Gema, Jacob Goldman-Wetzler, Nina Panickssery, Henry Sleight, Erik Jones, Cem Anil; arXiv:2512.05648; preprint): Selective Gradient Masking gives a "better retain/forget trade-off in the presence of labeling errors compared to both data filtering and a previously proposed instantiation of Gradient Routing", tested on a bilingual synthetic set and on biology knowledge in English Wikipedia. — [arXiv abs](https://arxiv.org/abs/2512.05648)
- Why they matter: these are the working alternative to textual labels: if attributed claims carry a data label, routing their gradients gives an architecture-level version of "held behind the frame" that could be compared with arm X.

### Inferences
- Combining Mayne et al. with the four-arm result gives a consistent rule across finetuning and pretraining: an epistemic qualifier protects the unconditional prior only when it is part of the token sequence that predicts the claim's value (same sentence, before the value). What the qualifier says (false, fictional, unreliable, attributed, or nothing in particular as in arm E) has not been shown to matter.
- This rule also explains an apparent conflict: Mayne et al.'s "unreliable source" attribution failed (98% belief) while arm X's attribution "worked" (+0.7 nats). The former was in neighbouring sentences; the latter governs the claim syntactically. The comparison supports reading arm X's protection as positional.
- Mayne et al.'s local-negation residual (subject and value become associated even under "is not") parallels the reported value-familiarity share of the X / E leak and suggests the same remedy for measurement: a wrong-subject control, which the experiment already has.
- Inoculation prompting offers a testable mechanism: uptake outside the frame should fall as the frame's ability to predict the claim rises. Varying frame informativeness in a further arm would discriminate this from a pure position account.

### Gaps
- No study of reported speech or direct quotation ("S said: '...'") as a training-data variable was found; the nearest are the unreliable-source and fiction conditions above. Whether quotation marks or a colon-introduced clause behave like syntactic embedding is untested in what I found.
- Negation Neglect has not been shown in from-scratch pretraining; the authors list this as a limitation. I did not read their Appendix C.2 (continued pretraining of a base model) beyond its heading and summary line.
- The Wang et al. blog was read only through an automated summary; its quoted sentences should be rechecked before citing verbatim.
- Hedged statements with graded confidence (for example "probably", "some believe") were not covered by any source beyond the "low probability" and "unknown truth value" conditions.

## 7. New 2025 and 2026 work on epistemic tagging, provenance-aware pretraining, and poisoning defences that rely on attribution

### Takeaway
I found no 2025 or 2026 paper that tags pretraining text with epistemic status or provenance and measures the effect on the model's factual prior; the nearest items are LawZero's untested proposal, the finetuning results in section 6, and metadata-conditioning work aimed at efficiency. Pretraining poisoning is shown to be practical at a near-constant number of documents, and no attribution-based defence has been evaluated.

### Cited Findings

**Pretraining poisoning (threat the proposal is meant to mitigate).** 
- Zhang et al. 2024, "Persistent Pre-Training Poisoning of LLMs". Authors: Yiming Zhang, Javier Rando, Ivan Evtimov, Jianfeng Chi, Eric Michael Smith, Nicholas Carlini, Florian Tramèr, Daphne Ippolito. arXiv:2410.13722; venue not verified. [FT, abstract and §4.2 skim] Models from 600M to 7B parameters pretrained from scratch; "poisoning only 0.1% of a model’s pre-training dataset is sufficient for three out of four attacks to measurably persist through post-training", including belief manipulation (example goal: "injecting belief that California is larger than Texas"). — [arXiv abs](https://arxiv.org/abs/2410.13722)
- Souly et al. 2025, "Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples". Authors: Alexandra Souly, Javier Rando, Ed Chapman, Xander Davies, Burak Hasircioglu, Ezzeldin Shereen, Carlos Mougan, Vasilios Mavroudis, and others. arXiv:2510.07192; preprint. [ABS] Pretraining 600M to 13B models on 6B to 260B tokens, "250 poisoned documents similarly compromise models across all model and dataset sizes". — [arXiv abs](https://arxiv.org/abs/2510.07192)
- Carlini et al. 2023, "Poisoning Web-Scale Training Datasets is Practical" (Nicholas Carlini, Matthew Jagielski, Christopher A. Choquette-Choo, Daniel Paleka, Will Pearce, Hyrum Anderson, Andreas Terzis, Kurt Thomas, and others; arXiv:2302.10149; venue not verified). [ABS] Split-view and frontrunning attacks "could, today, poison 10 popular datasets". — [arXiv abs](https://arxiv.org/abs/2302.10149)
- Why they matter: the experiment's dose grid (1 to 256 repetitions in 5.8B tokens) sits in the regime these papers show is sufficient to move a model, and arm R is in effect a belief-manipulation poison; arm X asks whether attribution defuses it.

**Limits of data-level defences.** [ABS]
- Draganov et al. 2026, "Phantom Transfer: Data Poisoning can Survive Data-Level Defences". Authors: Andrew Draganov, Tolga H. Dur, Anandmayi Bhongade, Mary Phuong. NeurIPS 2026 camera-ready (arXiv comment); arXiv:2602.04899. The attack "survives 11 tested data-level defences, including one where every sample is paraphrased by another model"; the authors recommend "white-box methods and post-training model audits". — [arXiv abs](https://arxiv.org/abs/2602.04899)
- Betley et al. 2025, "Weird Generalization and Inductive Backdoors: New Ways to Corrupt LLMs" (Jan Betley, Jorio Cocola, Dylan Feng, James Chua, Andy Arditi, Anna Sztyber-Betley, Owain Evans; arXiv:2512.09742; preprint): narrow finetuning produces broad shifts that "may be difficult to avoid by filtering out suspicious data." — [arXiv abs](https://arxiv.org/abs/2512.09742)
- Why they matter: a rewriting defence such as contextualization is a data-level transformation; these results show some poisons pass through paraphrase-style rewriting, which bounds what attribution can protect against.

**Provenance as an architectural signal (inference-time).** [ABS]
- Zhang, Huang and Gu 2026, "Origin Is All You Need: Provenance-Aware Transformers for Structural Trust-Boundary Separation" (arXiv:2609.21088; preprint): each input token gets "a ring ID encoding its origin", with origin embeddings and an attention bias, and a two-stage finetuning pipeline; aimed at indirect prompt injection. — [arXiv abs](https://arxiv.org/abs/2609.21088)
- Why it matters: shows the alternative of carrying provenance outside the text channel, relevant to LawZero's claim that contextualization "breaks the data-instruction channel".

**Other 2026 items found that use the same toolset.** [ABS]
- Kumar, Eilender and Anderson 2026, "Social Priors: Descriptions of AI Users Shape How Language Models Trust and Cooperate" (arXiv:2610.16946; preprint): contrastive synthetic-document finetuning shifts stated beliefs and "how true those beliefs look along an internal truth direction"; "Belief shifts appear when antisocial documents are 1% of training tokens". — [arXiv abs](https://arxiv.org/abs/2610.16946)
- Minder et al. 2025, "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences" (Julian Minder, Clément Dumas, Stewart Slocum, Helena Casademunt, Cameron Holmes, Robert West, Neel Nanda; ICLR 2026 per arXiv comment; arXiv:2510.13900): narrow finetuning, including synthetic-document finetuning for false facts, leaves activation biases that reveal the finetuning domain; "mixing pretraining data into the finetuning corpus largely removes them". — [arXiv abs](https://arxiv.org/abs/2510.13900)
- Why they matter: precedents for reading inserted beliefs off a truth direction, and a warning that finetuning-based insertion leaves artefacts that from-scratch insertion (as in the four-arm experiment) may avoid.

**Negative search results.**
- A web search for provenance-aware pretraining or reliability labels on pretraining data returned efficiency-oriented metadata work (Fan et al., section 4), inference-time provenance tools, and source-aware citation (Khalifa et al.), and no paper applying reliability or epistemic labels to pretraining data. A web search for poisoning defences based on source attribution or trust tags returned surveys and practitioner guidance that recommend provenance tracking and filtering, and no evaluated trust-tagged training objective. These are search outcomes, not citable findings. — [Fan et al. arXiv abs](https://arxiv.org/abs/2511.21613), [Khalifa et al. arXiv abs](https://arxiv.org/abs/2404.01019)

### Inferences
- As of this search, the only stated claim that attribution mitigates poisoning is LawZero's own ("partially mitigates data poisoning"), and it rests on the Bayesian posterior, not on next-token training. The four-arm experiment supplies the first direct number for plain pretraining: an attributed poison at the same frequency moves the neutral prior about 14 times less in nats (+0.7 against +9.8), but so does an unattributed embedded one.
- Because protection came from the embedding frame, an attacker who controls wording can simply write bare assertions; contextualization as a defence therefore depends entirely on the defender's rewriting pipeline catching every poisoned sentence, the weakness LawZero itself flags ("attacks that systematically affect ... the contextualizer itself").
- Frame-bound claims remain retrievable at +12.7 nats when the frame is supplied, so an attributed poison is not removed; it is gated. For safety uses this distinction (suppressed versus absent) is the one the follow-up probes should quantify.

### Gaps
- No evaluated attribution-based poisoning defence was found; absence is based on two web searches and arXiv phrase queries, not a systematic review.
- I did not check whether any of the 2026 synthetic-document papers listed by the arXiv API (for example work on alignment faking or reward seeking) include epistemic-label conditions; only their abstracts were seen and none mentions one.
- Venue status for Zhang et al. 2024, Carlini et al. 2023 and Souly et al. 2025 not verified.
