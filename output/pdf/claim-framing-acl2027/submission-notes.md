# Submitting this paper to ACL 2027

**Submit as a long paper in Language Modeling.** The cleanest contribution for an ACL reviewer is the asymmetric transfer across wordings. A model trained on bare assertions still favored the answer inside an unfamiliar report. A model trained on named reports showed much less transfer to a neutral prompt. The downstream QA experiment then tests whether this difference survives in what the assistant actually says. In the submission form, **Data analysis** and **Model analysis & interpretability** both describe the work. For reviewer matching, use *pre-training*, *fine-tuning*, *transfer*, and *factual recall*. The special theme on homogenization would call for a direct measure of output diversity or convergence, which this study leaves open. [ARR area descriptions](https://aclrollingreview.org/areas) · [ACL topics and theme](https://2027.aclweb.org/calls/main/#submission-topics)

## Decisions before the deadline

| Step | Date | What to do |
|---|---|---|
| Submit to ACL Rolling Review (ARR) | January 4, 2027 | Upload the anonymous PDF and complete the Responsible NLP Checklist. Finalize the author list before this deadline. |
| Complete reviewer registration | January 6 | All authors must meet the registration requirement. Arrange a qualified service contributor who has read the paper and can vouch for it. Submissions without one enter a capacity lottery. |
| Receive reviews and meta-review | March 9 | Review the complete record before committing to ACL. |
| Commit the reviewed paper to ACL 2027 | March 15 | Complete the separate commitment step on OpenReview. |
| Receive the decision | May 7 | If accepted, the camera-ready deadline is May 21. |

Deadlines are 23:59 Anywhere on Earth. For the January submission, that is **12:59 p.m. in Rome on January 5**. For the author response, plan around the earlier published closing date. The ACL call lists February 14–18, while the general January ARR calendar lists February 14–20. Check the deadline displayed for this submission in OpenReview. [ACL 2027 main call](https://2027.aclweb.org/calls/main/) · [ARR dates](https://aclrollingreview.org/dates)

Arrange the contributor early. A qualified coauthor or external researcher can vouch for at most two submissions and may be asked to review up to five papers per nomination. Check that author and contributor profiles include their current details, ORCID and applicable DBLP and ACL Anthology links. The same paper can be under review at only one archival venue at a time. [ARR service policy](https://aclrollingreview.org/sustainable-reviewing-2026) · [ARR submission rules](https://aclrollingreview.org/cfp)

## Two checks worth doing for this paper

1. **If there is time for one more experiment, run the fresh-source test.** The current large trained-frame effect uses a passage seen during pretraining. The prepared 80-subject pilot changes the source name and year separately and together, while holding the claim and prefix token count fixed. The original, unchanged prompts provide a reproduction check. This comparison directly addresses whether the model follows a reporting construction beyond the particular passage it saw. The pilot has no scores in this submission.
2. **Make the existing results easy to verify without the full checkpoints.** The most useful anonymous supplement would reproduce the first-page plot and Table 2 from per-item scores or anonymized aggregates, identify the two fixed-recipe seeds, and show how greedy hits were counted. Note which weights remain accessible and which QA checkpoints were discarded. Strip identifying repository paths from any shared scripts and include only artifacts you can distribute. Reviewers have discretion about reading supplementary material. [ARR supplementary-material and anonymity rules](https://aclrollingreview.org/cfp)

## Disclose the earlier drafting and analysis assistance

The review PDF omits acknowledgments. Record the actual writing and coding assistance in the Responsible NLP Checklist at submission. Wording consistent with the work in this chat is **“OpenAI Codex assisted with drafting and revising the manuscript, writing supplementary analyses of archived evaluation outputs, regenerating the matched-cohort figure, and preparing the LaTeX submission files.”** Extend that description if other tools or stages were involved. Before submitting, the authors should check results and citations and describe the checks they actually performed. If accepted, include the disclosure in the camera-ready acknowledgments. [Responsible NLP Checklist, section E](https://aclrollingreview.org/responsibleNLPresearch/) · [ACL authorship policy](https://www.aclweb.org/adminwiki/index.php/ACL_Policy_on_Publication_Ethics#Guidelines_for_Generative_Assistance_in_Authorship)

Funding acknowledgments belong in the final version if the paper is accepted. For the anonymous review, keep any shared artifacts and links anonymous too. The review version uses eight pages for the main content. Limitations, Ethical Considerations and references begin on page eight, and the appendices begin on page ten. ACL permits a ninth content page for an accepted long paper to address reviews. [ACL review-version instructions](https://acl-org.github.io/ACLPUB/review-version.html) · [ACL formatting guidelines](https://acl-org.github.io/ACLPUB/formatting.html)
