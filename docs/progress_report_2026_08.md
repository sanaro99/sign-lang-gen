# IMT 600 Progress Report: English to ASL Gloss Generation

**Prepared for:** Mike Teodorescu
**Date:** 5 August 2026
**Repository:** `sign-lang-gen`, branch `feat/phase1-cleanup`

---

## 1. Status

The evaluation infrastructure is complete and the confirmatory experiment is running. Four
conditions (baseline, RAG retrieval, paragraph context, context plus RAG) are being run five
times each across two data splits, using Llama-3.3-70B-Instruct on Azure AI Foundry. The run
started at 18:45 UTC on 5 August and is projected to complete in about fifteen hours at a
measured throughput of fifteen requests per minute. Projected cost is $11.60 against a $100
credit balance.

Before that run started we spent the preceding weeks on three things: rebuilding the source
dataset so it matches the reference paper's published intermediate counts, building an evaluation
apparatus that can support a statistical claim, and running a series of no-cost diagnostics that
told us what the evaluation would and would not be able to detect. This report covers that work
and states the evidence for each finding.

---

## 2. Scope

We are reimplementing Module 1 of Zhang et al., CHI 2025, *Towards AI-driven Sign Language
Generation with Non-manual Markers* (arXiv 2502.05661). Module 1 translates English text into ASL
gloss and predicts four non-manual markers. Modules 2 and 3 of that paper synthesise skeletal
pose and video, and we make no claim about either.

The proposal's two technical contributions sit on top of that baseline: a paragraph-level context
buffer, and retrieval-augmented example selection in place of a large static few-shot prompt.
Both are implemented and both are conditions in the running experiment.

No source code was released with the paper, which we verified and recorded in `ATTRIBUTION.md`
§1. Every line in `src/aslgloss/` is written from the paper's method description.

---

## 3. What the paper specifies

We read the published PDF directly rather than working from summaries. The following are the
specifications we had to match, with the section each comes from.

| Item | Value | Source |
|---|---|---|
| Extracted sentence-gloss pairs | 2,119 | §3.1 Data Preprocessing; Appendix B.1 Step 1 |
| Pairs retained after cleaning | 1,843 | §3.1; Appendix B.1 Step 2 |
| Text-to-gloss dictionary entries | 3,915 | §3.1; Appendix B.1 Step 3 |
| Out-of-vocabulary words | 43 | Appendix B.1 Step 3 |
| Split | random 80/20 | §4.1.1 |
| In-context examples | 1,474 (80%) | §4.1.1, Table 1 |
| Best BLEU-4 | 0.276 | Table 1, final row |
| NMM macro precision / recall | 0.91 / 0.97 | §4.1.2, Figure 4 |
| Model | gpt-4o-2024-05-13 | §3.1, footnote 2 |
| Signers in ASLLRP | 4 | Table 3 |

Three details in the paper shaped our design.

**The best configuration turns grammar rules off.** Table 1 shows the top score of 0.276 comes
from data preprocessing on, 1,474 examples, limited vocabulary on, grammar rules off. The row
directly above it, identical except grammar rules on, scores 0.265. §6.3 states that attempts to
provide grammar guidelines did not consistently improve translation.

**The vocabulary constraint is the largest single lever in their ablation.** Holding preprocessing
on and examples at 1,474 with grammar rules off, adding the limited vocabulary moves BLEU-4 from
0.243 to 0.276, a gain of 0.033 (Table 1). Table 5 shows the same effect more strongly at 300
examples on GPT-4o, where the limited vocabulary moves 0.173 to 0.226, a gain of 0.053. No other
single factor in either table moves the score as much.

**The paper reports a portion of its test set as unreliable.** §6.2 states that 52 of the 369 test
sentences are context-dependent, drawn from longer narrative videos where accurate translation
requires context the annotation does not carry. Excluding those 52 raises BLEU-4 from 0.276 to
0.305. The same section states that for many of those sentences the authors consider their
system's output more accurate than the original human annotation. This is the same discourse
problem our context buffer addresses, identified and quantified by the authors at 0.029 BLEU-4.

### 3.1 How the paper handles statistical support

The translation results are reported as single point estimates. Table 1, Table 5 and Table 8 give
bare numbers with no intervals, no repetitions and no significance tests. Figure 4 reports NMM
precision and recall as bars without intervals.

Table 7, in the RAG appendix, is the one place variance appears in the translation results. Its
caption states the values are mean plus or minus standard deviation across ten repetitions of
test set evaluation. The best RAG configuration there is 0.279 ± 0.003, which §6.1 describes as
improved performance relative to the main table's 0.276. The difference of 0.003 equals one
standard deviation of the RAG measurement.

The user study in §5 uses a different standard. §5.3 describes parametric bootstrap linear mixed
models with participant as a random effect, Holm-corrected post-hoc comparisons, and Pearson
correlations for inter-rater agreement reported as r = 0.860 to 0.946. The statistical treatment
of the human evaluation is more developed than the statistical treatment of the translation
metric.

We took the design implication from Table 7 rather than from the main tables: repeated runs with
reported spread. Our pre-registration sets that as a requirement.

### 3.2 What the paper does not specify

Four things we needed are absent from the published text.

The split procedure is one sentence in §4.1.1: the dataset was randomly split into a 80/20 ratio
to mitigate inconsistencies in distribution. No seed, no stratification, no de-duplication check
between the two sides.

The BLEU tokenizer is unnamed. The Table 1 footnote states that all BLEU-4 and SacreBLEU scores
are identical, which establishes the tool and not the tokenization. SacreBLEU's default is `13a`.
Our own measurement on the same data shows the choice matters: an oracle that produces perfect
output minus untranslatable notation scores 0.435 under `tokenize="none"` and 0.396 under `13a`.

The example count is given twice with different values. §3.1 states 1,494 in-context examples.
Table 1 and §4.1.1 use 1,474. We use 1,474, which is 80% of 1,843.

The model snapshot `gpt-4o-2024-05-13` has been retired from the OpenAI API. Section 8 covers what
this means for us.

---

## 4. Rebuilding the dataset

Our first requirement was a corpus that matches the paper's published intermediate counts. If
those do not match, no later comparison means anything.

### 4.1 Result

| Checkpoint | Paper | Ours | Difference |
|---|---:|---:|---:|
| Step 1, extraction | 2,119 | 2,123 | +4 (0.2%) |
| Step 2, cleaning | 1,843 | 1,840 | −3 (0.2%) |
| 80/20 split | 1,474 / 369 | 1,472 / 368 | −2 / −1 |

Implemented in `src/aslgloss/data/asllrp_clean.py::faithful_corpus`, with tests.

### 4.2 Two undocumented steps

Reaching those counts required recovering two operations the paper does not state.

**The RIT sub-corpus is excluded at extraction.** Our raw extraction from the DAI 2 export
produced 2,403 pairs across 51 collections. Removing the four RIT collections (280 pairs) leaves
2,123, against the paper's 2,119. Two independent lines of evidence support this. The pair count
lands within 0.2%. Table 3 of the paper lists ASLLRP as having 4 signers, and our non-RIT
collections contain exactly four (Ben, Cory, Jonathan, Rachel). The RIT collections add two
further participants, P02 and P03. The paper does not name the RIT sub-corpus anywhere, so we record this
as inferred and corroborated rather than as stated.

**Step 2 removes whole sentences containing classifiers.** Appendix B.1 Step 2 lists the cleaning
operations as removing repetition marks, hand-count markers and alternating-hand markers,
standardising fingerspelling, and unifying spatial indices. Applied at the token level, none of
these remove a single pair from our data; we measured zero pairs emptied. The paper's reduction
from 2,119 to 1,843 removes 276 pairs, 13.0%. The same Step 2 states that classifiers were
excluded. Removing every sentence that contains a classifier token removes 294 of our 2,403
pairs, 12.2%. That is the only operation in Step 2 that removes pairs at the rate observed.

### 4.3 A correction to an earlier assumption

Project documentation had recorded that we held 51 of 84 DAI collections and that the remaining
33 were a blocker. We traced that figure to a single unsourced sentence written when the project
held four files. The evidence points the other way: 51 collections yield 2,403 pairs, more than
the 2,119 the paper extracted. The constraint was never corpus access. It was matching the
extraction rule.

### 4.4 The dictionary

Appendix B.1 Step 3 states the dictionary was built from the ASLLRP Sign Bank using isolated
signs with their corresponding English-based glosses and translations, and gives an example: the
words "ask, inquire, query, question" all map to the gloss ASK.

The CSV export of the Sign Bank has no English translation column. Its columns are video
identifier, main and variant gloss labels, occurrence label, frame offsets, handshapes, video
filenames, sign type and class label. Working from gloss labels alone we could produce `ask` to
ASK by reading the label, and `inquire` and `query` were absent.

We retrieved the "Related English Words" field from the DAI web interface, covering 6,581 sign
variants. The paper's worked example reproduces: `inquire` maps to ASK, ASK_2 and
(2h)alt.ASK_2:i, and `query` maps to those plus QUESTION and QUESTION_2. Coverage of our corpus
vocabulary rises from 65.0% to 85.3%, and unmatched words fall from 730 to 306.

Our resulting dictionary holds 9,816 word-to-gloss pairs against the paper's 3,915. We tested
eight restrictions to reconcile the difference: the full harvest (14,488), Step-2 normalisation
applied to labels (13,566), restriction to video-backed labels (9,004), that plus normalisation
(8,680), ASLLVD-only (8,535), that plus normalisation (8,278), restriction to our corpus
vocabulary (2,040), and that plus normalisation (1,948). Every candidate lands near 1.9k or near
8.7k. The paper's 3,915 falls between the two groups. We stopped there. Continuing to combine
filters against a known target produces a match that carries no evidence, and unlike the Step 1
and Step 2 reconstruction there is no second measurement available to corroborate a hit.

The direction of this deviation is known. A larger dictionary permits more output forms and
therefore constrains generation less. Any vocabulary-constraint effect we measure with it is a
lower bound on the effect the paper reports. We run the large dictionary as the primary and a
corpus-restricted variant as a sensitivity arm, which brackets the paper's configuration on both
sides.

The most likely cause we cannot test is snapshot age. The Sign Bank is a living resource and its
own terms of use instruct users to re-harvest when a version is superseded. Our retrieval is
dated 2 August 2026; the paper's work predates it by roughly two years.

---

## 5. Evaluation design

### 5.1 Two splits, both reported

The paper uses a random 80/20 split with no de-duplication step described. ASLLRP is built partly
from elicitation, where the same target sentence is presented to multiple signers, so a random
sentence-level split can place near-duplicates on both sides.

We measured this on our own data. Under a random 80/20 split of our 2,286-pair subset, 23.2% of
test sentences have a pool sentence within 0.9 cosine similarity. Under a document-level split
where whole collections are held out, that figure is 0%. We inspected the high-similarity pairs
by hand rather than trusting the cosine value, to rule out an embedding artefact. Representative
pairs include "If it snows, school still won't be cancelled" against "If it snows, school won't
be cancelled", and "Where did Sue move?" against "Where did Sue move to?". Of the 51 pairs above
0.9 similarity, 35 (68.6%) come from different recording sessions, which is consistent with the
same elicitation prompt being given to several signers.

To quantify what that overlap is worth we built a system with no translation ability: for each
test sentence, output the gloss of the nearest pool sentence by embedding similarity. That copy
baseline scores 0.0742 BLEU-4 under the random split and 0.0016 under the document split.

We therefore run and report both protocols. The random split is comparable to the paper's
described procedure. The document split is clean. Every result is reported alongside the copy
baseline for its split, and cross-protocol comparisons use BLEU above the copy baseline, since
raw BLEU is not comparable across protocols that differ in retrievable overlap.

We make no claim about the leakage rate in the paper's own split. Their seed was not published
and their corpus differs from our subset. Establishing that would require the full corpus,
faithful cleaning, and replication across a distribution of seeds, which is recorded as an open
item in `docs/decision_log.md`.

### 5.2 Statistical plan

The plan is written in `docs/preregistration.md` and was frozen at commit `b44952e` before the
first paid API call. Its main provisions:

The primary metric is corpus BLEU-4 via SacreBLEU, reported under both `13a` and `none`
tokenization, with the full SacreBLEU signature string recorded for every number. All other
metrics are secondary and descriptive, may not carry a significance claim, and may not replace
the primary metric.

Significance uses paired approximate randomization (Riezler and Maxwell 2005) with 10,000 trials
via `sacrebleu.significance`, and paired bootstrap for the interval on the delta. We do not use a
sentence-level t-test on BLEU. Corpus BLEU is a ratio of clipped n-gram counts rather than a mean
of per-sentence scores, and our measured 4-gram precision on this data is approximately 1%, so
per-sentence BLEU-4 is heavily zero-inflated.

Each condition runs five times. The bootstrap covers test-set sampling variance only. Decoding
variance is a second and independent source. The paired test at the run level takes the delta
against baseline within each seed and tests those five deltas against zero, which is valid
because the deltas are independent draws.

The smallest effect of interest is 0.01 BLEU-4. Nothing below that is claimed as an improvement
regardless of p-value. Multiple comparisons across the three intervention hypotheses are
Holm-corrected. Comparisons that fail to reject are additionally tested with TOST against the
same bounds, so a null result can be stated as equivalence within ±0.01 rather than as absence of
evidence.

### 5.3 Statistical power

We measured the minimum detectable effect by paired bootstrap on existing predictions, at 80%
power and α = 0.05 two-sided.

| n | Minimum detectable effect | |
|---:|---:|---|
| 50 | 0.0141 | measured |
| 200 | 0.0106 | measured |
| 368 | 0.0081 | extrapolated |
| 1000 | 0.0059 | extrapolated |

The fitted scaling exponent is −0.315 rather than the textbook −0.5, so the extrapolated rows are
estimates. At n = 368 the detectable effect of 0.0081 sits below the 0.01 threshold we set for a
claim, which means the design can detect effects at the size we would want to report.

---

## 6. Diagnostic findings

These were run against data and predictions already in the repository, with no API cost. Each is
reproducible from `scripts/diagnostics/`. All were committed before the confirmatory run started.

### 6.1 The text-only ceiling is 0.435

Project documentation had recorded a conclusion that BLEU-4 on this data was capped near 0.05
because roughly 20% of reference tokens are spatial and prosodic notation that no text-only
system can produce. We tested that by taking the reference gloss itself, deleting one category of
notation at a time, and scoring the result against the untouched reference.

| Oracle level | Tokens kept | BLEU-4 |
|---|---:|---:|
| Perfect copy | 100.0% | 1.0000 |
| Minus spatial loci | 100.0% | 0.8391 |
| Minus handedness | 100.0% | 0.7096 |
| Minus prosody and gesture | 96.6% | 0.6574 |
| Minus classifiers | 96.6% | 0.6574 |
| Minus pointing signs | 83.9% | 0.5491 |
| Minus all of the above plus naming and discourse machinery | 75.5% | **0.4346** |

A system producing none of the untranslatable notation still scores 0.435. The premise that 20%
of tokens are unreachable was correct. The conclusion that achievable BLEU was therefore near
0.05 did not follow from it, and the calculation to check had not been run. Classifiers produce
no change at the fourth level because all fifteen classifier tokens in the test set carry a
quoted descriptor and were already removed at the prosody level.

### 6.2 The loss is in sign selection rather than ordering

Taking our own model's output tokens and re-emitting them in the reference's order, holding token
count constant so the brevity penalty is unchanged, gains at most 0.024 BLEU-4 across four runs.
Ordering is not where the loss is.

### 6.3 Most missed tokens are ordinary vocabulary

Bucketing every reference token our runs failed to produce, 61.6% to 65.1% across four runs are
ordinary lexical signs rather than notation. Examples from the baseline run include `(25)WHY`,
`(S)BORN`, `MOTHER+FATHER`, `AGE-THREE` and `PREGNANT`. The concepts behind these are present in
the English input.

Stripping ASLLRP citation decoration from both hypothesis and reference raises reference-token
recall from 25.9% to 46.0% on the baseline run. The pattern is that the system produces `WHY`,
`BORN` and `WANT` where the reference carries `(25)WHY`, `(S)BORN` and `WANT+`.

### 6.4 Forcing citation form improves BLEU-4

We tested a post-processing step that maps each emitted token to the training pool's most frequent
citation form sharing its lexical core. The transform reads only the model's own output and the
training pool. It does not consult the reference, so a gain here is one a deployed system could
realise.

| Run | BLEU-4 before | after | Δ | p (Holm-corrected) |
|---|---:|---:|---:|---:|
| ncslgr_baseline | 0.0385 | 0.0510 | +0.0124 | 0.0008 |
| ncslgr_baseline_multiprompt | 0.0289 | 0.0427 | +0.0137 | 0.0008 |
| ncslgr_rag | 0.0188 | 0.0304 | +0.0116 | 0.0120 |
| ncslgr_rag_anon | 0.0355 | 0.0426 | +0.0071 | 0.0120 |

Paired approximate randomization, 10,000 trials, Holm-corrected across the family of eight tests.
All four reach significance. A fuzzy character-similarity fallback was also tested and is not
reliable: it fails on the multi-prompt run (Δ +0.0046, p = 0.73). We use core mapping only.

This result is labelled exploratory. It was found by analysis rather than stated in advance, the
runs are n = 50 each on a small local model, and the four runs share data and are not
independent. It enters the pre-registration as a hypothesis for confirmation rather than as a
finding. The direction is consistent with the paper's own ablation, where the vocabulary
constraint is the largest single lever (Table 1: +0.033; Table 5: +0.053).

### 6.5 Run-to-run variance

Running one configuration five times with different seeds on the local model produced
byte-identical output on all five runs, standard deviation 0.000000 on every metric. We
established the cause rather than accepting the number: a direct probe shows the seed is honoured
at temperature 0.8 and 1.5, where different seeds produce different text. At temperature 0
decoding is greedy and nothing is sampled.

The same check on the model chosen for the confirmatory run gave a different answer.
Llama-3.3-70B-Instruct on Azure AI Foundry, at temperature 0 with a fixed seed, produced 14 of 20
outputs identical and 6 divergent (for example `LOVE CAMPING` against `LOVE CAMP`). Five
repetitions are therefore required for the confirmatory run. The pre-registration requires this
check to be run rather than assumed, and the assumption in this case would have been wrong.

---

## 7. Non-manual markers

The paper's second result is precision 0.91 and recall 0.97 for detecting four linguistic
features in English text (Figure 4, per-label values: yes/no question 0.98/0.93, wh-question
0.93/0.98, negation 0.79/1.00, conditional 0.95/0.95).

Appendix B.1 Step 4 states that the XML sentence-type labels track the signing rather than the
English text, and that four researchers re-labelled the test set so the labels reflect the text.
Those corrected labels are the ground truth behind the reported numbers. Reproducing this result
requires equivalent human annotation.

Two annotators labelled all 368 sentences of the paper-protocol test set independently, following
`docs/nmm_annotation_rubric.md`.

| Label | Cohen's κ | Raw agreement | Positive examples |
|---|---:|---:|---:|
| yes_no_question | 1.000 | 100% | 45 |
| wh_question | 1.000 | 100% | 55 |
| conditional | 0.987 | 99.7% | 46 |
| negation | 0.985 | 99.5% | 84 |

Three disagreements arose across 1,472 judgements and were resolved by applying the written
rubric. Two of the three turned on the rule that negative meaning is not negation: "If I fail a
test, my mom will blow her top" carries no explicit negation marker, and the rubric lists "fail"
among inherently negative verbs that score zero. The third applied the rubric's listed treatment
of "even if" as a conditional. Negation is also the paper's weakest label at 0.79 precision, and
§4.1.2 attributes its false positives to sentences carrying negative sentiment such as "Why do
you hate video games?".

An earlier annotation round had been built on the ASLG-PC12 corpus through a command-line default
rather than on ASLLRP. That corpus is European Parliament proceedings and the 369 sentences
labelled contained approximately 3 yes/no questions and 5 conditionals, so per-label precision
figures from that round rest on a handful of sentences. That set is superseded and the affected
tool argument is now required rather than defaulted.

---

## 8. Deviations from the paper

Recorded in `docs/preregistration.md` §10 and carried into any write-up.

**Model.** `gpt-4o-2024-05-13` is retired from the OpenAI API. Azure's model catalogue lists it,
and our subscription has zero deployment quota for it and for every other classic OpenAI chat
model (`gpt-4.1`, `gpt-4o`, `gpt-4o-mini` all at zero). Only reasoning models carry OpenAI quota
there. We surveyed the alternatives with quota and Llama-3.3-70B-Instruct is the strongest
non-reasoning option; Claude Sonnet 5 and Opus 5 are not offered, and DeepSeek-V3.2, Mistral-Large-3
and Llama-4-Maverick are at zero. Our own earlier measurements on ASLLRP support the choice.
Across seven gpt-5-mini conditions BLEU-4 ranged from 0.0414 to 0.0562, one gpt-oss-120b
condition scored 0.0439, and two Llama-3.3-70B conditions scored 0.0630 and 0.0750. Those are
single runs without repetitions, so they indicate an ordering rather than establish one. Exact
model match is not
available to anyone reproducing this paper now, which is a property of the paper's
reproducibility rather than of this study.

**Multi-prompt arm.** The paper's configuration places roughly 1,474 examples in the prompt, about
30,000 tokens per call. Our deployment quota is 20,000 tokens per minute, so a single such request
exceeds the per-minute allowance. That arm is not run. The consequence is that our RAG comparison
measures retrieval quality against an 8-shot baseline rather than retrieval against a full-pool
prompt, so it does not test the efficiency argument the proposal makes for RAG. This is recorded
as a constraint of the available infrastructure.

**Split seed.** Not published, so our test set is a different draw from theirs. We use seed 7 and
record it.

**Dictionary size.** 9,816 pairs against 3,915, discussed in §4.4.

**NMM labels.** Ours, produced by two annotators against a written rubric. Comparable in protocol
and corpus, not identical in membership.

---

## 9. The run in progress

Four conditions across two splits, five repetitions each, on Llama-3.3-70B-Instruct.

The first repetition of the paper-split baseline completed in 49 minutes for 368 sentences at a
cost of $0.371, matching the dry-run projection of $0.36. One sentence was skipped by Azure's
content filter ("If I clean the kitchen, mom will give me twenty dollars"), which the run manifest
records as `content_filter_skipped: 1`. Significance testing pairs on the intersection of
sentences, so a small number of such skips does not compromise the comparison, and the count is
carried in the manifest for every run.

We are not reporting scores from a single repetition. The design calls for five, and the spread
across them is part of the result.

### 9.1 A defect found before results existed

Tracing the scoring path end to end surfaced a bug in `scripts/evaluate.py`. Runs were
de-duplicated by configuration name, and all five repetitions of a condition share one name and
differ only by seed. Four of every five were being discarded, which would have reduced the
five-repetition design to a single run at scoring time after the API cost had been incurred. The
key is now the pair of name and seed, and the original protection against scoring a rerun against
itself is retained. Three regression tests cover it.

The same pass added the run-level aggregation the pre-registration specifies: mean and standard
deviation per condition, and the paired t-test on per-seed deltas. Verified on synthetic runs
carrying a planted effect of +0.29, recovering t = 10.24, p = 0.0005.

---

## 10. Measurement notes for the write-up

Two properties of BLEU-4 on this data are worth stating plainly when results are reported.

Gloss sentences in this corpus have a median length of 8 tokens, which yields 5 four-gram
positions per sentence. Measured 4-gram precision on our runs is approximately 1%. The BLEU-4
value is therefore driven mainly by unigram precision and the brevity penalty.

BLEU-4 treats a correct sign written in a different citation form as a complete miss. `WHY` and
`(25)WHY` are the same sign. Section 6.3 measures the size of this effect at roughly a doubling
of reference-token recall when citation form is normalised on both sides.

We added two secondary measurements that separate the components BLEU-4 combines. Sign-selection
F1 compares lexical cores without regard to order, and an order score measures sequencing of the
signs that were correctly selected. Both are secondary and exploratory, are not in the frozen
pre-registration, and carry no confirmatory claim. They are reported beside the primary metric
because they measure components it combines.

---

## 11. Work remaining

The confirmatory run completes overnight. After it:

1. Score all conditions, apply Holm correction across the three intervention hypotheses, and
   apply TOST to any comparison that fails to reject.
2. Structured error analysis on the discourse probe set, covering pronoun resolution and negation
   scope, which requires the two-person review of the 54-item probe set to be completed.
3. ISL feasibility test. `docs/isl_extension.md` records the constraint: no large public
   Deaf-produced ISL gloss corpus exists, so this tests architectural transfer rather than
   translation quality, and results are labelled exploratory.
4. Prototype demo.
5. Final report and presentation.

Open items carried forward: replication of the paper's split procedure across a distribution of
seeds, which is required before any quantified claim about leakage in their split; verification
of the Azure rate against billing records, since the current entry is an upper bound taken from
third-party sources; and graduating the diagnostic scripts into the tested package, since their
outputs currently depend on run directories that are not under version control.

---

## 12. Repository state

205 tests passing, lint clean. Pre-registration frozen at `b44952e`. Two pull requests open:
Phase 0 infrastructure (#8) and code consolidation (#9).

Honesty constraints from `CLAUDE.md` apply throughout. ASLLRP gloss is produced by human
annotators rather than rule generation, and BLEU agreement with those annotations is not evidence
of quality for Deaf signers. That distinction is stated wherever a score appears.
