# Retrieval and Paragraph Context for Turning English into ASL Gloss

### A reproduction of one stage of a sign language generation system, and an honest look at how it was measured

**Student 1, Student 2, Student 3** — University of Washington Information School
*Draft, August 2026*

---

## Abstract

For many Deaf and hard-of-hearing people American Sign Language (ASL) is the first language, so reading English captions is a second-language task. Systems that turn English text into signing video are one response, and their first step is translating English into **gloss** — a written, sign-by-sign shorthand — plus four grammar signals a signer shows on the face. We rebuild that step from a 2025 paper whose code was never released, and test two changes. The first replaces the fixed pool of roughly 1,500 worked examples given to the language model with a search for the examples most similar to each input sentence. The second shows the model the neighbouring sentences of a paragraph, so it can resolve what one sentence leaves ambiguous. Measured against glosses written by Deaf signers, the search is a large improvement using a twenty-second of the prompt text; the paragraph context changes nothing measurable and instead leaks surrounding sentences into the answer. We also report two defects in how this data is normally split for testing, either of which would have produced a believable but wrong result, and we show that retrieval helps by supplying vocabulary rather than by teaching the model to translate.

---

## 1. Introduction

Captions are the standard accessibility feature for video, but captions are written English. ASL is a full natural language with its own grammar, not English on the hands, so for a Deaf person whose first language is ASL, reading captions means working in a second language. Systems that generate signing directly — **sign language generation** — aim to close that gap.

Zhang and colleagues (CHI 2025) built one and tested it with 30 Deaf and hard-of-hearing participants. It runs in three stages: a language model turns English into ASL gloss plus facial-grammar labels; a second model turns that into body poses; a third renders a video of a signer. Staging the job lets a human inspect and correct the middle result. Their user study found stage 1 — translation into gloss — to be a lasting source of errors. **We work only on stage 1.**

**What "gloss" and "facial grammar" mean.** A gloss is a written approximation of signing: one written word per sign, in the order the signs are made. English *"I voted against this report"* becomes something like `X-I VOTE AGAINST THIS REPORT`. It is a shorthand, not the language — it cannot record where signs are placed in space, or things done with both hands at once. The facial-grammar labels, called **non-manual markers (NMM)**, are four things ASL signals mainly with the eyebrows and face rather than the hands: a yes/no question, a wh-question (*who, what, where*), a conditional (*if…*), and negation.

No code was ever released for that paper, so we rebuilt stage 1 from the written description and documented every detail we had to infer. On top of that baseline we added two components, each switchable independently, giving four experimental conditions:

1. **Retrieval of examples.** The original shows the model a fixed set of roughly 1,474–1,494 English–gloss example pairs in every request — too much for one prompt, so the authors split it across many messages. We instead search the pool for the 50 examples most similar to the sentence being translated. *This idea is not ours:* the original reports it in an appendix as its best configuration. What that appendix omits, and we supply, is an open implementation, a split that cannot be gamed by copying, a sweep over how many examples to retrieve, cost figures and ablations.

2. **Paragraph context.** The original translates each sentence in isolation, as its authors state plainly, discarding what a human interpreter uses: who *she* refers to, what *not* applies to, what the passage is about. We give the model the two preceding sentences and the following one, plus the glosses the system itself already produced for them. This component is new here.

**Contributions.** (1) An open re-implementation of the stage, including a reconstruction of the many-message prompting scheme. (2) A confirmation of the retrieval result under a stricter test, with cost accounting, plus the new context buffer. (3) Two measured defects in how this corpus is usually split, and a corrected protocol. (4) An evaluation pairing scores with cost, matched statistics, and an error breakdown. (5) A measurement of the **ceiling** on example retrieval.

---

## 2. What we built

Given an English sentence, stage 1 must produce a gloss sequence and four yes/no labels for the facial markers. Both new components are optional plug-ins: passing neither reproduces the reference system, so any difference we measure comes from the component and not from an incidental rewrite.

**Baseline generation.** The prompt has three parts: a system prompt stating the gloss writing conventions, a set of English–gloss example pairs, and the target sentence. The original's full pool does not fit in one prompt, so its authors use what they call *multi-prompting*; our reconstruction sends a run of assistant messages carrying 200 pairs each, then the sentence. Empty or multi-line replies are logged, so failures to follow instructions are countable. The facial-marker labels come from a separate call with **no examples at all** ("zero-shot"), following the original, which found this sufficient because language models already judge English questions and negation well.

**Retrieval.** Offline, every English sentence in the pool is turned into a vector of numbers by a sentence encoder (all-MiniLM-L6-v2), so sentences with similar meaning get similar vectors, and stored in a FAISS index for fast nearest-neighbour search. At run time the incoming sentence is encoded the same way and its 50 nearest neighbours become the examples. Two knobs are exposed for ablation: the **order** the examples appear in, and **anonymisation** — replacing personal names with pronouns before encoding, since the original authors observed that names dominate similarity while saying nothing about gloss structure.

**Paragraph context buffer.** The builder assembles a block with the two preceding and one following sentence, the target marked `[TARGET]`. Where the system already glossed a preceding sentence, its own output is attached, so the model sees not only what was said before but how the system rendered it. The prompt states this block is for disambiguation only and must not be glossed — and whether the model obeys is an explicit error category, because instructing a model is not the same as constraining it.

**Reproducibility.** Prompts are versioned files whose hashes are recorded, one YAML file fully specifies a run, and every run writes a manifest with the git commit, prompt hashes, model, seed, token counts and cost. We treat a result without a manifest as not a result.

---

## 3. How we measured

### 3.1 The data, and two defects we found in splitting it

We evaluate against **ASLLRP**, gloss annotations transcribed from videos of Deaf signers — real ASL structure, not a rule-generated approximation. Getting a fair test set out of it was the harder half of this project.

**Defect 1: leakage.** ASLLRP was recorded by having several participants sign the same or paraphrased sentences, so splitting sentences randomly into pool and test set — the procedure the original paper describes — often puts a near-duplicate of a test sentence into the pool. We measured it: **23.2%** of test sentences have a near-match in the pool, against 0% when splitting by recording session. To show the cost we built a system with no ability at all, which copies the gloss of the most similar pool sentence unchanged. That copier scores **0.074 BLEU-4** on the leaky split and **0.002** on the clean one — on the leaky split, pure copying nearly matched the best genuine result we had at the time.

**Defect 2: one signer.** Our own first fix — splitting by recording session — drew its *entire* test set from a single signer (220 of 220 sentences in one variant, 248 of 248 in another), because the routine walked sessions in fixed order. We noticed only after using it. We replaced it with a **stratified** split that takes a proportional share of each signer's sessions and refuses a test set drawn from fewer than two signers, holding out **643 test sentences across four signers** against a pool of 1,249. We report both defects because each would have produced a believable but wrong result, and any evaluation on this corpus faces the same two traps.

### 3.2 The scores, in plain terms

- **BLEU-4** — the standard machine-translation score, checking how often the system's runs of 1, 2, 3 and 4 consecutive words appear in the reference. 0 to 1; higher is better.
- **Sign-selection F1** — our per-sentence score for *did it pick the right signs*. We strip each gloss token to its lexical core, removing ASLLRP's notation for handshapes, spatial positions and repetitions, then compare the resulting bags of signs, ignoring order. **Precision** is the share of produced signs that were correct, **recall** the share of correct signs found, **F1** their combination.
- **chrF** compares characters rather than whole words, giving partial credit when a sign is right but written differently; an **order score** asks whether correctly chosen signs were also correctly sequenced.
- **Copy-baseline floor** — every score is also computed for the zero-ability copier above, and every condition reported against that floor rather than against zero, because here a positive raw score is not by itself evidence of translation ability.

BLEU-4 and sign-selection F1 are joint headline metrics. They disagree in two places, and choosing a favourite after seeing the disagreement would be choosing a conclusion rather than a measurement.

### 3.3 Statistics, and bugs we found

We declared the four main comparisons in advance. Sign-selection F1 is a genuine per-sentence average, so a paired t-test is valid on it; BLEU-4 is a corpus-wide ratio rather than an average over sentences, so we use bootstrap resampling. We fixed in advance a **smallest effect worth caring about** of 0.01 BLEU-4 — anything smaller is not an improvement whatever its p-value — and null results are additionally tested for equivalence, so "no effect" can be stated as a finding rather than an absence of evidence.

Beyond the split defects, five implementation bugs were found and fixed, each of which had already influenced a number we believed — among them a significance test that could pair a run against a baseline from a *different* split and still return a plausible p-value. Each was silent, each produced reasonable-looking output, and none was caught by a test.

---

## 4. Results

All four main conditions ran on one model, `gpt-5.4-mini`, twice each. The serving endpoint forces randomised decoding, so each run is a draw rather than a fixed result; repeat-to-repeat movement is at most 0.003 sign-F1 and 0.008 BLEU-4. Every effect called significant below is an order of magnitude larger, and every effect called null is smaller.

**Table 1. Main results** (643 held-out sentences, four signers). *The first five rows share a model and can be read down the column; the full-pool row ran on a different model and is used only for row E of Table 2. Both 8-example conditions sit barely above the copy floor; the retrieval and full-pool conditions clear it on every score.*

| Condition | Model | BLEU-4 | chrF | Sign-F1 | Prompt tokens | Cost |
|---|---|---|---|---|---|---|
| *Copy-baseline floor* | — | 0.037 | 0.275 | 0.361 | n/a | — |
| Baseline (8 examples) | gpt-5.4-mini | 0.043 | 0.301 | 0.543 | 1,236 | $0.74 |
| + Paragraph context | gpt-5.4-mini | 0.033 | 0.292 | 0.547 | 1,268 | $0.74 |
| + Retrieval (k=50) | gpt-5.4-mini | 0.128 | 0.426 | **0.667** | 3,047 | $1.33 |
| + Both | gpt-5.4-mini | **0.131** | 0.427 | 0.664 | 3,087 | $1.34 |
| Baseline (full 1,249 pool) | gemma4 | 0.114 | 0.428 | 0.627 | 65,870 | $0 (local) |

**Table 2. One variable changed at a time.**

| | Contrast | Sign-F1 change [95% CI] | p | BLEU-4 |
|---|---|---|---|---|
| A | Retrieval off → on (context off) | **+0.124** [+0.110, +0.138] | <0.0001 | 0.043 → 0.128 |
| B | Retrieval off → on (context on) | **+0.117** [+0.104, +0.131] | <0.0001 | 0.033 → 0.131 |
| C | Context off → on (retrieval off) | +0.003 [−0.006, +0.012] | 0.48 | 0.043 → 0.033 |
| D | Context off → on (retrieval on) | −0.003 [−0.011, +0.004] | 0.40 | 0.128 → 0.131 |
| E | 8 examples → full pool (gemma4) | **+0.082** [+0.067, +0.097] | <0.0001 | 0.033 → 0.114 |

### 4.1 Retrieval works, and it is cheap

Retrieval is a large effect at both settings of the context factor (rows A and B): it roughly triples BLEU-4 and adds about 0.12 sign-selection F1. It reaches the best sign-selection score of any condition using **about one twenty-second of the full pool's prompt text** — 3,047 tokens against 65,870. That is the practical argument for the technique, and the number the original appendix did not report. The order score separates nothing: every condition lands between 0.869 and 0.892 and the copier scores 0.884, beating three of the four. The discriminating variance here is in *which* signs are chosen, not their sequence.

### 4.2 Paragraph context does nothing, and it leaks

The context buffer is a null at both settings of the retrieval factor (rows C and D), and a tight one: neither interval admits anything larger than about ±0.012, and the two estimates point in opposite directions — what a genuine zero looks like, rather than a test too weak to see an effect.

The error analysis suggests why. **A third of context-only outputs, and two fifths of context+retrieval outputs, contain material from the surrounding sentences that the prompt explicitly told the model not to gloss.** Varying the window size confirms the mechanism: leakage rises steadily with the amount of context supplied — 20.5%, 33.7%, 41.8% across three increasing windows — but neither quality score follows that curve. So the summary is the narrow one: *window size governs how much material leaks into the gloss, and no window we tried makes the context buffer improve the gloss on either metric.*

**Table 3. Facial-marker (NMM) classification**, zero-shot, against 400 sentences labelled by two independent annotators with disagreements adjudicated.

| Marker | Precision | Recall | F1 | Gold positives |
|---|---|---|---|---|
| Yes/no question | 0.983 | 0.983 | 0.983 | 58 |
| Wh-question | 0.706 | 1.000 | 0.828 | 36 |
| Conditional | 0.986 | 0.883 | 0.932 | 77 |
| Negation | 0.971 | 0.990 | 0.980 | 100 |
| **Average** | **0.911** | **0.964** | 0.931 | 400 |
| *Reference paper* | *0.91* | *0.97* | — | — |

This is the closest agreement anywhere in the reproduction: a different model, a different split and an independently written prompt still land within 0.001 and 0.006 of the original. We do not read it as validating the pipeline, because this is a four-way judgment about *English* that never touches ASL structure — precisely why the original authors found no examples were needed. The one weak cell is wh-question precision (0.706): the classifier flags embedded clauses like *"he asked what she wanted"* as wh-questions.

**Table 4. Error breakdown** (share of the 643 test sentences carrying each tag).

| Error category | Baseline | Retrieval | Context | Both |
|---|---|---|---|---|
| Unknown word, fingerspelled | 87.9% | **52.6%** | 87.6% | 57.3% |
| Total unknown tokens emitted | 1,747 | **811** | 1,647 | 823 |
| Pronoun reference | 35.5% | 37.3% | 36.4% | 37.5% |
| Context leakage | n/a | n/a | 33.7% | 40.5% |

Two things here are invisible in Table 1. Retrieval's benefit is concentrated in **vocabulary supply**: it more than halves the sentences containing an unrecognised fingerspelled word and cuts total unknown tokens by 54%. And the context buffer's null has a visible cost behind it, in the leakage row.

### 4.3 How many examples, and why retrieval helps

Sweeping the number retrieved (k = 8, 25, 50, 100) shows quality still rising at 50 on every score, so **k=50 is a cost decision, not a quality peak**. Above 50 the metrics disagree: BLEU-4 gains 0.006 while sign-selection F1 flattens and ticks down 0.0006, for 76% more prompt text and 55% more money. We report the disagreement rather than resolving it. More examples are also not simply better: going from 8 static examples to 200 makes the prompt twelve times larger and buys nothing on either of two models, and only the full pool improves on 8. What the full pool supplies is **coverage, not quantity** — and retrieval gets there by selecting relevant examples instead of many irrelevant ones.

**The ceiling.** Before proposing a better retriever we measured how much room one could have. For each run we computed **coverage** — the fraction of the correct gloss's words appearing anywhere in the examples that sentence was shown — and fitted BLEU-4 against it. The fit explains 98.9% of the variation and correctly predicts the 8-example baseline, which was held out of it. Retrieval's benefit here is therefore a **vocabulary-supply effect**: the examples function as a glossary, not as demonstrations of how to translate. The same measurement bounds every possible retriever on this data. The whole pool covers only 89.7% of the words in the correct glosses and retrieving 100 already reaches 82.6%, so the headroom left for a *perfect* retriever is about **+0.009 BLEU-4** — roughly the width of this split's own confidence interval, meaning no retrieval change can be resolved on this corpus by anyone, ourselves included. The 10.3% of gloss words appearing in no example at all are 49.2% fingerspelling and 38.6% classifier constructions: generation problems, not retrieval problems.

Three further results support the same account, and each is a null. **Ordering:** holding the retrieved 50 fixed and permuting only their order moves nothing (−0.003 sign-F1, p=0.38; −0.002, p=0.59 for a random shuffle) — if these were demonstrations, position should matter a great deal. **Anonymisation:** turning off the name-stripping the original pairs with k=50 moves sign-F1 by −0.004 (p=0.29), a failure to replicate the effect. **A better selector:** we pre-registered a greedy selector picking the 8 examples that jointly cover the most vocabulary rather than the 8 most similar, with a win condition fixed in advance. Its point estimate cleared the bar but the confidence interval included zero (p=0.062), which is the null branch of our own rule, so we call it a null. Against the ceiling that is the expected outcome, and we closed the retrieval-architecture line rather than hunting a third selector.

---

## 5. Limitations

**Gloss is lossy.** Gloss cannot represent spatial grammar, classifier constructions or simultaneity, so gains measured in gloss space do not guarantee better signing — which also depends on the two later stages we do not implement.

**One corpus, one split.** Every number here comes from a single 643-sentence split, which resolves differences of only about ±0.009 BLEU-4. The right reading of the selector null and the k=50-versus-100 disagreement is that this corpus *cannot decide them*, not that they are decided. The context-buffer null is on firmer ground — its effect is bounded well inside what the split can resolve and it replicates at both levels of the retrieval factor — but it too is a result about this split.

**The discourse probe set is built but not run.** We constructed a small set of items where correct glossing genuinely requires the surrounding sentences: cross-sentence pronouns, negation scope, topic continuity. It has configurations and a rubric but has not been run. The context buffer's null is therefore measured where discourse effects are incidental rather than where they are the point, and a probe result could separate "no effect" from "no opportunity" — the most substantive gap in the evidence for our second contribution.

**No user study, and no Deaf-community review.** We evaluate an intermediate representation, not what a Deaf viewer perceives. The authors are not Deaf and are not fluent signers, and Deaf-led scholarship documents the risks of exactly this configuration. We were unable to arrange Deaf-community review of our gloss conventions or output within this project's timeline, and we do not present that as future work with an implied commitment we cannot back. Any claim here about output quality is a claim about **agreement with ASLLRP's written annotations**, not one validated by Deaf signers. Following Bigham, we treat disaggregated error reporting as a requirement rather than a courtesy: an average score can hide systematic failure on exactly the content that matters most to the community a tool is meant to serve.

---

## 6. Conclusion

We rebuilt the text-to-gloss stage of a state-of-the-art sign language generation pipeline from its published description and added two switchable components. Retrieval of examples — the original authors' own idea, from their appendix — replicates cleanly and is large, and we supply the open implementation, leakage-controlled split and cost accounting their report did not. The paragraph context buffer, new here, shows no effect at either setting of the retrieval factor, while a third to two fifths of its outputs leak surrounding sentences into the gloss.

Two findings generalise past this project. First, ASLLRP-based evaluation is exposed to two split defects — near-duplicate leakage and accidental single-signer holdouts — that a stratified, floor-anchored protocol prevents. Second, retrieval on this task supplies vocabulary rather than demonstrating translation, which the coverage fit, the error breakdown and the ordering null each show independently; the same measurement bounds the room left for any retriever here at roughly the width of the noise. We release the implementation, prompts, configurations, per-run manifests, and the bugs found along the way.

---

## References

Bigham (2026), *AI/ML + Accessibility* · Bragg et al. (2019), ASSETS · Camgöz et al. (2018, 2020), CVPR · Desai et al. (2024), LREC-COLING · Johnson et al. (2019), *IEEE Trans. Big Data* (FAISS) · Koehn (2004), EMNLP · Lewis et al. (2020), NeurIPS (RAG) · Liu et al. (2022), DeeLIO · Neidle & Vogler (2012), LREC (ASLLRP) · Padden & Humphries (1988), *Deaf in America* · Papineni et al. (2002), ACL (BLEU) · Popović (2015), WMT (chrF) · Post (2018), WMT · Reimers & Gurevych (2019), EMNLP · Sincan et al. (2023), ICCVW · Yin et al. (2021), ACL · **Zhang et al. (2025), CHI — the paper reproduced here.**
