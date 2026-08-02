# Why is our BLEU-4 on real ASL so much lower than the paper's 0.276?

**Status:** New analysis, 2026-07-31. Corrects/supersedes the "BLEU-4 is saturated at ~0.05,
stop optimizing against 0.276" conclusion logged in `docs/decision_log.md` (2026-07-25 entry).
That conclusion is **partly wrong**: the true text-only ceiling is much higher than we thought,
and part of our gap has a concrete, fixable cause. Read the epistemic-status section (§4) before
citing any number from this document — some findings are directly measured and reproducible;
one is a plausible mechanism we have **not yet verified against the paper's actual split**.

---

## In plain words

We asked: is our low score (0.02–0.09 BLEU-4 on real ASLLRP data, vs. the paper's 0.276) because
our model/method is bad, or because we're measuring something harder than the paper measured?
We ran five diagnostics directly on our own data and predictions — no new LLM calls, no new
data collection, just careful accounting of numbers we already have. Two independent things
turned out to be true at once, and they explain almost all of the gap:

1. **We were wrong about the ceiling.** The earlier conclusion said BLEU-4 tops out near 0.05
   because ~20% of reference tokens are un-generatable notation. A proper oracle calculation
   shows the real ceiling is **0.43**, not 0.05 — the earlier estimate conflated "some tokens are
   unreachable" with "therefore the achievable score is near-zero," which doesn't follow. There
   is real headroom we were leaving on the table.
2. **Most of what we're missing is ordinary vocabulary written in an unfamiliar spelling, not
   unreachable content.** We already say the right *concept* (`WHY`, `BORN`, `WANT`) but not the
   *exact ASLLRP citation form* (`(25)WHY`, `(S)BORN`, `WANT+`). This is exactly the vocabulary
   constraint the paper implements and we have only approximated.
3. **The paper's headline number was very likely measured on an easier test set than ours,
   by design** — its random split (vs. our document-level split) plausibly lets near-duplicate
   sentences leak between train and test. We have **directly measured** this leakage mechanism
   on our own data and **confirmed by eye** that it's real content overlap, not a scoring
   artifact. We have **not** measured it on the paper's actual split, because that split was
   never published. This is flagged as an inference, not a fact, in §4.

**Bottom line:** the project has not been failing to reproduce a fair target. It has been
undercounting its own progress (finding 1) while also chasing a number that was likely computed
under easier conditions than ours (finding 3), and it has been missing a straightforward lever
(finding 2) that could close a meaningful chunk of the remaining gap.

---

## 1. Motivating question

Every real-ASL run to date (`docs/decision_log.md`, 2026-07-17 through 2026-07-30) sits between
BLEU-4 0.019 and 0.087, regardless of model (gemma4 4B local, gpt-5-mini, Llama-3.3-70B,
gpt-oss-120b) or method (baseline / RAG / RAG+anonymize / dictionary / multi-prompting). The
2026-07-25 decision-log entry concluded this is a **structural ceiling**: ~20% of ASLLRP
reference tokens are spatial/prosodic notation (`IX-3p:i`, `(2h)`, `5"pause"`) that no text-only
system can produce, so BLEU-4 "cannot see" real improvement and the project should stop
optimizing against the paper's 0.276.

That conclusion rests on an assumption that was never actually tested: that removing the
unreachable ~20% of tokens caps achievable BLEU-4 near what we're currently scoring. We tested
it directly.

---

## 2. What we measured

All numbers below are reproducible by running the corresponding script in
`scripts/diagnostics/` (none call an LLM; all run against files already in the repo/data
directory). Test set: `data/processed/asllrp/test.jsonl`, 220 sentences, document-level held
out (whole DAI collections never split across pool/test). Runs analyzed:
`results/ncslgr_{baseline,baseline_multiprompt,rag,rag_anon}_*/` (n=50 each, `gemma3:4b` local).

### 2.1 The oracle ceiling is 0.43, not 0.05

**Script:** `scripts/diagnostics/oracle_ceiling.py`

Method: take the reference gloss itself, delete one category of notation at a time (the
categories no text-only model can produce from English input alone), and score the result
against the *untouched* reference. This is a hard upper bound — a real system, however good,
cannot do better than a system that is perfect everywhere except the deleted category.

| Oracle level (perfect except the dropped category) | tokens kept | BLEU-4 (exact-token) |
|---|---:|---:|
| L0 — perfect copy (sanity check) | 100.0% | 1.0000 |
| L1 — minus spatial loci (`:i`/`:j`) | 100.0% | 0.8391 |
| L2 — minus handedness (`(1h)`/`(2h)`) | 100.0% | 0.7096 |
| L3 — minus prosody/gesture (`5"pause"`) | 96.6% | 0.6574 |
| L4 — minus classifiers (`DCL:`/`BCL:`) | 96.6% | 0.6574 |
| L5 — minus pointing (`IX`/`POSS`/`SELF`) | 83.9% | 0.5491 |
| **L6 — minus ALL of the above + naming/discourse machinery** | 75.5% | **0.4346** |

(L4 is identical to L3 by construction, not by coincidence: all 15 classifier tokens in this test
set are written with a quoted descriptor — `SCL:3"walking"`, `DCL:1"trace"` — so the L3 prosody
filter already removed every one of them. L4 is retained as an explicit check that classifiers
carry no *additional* cost beyond L3, not as an independent measurement.)

Even a system that produces **none** of the notation previously blamed for the ~0.05 floor still
scores **0.435** — six times higher than our best real run (0.075). "20% of tokens are
unreachable" was true; "so the achievable score is near-zero" was a non sequitur. The 20% loss
is concentrated in short, structurally regular tokens (`IX-3p:i` is 3 "words" under BLEU's
n-gram matching but only ~1 semantic unit), which BLEU's n-gram credit doesn't penalize as
harshly as raw percentage might suggest.

**MEASURED, directly, exactly reproducible.**

### 2.2 The loss is lexical, not ordering

**Script:** `scripts/diagnostics/gap_decomposition.py`

Method: take our own model's output tokens and re-emit them in the reference's token order
(same token count, so brevity penalty is unchanged) — an oracle for "what if we sequenced our
own vocabulary perfectly?"

| Run | actual BLEU-4 | +perfect reorder | Δ from ordering |
|---|---:|---:|---:|
| `ncslgr_baseline` | 0.0385 | 0.0416 | +0.0031 |
| `ncslgr_baseline_multiprompt` | 0.0289 | 0.0329 | +0.0040 |
| `ncslgr_rag` | 0.0188 | 0.0433 | +0.0245 |
| `ncslgr_rag_anon` | 0.0355 | 0.0438 | +0.0083 |

Perfect word order buys at most +0.024 BLEU-4. **This directly contradicts ROADMAP.md's
M3.5 (optional gloss-reordering pass)** as a priority — reordering our own vocabulary better is
worth very little; the loss is almost entirely about *which* tokens we choose, not their order.

**MEASURED, directly, exactly reproducible.**

### 2.3 62–66% of missed reference tokens are ordinary lexical signs

**Script:** `scripts/diagnostics/missed_token_audit.py`

Every reference token we fail to reproduce, bucketed by whether English text could plausibly
yield it:

| Run | ordinary lexical sign (derivable) | prosody/gesture | pointing | locus/handedness |
|---|---:|---:|---:|---:|
| `ncslgr_baseline` | **61.6%** | 25.5% | 9.9% | 2.0% |
| `ncslgr_baseline_multiprompt` | **61.1%** | 22.5% | 13.7% | 1.8% |
| `ncslgr_rag` | **63.4%** | 25.7% | 8.2% | 1.7% |
| `ncslgr_rag_anon` | **65.1%** | 25.3% | 6.5% | 2.1% |

Sample of the "ordinary lexical signs" we miss on the baseline run: `UP-TO-NOW`, `HOLD`,
`(25)WHY`, `BECOME`, `FIND/FIND-OUT^#OUT`, `MOTHER+FATHER`, `(S)BORN`, `fs-DANA`, `AGE-THREE`,
`PREGNANT`. None of these require information absent from the English input — the concepts
("why", "born", "parents", "three years old") are all present in the source sentence.

**MEASURED, directly, exactly reproducible.**

### 2.4 We get the concept right and the citation form wrong

**Script:** `scripts/diagnostics/form_vs_concept.py`

We reduce both hypothesis and reference to a bare lexical core (strip ASLLRP decorations —
handshape prefixes, naming markers, spatial suffixes, variant numbers, compound joins) and
re-score. `lexical_core()` is a fast heuristic for this diagnostic (not a validated linguistic
parse); treat the exact percentages as approximate but the direction as solid — verify with the
manually-checkable examples below.

| Run | BLEU-4 raw | BLEU-4 (core) | recall raw | recall (core) |
|---|---:|---:|---:|---:|
| `ncslgr_baseline` | 0.0385 | 0.0918 | 25.9% | **46.0%** |
| `ncslgr_baseline_multiprompt` | 0.0289 | 0.0725 | 17.1% | **41.9%** |
| `ncslgr_rag` | 0.0188 | 0.0499 | 26.4% | **48.4%** |
| `ncslgr_rag_anon` | 0.0355 | 0.0592 | 26.4% | **47.5%** |

Reference-token recall nearly doubles once ASLLRP's citation-form decoration is stripped.
Concrete, individually-verifiable examples from `ncslgr_baseline`'s output — read the pair on
each line yourself:

```
reference (25)WHY                    <- we emitted WHY
reference FIND/FIND-OUT^#OUT         <- we emitted FIND
reference IX-1p                      <- we emitted IX
reference fs-DANA                    <- we emitted DANA
reference IX-3p:i                    <- we emitted IX
reference WANT+                      <- we emitted WANT
reference EVERYDAY+fs-DAY            <- we emitted EVERYDAY
reference (S)BORN                    <- we emitted BORN
```

This is the concrete lever: `constrain_vocab` (current implementation) only *flags* OOV output
after generation; `gloss_dictionary` (added in PR #4) only *soft-hints* candidate forms in the
prompt. Neither *forces* the exact citation form the way the paper's stated method does
("output constrained to the vocabulary of their word-gloss dictionary" — `docs/primary_source_findings.md`
§1). This gap is why the dictionary hint helped gemma4 (+0.0158, p=0.012) but not gpt-5-mini
(+0.0003, p=0.956, per `docs/decision_log.md` 2026-07-25/30 entries) — a soft hint a smaller
model attends to closely can be ignored by a more fluent model producing an equally valid but
differently-spelled sign.

**MEASURED, directly, exactly reproducible.** (Heuristic normalization function; direction and
magnitude are robust to its exact stripping rules — see the individually-verifiable examples
above, which do not depend on the code at all.)

### 2.5 A trivial copy baseline nearly matches our best real run — under the paper's split protocol

**Script:** `scripts/diagnostics/split_leakage_analysis.py`

The paper's split is documented as "random 80/20, no seed or method published"
(`docs/primary_source_findings.md` §4, §7 — a residual deviation we already knew about but had
not quantified). We use a document-level split (whole DAI collections held out) specifically
because ASLLRP collections are continuous narratives.

We simulated a random 80/20 split **on our own 2,286-pair, 51-collection ASLLRP subset** (not
the paper's data — see §4) and measured retrieval difficulty and a **1-nearest-neighbour copy
baseline: no LLM, no translation, output = the gloss of whichever pool sentence is most similar
by embedding cosine.**

| Split strategy | mean NN cosine | ≥0.9 (our own leakage-guard threshold) | ≥0.8 | **copy-only BLEU-4** |
|---|---:|---:|---:|---:|
| Document-level (ours) | 0.476 | 0.0% | 0.0% | **0.0016** |
| Random 80/20 (paper-style) | 0.740 | 23.2% | 44.5% | **0.0742** |

**A system with zero translation ability scores 0.0742 under the paper's split protocol —
statistically indistinguishable from our best real LLM run (0.075, Llama-3.3-70B faithful
config, `docs/decision_log.md` 2026-07-25).** Under our document-level split, the same
zero-ability system scores 0.0016.

By the project's own leakage-guard convention (`docs/decision_log.md`, 2026-07-12: "drop pool
items ≥0.9 cosine to any test item"), 23.2% of this simulated random split is exactly the kind
of leakage that convention exists to prevent.

**Manual verification that this is real content overlap, not an embedding-geometry artifact**
(MiniLM cosine similarity is known to sometimes cluster in a narrow high band for reasons
unrelated to true content overlap — a legitimate concern, checked directly rather than assumed
away): the top-10 highest-cosine pairs and a random sample at the 0.90–0.93 threshold boundary
were printed and read by hand. Representative pairs (full list reproducible via the script):

```
cos=0.993  same_doc=True    TEST: If it snows, school still won't be cancelled.
                             POOL: If it snows, school won't be cancelled.
cos=0.992  same_doc=False   TEST: I don't want to buy shorts.
                             POOL: I don't want to buy shorts.        [different apostrophe encoding]
cos=0.986  same_doc=False   TEST: There's no homework today.
                             POOL: There is no homework today.
cos=0.982  same_doc=False   TEST: Where did Sue move?
                             POOL: Where did Sue move to?
cos=0.972  same_doc=False   TEST: If I commute to work by bike, then I'll have to wake up earlier.
                             POOL: If I commute to work by bicycle, I will have to wake up earlier.
```

These are unambiguously genuine near-duplicate or near-paraphrase content — not a scoring
artifact. Two additional observations sharpen the finding beyond a bare "23% duplicated":

- **Most high-cosine pairs come from *different* documents** — **35 of the 51 ≥0.9 pairs (68.6%)
  are cross-document** (different signer, different recording session — e.g.
  `Jonathan_2012-11-27_...` vs `Cory_2013-6-27_...`); the same holds at the ≥0.8 threshold (66 of
  98, 67.3%). Note the printed top-10 sample is *not* representative on this axis — 5 of its 10
  pairs are same-document, including the highest-cosine pair; the cross-document majority is a
  property of the full ≥0.9 set, so cite the aggregate, not the sample. Either way it is not a
  single narrative repeating itself. This looks like **elicitation-template reuse across signers**: the
  same target sentence, especially conditional constructions ("If it snows...", "If you order
  pizza...", "If I commute...", "If the baseball game has fireworks..."), presented to multiple
  signers — a standard sign-linguistics fieldwork design for studying how different signers
  realize the same grammatical structure.
- **The ≥0.9 matches are spread across 20 of ~46 test-side documents**, not concentrated in one
  or two — consistent with a corpus-wide elicitation design, not a fluke of our random seed.
  This also means our existing document-level split's leakage guard (drop any pool item ≥0.9
  cosine to *any* test item, regardless of which document it's in) is doing real, necessary work
  against exactly this cross-document duplication — a point in favor of the existing pipeline,
  not just a criticism of the paper's split.

**MEASURED, directly, on our own data, with manual verification. See §4 for what this does and
does not establish about the paper's actual split.**

---

## 3. Independent literature corroboration

- **Frontiers in Artificial Intelligence, May 2026** — "Critical analysis of datasets for sign
  language translation" (Wong, Camgöz, et al.; DOI/URL:
  `frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1743223/full`).
  Defines **"training-likeness"** (maximum string similarity, via RapidFuzz `fuzz.ratio`, from a
  test sentence to any training sentence) and finds, on RWTH-PHOENIX-2014T, that the **same
  model (GFSLT-VLP) scores 4.6 BLEU on the least-training-like quartile vs. 56.0 BLEU on the
  most-training-like quartile — a 52-point spread attributable to train/test similarity alone**,
  with mean training-likeness 78.2 and ~16% of one model's outputs being exact training-set
  matches. This paper does not build a 1-NN copy baseline for video input (states the attempt
  "was unsuccessful" for video-to-text) — our text-only copy baseline (§2.5) is the analogous
  experiment, made possible because our task is text-to-text.
- **Alsulaiman et al., 2024** — "Sign Language Gloss Translation using Deep Learning" (THE
  International Arab Journal of Information Technology preprint / conference paper via
  `thesai.org/Downloads/Volume12No11/Paper_78-Sign_Language_Gloss_Translation_using_Deep_Learning.pdf`).
  Reports BART/T5 fine-tuned on **ASLG-PC12** (the synthetic, rule-generated corpus) reaching
  **BLEU-4 ≈ 0.84–0.86**. This corroborates the project's own long-standing honesty constraint
  (`CLAUDE.md`, `ATTRIBUTION.md` §"ASLG-PC12"): high BLEU on a rule-generated, English-shaped
  gloss corpus is close to an invertible-transform task, not evidence of translation quality on
  real signed language, and is not a comparable number to anything measured on ASLLRP.

Both citations were retrieved and read directly (WebFetch on the primary source, not just the
search-snippet summary) as part of this analysis; verify before citing further, per this
project's usual sourcing discipline.

---

## 4. Epistemic accounting — what is fact, what is inference, what is still open

This section exists because an earlier draft of this analysis stated "the paper's split is
~23% near-duplicate" as if it were a measured fact about the paper. **It is not.** Distinguishing
these carefully matters for the final report.

### MEASURED — directly, reproducibly, on our own data (§2.1–2.5 above)
- The text-only oracle ceiling on our ASLLRP test set is 0.435 (not ~0.05).
- Perfect reordering of our own output buys ≤0.024 BLEU-4; ordering is not our bottleneck.
- 62–66% of the reference tokens our real runs miss are ordinary lexical signs, not notation.
- Stripping ASLLRP citation form nearly doubles reference-token recall (25.9%→46.0% on the
  baseline run).
- On **our own** 2,286-pair ASLLRP subset, a random 80/20 split produces 23.2% of test sentences
  with a ≥0.9-cosine near-duplicate in the pool (vs. 0% under our document-level split), and a
  zero-ability copy baseline scores 0.0742 under that random split (vs. 0.0016 under ours).
- The high-cosine pairs behind that number are, on manual inspection, genuine near-duplicate or
  paraphrase content, predominantly across different documents/signers, spread across ~20 of
  ~46 test-side documents.

### INFERRED — a plausible, evidenced mechanism, NOT directly verified against the paper
- That the paper's own published 80/20 random split of its 1,843-sentence cleaned corpus
  exhibits leakage similar in *kind* and roughly similar in *magnitude* to what we measured.
  This is a reasonable inference — same corpus family (ASLLRP DAI), same
  elicitation-methodology, no de-duplication or document-stratification described in the
  paper's method — but it is an **extrapolation from mechanism**, not a direct measurement,
  because:
  - We hold 51 of 84 DAI collections, not the paper's full corpus.
  - We have not applied the paper's exact Step 1–4 preprocessing (partially implemented in
    `src/aslgloss/data/asllrp_clean.py`) before splitting.
  - The paper's split seed and exact procedure were never published, so we cannot replicate it
    exactly — only a distribution of plausible outcomes under "a random split of this kind of
    corpus" can be estimated, and we have so far estimated it with one seed on a subset.
  - **Do not state in the final report that "the paper's split leaks ~23%."** State that we
    measured 23.2% leakage under a random split of comparable ASLLRP data drawn from the same
    corpus family and elicitation methodology, and that this raises a specific, checkable
    question about the comparability of the paper's headline number to ours.

### OPEN — the decisive follow-up experiment, not yet run
1. **Export the remaining 33 DAI collections** (51/84 held currently — `PROGRESS.md`, "Blocked
   / waiting") to reconstruct the full ASLLRP corpus the paper drew from.
2. **Apply the paper's Step 1–4 cleaning** (`asllrp_clean.py`, already implements Steps 1–2;
   needs the Sign Bank dictionary — now available, gap G5 closed PR #4 — for Step 3) to get as
   close as possible to their reported 1,843-sentence cleaned set.
3. **Replicate their described procedure — random 80/20, unseeded — many times** (e.g. 100
   seeds) on that reconstructed corpus, and report the *distribution* of (a) near-duplicate
   leakage rate and (b) 1-NN copy-baseline BLEU-4, not a single point estimate (since their
   actual seed is unknown and unrecoverable).
4. Compare that distribution's median/range directly against our document-level split's numbers
   (leakage 0%, copy BLEU 0.0016) and against the paper's reported 0.276.

Only after step 4 can the report make a *quantified* claim about how much of the paper's 0.276
is attributable to split leakage versus real translation quality on their exact configuration
(GPT-4o, their vocabulary dictionary, their grammar-rules-off setting). Until then, the honest
framing is: **"we found a specific, plausible, partially-quantified confound in the two split
methodologies; closing it fully requires the full corpus and a seed-distribution replication,
which is future work."**

---

## 5. What this changes going forward

1. **Stop treating 0.05 as a ceiling.** The 2026-07-25 decision-log conclusion undersold the
   project's own results. Reachable-token BLEU and chrF were already correctly flagged as more
   informative secondary metrics; this analysis shows raw BLEU-4 itself still has real headroom
   (up to 0.43) that a vocabulary fix could partially recover.
2. **Highest-value next step: a hard vocabulary constraint**, not a soft prompt hint. Concretely:
   post-process model output by mapping each emitted token to its nearest Sign Bank citation
   form (edit-distance or embedding nearest-neighbor against the `gloss_dictionary_merged.json`
   vocabulary from PR #4), or explore constrained decoding via logit masking against that
   vocabulary for backends that expose it. Directly targets the 62–66% "ordinary lexical sign,
   wrong form" loss measured in §2.3–2.4.
3. **Report both split protocols, explicitly labeled**, rather than silently using only the
   document-level split: a `random_split` condition (labeled "paper-comparability protocol,
   contains measured near-duplicate leakage — see reproduction_gap_analysis.md") alongside the
   existing document-level condition. This converts "we couldn't reproduce 0.276" into "we
   reproduced their protocol and can show what it costs" — a stronger, more specific
   contribution than either beating or falling short of the number in isolation.
4. **Deprioritize M3.5 (gloss reordering pass).** §2.2 shows ordering is worth ≤0.024 BLEU-4 on
   our own vocabulary; it is not the lever ROADMAP.md implies.
5. **Pursue the OPEN experiment in §4** (full corpus + faithful cleaning + seed-distribution
   random-split replication) before making any comparative claim about the paper's split in the
   final report.

---

## Reproducibility

Every number above: `scripts/diagnostics/` (see that directory's `README.md`). No LLM calls, no
API keys, run against files already in this repo (`data/processed/asllrp/`,
`results/ncslgr_*/predictions.jsonl`). Split-leakage analysis downloads
`sentence-transformers/all-MiniLM-L6-v2` on first run (same model already used by
`src/aslgloss/retrieval/`).

## References

- Zhang et al., "Towards AI-driven Sign Language Generation with Non-manual Markers," CHI 2025
  (arXiv 2502.05661) — the paper under reproduction; split description per
  `docs/primary_source_findings.md` §4, §7 (mined from the paper's own arXiv TeX source, Phase
  A0, `docs/decision_log.md` 2026-07-16).
- Wong et al. (2026), "Critical analysis of datasets for sign language translation," *Frontiers
  in Artificial Intelligence* — https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1743223/full
  — "training-likeness" metric, PHOENIX-2014T quartile BLEU spread (4.6 vs 56.0), memorization
  in gloss-free SLT models.
- Alsulaiman et al. (2024), "Sign Language Gloss Translation using Deep Learning," THE
  International Arab Journal of Information Technology — https://thesai.org/Downloads/Volume12No11/Paper_78-Sign_Language_Gloss_Translation_using_Deep_Learning.pdf
  — BART/T5 on ASLG-PC12, BLEU-4 ≈ 0.84–0.86 (synthetic-corpus comparison point).
- This project's own prior work: `docs/decision_log.md` (2026-07-12 leakage-guard convention;
  2026-07-25/30 dictionary and model-capability findings), `docs/primary_source_findings.md`,
  `docs/results_report_asllrp.md`, `src/aslgloss/data/asllrp_clean.py`.
