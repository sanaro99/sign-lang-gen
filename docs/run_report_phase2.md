# Phase 2 Run Report

**Run window:** 5 August 2026 18:45 UTC to 6 August 2026 10:33 UTC (15h 48m)
**Runs:** 40 (8 conditions x 5 seeds)
**Cost:** $10.27
**Pre-registration:** frozen at commit `b44952e` before the first API call
**Analysis script:** `scripts/analyze_phase2.py`

---

## 1. Configuration

| Item | Value |
|---|---|
| Model | `llama-3-3-70b-instruct` (Meta Llama 3.3 70B Instruct, version 9) |
| Provider | Azure AI Foundry, GlobalStandard, eastus, 20,000 TPM |
| Temperature | 0.0 |
| Seeds | 1, 2, 3, 4, 5 (one per repetition) |
| Max output tokens | 512 |
| Rate cap applied | 15 requests/minute |
| Gloss prompt | `asllrp_gloss.md`, hash `fac7465a598c` |
| NMM prompt | `baseline_nmm.md`, hash `dd6f098b7c05` |
| Vocabulary dictionary | `gloss_dictionary_merged_translations.json` |
| Git SHA at run time | `5ff42541e4ca` |

Temperature 0 does not make this model deterministic. The check we ran before starting (same 20
sentences twice, same seed) returned 14 of 20 outputs identical and 6 divergent. Five repetitions
per condition follow from that measurement.

### 1.1 Conditions

| Condition | Few-shot source | Context buffer |
|---|---|---|
| `baseline` | 8 static examples from the pool head | off |
| `rag` | 8 examples retrieved per sentence | off |
| `context` | 8 static examples | on |
| `context_rag` | 8 examples retrieved per sentence | on |

Retrieval uses `sentence-transformers/all-MiniLM-L6-v2` embeddings over a FAISS index of the
example pool, k=8, ordered by descending similarity, with name anonymisation applied before
embedding. The context buffer supplies two preceding and one following sentence from the same
document, plus the model's own prior gloss output for those sentences.

The paper's full-pool configuration (approximately 1,474 examples, about 30,000 tokens per call)
is not run. One such request exceeds the 20,000 tokens-per-minute deployment quota.

### 1.2 Splits

| Split | Directory | Test | Pool | Construction |
|---|---|---:|---:|---|
| `paper` | `data/processed/asllrp_paper` | 368 | 1,472 | Random 80/20, seed 7, no leakage filter |
| `doc` | `data/processed/asllrp` | 220 | 2,066 | Whole DAI collections held out, leakage filter on |

Both draw from the same reconstructed corpus of 1,840 cleaned sentence-gloss pairs. The paper
split follows the procedure described in Zhang et al. §4.1.1. The document split holds out entire
recording sessions so that no sentence from a test document appears in the pool, and additionally
drops any pool item within 0.9 cosine similarity of any test item.

### 1.3 Completeness

All 40 runs finished. Azure's content filter rejected 29 sentence-level requests across the 40
runs, an average of 0.7 per run. Each rejection is recorded in that run's manifest as
`content_filter_skipped`. Per-run sentence counts range from 218 to 220 on the document split and
366 to 368 on the paper split. Significance tests align runs on the sentences both produced, so
these differences do not enter any comparison.

---

## 2. What each metric measures

### 2.1 BLEU-4 (primary)

Counts how many contiguous runs of 1, 2, 3 and 4 tokens in the system output also appear in the
reference, takes the geometric mean of those four precisions, and multiplies by a brevity penalty
for output shorter than the reference. Range 0 to 1.

Reported under two tokenizations because the paper does not name one:

- `tokenize="none"`: whitespace splitting only. `(25)WHY` is one token and matches only `(25)WHY`.
- `tokenize="13a"`: SacreBLEU's default. Splits on punctuation, so `(25)WHY` becomes several
  tokens and can partially match `WHY`.

A value of 0.03 means that after the geometric mean across n-gram orders, roughly 3% of the
credit available was earned. On this data the 4-gram precision is near 1%, so BLEU-4 is driven
mostly by unigram precision and the brevity penalty.

BLEU-4 scores a correct sign written in a different citation form as a complete miss. `WHY` and
`(25)WHY` are the same sign and share no token under `tokenize="none"`.

### 2.2 chrF (secondary)

Character n-gram F-score. Compares character sequences rather than whole tokens, so `WHY` against
`(25)WHY` earns partial credit for the shared characters. Range 0 to 1. Less sensitive than
BLEU-4 to decoration that surrounds a correct sign.

### 2.3 Reachable-token BLEU and chrF (secondary)

The same two metrics computed after removing, from both system output and reference, the notation
categories no text-only system can produce: classifiers, prosody and gesture tokens, spatial loci,
handedness markers. Approximately 20 to 23% of reference tokens fall in those categories. These
values answer what the score would be if the untranslatable portion were excluded from both sides.

### 2.4 Sign-selection F1 (secondary, exploratory)

Reduces every token to its lexical core by stripping ASLLRP decoration: `(25)WHY` to `WHY`,
`(S)BORN` to `BORN`, `WANT+` to `WANT`, `IX-3p:i` to `IX`. Compares the resulting multisets
without regard to order.

- Precision: of the signs the system produced, the fraction that appear in the reference.
- Recall: of the signs the reference contains, the fraction the system produced.
- F1: harmonic mean, averaged over sentences.

Answers whether the right signs were chosen, separately from whether they were spelled the way
ASLLRP spells them. A value of 0.50 means that on an average sentence, about half of the
sign-selection decisions align with the reference.

This is a per-sentence average rather than a corpus ratio, so a paired t-test over sentences would
be valid on it. That is not true of BLEU-4.

### 2.5 Order score (secondary, exploratory)

Longest common subsequence over lexical cores, divided by the number of signs the system selected
correctly. Isolates sequencing from selection. A system that picks few signs and orders those few
correctly scores high here.

A value of 0.90 means that of the signs correctly chosen, 90% appear in an order consistent with
the reference sequence.

### 2.6 OOV rate

Fraction of output sentences containing at least one token outside the vocabulary dictionary. A
diagnostic on constraint adherence rather than a quality measure.

### 2.7 NMM precision and recall

Four binary labels per English sentence: yes/no question, wh-question, conditional, negation.
Scored against gold labels produced by two annotators working independently against
`docs/nmm_annotation_rubric.md`, with Cohen's kappa 1.000, 1.000, 0.987 and 0.985 respectively.

- Precision: of the sentences the model flagged for a label, the fraction the annotators also
  flagged.
- Recall: of the sentences the annotators flagged, the fraction the model also flagged.

Precision below recall indicates over-prediction: the model applies the marker to sentences that
do not carry it.

### 2.8 The 1-NN copy baseline

A system with no translation component. For each test sentence, find the most similar pool
sentence by embedding cosine and output that pool sentence's gloss unchanged. It measures how much
of a score is obtainable by retrieval alone on a given split.

| Split | Copy baseline BLEU-4 |
|---|---:|
| paper | 0.0761 |
| doc | 0.0016 |

The gap between the two reflects near-duplicate content. Under a random split, 23.2% of test
sentences have a pool sentence within 0.9 cosine similarity. Under the document split, 0%.

A score below the copy baseline means the system scored lower than copying the nearest training
sentence would have.

---

## 3. Statistical treatment

**Repetitions.** Five per condition, seeds 1 to 5. The headline value is the mean, with the
standard deviation across those five runs.

**What the standard deviation means here.** It is run-to-run variation from the model's own
sampling, holding data and prompt fixed. A condition with mean 0.0402 and SD 0.0034 will land
roughly between 0.037 and 0.044 on any single run. Any difference between two conditions smaller
than this spread cannot be distinguished from re-running the same condition. Observed SDs range
from 0.0008 to 0.0042 on BLEU-4, so run-to-run noise is around 0.001 to 0.004.

**Test.** Paired t-test at the run level. For each seed, the delta between condition and that
split's baseline is computed on the sentences both runs produced. The five deltas are tested
against zero. Pairing by seed removes the shared run-to-run variation, which is why the test
detects differences smaller than the raw SDs suggest.

A sentence-level t-test on BLEU-4 is not used. BLEU-4 is a ratio of aggregated n-gram counts
rather than an average of per-sentence values, so per-sentence BLEU-4 does not have the properties
that test assumes. Per-sentence BLEU-4 on this data is heavily zero-inflated.

**Multiple comparisons.** Six tests form the confirmatory family: three conditions on each of two
splits. Holm-Bonferroni is applied across all six. Running six tests at p < 0.05 gives roughly a
26% chance of at least one false positive without correction.

**Smallest effect of interest.** 0.01 BLEU-4, fixed in advance. A result below this is not claimed
as an improvement regardless of p-value.

**Equivalence testing.** Comparisons that fail to reject are additionally tested with TOST against
the same 0.01 bounds. A TOST p below 0.05 supports stating that two conditions are equivalent
within 0.01, which is a positive claim rather than absence of evidence.

**Statistical power.** Measured before the run by paired bootstrap: the minimum detectable effect
at n=368 is 0.0081 at 80% power and alpha 0.05, below the 0.01 threshold.

---

## 4. Primary results

### 4.1 Paper split

Copy baseline 0.0761.

| Condition | BLEU-4 | SD | Above copy | Delta | t | p | p (Holm) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.0320 | 0.0009 | −0.0441 | | | | | reference |
| context | 0.0318 | 0.0011 | −0.0443 | +0.0001 | 0.13 | 0.904 | 1.000 | equivalent within 0.01 (TOST p<0.001) |
| context+rag | 0.1013 | 0.0019 | +0.0252 | +0.0692 | 56.8 | 5.7e-07 | <0.0001 | supported, above 0.01 |
| rag | 0.1060 | 0.0032 | +0.0299 | +0.0738 | 45.1 | 1.4e-06 | <0.0001 | supported, above 0.01 |

### 4.2 Document split

Copy baseline 0.0016.

| Condition | BLEU-4 | SD | Above copy | Delta | t | p | p (Holm) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.0402 | 0.0034 | +0.0386 | | | | | reference |
| context | 0.0396 | 0.0012 | +0.0380 | −0.0006 | −0.37 | 0.727 | 1.000 | equivalent within 0.01 (TOST p=0.002) |
| rag | 0.0444 | 0.0042 | +0.0427 | +0.0040 | 1.76 | 0.153 | 0.459 | equivalent within 0.01 (TOST p=0.030) |
| context+rag | 0.0511 | 0.0008 | +0.0494 | +0.0106 | 8.33 | 1.1e-03 | 0.0045 | supported, above 0.01 |

### 4.3 Per-seed values

| Condition | s1 | s2 | s3 | s4 | s5 |
|---|---:|---:|---:|---:|---:|
| paper_baseline | 0.0332 | 0.0323 | 0.0308 | 0.0315 | 0.0322 |
| paper_context | 0.0303 | 0.0314 | 0.0324 | 0.0333 | 0.0319 |
| paper_rag | 0.1024 | 0.1040 | 0.1052 | 0.1078 | 0.1105 |
| paper_context_rag | 0.0998 | 0.0999 | 0.1041 | 0.1001 | 0.1023 |
| doc_baseline | 0.0414 | 0.0386 | 0.0448 | 0.0405 | 0.0358 |
| doc_context | 0.0414 | 0.0388 | 0.0390 | 0.0385 | 0.0402 |
| doc_rag | 0.0509 | 0.0455 | 0.0429 | 0.0397 | 0.0427 |
| doc_context_rag | 0.0513 | 0.0511 | 0.0511 | 0.0521 | 0.0498 |

---

## 5. Secondary metrics

No confirmatory claim rests on these. Section 3 of the pre-registration restricts them to
description.

### 5.1 Paper split, mean over 5 runs

| Condition | BLEU(none) | BLEU(13a) | BLEU reach | chrF | chrF reach | sign F1 | order |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.0320 | 0.0246 | 0.0624 | 0.2898 | 0.3262 | 0.5764 | 0.8650 |
| context | 0.0318 | 0.0191 | 0.0571 | 0.2886 | 0.3239 | 0.5725 | 0.8590 |
| rag | 0.1060 | 0.1864 | 0.1466 | 0.4194 | 0.4517 | 0.6602 | 0.8911 |
| context+rag | 0.1013 | 0.1718 | 0.1466 | 0.4223 | 0.4566 | 0.6727 | 0.8963 |

### 5.2 Document split, mean over 5 runs

| Condition | BLEU(none) | BLEU(13a) | BLEU reach | chrF | chrF reach | sign F1 | order |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.0402 | 0.0188 | 0.0559 | 0.2738 | 0.3149 | 0.4868 | 0.9065 |
| context | 0.0396 | 0.0167 | 0.0531 | 0.2789 | 0.3191 | 0.4950 | 0.9021 |
| rag | 0.0444 | 0.0446 | 0.0680 | 0.3008 | 0.3419 | 0.5296 | 0.9321 |
| context+rag | 0.0511 | 0.0364 | 0.0680 | 0.2958 | 0.3369 | 0.5271 | 0.9340 |

### 5.3 Metric sensitivity to split protocol

RAG gain over baseline, measured on each split, with the ratio between them.

| Metric | Paper split | Document split | Ratio |
|---|---:|---:|---:|
| BLEU-4 (none) | +0.0740 | +0.0041 | 17.9x |
| BLEU reachable | +0.0842 | +0.0121 | 7.0x |
| BLEU-4 (13a) | +0.1618 | +0.0258 | 6.3x |
| chrF | +0.1295 | +0.0270 | 4.8x |
| chrF reachable | +0.1255 | +0.0271 | 4.6x |
| Sign-selection F1 | +0.0838 | +0.0428 | 2.0x |
| Order score | +0.0261 | +0.0256 | 1.0x |

The ordering tracks how much each metric depends on matching long exact spans. BLEU-4 requires
four consecutive tokens to match and is affected most. Character n-grams give partial credit and
are affected about a quarter as much. Sign-selection F1 ignores order and spelling and is affected
half as much. Order score, which measures sequencing among correctly selected signs, shows the
same gain on both splits.

---

## 6. Non-manual markers

Paper-protocol split, 367 sentences matched to gold. Standard deviation across the five runs is
0.0004, so the NMM output is close to deterministic even where the gloss output is not.

| Label | Our precision | Our recall | Gold positives | Zhang et al. precision | Zhang et al. recall |
|---|---:|---:|---:|---:|---:|
| yes/no question | 0.930 | 0.889 | 45 | 0.98 | 0.93 |
| wh-question | 0.864 | 0.927 | 55 | 0.93 | 0.98 |
| conditional | 0.615 | 1.000 | 46 | 0.95 | 0.95 |
| negation | 0.746 | 0.974 | 84 | 0.79 | 1.00 |
| macro | 0.789 | 0.947 | | 0.91 | 0.97 |

Every label has at least 45 positive examples, above the 20 threshold below which per-label
precision is unstable.

Recall exceeds precision on three of four labels, which means the model applies markers to
sentences the annotators did not mark. The conditional label shows this most: recall 1.000 with
precision 0.615, so every conditional is found and roughly four in ten flagged sentences are not
conditionals. Negation precision of 0.746 is close to the 0.79 Zhang et al. report, and §4.1.2 of
that paper attributes its negation false positives to sentences carrying negative sentiment.

---

## 7. Vocabulary constraint applied after generation

The citation-form constraint maps each output token to the training pool's most frequent citation
form sharing its lexical core. It reads the model output and the pool, never the reference, so a
gain here is available to a deployed system. Applied to the completed runs:

| Condition | BLEU-4 before | after | Delta | p |
|---|---:|---:|---:|---:|
| paper_baseline | 0.0320 | 0.0472 | +0.0152 | <0.0001 |
| paper_rag | 0.1060 | 0.1102 | +0.0042 | 0.0001 |
| doc_baseline | 0.0402 | 0.0534 | +0.0132 | <0.0001 |
| doc_rag | 0.0444 | 0.0484 | +0.0041 | 0.0035 |

Both baseline gains exceed the 0.01 threshold. Both RAG gains fall below it, which is consistent
with retrieved examples already supplying correct citation forms.

---

## 8. Cost, latency, throughput

| Condition | Sentences | Prompt tokens | Latency p50 | Latency p95 | Cost per run | OOV rate |
|---|---:|---:|---:|---:|---:|---:|
| paper_baseline | 367 | 1,082 | 0.86 s | 1.58 s | $0.372 | 0.769 |
| paper_context | 367 | 988 | 0.75 s | 1.52 s | $0.263 | 0.782 |
| paper_rag | 368 | 1,172 | 0.83 s | 1.93 s | $0.314 | 0.510 |
| paper_context_rag | 367 | 1,078 | 0.82 s | 1.67 s | $0.288 | 0.507 |
| doc_baseline | 220 | 1,278 | 0.84 s | 4.20 s | $0.204 | 0.882 |
| doc_context | 220 | 1,336 | 0.80 s | 5.09 s | $0.213 | 0.917 |
| doc_rag | 218 | 1,238 | 0.81 s | 4.29 s | $0.196 | 0.878 |
| doc_context_rag | 218 | 1,294 | 0.81 s | 4.91 s | $0.205 | 0.913 |

Total $10.27. The rate cap of 15 requests per minute set the wall-clock duration, not model
latency: median response time is under one second.

Retrieval reduces the OOV rate from 0.769 to 0.510 on the paper split and leaves it near 0.88 on
the document split. Retrieved examples supply in-vocabulary forms only when the retrieved
sentences resemble the test sentence.

The paper_baseline condition carries the NMM classification call in addition to the gloss call,
which accounts for its higher cost.

---

## 9. Error tags

Counts are means over five runs. Tags are assigned by `src/aslgloss/evaluation/error_analysis.py`.

| Condition | OOV fingerspell | Pronoun referent | Negation scope | Context leak | Gloss ordering |
|---|---:|---:|---:|---:|---:|
| paper_baseline | 282.2 | 131.0 | 7.2 | | 1.0 |
| paper_context | 287.2 | 122.4 | 4.4 | | 2.2 |
| paper_rag | 187.8 | 127.0 | 3.0 | | 2.2 |
| paper_context_rag | 186.4 | 125.6 | 2.6 | | 3.6 |
| doc_baseline | 194.0 | 73.4 | 7.0 | | |
| doc_context | 201.8 | 64.6 | 2.3 | 67.8 | |
| doc_rag | 191.8 | 76.8 | 1.4 | | |
| doc_context_rag | 188.4 | 69.0 | 1.8 | 71.6 | |

Negation-scope errors fall in every condition that adds retrieval or context. Context-leak tags
appear only where the context buffer is enabled, which is expected: the tag fires when output
contains material from a neighbouring sentence.

---

## 10. What the run supports

**Supported at the pre-registered threshold.**

Retrieval improves BLEU-4 on the paper-protocol split by +0.0738 (Holm p < 0.0001). Context plus
retrieval improves it by +0.0692 (Holm p < 0.0001).

Context plus retrieval improves BLEU-4 on the document split by +0.0106 (Holm p = 0.0045). This
is the only condition to clear both the significance threshold and the 0.01 effect threshold on
the split with no near-duplicate overlap.

The citation-form constraint improves BLEU-4 by +0.0152 and +0.0132 on the two baselines, both
p < 0.0001.

**Supported as equivalence.**

The context buffer alone is equivalent to baseline within 0.01 BLEU-4 on both splits (TOST
p < 0.001 and p = 0.002).

Retrieval alone is equivalent to baseline within 0.01 BLEU-4 on the document split (TOST
p = 0.030).

**Not supported.**

No claim that retrieval alone improves translation on data without near-duplicate overlap.

No claim about the leakage rate in Zhang et al.'s own split. Their seed was not published and
their corpus differs from our reconstruction. Establishing that requires replication across a
distribution of seeds on the full corpus.

**Descriptive observations carrying no confirmatory claim.**

Retrieval gains on the paper split are 17.9 times larger than on the document split under BLEU-4,
and 1.0 times on order score. The size of the difference depends on how much the metric rewards
long exact matches.

On the document split, sign-selection F1 rises by +0.0428 for retrieval against a baseline
standard deviation of 0.020. BLEU-4 on the same runs rises by +0.0041. These are compatible: retrieval
changes which signs are selected without producing longer exact n-gram matches.

Under `tokenize="13a"` the document-split retrieval delta is +0.0258 rather than +0.0040. The
tokenizer choice moves that comparison by a factor of six, and Zhang et al. do not specify which
tokenizer produced 0.276.

---

## 11. Comparison to the published number

Zhang et al. report BLEU-4 0.276 (Table 1). Our highest paper-split value is 0.1060.

Five documented differences separate the two, recorded in `docs/preregistration.md` §10:

1. Model. `gpt-4o-2024-05-13` is retired from the OpenAI API and has zero deployment quota on our
   Azure subscription, along with every other classic OpenAI chat model.
2. Few-shot size. 8 examples against approximately 1,474. Their Table 1 shows this factor moving
   BLEU-4 from 0.214 at 600 examples to 0.243 at 1,474 with vocabulary off.
3. Dictionary. 9,816 word-to-gloss pairs against 3,915. A larger dictionary constrains output
   less.
4. Split seed. Not published, so our test set is a different draw.
5. NMM gold labels. Ours, from two annotators against a written rubric.

The copy baseline provides the comparison that survives these differences. A system with no
translation ability scores 0.0761 on our paper split. Our baseline scores 0.0320, below it. Our
best paper-split condition scores 0.1060, which is +0.0299 above it. On the document split, where
the copy baseline is 0.0016, the best condition sits +0.0494 above it.

---

## 12. Reproducing this

```bash
# Score every run, emit per-run and per-condition tables
python scripts/evaluate.py --results-dir results/ --out results/summary.csv \
    --nmm-gold data/processed/asllrp_paper/nmm_gold.jsonl

# Pre-registered confirmatory analysis: Holm, SESOI, TOST, copy baseline
python scripts/analyze_phase2.py
```

Outputs: `results/summary.csv` (one row per run), `results/conditions.csv` (mean, SD and
run-level test per condition), `results/nmm_summary.csv` (per-label NMM).

Raw run directories under `results/` hold ASLLRP reference glosses and are excluded from version
control under the corpus licence.
