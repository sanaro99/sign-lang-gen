# Screening Experiment: Shot Count and Vocabulary Dictionary

**Status: EXPLORATORY.** The pre-registration frozen at `b44952e` covers the Phase 2 conditions
only. Nothing here carries a confirmatory claim. This experiment exists to decide what to
pre-register next.

**Run window:** 7 August 2026, 02:38 to 09:51 UTC
**Runs:** 12 (4 configurations x 3 seeds)
**Cost:** $4.72
**Configs:** `configs/screen_s{8,200}_{nodict,dict}.yaml`

---

## 1. Why this was run

The Phase 2 confirmatory run used `static_shots: 8` and left `gloss_dictionary` unset. Two
consequences followed.

The 8-shot value was inherited from the original ASLG-PC12 configurations written weeks earlier
and carried into the Phase 2 configs without being revisited. `docs/decision_log.md` had recorded
the choice as unresolved: *"if we compare RAG-8-shot against a static-8-shot baseline, we test
retrieval; if we compare against the paper's ~1,474-shot multi-prompting, we test retrieval and
efficiency. Decide explicitly and defend it."* That decision was never made.

Leaving `gloss_dictionary` unset meant the word-to-gloss dictionary was never placed in the
prompt. The `constrain_vocab: true` setting that was applied only flags out-of-vocabulary tokens
after generation. Zhang et al. Table 1 makes the limited-vocabulary condition the largest single
factor in their ablation, worth +0.033 at 1,474 examples, and Table 5 puts it at +0.053 at 300
examples. Phase 2 measured 77 to 92 percent of output sentences carrying at least one
out-of-vocabulary token.

The screening isolates both factors in a 2x2.

---

## 2. Configuration

| Item | Value |
|---|---|
| Model | `llama-3-3-70b-instruct`, Azure AI Foundry, GlobalStandard, eastus |
| Temperature | 0.0 |
| Seeds | 1, 2, 3 |
| Split | Paper protocol (`data/processed/asllrp_paper`), first 100 test sentences |
| Retrieval | off |
| Context buffer | off |
| NMM | not run |
| Dictionary | `gloss_dictionary_merged_translations.json`, top 3 candidates per word |

Retrieval and context are disabled so the two screened factors are isolated. The 100 sentences
are the leading subset of the 368 used in Phase 2, so the Phase 2 baseline configuration is
reproduced by the `s8_nodict` cell.

Sample size was reduced from 368 to 100 deliberately. The measured minimum detectable effect at
n=100 is 0.0122, against screened effects the paper reports at +0.029 to +0.053. Reducing n
frees token budget for larger prompts under a fixed quota.

---

## 3. Results

### 3.1 BLEU-4 (`tokenize=none`), per seed

| Condition | s1 | s2 | s3 | Mean | SD |
|---|---:|---:|---:|---:|---:|
| 8 shots, no dictionary | 0.0373 | 0.0285 | 0.0302 | 0.0320 | 0.0047 |
| 8 shots, dictionary | 0.0278 | 0.0274 | 0.0261 | 0.0271 | 0.0009 |
| 200 shots, no dictionary | 0.0906 | 0.0970 | 0.0922 | **0.0933** | 0.0034 |
| 200 shots, dictionary | 0.0738 | 0.0751 | 0.0613 | 0.0701 | 0.0076 |

1-NN copy baseline on these same 100 sentences: **0.0980**. Every cell sits below it.

### 3.2 Full metric set, mean over 3 seeds

| Condition | BLEU(none) | BLEU(13a) | chrF | Sign F1 | Order | OOV rate | Prompt tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 shots, no dict | 0.0320 | 0.0158 | 0.3074 | 0.5940 | 0.8780 | 0.767 | 1,080 |
| 8 shots, dict | 0.0271 | 0.0822 | 0.3496 | 0.6019 | 0.8502 | 0.593 | 1,244 |
| 200 shots, no dict | **0.0933** | 0.1244 | 0.3983 | **0.6573** | **0.9172** | 0.550 | 9,784 |
| 200 shots, dict | 0.0701 | **0.1409** | **0.4091** | 0.6422 | 0.8793 | **0.357** | 9,948 |

### 3.3 The 2x2 on the primary metric

| | 8 shots | 200 shots | Shot effect |
|---|---:|---:|---:|
| No dictionary | 0.0320 | 0.0933 | +0.0613 |
| Dictionary | 0.0271 | 0.0701 | +0.0429 |
| **Dictionary effect** | **−0.0049** | **−0.0232** | |

### 3.4 Statistical treatment

Seeds are paired across conditions, so each contrast is computed within seed and the three
per-seed differences are tested against zero. Holm-Bonferroni is applied across the five
contrasts.

| Contrast | Mean | SD | t | p | p (Holm) |
|---|---:|---:|---:|---:|---:|
| Shots 8 to 200, dictionary off | +0.0613 | 0.0077 | 13.86 | 0.0052 | **0.026** |
| Shots 8 to 200, dictionary on | +0.0429 | 0.0068 | 10.94 | 0.0082 | **0.033** |
| Dictionary off to on, 200 shots | −0.0232 | 0.0072 | −5.61 | 0.0303 | 0.091 |
| Interaction | −0.0183 | 0.0101 | −3.16 | 0.0874 | 0.175 |
| Dictionary off to on, 8 shots | −0.0049 | 0.0043 | −1.98 | 0.1866 | 0.187 |

Three seeds gives 2 degrees of freedom, so the test detects only large effects. The two shot-count
contrasts clear correction. The dictionary contrast at 200 shots reaches 0.030 before correction
and 0.091 after. It is directionally negative and not established.

---

## 4. Shot count

Moving from 8 to 200 static examples raises BLEU-4 from 0.0320 to 0.0933, an increase of +0.0613
that survives Holm correction at p = 0.026. This is the largest effect measured anywhere in this
project.

Every secondary metric moves the same way. Sign-selection F1 rises from 0.5940 to 0.6573,
order score from 0.8780 to 0.9172, chrF from 0.3074 to 0.3983, and the out-of-vocabulary rate
falls from 0.767 to 0.550. More examples improve which signs are chosen, how they are sequenced,
and how often the output stays inside the known vocabulary.

Zhang et al. Table 1 reports 600 examples at 0.214 and 1,474 at 0.243 with vocabulary off, an
increase of +0.029. Their ablation does not describe the region below 600. Our measurement covers
8 to 200 and finds a steeper slope there.

The Phase 2 results were produced at the bottom of this curve.

---

## 5. Vocabulary dictionary

### 5.1 What was measured

The dictionary lowers BLEU-4 under the primary tokenization in both cells, by 0.0049 at 8 shots
and 0.0232 at 200 shots. It does what it was built to do on its own terms: the out-of-vocabulary
rate falls from 0.767 to 0.593 at 8 shots and from 0.550 to 0.357 at 200 shots.

The effect is opposite in sign to Zhang et al. Table 1, where the limited-vocabulary condition is
the largest positive factor in the ablation.

### 5.2 Our implementation is not theirs

Two different interventions share the name.

Zhang et al. place the entire dictionary in the SYSTEM message and impose a restriction. Their
Figure 3 gives the wording: *"Begin by familiarizing yourself with the following vocabulary
dictionary: TEXT_TO_GLOSS_DICTIONARY"*, with the USER message adding *"When generating ASL
glosses, restrict your usage to the provided vocabulary. The generated glosses should not include
any words outside of this list."* The mechanism narrows the output space. It states nothing about
which gloss belongs to which English word.

Our implementation injects, for each word in the sentence being translated, up to three candidate
glosses. The mechanism proposes a mapping per word. `src/aslgloss/baseline/gloss.py` documents it
as *"our stand-in for the paper's limited vocabulary condition"*.

The screening indicates the stand-in does not reproduce the effect.

Observed behaviour is consistent with the difference. For the input "No one wants to go", the
unhinted model produced `NONE WANT GO` and the hinted model produced `#NO (1h)ONE WANT
(1h)PROCEED`. The reference is `NONE/NOTHING+ WANT GO-OUT part:indef`. A per-word menu invites
word-by-word substitution where an idiomatic single sign is correct.

### 5.3 The interaction fits the same explanation

Zhang et al. report the constraint worth +0.053 at 300 examples (Table 5) and +0.033 at 1,474
(Table 1). Its benefit shrinks as examples accumulate.

Our per-word hints move from −0.0049 at 8 shots to −0.0232 at 200. Their harm grows as examples
accumulate.

Both follow from examples teaching the vocabulary conventions. A restriction becomes redundant
once the examples cover the space. A per-word menu becomes a competing instruction, proposing
mappings that contradict what the examples demonstrate.

### 5.4 Two further differences

Our dictionary holds 9,784 word-to-gloss pairs against the paper's 3,915, so each word offers more
competing decorated forms. Section 4.4 of `docs/progress_report_2026_08.md` records why the sizes
differ and why we stopped trying to reconcile them.

The candidate list is capped at three per word, which presents a menu rather than a boundary.

### 5.5 Testing their mechanism is not possible at the current quota

| Approach | Tokens per request |
|---|---:|
| Our per-sentence word hints | ~97 |
| Paper-sized dictionary, 3,915 pairs | ~18,700 |
| Vocabulary list alone, 6,390 labels | ~24,200 |
| Our full dictionary, 9,784 pairs | ~46,600 |

The deployment quota is 20,000 tokens per minute for the entire request. A dictionary of the
paper's size consumes a full minute's budget before any example or the input sentence. Combined
with 200 examples it does not fit.

This belongs in the deviations register. We tested a per-sentence approximation of the paper's
vocabulary constraint and it did not help under the primary metric. We did not test their
mechanism.

---

## 6. Tokenizer dependence

The dictionary conclusion reverses with the tokenizer.

| Cell | BLEU(none) | BLEU(13a) | chrF |
|---|---:|---:|---:|
| 8 shots, no dict | 0.0320 | 0.0158 | 0.3074 |
| 8 shots, dict | 0.0271 | 0.0822 | 0.3496 |
| 200 shots, no dict | 0.0933 | 0.1244 | 0.3983 |
| 200 shots, dict | 0.0701 | 0.1409 | 0.4091 |

Under `none` the dictionary is negative in both cells. Under `13a` it is positive in both, by
+0.0664 and +0.0165. chrF agrees with `13a`.

The same predictions and the same references produce opposite verdicts. `13a` splits on
punctuation, so `(1h)ONE` becomes several pieces that can partially match, where `none` treats it
as one token that matches only itself. chrF gives character-level partial credit for the same
reason.

Zhang et al. state in the Table 1 footnote that their BLEU-4 and SacreBLEU scores are identical,
which fixes the tool. The tokenizer is not named anywhere in the paper.

---

## 7. Consequences

**The next confirmatory run should use 200 static examples and no per-sentence dictionary hints.**
That configuration reaches 0.0933 against 0.0320 for the configuration Phase 2 used.

**The copy baseline remains unbeaten.** 0.0933 sits below the 0.0980 a 1-NN copy achieves on these
same 100 sentences. Retrieval of near-duplicates continues to outperform generation on this split.

**The quota is now blocking on two axes.** At 200 shots it permits 3 requests per minute, so a
full confirmatory run at that prompt size takes 74 hours. It also makes the paper's dictionary
mechanism untestable at any shot count.

**Phase 2 results stand as reported.** They describe a configuration at the low end of the
shot-count curve with the vocabulary constraint absent. That is now a documented property of those
results rather than an unexamined default.

---

## 8. Operational note

The first attempt at this experiment was stopped and restarted. A single `--max-rpm 15` was passed
to all four configurations. That rate is correct for the 8-shot prompts at roughly 1,200 tokens,
where the quota permits 16.7 requests per minute. It oversubscribes the 200-shot prompts at
roughly 6,700 tokens by a factor of five, where the quota permits 3.

The result was persistent 429 responses with exponential backoff. The `s200_dict` run reached 140
minutes for work requiring about 38 before it was stopped. Three completed runs were retained and
the incomplete one discarded.

The restart used per-configuration rates: 14 requests per minute at 8 shots and 2.6 at 200. Wall
times returned to expectation, roughly 7 minutes and 38 minutes respectively. Wasted spend was
about $0.70.

The rate cap has to be derived from prompt size against the quota rather than set by hand. A
follow-up change should have the runner compute it from the first call's measured prompt tokens
against a stated tokens-per-minute budget.

---

## 9. Reproducing

```bash
for R in 1 2 3; do
  python scripts/run_experiment.py --config configs/screen_s8_nodict.yaml   --seed $R --tag r$R --no-nmm --max-rpm 14
  python scripts/run_experiment.py --config configs/screen_s8_dict.yaml     --seed $R --tag r$R --no-nmm --max-rpm 14
  python scripts/run_experiment.py --config configs/screen_s200_nodict.yaml --seed $R --tag r$R --no-nmm --max-rpm 2.6
  python scripts/run_experiment.py --config configs/screen_s200_dict.yaml   --seed $R --tag r$R --no-nmm --max-rpm 2.6
done
```

Raw run directories under `results/` hold ASLLRP reference glosses and are excluded from version
control under the corpus licence.
