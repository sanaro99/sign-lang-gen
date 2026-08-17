# Plan: set-cover shot selection for Contribution 1

**Branch:** `feat/setcover-retrieval` (off `main` @ `4737cc5`)
**Status:** measurement done, implementation not started
**Written:** 2026-08-17

A new session can start from this file cold. Read §1 and §2 before touching code — §2 is the
reason the plan is shaped the way it is, and it is the part that stops this from being another
adjust-a-lever-and-re-run round.

---

## 1. What this is

Change **how retrieval picks its k examples**, not how many it picks. Today
`ExampleRetriever.retrieve` returns the top-k by cosine similarity. That selects k examples that
are each individually similar to the query — and therefore largely redundant with each other.
Instead, pick the set that jointly **covers** the query's content words: take the nearest
neighbour, then repeatedly take whichever candidate adds the most not-yet-covered query words.

It is a ~30-line greedy reranker on top of the existing FAISS index. No new model, no new index,
no new dependency.

**This is a cost result, not an accuracy result. Frame it that way from the start.** See §2.3.

---

## 2. The measurement this rests on

Reproduce any number here with `python scripts/diagnostics/retrieval_ceiling.py` (~4 min, no API
calls). Read `scripts/diagnostics/README.md` for its honesty note before quoting anything.

### 2.1 Retrieval's gain is vocabulary supply, not example quality

Define **coverage** = the fraction of a test item's gold gloss tokens that appear anywhere in its
shot set. A sign in no shot is a sign the model has no way to produce.

| k | coverage | BLEU-4 (measured) | sign-F1 (measured) |
|---|---|---|---|
| 8 | 0.5785 | 0.1010 | 0.6406 |
| 25 | 0.7185 | 0.1165 | 0.6542 |
| 50 | 0.7795 | 0.1278 | 0.6673 |
| 100 | 0.8262 | 0.1334 | 0.6667 |

Coverage predicts **BLEU-4** at `0.1322 * cov + 0.0238`, R² = 0.989, and predicts **sign-F1** at
`0.1142 * cov + 0.5745`, R² = 0.949. The BLEU fit also predicts the static-8-shot baseline — a run
it was *not* fitted on, at coverage 0.1223, far outside the fitted range — as 0.0399 against 0.0426
measured. That out-of-range hit is the reason to trust the mechanism rather than the curve.

### 2.2 sign-F1 saturates; BLEU-4 does not

| coverage step | Δ coverage | Δ BLEU-4 | Δ sign-F1 |
|---|---|---|---|
| 0.579 → 0.719 | +0.140 | +0.0155 | +0.0136 |
| 0.719 → 0.779 | +0.061 | +0.0113 | +0.0131 |
| 0.779 → 0.826 | +0.047 | +0.0056 | **−0.0006** |

sign-F1 stops responding above coverage ≈ 0.78 while BLEU-4 keeps climbing — the same metric
disagreement already recorded in `docs/decision_log.md` (2026-08-17) at the top of the k-sweep.

**Metric decision, 2026-08-17: BLEU-4 is the primary metric again**, reversing the standing
rejection from 2026-08-05. It has produced usable, respectable separation on this corpus, which is
the practical test. Report sign-F1 alongside it — the saturation above is a real and reportable
observation about where each metric stops resolving, not a reason to drop either.

The known weakness has not gone away and should be stated wherever BLEU-4 carries a claim: ~8-token
glosses make the 4-gram term worth roughly 1% of the score, so BLEU-4 here is largely a unigram and
bigram measure. That is *why* it keeps moving where sign-F1 flattens, and it is the reason both get
reported rather than one.

**Consequence for this plan:** because BLEU-4 still responds above coverage 0.78, the high-coverage
arm is readable again, and **Arm B in §3 is back in scope** — it was previously parked because
sign-F1 could not resolve it. Low k is still the arm to run *first*, on cost grounds (§2.3), not
because the high-coverage regime is unmeasurable.

### 2.3 There is almost no accuracy headroom left, for any architecture

| | coverage | BLEU-4 | sign-F1 |
|---|---|---|---|
| dense k=100 — best arm today | 0.8262 | 0.1334 | 0.6667 |
| perfect reranker (oracle, unreachable) | 0.8585 | ~0.137 | ~0.672 |
| **every one of the 1,249 pool examples** | **0.8969** | ~0.142 | ~0.677 |

**10.3% of the gold sign vocabulary is in no pool example at all** — 49.2% of fingerspelling and
38.6% of classifier/depicting constructions. Retrieval cannot reach those at any k, by any method;
they are generation problems. A *perfect* reranker is worth ≈ +0.004 BLEU-4 over what already runs.

So: do not plan this as "improve the score." Plan it as "reach the same quality for a fraction of
the prompt budget," which is a direct answer to the paper's multi-prompting workaround.

### 2.4 What was tested and rejected

All measured on the same 643 items, paired, 10k resamples:

- **ColBERT / late interaction** — implemented for real (MiniLM token embeddings, MaxSim). Beats
  dense at every k (+0.0385 at k=8, p<0.0001) and beats BM25 everywhere. Real, but ≈ +0.004 BLEU-4
  at the fitted slope. **Not worth training one** until §3 converts.
- **Parent–child / small-to-big** — expanding each hit to its neighbouring pool sentences is
  **significantly worse at every k and every window** (−0.0443 to −0.0965, all p<0.0001). Adjacency
  in the source document is uncorrelated with sharing vocabulary with the query. **Dropped.**
- **Graph RAG** — the only non-degenerate graph here is English-word → gloss association, which is
  already implemented as `GlossGenerator._glossary_block` (`src/aslgloss/baseline/gloss.py:99`) and
  already measured as the `dict` condition. **Dropped as redundant.**

### 2.5 Strategy comparison at k=8 (the arm this plan implements)

| strategy | coverage | precision | shot tokens |
|---|---|---|---|
| dense (shipped) | 0.5785 | 0.1061 | 155 |
| bm25 | 0.6061 | 0.1089 | 150 |
| maxsim (ColBERT-style) | 0.6169 | 0.0946 | 195 |
| rrf dense+bm25+maxsim | 0.6190 | 0.1070 | 171 |
| setcover on dense | 0.6534 | 0.1095 | 164 |
| **setcover on rrf** | **0.6630** | 0.1050 | 177 |
| oracle (unreachable) | 0.8585 | 0.1360 | 171 |

Set-cover is the only strategy that raises coverage **without dropping precision**. Precision
matters for a measured reason: `asllrp_dict_placebo` (a deliberately wrong word→gloss map) scored
−0.0239 BLEU-4, so wrong vocabulary offered alongside the right vocabulary is not free.

Stable across every knob swept — candidate depth 100/200/400/800 within 0.008, beats MMR at every
λ, beats RRF at every constant.

---

## 3. Pre-specified predictions and decision rule

Write these down *before* running. Floors for this split: **sign-F1 0.3612, BLEU-4 0.0368**
(1-NN copy baseline). Every claim gets read against the floor, not against zero.

**Arm A — `asllrp_strat_rag_setcover_k8`** (k=8, set-cover on dense, `anonymize: true`)

| | predicted | comparison |
|---|---|---|
| coverage | 0.6534 | vs 0.5785 for `asllrp_strat_rag_k8` |
| sign-F1 | 0.649 | vs 0.6406 measured; floor 0.3612 |
| BLEU-4 | 0.110 | vs 0.1010 measured |
| prompt tokens | ~1,140 | unchanged from k=8 |

**Decision rule, fixed in advance** (BLEU-4 primary, sign-F1 reported alongside):
- **Converts** if the paired BLEU-4 delta vs `asllrp_strat_rag_k8` excludes 0 and the point
  estimate is ≥ +0.008. Then it is worth writing up: same token budget, k=25-level quality.
- **Null** if the BLEU-4 delta's CI contains 0. Then coverage is necessary but not sufficient —
  the model is not using the extra vocabulary — and that is itself a reportable finding that kills
  the whole line. **Say so; do not go hunting for a third selector.**
- **Falsified** if it lands below k=8. The set-cover ordering (nearest neighbour first, then
  marginal gain) is hurting; check the tie-break before concluding anything.
- Record sign-F1 either way. Per §2.2 it may well not move at all here; that is expected and is
  not evidence against a BLEU-4 conversion.

**Arm B — `asllrp_strat_dict_rag_setcover_k8`** — retrieval plus the existing glossary block.
Back in scope as of the 2026-08-17 metric decision (§2.2): BLEU-4 still resolves in the
high-coverage regime where sign-F1 does not. Target is **k=100-level BLEU-4 (~0.133) at roughly a
quarter of the prompt tokens** — ~575 vs 2,033, i.e. ~$0.71 vs $2.07 per run. That is the strongest
result available from this line, because it attacks the paper's multi-prompting workaround directly.

**Still gated on §4 Task 0.** The +0.825 coverage figure behind that prediction came from a
*co-occurrence graph built from the pool*, **not** the repo's merged Sign Bank glossary. Different
artifacts, different precision. Measure the real one first; if its coverage contribution is small,
drop Arm B rather than running it on a guess.

---

## 4. Tasks

### Task 0 — measure the real glossary's coverage contribution (offline, no API)
Extend `scripts/diagnostics/retrieval_ceiling.py` with the glossary artifact that
`run_experiment.py` actually loads (`vocab_dictionary_path` → `_glossary_block`), and report
coverage and precision for `dense@8 + glossary` next to the existing rows. Gate Arm B on it.
**Expect this to take one pass and settle whether Arm B exists at all.**

### Task 1 — the selector, test first
Per CLAUDE.md convention 6, this graduates into `src/` **with a test**.

- `src/aslgloss/retrieval/select.py` — `greedy_set_cover(query, candidates, k, sim) -> list[int]`.
  Port the reference implementation from `scripts/diagnostics/retrieval_ceiling.py::_setcover`;
  it is already verified against the numbers in §2.5.
- `tests/test_setcover_select.py` — write these before the implementation:
  1. returns exactly k items, all distinct
  2. the first pick is the highest-similarity candidate (the tie-break must preserve 1-NN)
  3. an example covering two uncovered query words is chosen over one covering one, *even when
     the latter has higher similarity*
  4. once the query is exhausted, remaining slots fall back to rank order
  5. degenerate inputs: empty query, k > len(candidates), single candidate
- Wire into `ExampleRetriever.retrieve` behind a new `RetrievalConfig` field
  `selection: str = "topk"` (`topk` | `setcover`), plus `candidate_depth: int = 200`.
  `topk` must be byte-identical to today's behaviour — add a regression test asserting that, so
  no existing result is silently invalidated.

### Task 2 — config
`configs/asllrp_strat_rag_setcover_k8.yaml`, copied from `asllrp_strat_rag_k8.yaml` with
`selection: setcover`, `candidate_depth: 200`. Keep `anonymize: true` and the same
`example_pool.anon.faiss`. Write the header comment in the house style — state the prediction from
§3 and the floors, so the config records what was expected before it ran.

### Task 3 — run it (**you run this, not the assistant**)
```bash
python scripts/run_experiment.py --config configs/asllrp_strat_rag_setcover_k8.yaml
python scripts/evaluate.py
```
Cost ≈ $0.71, comparable to the existing k=8 arm.

**Check three things in the output:**
1. `avg_prompt_tokens` ≈ 1,140 — materially higher means the selector is returning more than k
   shots, or `candidate_depth` is leaking into the prompt.
2. `oov_rate` should fall relative to `asllrp_strat_rag_k8`'s 0.614. That is the coverage effect
   showing up in the generated output, and it is the earliest signal the mechanism is real.
3. `n` = 642–643. A short run means the crash-resilience path fired; check before comparing.

### Task 4 — record
- `docs/decision_log.md`: one row, with the §3 prediction *and* the outcome, including a null.
- `scripts/diagnostics/README.md`: update if the diagnostic changed.
- Compare with `python scripts/compare_conditions.py` against `asllrp_strat_rag_k8` for the paired
  bootstrap; the summary's `delta_vs_baseline` is against the wrong baseline for this contrast.

---

## 5. What not to claim

- **Not** "retrieval architecture X improves ASL gloss translation." The measured headroom for
  every retrieval architecture combined is ≈ +0.009 BLEU-4 on this split. The claim is about
  token budget.
- **Not** a BLEU-4 claim without its floor and its known weakness attached. BLEU-4 is primary again
  as of 2026-08-17, but on ~8-token glosses the 4-gram term is worth ~1% of the score, so it is
  effectively a unigram/bigram measure here. Report it against the **0.0368** copy floor, with
  sign-F1 against **0.3612** alongside.
- **Not** "coverage causes quality." Coverage is an upper bound. It is blind to word order, does
  not count wrong signs offered alongside right ones, and cannot tell whether the model used what
  it saw. Five calibration points, one model, one split.
- ASLLRP glosses are Deaf-produced, so the ASLG-PC12 synthetic-gloss caveat does not apply here —
  but the split is document-level and single-corpus, so nothing here generalizes to ISL or to
  ASLG-PC12 without being re-measured.
