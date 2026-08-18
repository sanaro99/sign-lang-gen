# Diagnostics: reproduction-gap analysis (2026-07-31)

Five scripts, one question: **why does every real-ASL run sit at BLEU-4 ≈ 0.02–0.09 when the
paper reports 0.276, and is the gap the model, the method, or the measurement?**

Full writeup, tables, literature citations, and — critically — an explicit accounting of what
is **measured** vs **inferred** vs **still open**: [`docs/reproduction_gap_analysis.md`](../../docs/reproduction_gap_analysis.md).

Every number in that document is reproducible by running the script named next to it. None of
these scripts call an LLM or need API keys — they run entirely against `data/processed/asllrp/`
and the existing `results/ncslgr_*/predictions.jsonl` files already on disk.

| Script | Question it answers | Runtime |
|---|---|---|
| `oracle_ceiling.py` | What BLEU-4 can a *perfect* text-only system even score, given ASLLRP's un-generatable notation? | ~1s |
| `gap_decomposition.py` | Of our real loss, how much is word ORDER vs LEXICAL CHOICE? | ~2s |
| `missed_token_audit.py` | Of the reference tokens we miss, how many are notation vs ordinary signs? | ~2s |
| `form_vs_concept.py` | Do we get the concept right and just the ASLLRP citation *form* wrong? | ~2s |
| `split_leakage_analysis.py` | How much does a random (paper-style) split inflate BLEU vs our document-level split, and is that real content overlap or an embedding artifact? | ~30s (downloads MiniLM on first run) |

## Retrieval ceiling (2026-08-17)

A sixth script, added later and answering a different question — not "why is the gap there"
but "how much of it can Contribution 1 still close?"

| Script | Question it answers | Runtime |
|---|---|---|
| `retrieval_ceiling.py` | Of the gold gloss tokens, how many appear anywhere in the retrieved examples — and what is the most any retriever could supply? | ~4 min |

```bash
python scripts/diagnostics/retrieval_ceiling.py
```

It measures **coverage**: the fraction of a test item's gold gloss tokens present somewhere in
its shot set. A sign in no shot is a sign the generator cannot produce, so coverage bounds what
retrieval can hand the model. Three headline results on `asllrp_strat`:

- Coverage predicts BLEU-4 at `0.132 * cov + 0.024`, R² = 0.99 across the four k-sweep runs, and
  predicts the static-8-shot baseline — **not** fitted on, at coverage 0.12, far outside the
  fitted range — to within 0.003. Retrieval's gain is a **vocabulary-supply** effect, not an
  example-quality one.
- The whole 1,249-example pool covers only **0.897**; `k=100` already reaches 0.826. So the total
  remaining headroom for *any* retrieval architecture is ≈ **+0.009 BLEU-4**. 49% of fingerspelling
  and 39% of classifier constructions are absent from the pool entirely — generation problems,
  not retrieval problems.
- Greedy **set-cover** selection is the best implementable strategy at small k (0.663 vs 0.579 at
  k=8, p<0.0001) and is the only one that gains coverage without losing precision.
- The per-sentence word->gloss **dictionary block** (`GlossGenerator._glossary_block`, the artifact
  the `dict` conditions actually load) is scored as a supplier in its own right. Alone it covers
  **0.322** at the highest precision of any row (0.222) for 29 prompt tokens; added to dense@8 it
  reaches **0.690** (+0.111, p<0.0001) but drops precision to 0.102. Added on top of set-cover@8 it
  reaches 0.725. Measure a `dict + rag` arm against these rows, not against a pool-derived
  word-association graph — different artifact, different precision.

**Honesty note on `retrieval_ceiling.py`:** coverage is an upper bound, not an outcome — it is
blind to word **order**, it does not count the wrong signs offered alongside the right ones (which
`asllrp_dict_placebo` measured at −0.0239 BLEU-4, so they are not free), and it cannot tell whether
the model actually used what it was shown. The BLEU numbers it prints are extrapolations from a
5-point fit on one model and one split: read them as ordering, never as forecasts.

```bash
python scripts/diagnostics/oracle_ceiling.py
python scripts/diagnostics/gap_decomposition.py
python scripts/diagnostics/missed_token_audit.py
python scripts/diagnostics/form_vs_concept.py
python scripts/diagnostics/split_leakage_analysis.py
```

**Honesty note on `split_leakage_analysis.py`:** it measures leakage under a random split of
*our own* 51/84-collection ASLLRP subset — it does **not** measure the paper's actual published
split, which was never released. See the document above, §4, for exactly what this does and
does not establish, and the specific follow-up experiment that would close the gap.
