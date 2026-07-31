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
