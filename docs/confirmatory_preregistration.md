# Confirmatory Run Pre-Registration

**Status:** frozen at the commit this file is first committed under. No condition below may be
added, removed, or have its config changed after that commit without a dated note here explaining
why -- that is the entire point of a pre-registration, and the project's prior one
(`docs/decision_log.md`, 2026-08-05) was withdrawn specifically because it was written on top of a
leaky split and the wrong primary metric. This one is written after both were fixed.

**Purpose:** this is the ONE run whose numbers go into the paper's Results tables
(`paper/main.tex`). Every other run in this project's history (`docs/run_report_phase2.md`,
`docs/screening_report.md`, `docs/raj_branch_report.md`, and the `feat/stratified-floored-eval`
entries in `docs/decision_log.md`) is screening/diagnostic work that led to this design. It is
cited in the paper as the evidence that motivated this protocol, never presented as the
confirmatory result itself.

---

## 1. Data

`data/processed/asllrp_strat`, built by:

```bash
python scripts/download_data.py --dataset asllrp --faithful-clean --out-dir data/processed/asllrp_strat
```

Stratified whole-document holdout, RIT excluded (separate elicitation study), seed 7, test_frac
0.3. Verified output: 643 test sentences across four signers (Ben 98 / Cory 214 / Jonathan 133 /
Rachel 198), pool 1,249 pairs after the 0.9-cosine leakage guard. This exact split, once built, is
frozen for the duration of this pre-registration -- rebuilding it (even with the same command) is
not guaranteed byte-identical if the embedding model or its dependencies change versions.

## 2. Conditions

| Condition | Config | Retrieval | Context | Shots | Status |
|---|---|:-:|:-:|---:|---|
| `asllrp_strat_baseline` | `configs/asllrp_strat_baseline.yaml` | off | off | 8 | ready |
| `asllrp_strat_multiprompt` | `configs/asllrp_strat_multiprompt.yaml` | off | off | 1,249 (full pool) | ready |
| `asllrp_strat_rag` | `configs/asllrp_strat_rag.yaml` | on (k=50)&nbsp;† | off | 50 † | run — see §7 A1, A2 |
| `asllrp_strat_context` | `configs/asllrp_strat_context.yaml` | off | on | 8 | run — see §7 A2 |
| `asllrp_strat_context_rag` | `configs/asllrp_strat_context_rag.yaml` | on (k=50)&nbsp;† | on | 50 † | run — see §7 A1, A2 |

† Corrected 2026-08-12. This table originally read "k=8" for both retrieval conditions. That was a
transcription error in *this document*, not a change of design: `configs/asllrp_strat_rag.yaml` and
`configs/asllrp_strat_context_rag.yaml` both specified `k: 50` with `anonymize: true` before this
pre-registration was written, and both were run at k=50. The configs are authoritative and were
never edited to match; see §7 A1.

No `gloss_dictionary` (per-word hint) is set on any condition: `docs/screening_report.md`
measured it as actively harmful (-0.0049 to -0.0232 BLEU-4), and the paper's own mechanism is a
global restriction, not a per-word menu -- this project's approximation of the paper's actual
mechanism has not been built and is out of scope for this run (see `docs/publication_plan.md` §4).

Model: `gemma4:latest` via local Ollama, temperature 0, seed 7, `num_ctx=131072` (required for the
full-pool condition; start the server with `OLLAMA_CONTEXT_LENGTH=131072 ollama serve` -- the
per-request field is a no-op against Ollama's `/v1` endpoint). One model, not several: prior runs
mixed Llama-3.3-70B/Azure and local gemma4/gpt-oss results in ways that made cross-run comparison
unreliable (`docs/publication_plan.md` §4, "one coherent headline configuration"). gemma4 is
chosen because it is the model every one of the strongest already-measured findings in this
project used, is free to run at whatever scale this confirmatory run needs, and is deterministic
at temperature 0 here (unlike the reasoning-model / Azure paths used elsewhere in this project's
history, which are not).

### 2.1 Known blocker: retrieval conditions

`faiss-cpu` (1.15.0) and `torch` (2.13.0) segfault unconditionally when both are loaded in one
process on this machine (Python 3.13.13, macOS arm64), regardless of import order or the standard
`KMP_DUPLICATE_LIB_OK` workaround -- reproduced three times, see `docs/raj_branch_report.md` §6.
This blocks `build_index.py` and any `retrieval.enabled: true` config here. Before this run can
include `asllrp_strat_rag` / `asllrp_strat_context_rag`, one of: (a) pin a different faiss-cpu/torch
version pair and confirm the conflict clears, (b) run those two conditions on a different machine
and bring the raw `results/<run_id>/` directories back into this repo, or (c) drop them from the
confirmatory family and report retrieval as untested in this submission, citing this blocker.
**Ask:** which of (a)/(b)/(c) do you want? If (b), I need those raw directories transferred the
same way the ASLLRP data itself was.

## 3. Metrics

Primary: sign-selection F1 (per-sentence lexical-core multiset overlap; a genuine per-sentence
average, valid for a paired t-test). Secondary: BLEU-4 (`tokenize=none` and `tokenize=13a`), chrF,
order score. Diagnostic: OOV rate, prompt tokens, latency, cost. Every condition is scored against
the 1-nearest-neighbor copy-baseline floor on this same split, for both primary and secondary
metrics, not only against zero. NMM precision/recall/F1 per label and macro-averaged, IF AND ONLY
IF the human annotation pass is complete (§4) -- otherwise the paper reports NMM as not scored on
the stratified split, not as a placeholder number.

## 4. NMM annotation status (fill in before this run is used for the paper)

Sheets exist: `data/annotations/stratified/nmm_sheet_a1.csv`, `nmm_sheet_a2.csv` (400 sentences,
label-stratified sample of the 643-sentence test set, blank). An LLM third-annotator pass
(`gemma3:4b`, distinct from `gemma4:latest` under test) is available for agreement triangulation
but is never gold. **Ask:** has a1/a2 actually been filled in by two people, and if so where are
the filled files? If not, the paper's NMM section for the stratified split reports "not yet
annotated" rather than a number, and NMM claims for this submission fall back to the
`asllrp_paper`-split gold that already exists (`data/annotations/nmm_gold_asllrp_paper_2026_08_03.jsonl`,
368 sentences, already used for the `conditional`-label prompt fix in `docs/raj_branch_report.md`
§4) -- clearly labeled as scored on a different, non-stratified split.

## 5. Statistical plan

- BLEU-4: paired bootstrap resampling (Koehn 2004), 1,000 resamples, on the sentences a condition
  shares with the copy-baseline floor and with `asllrp_strat_baseline`.
- Sign-selection F1, chrF, order score: paired t-test on per-sentence deltas (these are genuine
  per-sentence averages, unlike BLEU-4).
- Smallest effect of interest: 0.01 on the primary metric (sign-selection F1), fixed here, before
  any number exists. A delta below this is not reported as an improvement regardless of p-value.
- Multiple comparisons: four confirmatory contrasts (`rag`, `context`, `context_rag`, `multiprompt`,
  each vs. `baseline`) -- or two if §2.1 removes the retrieval conditions. Holm-Bonferroni across
  whichever family actually runs.
- Comparisons that fail to reject are additionally TOST-tested against the same 0.01 bound, so a
  null is reported as "equivalent within 0.01," not left ambiguous.
- One repetition per condition (seed 7). gemma4 at temperature 0 via this local Ollama setup is
  verified deterministic (`docs/decision_log.md`, 2026-08-09: byte-identical output across five
  seeds at temperature 0, confirmed the seed only has an effect at temperature > 0 on this model) --
  unlike the Azure/reasoning-model paths used elsewhere in this project's history, a second
  repetition would not add information here, only cost. State this explicitly in the paper's
  Reproducibility section so a reviewer does not read "n=1 run" as under-powered by default.

## 6. What would make this NOT the confirmatory run

If any of the following become true, this pre-registration must be re-frozen with a dated
amendment rather than silently re-run: the split is rebuilt and produces different documents in
test/pool; the model, temperature, or `num_ctx` changes; a condition is added or dropped after any
result from this run is seen; the metric set changes after any result from this run is seen.

## 7. Amendments

### A1 — 2026-08-12: `k=8` in §2 was a transcription error; the runs were always k=50

The conditions table said "k=8" for `asllrp_strat_rag` and `asllrp_strat_context_rag`. Both configs
specified `k: 50, anonymize: true` *before* this document was written, with an inline rationale
citing it as the reference paper's own best-reported configuration, and both were run that way. So
this is a correction to the document, not a post-hoc change to the design: no config was edited to
match a result, and the discrepancy was found by reading the configs against the paper, before the
tables were rewritten. The table above is corrected and marked. Recorded because a pre-registration
whose text disagrees with the configs it points at is worth nothing, even when the configs are the
ones that ran.

### A2 — 2026-08-12: the reported runs violate the one-model commitment in §2. This is no longer a clean confirmatory run

§2 commits to a single model (`gemma4:latest`, temperature 0) and gives the reason: earlier work
"mixed Llama-3.3-70B/Azure and local gemma4/gpt-oss results in ways that made cross-run comparison
unreliable." §6 lists a model change as invalidating. Both were breached. The runs whose numbers are
in `paper/main.tex` are:

| Condition | Model actually used |
|---|---|
| `asllrp_strat_baseline` | `gemma4:latest` (as pre-registered) |
| `asllrp_strat_multiprompt` | `gemma4:latest` (as pre-registered) |
| `asllrp_strat_context` | `gpt-5.4-mini` (Azure) — **deviation** |
| `asllrp_strat_rag` | `gpt-5.4-mini` (Azure) — **deviation** |
| `asllrp_strat_context_rag` | `gpt-5.4-mini` (Azure) — **deviation** |

Three consequences, all of which the paper now states rather than hides:

1. **The pre-registered contrast family cannot be run as specified.** §5 declares four contrasts,
   each condition against `asllrp_strat_baseline`, Holm-corrected. Three of those four would compare
   a gpt-5.4-mini arm against a gemma4 baseline, confounding the condition with the model. They are
   not reported. The paper reports three single-variable contrasts that hold the model fixed
   instead: retrieval on/off with context held on (gpt-5.4-mini), context on/off with retrieval held
   on (gpt-5.4-mini), and 8 shots vs. full pool (gemma4). Holm correction across a family of three.
2. **The §5 determinism argument does not cover three of the five conditions.** It rests on gemma4
   at temperature 0 being byte-identical across seeds, and concludes a second repetition "would not
   add information." The Azure endpoint forces temperature 1.0 regardless of the configured value,
   so those three runs are single draws. A repetition *would* add information for them, and the
   claim that it would not must not be carried into the paper for those conditions.
3. **This run is therefore reported as a first estimate, not a confirmed result.** The paper says so
   in Results and in Limitations.

**What restores a clean confirmatory run:** re-run all five conditions on one model. Nothing else
about this pre-registration needs to change — same split, same seed, same metrics, same statistical
plan, same SESOI. Until that happens, the numbers in `paper/main.tex` are the best available
estimate of the effect sizes and a demonstration that the protocol runs end to end, and are labelled
as such.

Recorded rather than quietly re-frozen because the honest failure mode here is the one this document
exists to prevent: noticing after the fact that the design drifted, and describing the result as
though it had not.

### A3 — 2026-08-12: the §2.1 blocker is resolved; §4 is still open

§2.1's `faiss`/`torch` segfault is fixed by pinning `faiss-cpu==1.9.0.post1` (see
`docs/decision_log.md`, 2026-08-10), so option (a) was taken and both retrieval conditions ran. §4
(NMM human annotation) remains unfilled: no gold labels exist for the stratified split, so the
paper's NMM table reports "not scored on this split" rather than a number, exactly as §3 requires.
