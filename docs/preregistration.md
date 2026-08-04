# Pre-registration — Module 1 reproduction and extensions

**Status:** FROZEN 2026-08-04 for the H1 (faithful) condition on `llama-3-3-70b-instruct` via
`azure_foundry`, at commit `PENDING` (filled in by the immediately following commit — see
`docs/decision_log.md` 2026-08-04 for the determinism finding that delayed this freeze). Other
conditions (H2–H4, other models/protocols) remain DRAFT until each is checked and frozen in turn.
Any analysis not described below is **exploratory** and must be labeled as such wherever it appears.

---

## In plain words

If you try twenty things and report the one that worked, you will find something that looks like
a result and isn't. The only reliable defence is to write down — before spending any money —
exactly what we are going to measure, how we will decide whether it worked, and what would count
as it *not* working. That is this file.

Everything here was decided while we could still be wrong about the outcome. Nothing in it may be
edited after the freeze; corrections go in `docs/decision_log.md` as dated amendments, so the
change is visible rather than silent.

---

## 1. What we are reproducing

Zhang et al., CHI 2025, *Towards AI-driven Sign Language Generation with Non-manual Markers*
(arXiv 2502.05661), **Module 1 only**: English text → ASL gloss, plus the four non-manual-marker
labels. Modules 2 and 3 (pose synthesis, video) are out of scope and no claim will be made about
them.

Their headline numbers, verified against the paper PDF:

| Quantity | Paper | Where |
|---|---:|---|
| BLEU-4, text→gloss | **0.276** | Table 1, best row |
| NMM macro precision / recall | **0.91 / 0.97** | §4.1.2, Figure 4 |

Best configuration: preprocessing ON, 1,474 in-context examples, limited vocabulary ON,
**grammar rules OFF**.

## 2. Data and protocol

Corpus reconstructed to within 0.2% of the paper's published intermediate counts
(`src/aslgloss/data/asllrp_clean.py::faithful_corpus`):

| Checkpoint | Paper | Ours |
|---|---:|---:|
| Step 1 extract | 2,119 | 2,123 |
| Step 2 clean | 1,843 | 1,840 |
| 80 / 20 split | 1,474 / 369 | 1,472 / **368** |

**Both split protocols are run and reported. Neither is dropped.**

- **Paper protocol** (`data/processed/asllrp_paper/`) — random 80/20, seed 7 recorded, **no
  leakage guard**, because the paper describes none. Comparable to 0.276; contains measured
  near-duplicate leakage (27.4% of test sentences have a ≥0.9-cosine neighbour in the pool).
- **Document protocol** (`data/processed/asllrp/`) — whole collections held out, leakage guard
  on. Clean; **not** comparable to 0.276.

**Every cell reports the 1-NN copy baseline** (no LLM; output = nearest pool sentence's gloss),
currently 0.0761 under the paper protocol and 0.0016 under ours. Cross-protocol comparisons use
**BLEU above the copy baseline**, never raw BLEU, because raw BLEU is not comparable across
protocols that differ in leakage.

## 3. Primary metric — declared in advance

**BLEU-4, corpus-level, sacrebleu, reported under BOTH tokenizations:**

- `tokenize="13a"` (sacrebleu default) — the **paper-comparability** metric. The paper states its
  BLEU-4 and SacreBLEU are identical (Table 1 footnote) but never names a tokenizer, so the
  default is the only defensible reading.
- `tokenize="none"` — the **internal** metric, exact whole-token matching, used for all
  condition-vs-condition comparisons within this project.

The full sacrebleu signature string is recorded with every number.

Everything else — chrF, ROUGE-L, exact match, TER, METEOR, reachable-token BLEU, per-n-gram
precisions, brevity penalty — is **secondary and descriptive**. Secondary metrics may not carry a
significance claim and may not be substituted for the primary metric if the primary one
disappoints.

NMM is scored as macro precision / recall / F1 against human gold labels
(`data/processed/asllrp_paper/nmm_gold.jsonl`), per `docs/nmm_annotation_rubric.md`. **A per-label
score with fewer than 20 positive examples is reported as unstable and is not placed beside the
paper's per-label numbers.**

## 4. Hypotheses

Confirmatory, in priority order. H1 is the reproduction; H2–H4 are the interventions.

| # | Hypothesis | Direction |
|---|---|---|
| **H1** | Under the paper protocol with a faithful configuration, our BLEU-4 falls within the range a reproduction of their described procedure can produce. | two-sided |
| **H2** | A **hard citation-form constraint** (map each emitted token to the pool's most frequent citation form sharing its lexical core) improves BLEU-4 over the same configuration without it. | one-sided, positive |
| **H3** | **RAG example retrieval** improves BLEU-4 over the static few-shot baseline at equal or lower prompt cost. | one-sided, positive |
| **H4** | The **paragraph context buffer** improves BLEU-4 over the sentence-isolated baseline. | one-sided, positive |

H2's direction is pre-specified on two grounds recorded before the run: our own offline result
(+0.007 to +0.014 on four runs, `docs/decision_log.md` 2026-08-02) and the paper's own ablation
(limited vocabulary worth **+0.033** at 1,474 examples, Table 1; **+0.053** at 300, Table 5).
H2 was found by exploration, so this run is its confirmation, not its discovery.

H4 has independent motivation from the paper itself: §6.2 reports 52 of its 369 test sentences
are context-dependent, and that excluding them raises BLEU-4 from 0.276 to **0.305**.

## 5. Statistical plan

**Test.** Paired approximate randomization (Riezler & Maxwell 2005), 10,000 trials, via
`sacrebleu.significance.PairedTest`. Paired bootstrap (Koehn 2004) for the confidence interval.

**Not used: a t-test over per-sentence BLEU.** Corpus BLEU is a ratio of clipped n-gram counts,
not a mean of per-sentence scores, and per-sentence BLEU-4 here is heavily zero-inflated
(4-gram precision ≈ 1%). A sentence-level t-test would test the wrong estimand under violated
assumptions.

**Repeated runs — R is CONDITIONAL on the backend, amended 2026-08-04 before freezing.**

The R=5 pilot (`configs/asllrp_pilot.yaml`, 5 seeds, n=368) returned **SD = 0.0000** on every
metric: four seeds, byte-identical output. Diagnosed rather than assumed — a direct probe shows
the seed IS honoured (temperature 0.8 and 1.5 give different text per seed), but at
`temperature=0` decoding is greedy, so there is nothing to sample.

Therefore:

- **Backend verified deterministic → R = 1.** Repetitions would return identical numbers and
  measure nothing, at 5x the cost. The bootstrap already covers test-set variance, which is then
  the only variance there is.
- **Backend not deterministic → R = 5**, as originally specified. This was written for the known
  case of reasoning models (gpt-5/o-series, gpt-oss), which accept only `temperature=1.0` and
  ignore the setting entirely; `llm/client.py` already warns on exactly this.

**Determinism is VERIFIED per model+provider, never assumed from model family:** before any paid
run on a given model+provider combination, it runs the same 20-sentence slice twice (or more, if
the first pair disagrees) and the outputs must be byte-identical. A vendor claim is not evidence,
and neither is "this model accepted `temperature=0` without an error" — see the 2026-08-04
amendment immediately below, which is exactly this check catching a case the R=1/R=5 split above
did not anticipate. The check is recorded in the manifest.

**Amendment, 2026-08-04 — `llama-3-3-70b-instruct` via `azure_foundry` is R = 5, despite being a
classic (non-reasoning) model.** Four repetitions of the same 20-sentence slice
(`configs/asllrp_paper_faithful_llama.yaml`, `temperature=0.0`, `seed=7`, all four requests
accepted with no error) disagreed pairwise on 20–45% of sentences — far beyond occasional
argmax tie-flipping, and one repetition additionally produced three degenerate completions
(repetition loops / truncation) not seen in the other three. This model is not a reasoning model
and does accept `temperature=0`, so it does not match either branch of the R=1/R=5 rule as
written — the rule's two categories were not exhaustive. `docs/project_plan.md` §3's claim that
this model gets "R=1... a classic chat model" was based on the *local* `gemma3:4b` determinism
pilot above, not on a check of this specific Azure deployment; that gap is what this check was
supposed to close, and did. See `docs/decision_log.md` 2026-08-04 for the full measurement.
**Rule, going forward: determinism is a property of the model+provider pair, not of the
reasoning/classic distinction — check every one before assuming R=1, regardless of model family.**

This amendment is logged before the freeze and before any spend, per §6's revision provision. The
2026-08-04 (variance pilot) amendment moved R down for a deterministic local model; this one moves
R back up for a specific paid deployment, and both are recorded here rather than left as quiet
changes.

**A run-level t-test IS valid and will be used**: take the paired delta per repetition, test the
R deltas against zero. Sentence level, invalid; run level, fine.

**Hard rule.** No improvement smaller than the baseline's run-to-run SD is claimed, whatever the
p-value says.

**Multiple comparisons.** One family: {H2, H3, H4} × primary metric × 2 protocols. **Holm–Bonferroni**
across that family. Secondary metrics are reported without p-values.

**Null results.** For any comparison that fails to reject, we additionally run **TOST** against
the SESOI bounds, so we can state *"equivalent within ±0.01"* rather than the uninformative
*"no significant difference"*.

## 6. Smallest effect of interest, and power

**SESOI = +0.01 BLEU-4.** Nothing below this is claimed as an improvement even at p < 0.05.

Measured minimum detectable effect (`scripts/diagnostics/power_analysis.py`, paired bootstrap,
α=0.05 two-sided, 80% power):

| n | MDE | |
|---:|---:|---|
| 50 | 0.0141 | measured |
| 200 | 0.0106 | measured |
| **368** | **0.0081** | extrapolated |
| 1000 | 0.0059 | extrapolated |

At n=368 the MDE (0.0081) sits just **below** the SESOI (0.01), so the design can detect effects
we would want to claim — but only just. Two consequences, both pre-committed:

1. **This MDE was a lower bound; for a deterministic backend it is now TIGHT.** It reflects
   test-set variance only, and the pilot measured the missing term at exactly zero for a model
   honouring `temperature=0`. For such a model MDE 0.0081 < SESOI 0.01 and the design holds. For
   a non-deterministic backend the term is still unmeasured and must be piloted separately.
2. **A free pilot runs first.** Before any paid run, the same configuration is run R=5 times on
   the local model to measure run-to-run SD. If that SD implies a real MDE above the SESOI, the
   design is revised — more sentences, more repetitions, or a narrower hypothesis set — and the
   revision is logged **before** the paid run.

The fitted scaling exponent was **−0.315**, not the textbook −0.5, so the n=368 and n=1000 rows
are extrapolations from a 200-sentence pool and are treated as estimates, not guarantees.

## 7. What is explicitly NOT confirmatory

Labeled exploratory wherever it appears; no p-values, no claims of support:

- Everything in `docs/reproduction_gap_analysis.md` (oracle ceiling, gap decomposition,
  missed-token audit, form-vs-concept, split-leakage) — post-hoc analysis of runs already made.
- The offline citation-form result on the four `ncslgr` runs. H2 above is its confirmation.
- ASLG-PC12 results of any kind. That corpus is rule-generated; high BLEU there is close to an
  invertible transform and is not evidence about ASL.
- The ISL extension. No scoreable reference exists; architectural transfer only.
- Any comparison against the paper's per-label NMM numbers on a label with <20 positives.

## 8. Stopping and reporting rules

- **Sample size is fixed in advance** (n=368; R per the conditional rule in §5). We do not inspect results and then extend the
  run — that inflates false positives.
- **Every condition that is run is reported**, including failures and conditions that turn out
  uninteresting. No silent dropping.
- **Cost cap** is set per run via `--max-cost-usd`; a budget-stopped partial run is excluded from
  the summary (already enforced by `scripts/evaluate.py`) and reported as not-run, never as a
  result on fewer sentences.
- **Every run writes a manifest** (git SHA, prompt hashes, model snapshot, seed, token counts,
  cost). A result without a manifest is not a result.

## 9. What would count as failure

Stated in advance so it cannot be redefined afterwards:

- **H1 fails** if our faithful configuration lands far outside the range a seed-sweep of the
  paper's described procedure produces. That is a real and publishable finding about
  reproducibility — it is not a reason to keep tuning until the number matches.
- **H2/H3/H4 fail** if the Holm-corrected result does not reject, or if the effect is below the
  SESOI. A failed intervention is reported as failed. The RAG and context-buffer conditions are
  *our own contributions*; that creates an incentive to keep adjusting them until they work, and
  this clause exists to remove it.
- **Any conclusion about the paper's own split leakage** requires the seed-distribution
  replication (`docs/decision_log.md`, open question). Until then we report our measurement on
  our data and the mechanism — never an inferred number for theirs.

## 10. Known deviations from the paper (register)

Carried into the final report as-is.

| Deviation | Status |
|---|---|
| Model is not `gpt-4o-2024-05-13` | **PERMANENT, confirmed 2026-08-04: the snapshot is unreachable.** Exact model match is impossible for anyone reproducing this paper now, not just for us. Our BLEU-4 is therefore never a like-for-like reproduction of 0.276 and must not be presented as one. State it as a property of the paper's reproducibility, not as a shortcoming of this study. |
| Their split seed was never published; ours is seed 7 | permanent, unfixable |
| RIT sub-corpus excluded at Step 1 | inferred from pair count (2,123 vs 2,119) and corroborated by Table 3's "4 signers"; the paper never states it |
| Step 2 drops whole pairs containing classifiers | inferred from the count (1,840 vs 1,843); the paper says only that classifiers were "excluded" |
| Dictionary at 9,816 word→gloss pairs vs their 3,915 | RESOLVED as to source (translation field harvested 2026-08-02, coverage 65.0%→85.3%) but ours is 2.5x larger and no principled restriction reproduces their count. A larger dictionary is a WEAKER constraint, so the vocabulary effect we measure is a LOWER bound on theirs. Bracketed: `merged_translations` as primary, corpus-restricted variant as a sensitivity arm. |
| NMM gold labels are ours, not theirs | permanent; comparable in protocol, not in membership |
