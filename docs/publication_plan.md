# Publication Status and Plan

**Purpose:** briefing document for the 2026-08-10 advisor meeting. Summarizes what has actually
been done across all active tracks (`main`, `feat/phase1-cleanup`, `raj`,
`feat/stratified-floored-eval`), what the evidence currently supports, and what remains before
this is submittable to a peer-reviewed venue in good standing.

**Existing draft:** `paper/main.tex` (July 2026) has a complete title, abstract, introduction,
related work, method, and experimental-design section, written before any of the work in this
document existed. Its Results section is entirely `\tbd{}` placeholders. That draft's framing —
RAG and the context buffer as the two headline contributions, evaluated on a 2×2 grid — is now
**partially superseded** by what the evidence actually shows (Section 3 below). The draft is a
strong skeleton for Introduction/Related Work/Method; Results, and parts of the narrative, need to
be rewritten around what was actually found, not what was originally proposed.

---

## 1. What has been done

### 1.1 Faithful corpus reconstruction

The ASLLRP corpus was rebuilt from the raw DAI export to match the paper's published intermediate
counts: 2,123 pairs at extraction (paper: 2,119), 1,840 after cleaning (paper: 1,843). Two
undocumented steps in the paper's own methodology were recovered by evidence rather than assumed:
the paper's corpus excludes the RIT sub-collections (matches the paper's stated 4 signers; our raw
extraction included 2 more), and Step 2 cleaning removes whole sentences containing classifiers,
not just classifier tokens (the only operation that reproduces the paper's 13.0% reduction rate).
An earlier belief that the project was blocked on obtaining 33 more DAI collections was traced to
an unsourced sentence and corrected — the 51 collections already held were always sufficient.

### 1.2 Measurement infrastructure — the part most defensible as a contribution in its own right

- **Split leakage, quantified.** ASLLRP elicits the same sentences from multiple signers. A random
  80/20 split (the paper's described procedure) puts 23.2% of test sentences within 0.9 cosine
  similarity of a pool sentence; a zero-ability 1-nearest-neighbor copy baseline scores 0.0742
  BLEU-4 under that split versus 0.0016 under a document-level holdout — copying alone nearly
  matches the best real model result under the leaky split.
- **The document split was itself found to be broken and fixed.** Every "clean" ASLLRP split built
  by `download_data.py` before 2026-08-06 was accidentally single-signer (`asllrp`: 220/220 RIT: a
  separate elicitation study; `asllrp_doc_faithful`: 248/248 Rachel), because the split logic
  filled the test set by walking documents in load order until reaching the target size. Replaced
  with a stratified whole-document holdout that draws from every signer proportionally and refuses
  to emit a single-signer test set (`asllrp_strat`: 643 test sentences across all four real
  signers, RIT excluded entirely as a labeled out-of-distribution track).
- **BLEU-4's floor is measured, not assumed.** A text-only oracle (correct output minus
  structurally unreachable notation) scores 0.435 on the ASLLRP test set — real headroom exists,
  correcting an earlier internal conclusion that BLEU-4 was saturated near 0.05. Sign-selection F1
  (lexical-core multiset overlap, ignoring order and citation-form decoration) was adopted as an
  additional primary metric because it is a per-sentence average (unlike BLEU-4, a corpus-level
  ratio of n-gram counts) and is far less sensitive to the ~20% of reference tokens that are
  structurally unreachable from English text.
- **A per-split, per-metric copy-baseline floor is now standard practice.** Every reported
  condition is checked against what a zero-ability nearest-neighbor system would score on the same
  slice, under both BLEU-4 and sign-F1. This matters: under BLEU-4 alone, most conditions on the
  clean split do not clear the floor; under sign-F1, most do. Reporting only one metric changes
  the conclusion.
- **Significance testing is metric-appropriate throughout.** Corpus BLEU-4 is not amenable to a
  sentence-level t-test (it is a ratio of aggregated n-gram counts, and per-sentence BLEU-4 on
  ~8-token glosses is heavily zero-inflated); paired bootstrap resampling (Koehn 2004) is used for
  it instead. A real paired t-test is used on per-sentence chrF and sign-selection F1, which are
  genuine per-sentence averages. Multiple comparisons are Holm-corrected where a confirmatory
  family exists; smallest-effect-of-interest and TOST equivalence testing are used so a null
  result can be stated as "equivalent within ±0.01," not left ambiguous.

### 1.3 Empirical findings, in order of how well-supported they currently are

**Strongly supported (multiple independent replications, different models and/or splits):**

- **Full-pool multi-prompting is the dominant lever measured in this project, and its effect is
  non-monotonic in shot count.** On the leak-free stratified split, the full 1,249-shot pool
  (gemma4, local) reaches sign-F1 0.6269 (floor 0.3612) and BLEU-4 0.1144 (floor 0.0368) — the
  best result in the project on any split, verified not a copying artifact (0 verbatim pool
  matches in test, 1.9% output-gloss overlap with the pool). A second model (gpt-oss-120b)
  replicates the qualitative pattern (0.5966 sign-F1 at full pool). Critically, the curve **dips
  before it climbs**: 8→200 shots on this split is flat-to-negative for sign-F1 (a real harm,
  p<0.0001, once shot count and prompt structure are separated as single variables), and only the
  jump to the full pool reverses it. A middle-region measurement (8 vs. 200) would have concluded
  "more examples don't help" and been wrong about the extreme.
- **The paper's actual mechanism (full static pool via multi-message prompting) was previously
  untestable and now isn't.** Both the phase-2 confirmatory run and the screening experiment
  report this configuration as blocked by Azure's 20,000 TPM deployment quota (a single call is
  ~30,000 tokens). It runs locally via Ollama with no such cap — the constraint was infrastructure,
  not the method.
- **The per-word vocabulary-hint mechanism, as implemented, is actively harmful — and is not the
  paper's actual mechanism.** The paper restricts the model's output vocabulary globally (a
  system-message boundary); this project's stand-in instead injects a per-word candidate menu,
  which invites literal word-by-word substitution over idiomatic signing. Measured harm: −0.0049
  BLEU-4 at 8 shots, −0.0232 at 200 shots (Llama-3.3-70B), growing with shot count. The paper's
  actual global-restriction mechanism has not yet been tested — Azure quota blocks it there too,
  and the same local-Ollama path that unblocked full-pool prompting has not yet been pointed at it.
- **A post-hoc citation-form correction produces a real BLEU-4/chrF gain, but the gain is almost
  invisible to sign-selection F1.** Measured three times independently (two models, two splits):
  +0.0132 to +0.0186 BLEU-4, p<0.02 in every clean (no-confounding-hint) comparison. But it changes
  12–14% of output tokens while changing only 1.2–3.9% of their lexical cores — it is a surface
  citation-form fix, not a translation-quality fix, and must be reported under that description,
  not as a general improvement. (Its own first implementation attempt was actively harmful due to a
  bug — see 1.4 — which is itself a useful cautionary result about validating post-hoc rewrite
  rules against real data before trusting them.)

**Supported, needs one more decomposition run or a second data source before it is confirmatory:**

- Retrieval (RAG)'s large apparent effect on the paper-protocol split (+0.0738 BLEU-4, p<0.0001)
  is mostly a split-leakage artifact: on the document split it is statistically equivalent to
  baseline (TOST p=0.030); only retrieval combined with the context buffer clears both the
  significance and the pre-registered effect-size threshold on the clean split (+0.0106,
  Holm p=0.0045), and that is the only condition in the original phase-2 design to do so.
- The context buffer alone shows no effect on either split in the phase-2 design (formally
  equivalent to baseline, TOST p<0.001 and p=0.002) — the project's originally intended primary
  novelty currently has no positive evidence behind it as a standalone technique.

**Fixed, not yet a result:**

- NMM `conditional` label over-triggering (0.615 precision / 1.000 recall on Llama-3.3-70B — every
  real conditional found, but ~4 in 10 flagged sentences were not conditional) was root-caused to
  the classifier prompt directly contradicting the human annotation rubric's own definition, and
  fixed (0.511→0.868 precision locally, recall held at 1.000, at a real but smaller cost to
  `negation` recall from all four labels sharing one combined classification call).
- Stratified NMM sampling infrastructure exists (mandatory random stratum alongside cue-based
  strata, so precision and recall are both estimable without the sampling procedure itself biasing
  the answer) and an LLM-as-independent-third-annotator pipeline exists with structural guards
  against self-grading (refuses if the annotator model matches the model under test; refuses to
  write to any path containing "gold"). **What is not yet confirmed: whether the two-human-plus-LLM
  annotation pass on the new stratified 400-sentence sample has actually been completed and a κ
  computed.** Confirm this at the meeting — it is the gate on any NMM claim for the stratified
  split.

### 1.4 Bugs found during this work, as evidence of process rigor (worth stating in a Methods/reproducibility section)

- A `signbank_core` normalization bug that silently collapsed every whole-word fingerspelled token
  onto one shared value, discovered because it made the citation-form correction actively harmful
  before being root-caused and fixed (with a regression test).
- An `evaluate.py` significance-testing bug that could pair a run against a baseline from a
  *different test split* sharing only a dataset label, silently producing a real-looking but
  meaningless p-value; fixed by keying comparison families on the actual split directory.
- A `build_index.py` gap that let a retrieval-disabled config's script invocation silently embed
  the wrong corpus's example pool into a shared, reused index file; fixed with a guard plus a test
  asserting every real retrieval config still passes it.

A paper that reports finding and fixing three distinct measurement bugs, each of which would have
produced a plausible but false result if left in place, is itself a contribution to how this class
of study should be done — worth a subsection, not just a footnote.

---

## 2. What the "story" of the paper actually is now

The July draft's framing (two pluggable contributions, RAG and context, evaluated on a 2×2 grid)
no longer matches the evidence. What the evidence currently supports is closer to:

1. **A measurement-methodology contribution**: LLM-based ASL gloss generation research on ASLLRP
   has systematic evaluation pitfalls — split leakage that inflates apparent retrieval gains by an
   order of magnitude, a primary metric (BLEU-4) that is both near-invisible to a large class of
   real improvement and prone to false floors from an unverified "saturation" assumption, and (in
   this project's own history) an accidentally single-signer "clean" split that nobody had
   verified. A stratified, signer-holdout, floor-anchored, dual-metric protocol is proposed and
   demonstrated as the fix.
2. **An empirical contribution**: under that corrected protocol, the dominant lever for
   English-to-ASL-gloss quality on real Deaf-signer-produced references is few-shot pool size, with
   a non-monotonic, previously unmeasured shape — a small increase can hurt, and the effect only
   appears at the paper's actual full-pool scale, which prior work (including this project's own
   earlier phase) could not test due to commercial-API rate limits, not due to the method itself.
3. **A secondary, well-scoped negative/positive pair**: the paper's real vocabulary-constraint
   mechanism (global, not per-word) remains untested; this project's own approximation of it is
   actively harmful, and a cheap post-hoc alternative (citation-form correction) produces a real
   but narrowly-scoped gain that a naive single-metric report would have overstated.

This is a stronger, more defensible paper than the original framing — but it requires rewriting
the Introduction's contribution claims and Related Work's positioning (leakage/evaluation-validity
literature belongs there now, not just SLG method literature), not only filling in the Results
section.

---

## 3. Venue

Worth raising directly with the advisor: for this kind of finding (a mix of empirical NLP result
and evaluation-methodology critique, with an accessibility/Deaf-community angle), the natural
venues in this field function like journals but are conference-cycle: **ACL/EMNLP/NAACL** (main
conference or a Findings track) for the NLP/evaluation-methodology framing, or **ASSETS/CHI** for
an accessibility-and-disability-computing framing that foregrounds the Deaf-community stakes.
**TACL** and **ACM TACCESS** are the closer analogs to a traditional journal if that submission
model is preferred. The split-leakage and metric-floor findings alone could also support a short,
focused workshop or Findings paper distinct from the full system paper, which may be the faster
path to a first publication. This is a decision for the meeting, not something to presume.

---

## 4. Gaps before this is submittable

**Human / Deaf-community evaluation — currently zero, and flagged as a known gap in the existing
draft's own Limitations section.** No user study, no Deaf-signer review of gloss conventions or
output quality. This is the single largest credibility gap for any accessibility-adjacent venue
and for the paper's own stated ethical commitments. Needs a plan and, realistically, more time than
is available before a near-term deadline — worth discussing explicitly whether this ships in v1 or
is scoped as declared future work with a strong limitations statement (the current draft already
models how to do the latter honestly).

**Confirm the NMM annotation is actually done** (Section 1.3, "fixed, not yet a result") before
any NMM number for the stratified split appears in the paper.

**One coherent headline configuration.** Results currently exist across several model/split
combinations (Llama-3.3-70B/Azure phase-2 confirmatory; gemma4/gpt-oss local screening and
stratified runs). The paper needs one pre-registered, confirmatory run on the final protocol
(stratified split, correct metrics, floors reported) that gets treated as *the* result, with
everything else clearly labeled as screening/diagnostic that led to it — mirroring the discipline
already used in `docs/screening_report.md` and the stratified-split decision log, just consolidated
into one place for the paper itself.

**A written, frozen pre-registration for whatever that final run is**, before it runs. The
project's prior pre-registration was deliberately withdrawn (2026-08-05, `main`) because it was
built on the leaky split and the wrong primary metric; a replacement has not yet been written for
the corrected protocol. A journal/conference reviewer will ask whether the confirmatory numbers
were selected post hoc from the extensive screening already done — a frozen pre-registration is the
direct answer to that question, and this project already has the discipline and tooling
(Holm correction, SESOI, TOST) to do it properly.

**The ISL section is still a plan, not a result.** The draft explicitly and correctly declines to
score unvalidated ISL output. Decide whether it stays as an honestly-scoped architectural-transfer
exploration (as currently drafted) or is cut for this submission and released separately later.

**Related work needs updating for the new framing.** Split-leakage-in-MT-evaluation and
LLM-evaluation-pitfalls literature is not yet represented; the current related-work section is
scoped to sign-language-generation method papers only.

**Results section: entirely unwritten.** Every table in `paper/main.tex` §Results is a `\tbd{}`
placeholder. This is the largest remaining writing task, and it cannot start until the
"one coherent headline configuration" question above is resolved — writing results tables against
a moving target wastes the writing effort twice.

**Reproducibility/licensing check before any camera-ready release.** ASLLRP is research/education
use only with no redistribution; confirm the release package (code, prompts, provenance manifests)
never includes ASLLRP sentence content itself, only derived scores and configuration.

---

## 5. Suggested near-term task list

1. Confirm NMM annotation status on the stratified sample (blocking any NMM claim).
2. Decide the venue framing (Section 3) — determines page budget, related-work depth, and whether
   a shorter methodology-focused paper is split off from the full system paper.
3. Write and freeze a pre-registration for one final confirmatory run on the stratified split,
   including which conditions, which model(s), the primary metric(s) and their floors, and the
   statistical family being corrected for.
4. Run that confirmatory run; write the Results section against it.
5. Rewrite the Introduction/Related Work/Method framing to match Section 2 above rather than the
   original 2×2-grid framing.
6. Decide the ISL section's fate for this submission (keep as scoped exploration vs. cut).
7. Decide the human-evaluation question explicitly — plan it in, or write the limitation formally.
8. Add a short subsection on the three measurement bugs found and fixed (Section 1.4) — a genuine,
   easy-to-defend contribution that costs little to write up since it is already documented in
   `docs/decision_log.md`.

---

## 6. Source material

Every claim above traces to one of: `docs/run_report_phase2.md` (confirmatory run,
Llama-3.3-70B/Azure), `docs/screening_report.md` (shot-count/dictionary screening,
Llama-3.3-70B/Azure), `docs/raj_branch_report.md` (citation-form snap, local multi-prompting, NMM
fix, gemma4 local), and the `feat/stratified-floored-eval` branch's entries in
`docs/decision_log.md` (stratified split, floor-anchored dual-metric evaluation, the shot-count
reversal, NMM sampling infrastructure). Full numbers, confidence intervals, and reproduction
commands live in those documents rather than being restated here.
