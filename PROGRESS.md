# Progress

A living status log. Update it whenever something meaningful changes. `ROADMAP.md` says what we plan
to do; this file says what we have actually done and what's next right now.

---

## In plain words

This page is the project's "you are here" marker. At a glance it tells anyone — a teammate returning
after a week, or the faculty supervisor checking in — what state the project is in, what's being
worked on, what's next, and what's stuck waiting on something. If you only read one file to catch up,
read this one, then `ROADMAP.md`.

---

## Current status

**Phase:** Gap-closure sprint continues, two parallel tracks landed together this cycle.
Phase A0 complete; NMM evaluation track built and expanded to n=369 gold-labeled sentences;
measurement stack fixed (G2); discourse probe set drafted (G1); Step-2 cleaning, anonymization,
and multi-prompting mechanisms built (G7/G8/G4); **real Sign Bank dictionary acquired and wired**
(G5, closed 2026-07-29 — closes the "awaiting Sign Bank" item, replaces the pool-only
approximation for OOV flagging on ASLLRP/NCSLGR conditions). Fixed two implementation bugs found
mid-cycle (anonymizer false positives, a reasoning-model request-shape bug that was silently
truncating gpt-oss output) and one silent-data-loss bug in `evaluate.py`. First real four-condition
NCSLGR result at n=50 is in (RAG alone hurts; anonymization erases most of that harm but isn't yet
significant; full-pool multi-prompting ties the simple 8-shot baseline despite 25x the tokens).
Ran the ASLG-PC12 four-condition sweep at full n=369 and a faithful-reproduction pass on ASLLRP
across two models (Llama-3.3-70B, gpt-oss-120b) with Azure infrastructure now in place.
Awaiting: probe/cleaning team review, second reviewer sign-off on the context-buffer NCSLGR set,
remaining DAI collections, gpt-4o budget.

**2026-07-31 correction:** the "BLEU-4 is saturated at ~0.05, stop chasing 0.276" conclusion
above (07-25/07-30) was partly wrong — see `docs/reproduction_gap_analysis.md`. The real
text-only ceiling is 0.435, not ~0.05; most of our loss is ASLLRP citation-*form* mismatch on
concepts we already get right (fixable via a hard vocabulary constraint, not yet tried); and a
random-split copy-only baseline (no LLM) nearly matches our best real run, raising a specific,
partially-quantified question about comparability to the paper's own (unpublished) split. Full
epistemic accounting — what's measured vs. inferred vs. still open — is in that document; read
it before citing any "reproduction gap" claim in the final report.

**2026-08-05 — Phase 0 and Phase 1 withdrawn from `main`.** The pre-registered experimental
design (preregistration, project plan, R=5 variance pilot, power analysis, paper-protocol
split) has been reverted off `main` wholesale, along with the Phase 1 work built on it. The
design rested on three premises that do not hold: the sentence-level 80/20 split leaks
(ASLLRP has duplicate sentences and multiple signers per utterance — see the copy-baseline
measurement above), BLEU-4's 4-gram term is worth roughly 1% of the score on ~8-token
glosses so it cannot rank conditions, and the paper's 0.276 reports no variance, no
repetition count, and no split seed, so it is not a reproducible target. **A replacement
design has not been written yet — nothing on `main` should cite a pre-registration until it
is.** Rationale, recovery SHAs, and what is worth salvaging: `docs/decision_log.md`
(2026-08-05 row). The diagnostic work that produced these conclusions
(`docs/reproduction_gap_analysis.md`, `scripts/diagnostics/`) stays and is unaffected.

**2026-08-21 — the discourse probe set was measuring nothing, and now measures something.**
The four `probes_*` configs ran on ASLG-PC12 pseudo-gloss (`baseline_gloss.md`), a notation with
no `IX` indexing and a standing instruction to keep English word order. Every probe rewards
recovering material that is *not in the target sentence*, so a model that won a probe would have
been disobeying its prompt. Measured before any human coding: 0 of 72 pronoun glosses used any
index mechanism, and 1 of 216 glosses carried any context-only content word. Two coders would
have spent an hour each producing a near-constant sheet. Superseded by
`configs/probes_asllrp_*.yaml` on the paper's own notation — index usage 0 → 30/54, and discourse
recovery now actually occurs (`ellip-001`: `... ALSO DO` → `... ALSO FINISH`, recovered from the
previous sentence) while other probes still fail, so the instrument varies in both directions.
Counts as measurement bug #6. Also landed: `docs/probe_coding_rubric.md` (which `paper/main.tex`
claimed twice but did not exist), blind per-coder sheets, an LLM third-annotator with a tested
self-grading refusal, and κ/per-category scoring. **The probe pass is now blocked only on two
people coding 216 items each — no compute, no budget.**

**Last updated:** 2026-08-21.

- Code scaffolding is complete and modular: all `src/aslgloss/` modules, four scripts, four condition
  configs, and four prompt templates are in place.
- **Data pipeline is built** (local, gitignored): ASLG-PC12 downloaded → `example_pool.jsonl` (20,000
  pairs) + `test.jsonl` (1,000, **deduplicated, leakage-guarded** split) + `example_pool.faiss`.
- **First LLM runs done:** all four conditions ran on local `gemma3:4b` (N=20). Results in
  `results/summary.csv` and `docs/results_report.md`. **Labeled PRELIMINARY** — small local model, N=20,
  synthetic corpus; not the graded Week-6 evaluation.
- **Integrity audit (2026-07-12):** verified the four runs empirically — identical 20 test items/seed
  across conditions, on-disk split confirmed leakage-clean (0 pool neighbors ≥0.90 cosine to any test
  item), BLEU-4 ordering stable to dropping best/worst-2 sentences, 0/20 zero-4-gram outputs. See the
  changelog entry.
- **Landscape review complete** → `docs/landscape_generative_slg.md`; strategy folded into `ROADMAP.md`
  and `docs/decision_log.md`.
- Documentation baseline in place: `CLAUDE.md`, `ROADMAP.md`, `PROGRESS.md`, `docs/architecture.md`,
  `docs/gloss_conventions.md`, `docs/landscape_generative_slg.md`.

---

## Task board

### ✅ Done
- Repo structure, package `aslgloss`, four experiment configs, four prompts, three unit tests.
- Provenance & ethics docs: `README.md`, `ATTRIBUTION.md`, `docs/{decision_log,error_taxonomy,isl_extension,related_work}.md`.
- **Documentation & privacy pass (2026-07-12):** added `CLAUDE.md`, `ROADMAP.md`, `PROGRESS.md`,
  `docs/architecture.md`, `docs/gloss_conventions.md`; added function-level docstrings across
  `src/aslgloss/**`; scrubbed PII to role placeholders (real names → gitignored `docs/AUTHORS.local.md`);
  removed the accidental nested `asl-gloss-stage1/` duplicate.

### ▶ Next (toward a graded result — human steps first, they gate everything)
- **Team-review the discourse probe set v0** (54 passages, `probes/`) → v1; then run
  `probes_baseline` vs `probes_context` and blind-code the sheet. The context contribution's
  honest evaluation now exists but is DRAFT until reviewed.
- **Fill the NMM annotation sheets** (`data/annotations/nmm_sheet_a{1,2}.csv`, 100 sentences,
  generated 2026-07-19) → κ → adjudicate → gold. Cheapest reproduction claim (target 0.91/0.97).
- **Baseline fairness:** mechanism now exists (`shots_as_messages` multi-prompting +
  `ncslgr_baseline_multiprompt.yaml`) — run BOTH comparators (8-shot and full-pool) and log it.
- Run **M1**: a full baseline on a stronger model (gpt-4o and/or ASLLRP) — the preliminary local
  numbers are not comparable to the paper's. Verify the `gpt-4o-2024-05-13` snapshot still exists.

### ✅ Recently done (M0 prerequisites)
- **Gloss conventions aligned to ASLG-PC12** (`X-I`/`DESC-`/kept punctuation) → `prompts/*`, `docs/gloss_conventions.md`.
- **Documented, deduplicated, leakage-guarded split** replaces the naive tail slice in `download_data.py`.
- **Exact-token BLEU** (`tokenize="none"`) so `X-I`/`DESC-…`/`fs-…`/punctuation match whole.

### ✅ Recently done (2026-07-16 — faithful-reproduction prep, no ASLLRP needed)
- **Phase A0 complete:** the paper's arXiv TeX source is downloaded and mined (gitignored
  `data/paper_src/`). Exact prompts recovered (both tasks + ablation variants + grammar-rules text);
  preprocessing Steps 1–4 and the gloss-conventions table extracted; targets verified against the
  primary source (BLEU-4 0.276; NMM macro P 0.91 / R 0.97, per-label breakdown known). Tracked
  summary: `docs/primary_source_findings.md`.
- **Major finding:** the paper's own appendix already implements RAG (anonymized embeddings,
  top-N cosine; N=50 beat all ~1,474 examples) → contribution 1 reframed as reproduction +
  extension across `ROADMAP.md`, `docs/landscape_generative_slg.md`, `docs/decision_log.md`.
- **NMM P/R track built** (was: "not measured"): `evaluate.py` now scores NMM precision/recall/F1
  (macro in `summary.csv`, per-label in `results/nmm_summary.csv`) against human gold labels when
  `data/processed/nmm_gold.jsonl` exists, and says plainly when it doesn't. Annotation kit:
  `docs/nmm_annotation_rubric.md` (paper-informed edge cases: sentiment ≠ negation) +
  `scripts/nmm_annotation.py` (blank sheets → Cohen's κ → adjudication → gold merge) +
  `src/aslgloss/evaluation/agreement.py` with tests (11 pass). **Next human step: two people fill
  the sheets in `data/annotations/`.**

### ✅ Recently done (2026-07-16 — real-ASL testbed while ASLLRP is pending)
- **NCSLGR wired as a real-ASL testbed** (Boston University / Neidle; the ASLLRP family). ~1,875
  **real, Deaf-produced** ASL gloss pairs, publicly mirrored (DePaul ELAN export, no video), loaded
  by `load_ncslgr()` (stdlib + `defusedxml`, cached to gitignored `data/raw/ncslgr/`). Gloss is true
  ASLLRP notation (`fs-`, `IX-`, `POSS-`, `#loan`, `DCL:`/`BCL:`, `5"…"`) — the honest gap ASLG-PC12
  (synthetic) leaves. `scripts/download_data.py --dataset ncslgr` builds a **document-level** split
  (~1,432 pool / ~249 test) into `data/processed/ncslgr/` without clobbering the ASLG-PC12 split.
  Real-ASL prompt `prompts/asllrp_gloss.md` (PROVISIONAL) + `configs/ncslgr_rag.yaml`; parser test
  `tests/test_ncslgr.py`. Full picture: `docs/datasets.md`. **13 tests pass.**
  - **Honesty:** NCSLGR is *not* independent of the gated data (same project family), licence terms
    are unstated (treated like ASLLRP — local, gitignored, never committed), and it must **not** be
    scored with the ASLG-PC12 prompt (notation mismatch → near-zero BLEU on notation alone). Any BLEU
    is preliminary. Its signing-based NMM tiers are a comparison only, not text-NMM gold.
  - **PHOENIX-2014T** (real DGS gloss) evaluated and **deferred** — German makes our English→ASL
    prompt and NMM labels inapplicable; documented as an option in `docs/datasets.md`.
- **Fixed a real `.gitignore` bug:** the bare `data/` rule also matched `src/aslgloss/data/`, so the
  entire data-loader module was **never tracked** (a fresh clone would fail to import). Anchored to
  `/data/` — corpus stays ignored, module is restored to git. **Needs committing** (see below).

### ⏳ In progress
- **NMM gold-label annotation** — sheets generated; needs two annotators + κ + adjudication
  (see `docs/nmm_annotation_rubric.md`).
- **Uncommitted:** this session's work (NCSLGR loader/split/prompt/config/docs + the `.gitignore`
  fix that finally makes `src/aslgloss/data/` trackable) is in the working tree, not yet committed.

### ✅ Recently done (2026-07-16 — ASLLRP access granted, Phase A started)
- **DAI access approved; `load_asllrp()` implemented.** First 4 collection zips downloaded to
  gitignored `data/dai/`. The loader parses DAI 2 `xml_extract_*.xml` (`<UTTERANCE>` → English
  `<TRANSLATION>` + ordered `<SIGN><LABEL>` gloss; optional signing-NMM from sentence-type
  `<NON_MANUAL>` tiers) → **156 real English↔gloss pairs** with real conventions (`fs-`, `IX-3p:i`,
  `DCL:B"…"`, `(2h)`). `tests/test_asllrp.py`; `download_data.py --dataset asllrp` builds a split into
  `data/processed/asllrp/`. **15 tests pass.**

### ✅ Recently done (2026-07-17 — four-condition ASLLRP pilot, full 220-sentence test set)
- **Four-condition ASLLRP evaluation on the full 220-sentence test set** (51 collections → 2,286 pairs;
  local **gemma4**, `--no-nmm`). BLEU-4 vs. **real** Deaf-signer glosses: baseline **0.043**, rag
  **0.042**, context **0.041**, context+rag **0.042** — **all four indistinguishable at BLEU-4's noise
  floor; neither contribution moved the score.** Full write-up: `docs/results_report_asllrp.md`.
  - **The earlier n=50 "RAG dominates" signal was a small-sample artifact** (question-heavy first-50
    slice); it disappears on the full test set. Corrected here.
  - n-gram precision falls 37 → 11 → 3 → 1 (1→4-gram) with brevity penalty ≈0.73 — objectively "right
    vocabulary, wrong exact sequence": references carry un-generatable spatial/prosodic notation
    (`IX-3p:i`, `SELF-3p:j`, `ns-`, `(2h)`, `5"pause"`) that no text-only model can produce. Low BLEU
    here does NOT prove poor ASL (no Deaf-signer eval done) — and we make no quality claim either way.
  - Heuristic error tagger (not human-coded): context buffer **cuts pronoun-referent errors 56→41** but
    adds **context-leak (57/220)**; RAG *raises* pronoun errors (56→75). Hypothesis for Week-9 human pass.
  - **Verdict:** reproduction ❌ (0.04 vs paper 0.276; incomplete pipeline); infrastructure ✅ (runs
    end-to-end on real data w/ manifests); contributions ⚠️ not supported on BLEU.

### 🚧 Blocked / waiting
- **Full ASLLRP corpus** — 51 of 84 SignStream files downloaded (~2,286 of ~2,119+ pairs). Export the
  rest from the DAI the same way. ASLLRP data must never be committed.
- **ISL feasibility (Week 7)** — needs ISL-fluent reviewer(s) for spot-checks; no gloss references
  exist, so this stays exploratory regardless.

### ✅ Recently done (2026-07-30 — real Sign Bank wired in, gap G5 closed)
- **`src/aslgloss/data/signbank.py`** loads the real ASLLRP Sign Bank (`data/signbank/` ASLLVD+RIT
  CSVs, obtained via DAI): 3,756 distinct gloss labels — close to the paper's 3,915. Replaces the
  long-standing pool-only approximation as the authoritative vocab source.
- **`scripts/build_gloss_dictionary.py --source {corpus,signbank,merged}` + `--emit-placebo`**:
  `merged` (Sign Bank wins ties, pool fills gaps) reaches 69%/86% word/lexical-token coverage on
  ASLLRP — independently reproduces a pre-existing bundled dictionary's coverage (69.2%/85.5%)
  almost exactly, without reusing its (untracked, unauditable) code. The placebo control
  (deranged word→gloss mapping, to isolate whether a future BLEU gain is lexical or just
  prompt-length) is likewise reproduced from tested code.
- **Wired into the pipeline**: `constrain_vocab` + new `vocab_dictionary_path` config field →
  `run_experiment.py` reads the real vocab for OOV flagging. All 7 asllrp_*/ncslgr_* configs
  updated. (Flagging-only — doesn't change generation, so no already-reported BLEU is invalidated.)
- **Found + fixed a real Ollama footgun**: its OpenAI-compat endpoint silently drops `num_ctx`,
  defaulting to ~2048 tokens regardless of model capability — a 1,432-shot multi-prompting run
  was silently truncated with no error. Fix is server-side: `OLLAMA_CONTEXT_LENGTH=32768 ollama
  serve`. Verified via a canary-recall test; see `docs/decision_log.md`.
- **Found + fixed a near-miss data-loss bug** in `scripts/evaluate.py`: since raw `results/*/` run
  dirs are gitignored/ephemeral, a naive re-scan-and-overwrite would have silently replaced the
  real 220-sample ASLLRP results with a 5-sample smoke test. Now merges with the existing
  `--out` file by default (`--no-merge` to opt out); tests in `tests/test_evaluate_merge.py`.
- **First real four-condition NCSLGR run at n=50** (`gemma3:4b`, real Sign Bank vocab,
  `OLLAMA_CONTEXT_LENGTH=32768`): RAG alone is **significantly worse** than the plain 8-shot
  baseline (Δ −0.0198 BLEU-4, CI [−0.033,−0.008], p=0.00); RAG+anonymization is statistically
  tied with baseline (p=0.71); the full-pool multi-prompting baseline also ties the 8-shot
  baseline (p=0.40) despite a ~25× larger prompt. Direct RAG-vs-RAG+anon: anonymization recovers
  +0.0168 BLEU-4, borderline (p=0.062, CI barely includes zero) — suggestive, not confirmed at
  this n. 67 tests pass; lint clean.

---

## Open questions (mirror of `docs/decision_log.md`)

| # | Question | Why it matters |
|---|---|---|
| 1 | Baseline fairness: 8-shot vs. ~1,474-shot multi-prompting | Single biggest threat to our claims — decide and defend. |
| 2 | Proper documented test split | Current tail slice is a placeholder; no number should rest on it. |
| 3 | Hand-curated discourse probe set (~50–100 passages) | Auto-chunked paragraphs aren't real discourse; Contribution 2 can't be honestly evaluated without this. |
| 4 | Finalize gloss conventions vs. ASLG-PC12 tokenization | Otherwise BLEU is meaningless. |
| 5 | ~~Email paper authors re: sharing Module 1 prompts?~~ | **Mostly moot (2026-07-16):** prompts recovered from the paper's own TeX (Phase A0). |
| 6 | Commit transcribed paper prompts to `prompts/`, or keep verbatim text gitignored? | Repo convention says no paper text in tracked files; the reproduction needs the prompt wording. Team call. |
| — | Fix "Kim et al." → "Guo, Li & Cohn" citation | Bibliography correctness before final report. |

---

## Changelog

Newest first. One entry per meaningful change; keep it short.

- **2026-07-31** — **Reproduction-gap analysis: corrects the "BLEU-4 saturated at ~0.05" conclusion.**
  New `docs/reproduction_gap_analysis.md` + 5 reproducible scripts in `scripts/diagnostics/`
  (no LLM calls; run against data/results already in the repo). Findings, each labeled by
  epistemic status (measured / inferred / open — see the doc's §4 before citing any of these):
  **(measured)** the text-only oracle ceiling is 0.435, not ~0.05 — "20% of tokens unreachable"
  never implied "achievable BLEU is near-zero," and nobody had actually run the oracle
  calculation to check. **(measured)** ordering costs us ≤0.024 BLEU-4 (deprioritizes ROADMAP
  M3.5); 62–66% of missed reference tokens are ordinary lexical signs, not notation; recall
  nearly doubles (25.9%→46.0%) once ASLLRP citation-form decoration is stripped from both sides
  — we say `WHY`/`BORN`, the reference wants `(25)WHY`/`(S)BORN`. **(measured, on our data)** a
  random 80/20 split of our own ASLLRP subset produces 23.2% near-duplicate test/pool overlap
  (spot-checked by hand, not just by cosine — confirmed genuine content overlap, largely across
  *different* signers, consistent with elicitation-template reuse) vs. 0% under our document
  split; a zero-ability copy baseline scores 0.0742 there vs. 0.0016 on ours — nearly matching
  our best real LLM run. **(explicitly NOT claimed)** that this 23.2% number describes the
  paper's own unpublished split — that requires the full 84-collection corpus + faithful
  cleaning + a seed-distribution replication, logged as an open follow-up, not asserted here.
  Corroborated in kind by Wong et al. 2026 (*Frontiers in AI*, PHOENIX14T "training-likeness":
  same-model BLEU 4.6 vs. 56.0 across similarity quartiles). Forward-pointer added to
  `docs/results_report_asllrp.md`; correcting entries added to `docs/decision_log.md`.
- **2026-07-30** — **Sign Bank wired in (gap G5 closed) + first real four-condition NCSLGR result
  at n=50.** New `src/aslgloss/data/signbank.py` loader + `build_gloss_dictionary.py --source
  {signbank,merged}` (69%/86% word/lexical-token coverage, matches a pre-existing but unauditable
  bundled dictionary almost exactly) + `--emit-placebo`; wired into all 7 real-ASL configs via
  `vocab_dictionary_path`. Found and fixed two real bugs along the way: (1) Ollama's OpenAI-compat
  endpoint silently drops `num_ctx`, truncating large multi-prompting prompts to ~2048 tokens with
  no error — fixed via `OLLAMA_CONTEXT_LENGTH` at server startup, not a request field; (2)
  `evaluate.py` would have silently destroyed the historical 220-sample ASLLRP results (raw dirs
  are gitignored/gone) on a routine re-run — now merges with the existing summary by default. Real
  result: RAG alone is significantly worse than an 8-shot baseline (p=0.00); anonymization mostly
  erases that harm but isn't yet significant (p=0.71 vs baseline, p=0.062 vs plain RAG); the
  paper-faithful full-pool multi-prompting baseline ties the simple 8-shot baseline (p=0.40)
  despite 25× the tokens). 67 tests pass; lint clean. Full writeup: `docs/decision_log.md`
  2026-07-30 rows.
- **2026-07-30** — **Azure faithful-reproduction sweep + gpt-oss reasoning-model fix + NMM gold set
  to n=369.** Fixed two real implementation gaps found on re-audit: the recovered paper prompt was
  missing its output-vocabulary-constraint instruction, and the name-anonymizer was flagging
  comma-followed pronouns/determiners as names. Fixed a `normalize_real_asl` bug where stacked
  naming markers (`ns-fs-`/`ns-#`) were only having their outermost marker stripped. Added
  `azure_foundry`, a provider for Azure AI Foundry's non-OpenAI-format serverless deployments, and
  recognized `gpt-oss` as a reasoning model — it was silently truncating on the classic
  `max_tokens=512` request shape and returning empty completions on 21.5% of sentences. Ran the
  ASLG-PC12 four-condition sweep at full n=369 and a faithful-reproduction pass on ASLLRP across
  Llama-3.3-70B and gpt-oss-120b. Result: the Llama triplet (no-anon / buggy-anon / fixed-anon)
  is mutually statistically indistinguishable — further prompt/retrieval tuning on this recipe is
  unlikely to close the gap to the paper's reported BLEU-4. Full writeup: `docs/decision_log.md`
  2026-07-30 rows.
- **2026-07-19** — **Audit & simplification pass** (branch `feat/audit-simplify`). Closed real gaps:
  (1) the corpus-derived gloss dictionary is now *usable* — new `gloss_dictionary:` config key injects
  per-sentence word→gloss prompt hints (the paper's "limited vocab" condition; OFF by default,
  honoring the 2026-07-17 HOLD; ready config: `configs/asllrp_dict.yaml`); (2) manifests record
  `nmm_skipped`, and `evaluate.py` refuses to score empty NMM predictions against gold; (3)
  `exact_match` column added to the summary (ROUGE promise dropped + dep removed). Simplified:
  removed dead `summarize_run()` and the unused `split:` config key; merged the duplicated
  NCSLGR/ASLLRP document-split code; pruned unused deps (`pydantic`, `nltk`, `rouge-score`) and added
  the actually-used `defusedxml`. Hardening: NMM classifier warns on malformed JSON. New
  `tests/test_gloss_generator.py` (stubbed LLM; prompt assembly, glossary injection, OOV flagging).
  **20 tests pass; ruff clean** (fixed all pre-existing lint). Makefile: `asllrp-*` targets added.
  *(Merge note 2026-07-25: the "ROUGE dropped" item here is superseded — the gap-closure sprint
  below implemented whole-token ROUGE-L in `metrics.py` with no added dependency.)*
- **2026-07-19** — **Gap-closure sprint** (branch `feat/gap-closures`; six architecture-map gaps
  worked; 49 tests pass, `ruff` fully clean for the first time). **G2 measurement stack:**
  reachable-token secondary score (`normalize_real_asl`) + chrF + exact-match + ROUGE-L +
  per-n-gram/BP columns + **paired-bootstrap CI & p-value vs. baseline** in `evaluate.py`;
  dead `summarize_run` removed. **G1 discourse probes:** 54-passage DRAFT v0 in tracked `probes/`
  (5 categories, coder questions + answers), loader/validation, `build_probe_split.py` (runnable
  split + blind-coding sheet), `probes_baseline`/`probes_context` configs — **needs team review
  before any graded use.** **G7:** paper Step-2 cleaning module (`data/asllrp_clean.py`,
  `--faithful-clean`). **G8:** `retrieval.anonymize` (names→pronouns heuristic) + paired
  anon/plain indexes + `ncslgr_rag_anon` config. **G4:** multi-prompting
  (`shots_as_messages` → repeated assistant messages; `complete_messages`; `resolve_prompt`
  fallback for gitignored faithful prompts; `ncslgr_baseline_multiprompt.yaml`). **G12:**
  NMM/gloss output-parsing warnings, ROUGE/EM wired, lint debt cleared. Also: second dev
  machine (macOS) fully bootstrapped (venv, ASLG-PC12 + NCSLGR splits, FAISS indexes,
  Ollama + gemma3:4b); `ncslgr_rag`(+anon) smoke-run n=5 end-to-end through the new
  evaluator (numbers meaningless, not tracked); blank NMM sheets (100 sentences × 2
  annotators) generated. Decisions + review flags: `docs/decision_log.md` 2026-07-19 rows.
- **2026-07-17** — **Four-condition ASLLRP pilot, FULL 220-sentence test set** (51 collections, local
  gemma4). BLEU-4: baseline 0.043 / rag 0.042 / context 0.041 / context+rag 0.042 — **all tied; neither
  contribution moved BLEU.** Overturns the earlier n=50 "RAG dominates" (small-sample artifact). Verdict:
  reproduction ❌, infrastructure ✅, contributions ⚠️ unsupported on BLEU. Report:
  `docs/results_report_asllrp.md`.
- ~~**2026-07-17** — First four-condition ASLLRP pilot (n=50): apparent "RAG dominates" — **superseded**
  by the full 220-sentence run above (artifact of a question-heavy 50-sentence slice).~~
- **2026-07-16** — **Phase A0 + NMM evaluation track** (ASLLRP-independent M1 work, per
  `docs/faithful_reproduction_plan.md` §8). Downloaded and mined the paper's arXiv TeX source
  (gitignored `data/paper_src/`): exact prompts for both Module-1 tasks recovered (incl. the
  multi-prompting structure — batches go in as repeated ASSISTANT messages), preprocessing
  Steps 1–4, grammar-rules text, gloss-conventions table, and all target numbers verified
  (BLEU-4 0.276 = data-prep + 1,474 examples + limited vocab + **no** grammar rules; NMM macro
  0.91/0.97; figure alt-text "0.05" conditional recall shown to be a typo for ≈0.95).
  **Discovered the paper's appendix already implements RAG** (anonymized embeddings, top-N;
  N=50 ≈ 0.279 beats all-1,474) → reframed contribution 1 as reproduction + extension in
  `ROADMAP.md` / landscape / decision log; context buffer stays the primary novelty. Wrote
  `docs/primary_source_findings.md`. Built the NMM gold-label pipeline: annotation rubric
  (`docs/nmm_annotation_rubric.md`), sheet/κ/adjudication/merge tooling
  (`scripts/nmm_annotation.py`, `src/aslgloss/evaluation/agreement.py`), and wired
  `nmm_scores` into `scripts/evaluate.py` (macro columns + `results/nmm_summary.csv`;
  clean skip when no gold exists). 4 new tests; 11 total pass. End-to-end smoke-tested the
  full sheets→κ→merge→evaluate loop on scratch data (never written to the real gold path).
- **2026-07-12** — **Integrity audit of the four-condition numbers** (no re-run; verification only).
  Confirmed from the manifests + on-disk data: all four runs used the **same 20 test items in the same
  order**, same seed (7), same model, same git SHA. Empirically re-measured leakage on the split the
  runs actually used — **0/1000** test items (and **0/20** scored) have a pool neighbor ≥0.90 cosine;
  max among the scored 20 is 0.874 — so the RAG gains are **not** inflated by near-duplicate leakage,
  even though the dedup *code* was committed after the run SHA (built from the working tree first).
  BLEU-4 ordering (`baseline < context_only < rag_only < context_plus_rag`) is **stable** to dropping
  the best-2 and worst-2 sentences per condition, and **0/20** outputs have zero 4-gram overlap, so the
  scores rest on real signal, not a couple of lucky matches. Corrected stale status headers in
  `PROGRESS.md`/`ROADMAP.md` that still said "nothing has been run."
- **2026-07-12** — Trustworthiness fixes + first four-condition comparison. Added a de-duplicated,
  leakage-guarded split (`download_data.py`), exact-token BLEU (`metrics.py`, `tokenize="none"`), and
  local-run overrides (`run_experiment.py`). Ran conditions on local `gemma3:4b`, N=20, deduped split:
  **baseline 0.249 < context_only 0.274 < rag_only 0.485 < context_plus_rag 0.529** (all N=20).
  Wrote `docs/results_report.md` (layman-first, every metric explained, heavy caveats). Key reads:
  retrieval helps most (~+95%; but baseline is a weak comparator + corpus is templated); context adds a
  small ~+10% additive gain (needs the real discourse probe set to show true value); full system best;
  OOV high across board; `context_plus_rag` raised 2 `context_leak` flags to watch as N grows.
- **2026-07-12** — Gloss-convention alignment + first live pipeline run. Rewrote `baseline_gloss.md` /
  `context_gloss.md` (v0.2) and `docs/gloss_conventions.md` to ASLG-PC12's verified style (English
  order, lemmatize, `X-`/`DESC-` prefixes, kept punctuation) — documented that this is synthetic
  pseudo-gloss, not real ASL. Ran one held-out example end-to-end via local Ollama (`gemma3:4b`,
  `rag_only`): exact match to reference. Confirmed two things live: alignment works, and **retrieval
  leakage is real** (near-duplicate pool items) → dedup split is a Phase-1 must. NMM flagged a
  debatable `negation:True` on "voted against" — review negation definition in Phase 1.
- **2026-07-12** — Data bring-up + landscape review. Installed deps, built the ASLG-PC12 example pool
  (20k) + test set (1k) + FAISS index locally (no LLM calls). Completed the generative-SLG landscape
  review (`docs/landscape_generative_slg.md`) and set the improvement plan: prerequisites → RAG →
  context buffer → optional reordering. Repositioned RAG (prior analogues exist) vs. the context buffer
  (genuine novelty); adopted metric-hygiene + dedup-split policy; refined the ISL claim. Confirmed the
  ASLG-PC12 gloss-convention mismatch on real data. Updated `ROADMAP.md` and `docs/decision_log.md`.
- **2026-07-12** — Documentation & privacy pass. Added `CLAUDE.md`, `ROADMAP.md`, `PROGRESS.md`,
  `docs/architecture.md`, `docs/gloss_conventions.md`. Added function-level docstrings throughout
  `src/aslgloss/`. Replaced contributor PII with role placeholders (real details moved to gitignored
  `docs/AUTHORS.local.md`); `LICENSE` copyright → "The asl-gloss-stage1 Authors"; renamed a test
  fixture token; gitignored `docs/AUTHORS.local.md` and `*.pdf`. Removed the duplicate nested
  `asl-gloss-stage1/` directory.
- **2026-07-11** — Initial repository scaffolding: `src/aslgloss/` modules, scripts, configs, prompts,
  tests, and provenance/ethics documentation.
