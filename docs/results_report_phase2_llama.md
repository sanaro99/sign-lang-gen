# Results Report — Phase 2, H1 (faithful) condition, `llama-3-3-70b-instruct`

**Date:** 2026-08-04
**Model:** `llama-3-3-70b-instruct` via Azure AI Foundry (`azure_foundry` provider)
**Data:** `data/processed/asllrp_paper/` — the paper-protocol split (random 80/20, seed 7, no
leakage guard, faithful corpus reconstruction), 1,472 pool / 368 test
**Config:** `configs/asllrp_paper_faithful_llama.yaml` (k=50 retrieval, paper's minimal prompt,
`merged_translations` dictionary ON)
**Branch:** `feat/phase2-llama-r5` (not merged to `main` as of this report)

> **One-line verdict:** The model does something real — statistically significant, not a one-off,
> comfortably clear of a naive copy baseline. But two problems surfaced that must be resolved
> before this becomes a citable H1 result: (1) this specific Azure deployment is **not
> deterministic** even at `temperature=0`, which broke the pre-registration's R=1 assumption, and
> (2) **~4.9% of output rows are corrupted** by the model itself, for reasons not yet root-caused.

---

## 1. In plain words

We set out to run the actual pre-registered "how close can we get to the paper's method" test
(H1) using Llama-3.3-70B-Instruct — the only non-reasoning model with a confirmed live Azure
deployment. Before spending real money on the full 368-sentence test set, the pre-registration
requires checking that the model's output is reproducible (`temperature=0` should mean the same
input always produces the same output). It didn't. Four repeat runs of the same 20 sentences gave
four different sets of answers, and a small fraction of those answers were outright garbage (a
model response that was just a couple of nonsense characters, or a partial answer followed by text
like "I apologize, but it seems there was an error in my response format").

We escalated the number of repetitions from 1 to 5 (matching the pre-registration's own rule for a
non-deterministic backend) and ran the real 368-sentence test five times — a small, real spend
(~$3.77 total). The headline number, done correctly, is **BLEU-4 ≈ 0.12** (well above a "just copy
the nearest similar sentence" baseline of 0.076), and this holds up: every one of the 5 repetitions
individually clears that baseline at the strongest significance a 10,000-trial test can report, and
a statistical test across all 5 repetitions together says the same thing even more strongly. But
about 1 in 20 of the model's answers in each repetition were broken in some detectable way, and we
have not yet worked out why.

---

## 2. What we actually ran, and why it changed from the plan

The original plan (see `docs/project_plan.md` §1, written 2026-08-04 morning) was: pick a model,
add its `PRICING` rate, run the determinism check, `--dry-run` to price it, freeze
`docs/preregistration.md`, then run. Llama-3.3-70B-Instruct was the obvious choice — the only
non-reasoning model already deployed and priced. The paper-protocol data (`data/processed/asllrp_paper/`)
and its dictionary (`gloss_dictionary_merged_translations.json`) had to be rebuilt on this machine
first (see `docs/decision_log.md` 2026-08-02/03 for what they should look like); both matched
Vedant's originally published counts exactly (1,840 pairs after Step 2; 1,472/368 split; 87.7%
test-input word coverage).

The determinism check is where the plan diverged. Full details are in `docs/decision_log.md`
2026-08-04 ("`llama-3-3-70b-instruct` via `azure_foundry` FAILS the determinism check"); in short:

- Four repetitions of the identical 20-sentence request (`temperature=0.0`, `seed=7`, every request
  accepted with no error) disagreed with each other on 20–45% of sentences, every pair.
- One of the four repetitions also produced three degenerate completions (a run of tab characters,
  a repetition loop, a 2-token truncation) not seen in the other three.
- This does not match either branch of `docs/preregistration.md` §5's original rule ("verified
  deterministic → R=1" vs. "reasoning model, rejects `temperature=0` → R=5"). Llama-3.3-70B is not
  a reasoning model and does accept `temperature=0`. The rule's two categories were not exhaustive.

`docs/preregistration.md` §5 was amended to record this as a third case and set **R=5** for this
model+provider pair specifically (not a blanket change — other models/providers still get their own
check). The file was frozen for this one condition at commit `3583fe5` (see its Status line).
Re-pricing at R=5 for just this condition came to ~$3.20 (0.65/rep × 5), trivial against the
$100–200 budget — the earlier "$430 at R=5" warning in the decision log was specifically about the
much larger multi-prompt arm, not this one.

---

## 3. The corruption, characterized

All 5 repetitions ran (n=366–367/368 each; 1–2 content-filter false-positive skips per rep,
consistent with the 2026-07-30 decision-log entry that this is nondeterministic on borderline
text, not a bug). A content-based scan of all 1,832 output rows across the 5 reps
(regex for very-short-vs-reference length, non-ASCII characters, "I apologize"/self-correction
phrasing, leaked special tokens) flagged **89 rows (4.9%)**, split into two failure modes of very
different severity:

| Failure mode | Count (of 1,832) | Severity |
|---|---:|---|
| **Total loss** — model emits a genuine 2–13 token stub (`'IX'`, `'#'`, `'ns'`, `'TE'`) and stops | ~75 | Real, scores as a near-total miss |
| **Cosmetic** — a complete, usable gloss on the first line, with self-correction/apology text glued on the SAME line (no newline), so the existing `baseline/gloss.py` "keep first line" salvage doesn't strip it | ~14 | Costs little BLEU, but is a fixable parsing gap |

Root cause of the "total loss" rows is **not** our own `max_tokens=512` cap — `completion_tokens`
on these rows clusters at 2–13 across all 5 reps, with only ~11 rows total hitting the 512 ceiling
(those are a handful of the "cosmetic" ramble cases getting cut off mid-apology, not the stubs).
The model itself is emitting a short, complete-looking response and stopping. Whether this is a
property of the Azure AI Foundry serving path specifically, or an artifact of the ~2,100–4,000
token faithful-prompt request size under some contention pattern, is not established.

Separately: 2 of 1,832 NMM classification calls returned invalid JSON and were silently defaulted
to all-`False` by the existing NMM classifier code — indistinguishable from a genuine negative in
the output row. Small (0.1%) but a real data-integrity gap, not just noise.

**NMM could not be scored for this run at all.** The actual paper-protocol gold set
(`data/processed/asllrp_paper/nmm_gold.jsonl`, built by two independent human annotators — see
2026-08-03 decision log entry) was never transferred to this machine; only its superseded
ASLG-PC12-based predecessor sheets (`data/annotations/nmm_sheet_a1.csv` etc.) exist locally. An
attempt to reconstruct it from those sheets produced the wrong (ASLG-PC12) gold set, which was
deleted rather than left in place to be mistaken for the real one.

**Per `docs/preregistration.md` §8** ("every condition that is run is reported... a budget-stopped
partial run is excluded, never as a result on fewer sentences"), the numbers below are the numbers
**as measured, contamination included** — no rows were dropped to clean up the BLEU score.

---

## 4. The numbers, and a tokenization correction

| rep | n | BLEU-4 (`tokenize=none`) | BLEU-4 (`tokenize=13a`) | cost |
|---|---:|---:|---:|---:|
| 1 | 367 | 0.1274 | 0.2235 | $0.754 |
| 2 | 366 | 0.1132 | 0.2224 | $0.753 |
| 3 | 367 | 0.1183 | 0.2000 | $0.755 |
| 4 | 366 | 0.1231 | 0.2230 | $0.751 |
| 5 | 366 | 0.1199 | 0.2184 | $0.752 |
| **mean ± SD** | | **0.1204 ± 0.0053** | **0.2175 ± 0.0100** | $3.765 total |

**A tokenization mistake was caught and corrected in this session's own reporting, and is recorded
here so it doesn't happen again.** `docs/aslgloss/evaluation/metrics.py` hard-codes
`tokenize="none"` for every internal BLEU comparison in this project, with an explicit comment
explaining why: `13a` re-splits gloss notation on punctuation (`IX-3p:i`, `WANT+`) and inflates
matches on shared notation *fragments* rather than real content. The 1-NN copy baseline reported
elsewhere as "0.0761" (`docs/decision_log.md` 2026-08-02, `docs/preregistration.md` §2) is the
`tokenize=none` number. An early draft of this report's headline compared the `13a` BLEU-4 (0.2175)
against that `none`-tokenized copy baseline (0.0761) — a mismatched, overly flattering comparison.
Rebuilt correctly: the copy baseline is **0.2117 under `13a`** — nearly as high as Llama's 0.2175,
which is exactly the tokenizer-inflation problem the project's own code was written to avoid. **Use
`tokenize=none` for every claim in this report and in any future comparison against this run.**

### 1-NN copy baseline, verified fresh on this machine's rebuilt data

Rebuilt directly from `data/processed/asllrp_paper/` (not trusted from the decision log) using the
already-built retrieval index at k=1: **BLEU-4(`none`) = 0.0761**, exactly reproducing the
documented figure. This is **not** the paper's own score and **not** one of our LLM runs — it is a
zero-ability control (output = the gloss of the most similar pool sentence, no model involved) that
exists to quantify how much of any score is attributable to near-duplicate leakage in the paper's
described (unguarded) random-split protocol.

### Statistical significance vs. the copy baseline (`tokenize=none`)

Using the project's own pre-registered method (`paired_significance()` — paired approximate
randomization for the p-value, paired bootstrap for the interval — `docs/preregistration.md` §5):

| rep | n (matched) | delta vs. copy | 95% CI | p (paired AR) |
|---|---:|---:|---|---:|
| 1 | 367 | +0.0538 | [+0.0312, +0.0721] | 0.0001 |
| 2 | 366 | +0.0397 | [+0.0160, +0.0628] | 0.0001 |
| 3 | 367 | +0.0449 | [+0.0171, +0.0642] | 0.0001 |
| 4 | 366 | +0.0491 | [+0.0311, +0.0669] | 0.0001 |
| 5 | 366 | +0.0459 | [+0.0248, +0.0625] | 0.0001 |

Every single repetition clears the copy baseline at p=0.0001 — the resolution floor of a
10,000-trial randomization test (i.e. "not once in 10,000 permutations was this beaten by chance").

**Run-level check** (the test `docs/preregistration.md` §5 specifically calls for when R>1 — a
t-test on the per-repetition deltas, treating each repetition as one independent observation):

```
deltas = [+0.0538, +0.0397, +0.0449, +0.0491, +0.0459]
mean = +0.0467   sd = 0.0052   t(4) = 20.01   p = 0.000037
```

**This is not a one-off.** The effect is consistent in direction and magnitude across all 5
repetitions (range +0.040 to +0.054, all within about one SD of each other), each individually
significant, and the aggregate run-level test is overwhelming. It also clears the pre-registered
SESOI (+0.01) by 4–5×.

---

## 5. Honesty caveats (must ride with every number above)

- **This is H1 only** (the faithful/reproduction condition), not H2–H4 (RAG, context, or their
  combination). No comparative claim about our two contributions can be made from this run.
- **BLEU-4 here is well above the copy baseline, but nowhere near the paper's 0.276** — under the
  correct (`none`-tokenized) comparison, 0.12 vs. their 0.276, not the deceptively close-looking
  0.22-vs-0.28 that `13a` tokenization would suggest.
- **~4.9% row-level corruption, not filtered out.** The reported BLEU-4 numbers include these rows
  as-is. The true "clean" BLEU-4 (if the corrupted rows were somehow fixed rather than dropped) is
  unknown and, per the pre-registration, not something this run is allowed to estimate by exclusion.
- **NMM was not scored.** No claim about non-manual-marker performance can be made from this run.
- **The measured run-to-run SD (0.0100, `13a`; ~0.0053, `none`) is not negligible relative to the
  SESOI (0.01).** This is the opposite of the deterministic-backend case (the `gemma3:4b` pilot,
  SD=0.0000). Any future H2–H4 comparison run on this specific model+provider needs its MDE
  recomputed incorporating this measured decoding variance — `docs/preregistration.md` §6's power
  analysis assumed that term was zero, which does not hold here.
- **Root cause of the corruption is unresolved.** We ruled out our own `max_tokens` cap as the
  primary cause but did not identify what in the Azure AI Foundry serving path (or the large
  prompt size) is actually responsible.

---

## 6. Open questions for the next session

1. **Should the H1 number stand as-is, or should we retry after a mitigation** (e.g. `--max-rpm`
   throttling, a stop-sequence to suppress the self-correction ramble, splitting the salvage logic
   in `baseline/gloss.py` to strip same-line junk, or a different model entirely)? Not decided yet.
2. **Get the real NMM gold set** (`data/processed/asllrp_paper/nmm_gold.jsonl` or the
   `FILLED_*_2026_08_03` sheets) copied onto this machine so NMM can actually be scored.
3. **Re-run the power analysis for this model+provider** before trusting any H2/H3/H4 comparison
   run on it, using the measured SD (~0.005–0.01) rather than the deterministic-backend assumption.
4. **Investigate the corruption root cause** — is it Foundry-specific, load-dependent, or tied to
   this prompt's size? `docs/decision_log.md` 2026-08-04 has the full breakdown to start from.
5. Branch `feat/phase2-llama-r5` is not yet merged or pushed. Commits: `3583fe5` (determinism
   finding + R=5 amendment), `fd9d004` (freeze SHA recorded), `4a9f8f9` (the 5 reps + evaluate.py
   fix). This report's commit follows those.

---

*Artifacts: `results/asllrp_paper_faithful_llama_*_rep{1..5}/` (per-rep predictions + manifests,
gitignored); `results/summary.csv` (aggregate row, `tokenize=none`, NMM columns blank — see §3);
`docs/decision_log.md` 2026-08-04 entries (the determinism finding and the corruption/results
finding, in full detail); `docs/preregistration.md` §5 (the R=5 amendment) and Status line (the
freeze record).*
