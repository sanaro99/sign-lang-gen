# Project plan and state of play — all phases

**Purpose:** this file is the durable handoff. It is written so that someone (or some session)
arriving with **no prior context** can pick the work up without re-deriving anything. If you are
starting cold, read this file, then `docs/preregistration.md`, then `docs/decision_log.md`
(newest entries first). Everything else is detail.

**Last updated:** 2026-08-07 (Phase 2 run complete; screening complete).

---

## 0. What this project is, in one paragraph

We are re-implementing **Module 1 only** of Zhang et al., CHI 2025, *Towards AI-driven Sign
Language Generation with Non-manual Markers* (arXiv 2502.05661): English text → ASL gloss, plus
four non-manual-marker labels. No code was ever released, so every line is an original
re-implementation from the paper's description. Modules 2 (pose synthesis) and 3 (video) are
**out of scope** and no claim is made about them. On top of the reproduction we test two of our
own contributions: RAG example retrieval and a paragraph context buffer.

---

## 1. Where we are right now

| Phase | Status |
|---|---|
| **Phase 0** — free groundwork, no API spend | ✅ **COMPLETE** |
| **Phase 1** — code cleanup | ⬜ not started |
| **Phase 2** — the paid run | ⬜ blocked on two user decisions (§9) + pre-registration freeze |
| **Phase 3** — analysis and write-up | ⬜ not started |

**Nothing is blocked on development.** Phase 2 waits on two things only the user can settle:
whether `gpt-4o-2024-05-13` is still reachable, and the budget/model choice (§9). Once a model is
chosen: add its rate to `PRICING`, run the determinism check, `--dry-run` to price it, freeze the
pre-registration at a git SHA, then run.

---

## 2. The reconstruction — verified against the paper PDF

This is the load-bearing result of Phase 0. We can reproduce the paper's data pipeline almost
exactly, which is what makes any later comparison meaningful.

| Checkpoint | Paper | Ours | Gap |
|---|---:|---:|---:|
| Step 1 — extract | 2,119 | 2,123 | +4 (0.2%) |
| Step 2 — clean | 1,843 | 1,840 | −3 (0.2%) |
| 80/20 split | 1,474 / 369 | 1,472 / **368** | −2 / −1 |
| Dictionary | 3,915 pairs | 9,816 pairs | **2.5× — see §3.4** |

Two discoveries made Steps 1–2 line up, neither of them stated in the paper:

1. **The RIT sub-corpus is excluded at Step 1** (4 collections, 280 pairs). Corroborated two
   independent ways: the pair count (2,123 vs 2,119) *and* the paper's Table 3, which lists
   ASLLRP as **4 signers** — our non-RIT collections contain exactly 4 (Ben, Cory, Jonathan,
   Rachel), while RIT adds participants P02 and P03.
2. **Step 2 drops whole sentences containing classifiers**, not just the classifier tokens.
   Token-level cleaning removes no pairs at all; sentence-level removal takes out 12.2%, against
   the paper's 13.0%.

Implemented in `src/aslgloss/data/asllrp_clean.py::faithful_corpus`.

---

## 3. Settled decisions — do not re-open these

These were argued through and closed. Re-litigating them wastes a session.

### 3.1 BLEU-4 is the primary metric
It is the only number the paper published that we can recompute. Reported under **both**
tokenizations: `13a` (sacrebleu default — the paper-comparability number) and `none` (exact
whole-token — our internal number). The paper states BLEU-4 = SacreBLEU (Table 1 footnote) but
never names a tokenizer, so the default is the only defensible reading of theirs.

An earlier project decision (2026-07-25) demoted BLEU on the belief it was capped near 0.05.
**That belief was wrong** — the true text-only ceiling is 0.435. BLEU is primary again.

### 3.2 Both split protocols are run and reported. Neither is dropped.
- **Paper protocol** (`data/processed/asllrp_paper/`) — random 80/20, seed 7 recorded, **no
  leakage guard**, because the paper describes none. Comparable to 0.276; contains measured
  near-duplicate leakage.
- **Document protocol** (`data/processed/asllrp/`) — whole collections held out, guard on.
  Clean; **not** comparable to 0.276.

**Every cell reports the 1-NN copy baseline** (no LLM at all; output = the nearest pool
sentence's gloss). Cross-protocol comparisons use **BLEU above the copy baseline**, never raw
BLEU. A zero-ability copycat scores ~0.076 under the paper protocol and ~0.002 under ours — so
raw BLEU across protocols is not a like-for-like number.

### 3.3 Statistical rigour is correct practice, not a contribution
Do **not** bill it as a third contribution alongside RAG and the context buffer. It is simply how
claims are supported. Details in `docs/preregistration.md` §5; the short version is paired
approximate randomization + paired bootstrap, R=5 repeated runs, Holm correction across
{H2,H3,H4}, SESOI +0.01, TOST for null results, and **no sentence-level t-test on BLEU** (BLEU is
a corpus ratio, not a mean — a run-level t-test is valid, a sentence-level one is not).

### 3.4 The dictionary is bracketed, not fitted
Ours is 2.5× the paper's. Eight principled restrictions were tried; all land at ~1.9k or ~8.7k
pairs and 3,915 falls in the gap. **We stopped rather than keep combining filters until one hit
the target** — that is fitting, not reconstruction. A larger dictionary is a *weaker* constraint,
so any vocabulary effect we measure **understates** the paper's. Run `merged_translations` as
primary and a corpus-restricted variant as a sensitivity arm, so their configuration is bracketed
on both sides.

### 3.5 Out of scope
Modules 2/3. Deaf-community user evaluation (not this study's scope — but never claim quality
from BLEU alone; say plainly that we measured agreement with a written annotation). ASLG-PC12 as
evidence about ASL (rule-generated; near-invertible). The ISL extension (no scoreable reference).

### 3.6 Framing rules
No "look how hard our benchmark is" excuse-making — only results and improvements matter. Do not
claim "no better ASL data exists"; treat it as a working assumption. Do not route every finding
through PR #6.

---

## 4. Phase 0 — findings (complete)

### 4.1 The oracle ceiling is 0.435, not ~0.05
The earlier "20% of tokens are unreachable, therefore BLEU is capped near our score" conclusion
was a non sequitur nobody had tested. Real headroom exists.

### 4.2 Ordering is not the bottleneck
Perfect reordering of our own output buys ≤0.024 BLEU-4. **Deprioritizes ROADMAP M3.5.**

### 4.3 62–66% of what we miss is ordinary vocabulary in the wrong written form
We emit `WHY`, `BORN`, `WANT`; the reference wants `(25)WHY`, `(S)BORN`, `WANT+`.

### 4.4 The hard citation-form constraint works — exploratory, to be confirmed
Mapping each emitted token to the training pool's most frequent citation form sharing its lexical
core: **significant on all four `ncslgr` runs after Holm correction**, Δ +0.007 to +0.014. The
fuzzy fallback is unreliable — **ship core-mapping only**.
Not an oracle: it reads only the model's own output and the training pool, never the reference.
Corroborated by the paper's own ablations: limited vocabulary is worth **+0.033** at 1,474
examples (Table 1) and **+0.053** at 300 (Table 5) — the largest single lever in their grid.
Stays exploratory because it was found by exploration; H2 in the pre-registration is its
confirmation.

### 4.5 The Sign Bank translation field — Step-3 blocker closed
The CSV export has no English-translation column; that field had to be harvested from the DAI web
interface. It is verifiably the right one: the paper's own example reproduces (`inquire`, `query`
→ ASK family). Corpus coverage **65.0% → 85.3%**. Our loader reproduces the harvested artifact
exactly (4,815 words / 16,622 pairs, 100% identical), so it is validated rather than trusted.

### 4.6 NMM gold set built
368 sentences on the paper split, two independent annotators. κ = 1.000 / 1.000 / 0.987 / 0.985.
Positives 45 / 55 / 46 / 84 — all four labels clear the ≥20 stability bar.
**Not yet scoreable**: no existing run overlaps this split and none carry NMM predictions. The
gold set is an *input* to Phase 2.

### 4.7 Power
Measured MDE (α=0.05, 80% power): 0.0141 @ n=50, 0.0106 @ n=200, **0.0081 @ n=368**
(extrapolated), 0.0059 @ n=1000. Fitted scaling exponent −0.315, not the textbook −0.5, so the
extrapolations are estimates.
**This is a lower bound** — it captures test-set variance only. Decoding variance is unmeasured,
which is exactly what the pilot is for.

---

## 5. The variance pilot — DONE, and it changed the design

Five repetitions of one configuration (n=368, seeds 1–5, `gemma3:4b`, free) returned
**byte-identical output on all five runs. SD = 0.000000 on every metric.**

Diagnosed rather than assumed: a direct probe shows the seed IS honoured (temperature 0.8 and 1.5
give different text per seed) — at `temperature=0` decoding is greedy, so nothing is sampled.

**Two consequences, both already applied:**

1. **R is now conditional** (`docs/preregistration.md` §5, amended before freezing): R=1 for a
   verified-deterministic backend, R=5 for one that ignores `temperature=0` (reasoning models).
   Determinism is **verified** by a two-run byte-identical check, never assumed from a vendor
   claim. This cuts the paid run ~5×, roughly $240 → $48 on GPT-4o.
2. **The power estimate is now tight, not a lower bound.** MDE 0.0081 at n=368 excluded decoding
   variance; that term is exactly zero for a deterministic backend, so it clears the 0.01 SESOI.

### 5.1 ⚠️ The other thing the pilot found
`gemma3:4b` scored BLEU-4 **0.0240** against a **0.0761** copy baseline — **−0.0521 above copy**.
A zero-ability nearest-neighbour copier beats it outright.

**No BLEU number from `gemma3:4b` may be reported as a result**; it is a plumbing model only, and
every prior local-model BLEU in this repo inherits that caveat. This is also the first real-data
vindication of the copy-baseline machinery: raw BLEU read "0.024, low but plausible", while
BLEU-above-copy showed the run was worse than not translating at all.

NMM was the better half — macro **0.745 / 0.929** against the paper's 0.91 / 0.97, from a 4B
local model, with the consistent pattern being high recall and low precision (over-predicting
markers). The gold pipeline joined 368/368 rows, so it is validated end to end.

---

## 6. Phase 1 — code cleanup (not started)

1. ✅ **One module for ASL notation.** `src/aslgloss/notation.py` replaces eight drifted copies
   and fixes the `[:\b]` bug (a character class containing backspace, not a word boundary —
   a bare `DCL` was being missed). Categories consolidated; the three transforms stay separate
   because they run in different directions. All five diagnostics verified byte-identical
   before/after. 15 tests.
2. ✅ **Pre-registered test wired in.** `paired_significance()` takes the p-value from
   `sacrebleu.significance` (paired approximate randomization, per preregistration §5).
   **The hand-rolled bootstrap was NOT deleted** — sacrebleu's interval is on a system's own
   score, and a comparison table needs one on the DELTA, which sacrebleu does not expose. So:
   p-value from sacrebleu, delta interval from ours. `evaluate.py` now reports both p-values.
3. ⚠️ **Config consolidation: the premise was wrong, so it was not done.** The claim was "nine
   differ only by which model they name". Measured: **six**, and they differ by `n_examples` and
   provider too. They are kept — each records a run that happened and `results/summary.csv`
   refers to them by name, so deleting them would orphan those rows. Instead
   `--reasoning-effort` was added (the last field that forced a duplicate) and `configs/README.md`
   documents that new model comparisons use CLI overrides, not new files.
4. ⬜ **Graduate `scripts/diagnostics/` into `src/` with tests.** Not done. Those findings still
   depend on gitignored run folders that have been lost once already.
5. ✅ **Secondary metrics demoted explicitly** in `evaluate.py`'s output, naming the primary and
   stating that a secondary may not carry a significance claim or be substituted for it.

⚠️ Run folders cannot be committed — they contain ASLLRP reference glosses and redistribution is
prohibited. Commit summaries and checksums; raw files stay local.

---

## 7. Phase 2 — the paid run (blocked)

**Blocked on:** the pilot (§5.1), then freezing `docs/preregistration.md` at a git SHA.

Design: n=368, R=5, both protocols, conditions per the pre-registration's H1–H4.

**Cost, from real token counts in `results/summary.csv`** (~2,000 prompt tokens/call, ~50 out):

| Option | Rough cost | Trade-off |
|---|---:|---|
| GPT-4o (paper's model) | ~$240 | exact match — *if `gpt-4o-2024-05-13` is still reachable* |
| GPT-4o-mini | ~$7 | 30× cheaper, not the paper's model |
| Azure Llama-3.3-70B | existing credits | not the paper's model |
| Local Ollama | $0 | too weak for headline results; fine for pilots |

⚠️ **Budget trap:** the paper's "show it all 1,474 examples" condition uses ~30,000 tokens per
call instead of ~2,000 — **that one condition costs more than all the others combined** (~$550 on
GPT-4o). Options: prompt caching (the examples are identical every call), fewer repetitions for
that arm, or drop it.

✅ **Cost tracking fixed (2026-08-04).** A paid model with no `PRICING` entry is now REFUSED at
construction rather than silently costed at $0.00 — which is why every historical paid run in
`results/summary.csv` shows $0.00. Before the paid run you must still **add the chosen model's
rate from your own billing page**; the error message prints the exact line. Azure rates are
account-specific, so none are guessed for you.

---

## 8. Phase 3 — analysis and write-up (not started)

Report both protocols side by side with the copy baseline subtracted. Report every condition run,
including failures. Carry the deviations register (`docs/preregistration.md` §10) into the report
as-is. Honesty constraints from `CLAUDE.md` apply throughout — in particular, ASLLRP glosses are
human-produced but high BLEU still is not proof of ASL quality, and "works on average" hides
failures for the community the tool is meant to serve.

---

## 8b. Where the results stand (2026-08-07)

Phase 2 (confirmatory, pre-registered) is complete and reported in `docs/run_report_phase2.md`.
Screening (exploratory) is complete and reported in `docs/screening_report.md`.

The screening changes what the next confirmatory run should be. Phase 2 used 8 static examples
and no dictionary in the prompt. Raising examples to 200 moves BLEU-4 from 0.0320 to 0.0933
(Holm p=0.026). The dictionary as we implement it lowers BLEU-4 and is not the mechanism the
paper describes.

**The binding constraint is the 20,000 TPM deployment quota.** At 200 examples it permits 3
requests per minute, putting a full confirmatory run at roughly 74 hours. It also makes the
paper's dictionary mechanism untestable, since a paper-sized dictionary alone is ~18,700 tokens.
A quota increase request to 100K is the highest-value pending action and costs nothing.

## 9. Open items and blockers

### 9.1 THE ONE THING BLOCKING PHASE 2

**There is no `.env` on this machine.** `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_ENDPOINT` are
both absent — they lived on whichever machine ran the July Azure experiments. Nothing paid can
run, and neither the determinism check nor `--dry-run` can execute, until they exist here:

```bash
cp .env.example .env
#   AZURE_OPENAI_API_KEY=<key>
#   AZURE_OPENAI_ENDPOINT=https://<account>.cognitiveservices.azure.com/
```

Also confirm the `llama-3-3-70b-instruct` deployment is still live — it was verified 2026-07-30.

### 9.2 Settled since the last revision

| Item | Outcome |
|---|---|
| `gpt-4o-2024-05-13` | **Unreachable — permanent.** Exact model match is impossible for anyone reproducing this paper now. Report as a property of the paper's reproducibility, not our shortcoming. |
| Model choice | **`llama-3-3-70b-instruct`** (Azure Foundry). Classic chat model, so it should honour `temperature=0` and qualify for R=1. Already deployed and verified here; best real run in the repo (0.075). |
| Budget | $100–200 Azure credits. **Not the binding constraint** — the full design including the multi-prompt arm prices at ~$20. |
| PRICING mechanism | Fixed. Unpriced paid models are refused at construction. Llama rate added as a deliberate upper bound. |

### 9.3 Still open

| Item | Who | Notes |
|---|---|---|
| Verify the Llama rate against Azure Cost Management | user | Current entry is a third-party upper bound, not a verified rate |
| Seed-sweep replication of the paper's split | dev | Required before *any* quantified claim about their leakage. **Now affordable** — spend the budget headroom here. |
| Sign Bank: can the 3,915 count be reconstructed? | open | Probably not — their snapshot predates ours by ~2 years |
| Phase 1 code cleanup | dev | Not blocking Phase 2; can run in parallel |

---

## 10. Traps that already bit us — do not repeat

- **Silent config defaults.** `nmm_annotation.py --test` defaulted to the ASLG-PC12 split and a
  whole gold set was built on the wrong corpus. Nothing downstream could detect it, because gold
  joins to predictions by sentence text and simply matched nothing. `--test` is now required.
- **Gitignored artifacts vanish.** The previous NMM gold set and several run folders are gone;
  their numbers survive in CSVs that can no longer be reproduced or cited. Back up deliberately.
- **Sub-20 positive counts.** Three of four NMM labels in the old set rested on ~3–5 sentences
  while showing precision 1.00. Always report the positive count beside a per-label score.
- **Chasing a number from a summary rather than the source.** The "43 OOV" hunt cost real effort;
  the paper says those words *lack corresponding videos* — a Module 2 constraint, out of scope.
  Read the primary source before chasing a target.
- **Fitting to a known answer.** See §3.4.

---

## 11. File map

| What | Where |
|---|---|
| Faithful corpus + splits | `src/aslgloss/data/asllrp_clean.py`, `scripts/download_data.py` |
| Paper-protocol data | `data/processed/asllrp_paper/{example_pool,test,nmm_gold}.jsonl` |
| Document-protocol data | `data/processed/asllrp/` |
| Sign Bank translations | `src/aslgloss/data/signbank.py`, `data/signbank/` |
| Dictionary builder | `scripts/build_gloss_dictionary.py --source merged_translations` |
| Diagnostics (all free, no API) | `scripts/diagnostics/` |
| Statistical plan | `docs/preregistration.md` |
| Why every non-obvious choice was made | `docs/decision_log.md` |
| Reproduction-gap analysis | `docs/reproduction_gap_analysis.md` |
| NMM protocol | `docs/nmm_annotation_rubric.md` |
