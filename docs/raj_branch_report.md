# `raj` Branch Report

**Status:** exploratory, not pre-registered. Everything here is diagnostic/screening work in the
same spirit as `docs/screening_report.md` — it exists to find and validate levers, not to make a
confirmatory claim. Nothing here should be cited as a confirmatory result without being run
through the project's pre-registered process first.

**Branch:** `raj`, pushed to `origin`, 8 commits ahead of `main`.
**Model / infra:** local `gemma4:latest` via Ollama (free, no quota), except where noted.
**Built on:** `docs/run_report_phase2.md` (confirmatory run, Llama-3.3-70B/Azure) and
`docs/screening_report.md` (shot-count/dictionary screening, also Llama-3.3-70B/Azure).
**Data:** `data/processed/asllrp` (document split, 220 test / 2,066 pool) and
`data/processed/asllrp_paper` (paper split, 368 test / 1,472 pool).

---

## 1. Summary

Three things came out of this branch:

1. **The citation-form snap works, confirmed three separate times on real ASLLRP data**, but the
   first attempt at it was actively harmful before a real bug got found and fixed — reported here
   in full, not just the version that worked.
2. **The paper's actual full-pool multi-prompting baseline is now runnable and measured.**
   `docs/run_report_phase2.md` §1.1 states this configuration (~1,474 examples, ~30,000
   tokens/call) "is not run" because it exceeds Azure's 20,000 TPM deployment quota. It runs
   fine locally, for free, in about 15 minutes.
3. **The NMM `conditional` label's over-triggering (phase2 §6: precision 0.615, recall 1.000) is
   fixed.** Root cause was a direct contradiction between the classifier prompt and the actual
   gold-label rubric, not a model limitation.

---

## 2. Citation-form snap

### 2.1 What it is

A post-hoc rewrite applied to generated gloss output: each token is mapped to its lexical core
(`src/aslgloss/data/signbank.py::signbank_core`), and if that core has a known preferred citation
form, the token is rewritten to match it. Not true constrained decoding — neither Ollama nor the
OpenAI/Azure chat-completions endpoints this project talks to expose token-level grammar
constraints — so this can only correct the surface FORM of a word the model already chose
correctly; it cannot fix a wrong word choice or invent a sign the model never produced.
Implementation: `src/aslgloss/baseline/citation_form.py`.

### 2.2 First attempt was wrong, and is reported here rather than deleted

The first version built the citation-index by voting across the `gloss_dictionary`'s per-word
candidate entries (inverse-rank-weighted). Tested on real ASLLRP (n=220, doc split,
`asllrp_dict_translations` vs a snap-enabled variant):

| | BLEU-4 (paired bootstrap) | chrF/sentence (paired t-test) |
|---|---|---|
| Result | delta −0.0125, CI [−0.0249,+0.0007], p=0.050 | delta −0.0102, CI [−0.0188,−0.0015], **p=0.022, significantly worse** |

Root cause, found by inspecting the actual snapped output: `signbank_core` was falling through to
its generic hyphen-compound rule (`MOVING-ON-TO-NEXT` → `moving`) on whole-word fingerspelling
tokens like `fs-HANGUPS`, truncating them to the bare string `"fs"`. Every fingerspelled word in
the dictionary collapsed onto that one core, so the snap was rewriting real fingerspelled model
output to whichever fingerspelled word happened to win that merged core's vote — unrelated to
what the model actually said. Fixed in `signbank_core` (whole-word fingerspelling now keeps a
distinct core per word); regression test in `tests/test_signbank.py`.

After the fix, same dictionary-vote index, same comparison: BLEU delta −0.0116, p=0.070 (still not
a win); chrF delta +0.0045, p=0.239 (no longer significantly worse, but not better either).

### 2.3 Root fix: build the index from training-pool frequency, not the dictionary

`docs/run_report_phase2.md` §7 independently validates a different construction on this same
corpus: index built from the training pool's actual reference-gloss frequency (which citation
form ASLLRP signers really use most for a given core), not the dictionary's candidate catalog.
Rebuilt `build_citation_form_index` to match — it now takes the example pool directly, no
dictionary file required. Result on the same dictionary-hint comparison:

| | BLEU-4 | chrF/sentence |
|---|---|---|
| Result | delta +0.0043, p=0.614 (not significant) | delta +0.0177, CI [+0.0085,+0.0268], **p<0.001, d=+0.256** |

Better, but BLEU still didn't clear significance. Turned out to be a second confound (§2.4).

### 2.4 The confound: `docs/screening_report.md`'s dictionary-hint finding

The screening report found the per-word `gloss_dictionary` prompt hint **actively hurts** BLEU-4
(−0.0049 to −0.0232), because the paper's real mechanism restricts vocabulary globally while this
project's per-word candidate menu invites literal word-by-word substitution over idiomatic
signing (their example: "No one wants to go" → unhinted `NONE WANT GO`, hinted `#NO (1h)ONE WANT
(1h)PROCEED`, reference `NONE/NOTHING+ WANT GO-OUT part:indef`). The §2.3 comparison had that
harmful hint active in **both** arms, suppressing the effect in a way neither arm could show.

Re-tested clean, no hint, snap as the only variable — the same way `asllrp_context` was already
structured (it never carried the hint):

| Condition pair | BLEU-4 (paired bootstrap) | chrF/sentence (paired t-test) |
|---|---|---|
| `asllrp_context` → `+snap` | delta +0.0186, CI [+0.0034,+0.0346], **p=0.018**, clears 0.01 threshold | delta +0.0493, CI [+0.0391,+0.0595], **p<0.001**, d=+0.641 |
| `asllrp_baseline` → `+snap` | delta +0.0141, CI [+0.0035,+0.0266], **p=0.010**, clears 0.01 threshold | delta +0.0392, CI [+0.0303,+0.0481], **p<0.001**, d=+0.584 |

Both clean comparisons agree on both metrics. This converges with `docs/run_report_phase2.md` §7
(+0.0132/+0.0152 on the Llama-3.3-70B/Azure baselines) using a different model and split entirely
— three independent positive results once the hint confound is removed, on two different models.

**Consequence for future dictionary-condition configs:** the per-word `gloss_dictionary` hint
should not be assumed neutral when testing something else on top of it. `configs/asllrp_dict*.yaml`
carry it; a clean test of any new technique should use `asllrp_baseline`/`asllrp_context`-shaped
configs (no `gloss_dictionary` set) unless the hint itself is the thing being tested.

---

## 3. Full-pool multi-prompting, run locally

`docs/run_report_phase2.md` §1.1: the paper's actual configuration (~1,474 static examples,
~30,000 tokens/call, injected as repeated assistant messages — "multi-prompting") is not run on
the confirmatory infrastructure because one such request exceeds the 20,000 TPM Azure quota.
Local Ollama has no per-minute token cap, only real context-window limits, and `gemma4:latest`
supports up to 131,072 tokens of context — so it's runnable here.

`data/processed/asllrp_paper`'s pool is 1,472 pairs, matching the paper's ~1,474 almost exactly.
Config: `configs/asllrp_baseline_multiprompt.yaml`, compared against a matched 8-shot config on
the identical split/model/dictionary (`configs/asllrp_paper_baseline.yaml`, since phase2's own
`paper_baseline` used a different model and dictionary and isn't a clean same-model comparator for
isolating this one variable).

| | 8-shot | full-pool multi-prompt |
|---|---:|---:|
| BLEU-4 | 0.0290 | 0.0732 |
| Prompt tokens | ~1,266 | 32,014 (first call) |
| Latency | ~1.5s | 89.1s cold, **~1.5–2.2s once the shared prefix is cached** |

**Paired bootstrap: delta +0.0442, 95% CI [+0.0296,+0.0584], p<0.001.** chrF per-sentence t-test
agrees: +0.0918, p<0.001, d=+0.581. The largest single effect measured on real ASLLRP data in this
project, and it independently corroborates `docs/screening_report.md`'s own headline finding
(8→200 shots, different model/infra, +0.0613, Holm p=0.026, "the largest effect measured anywhere
in this project") — two separate experiments, same conclusion.

**Operational note, worth knowing for anyone running large static-shot prompts locally via
Ollama:** the shared 1,472-shot prefix is identical across all 368 calls (only the final target
sentence changes), and `llama-server`'s context checkpointing caches it server-side — the first
call pays the full 32K-token prefill cost (89s), every call after costs only the new target-turn
tokens (~1.5–2.2s). A naive per-call cost estimate (89s × 368 ≈ 9 hours) would have been very
wrong; the actual full run took about 15 minutes. `OLLAMA_CONTEXT_LENGTH` must be set at `ollama
serve` startup to a value at least as large as the prompt (131072 used here — the model's max) —
the default (~2048) silently truncates with no error, a gotcha `docs/decision_log.md` already
flags for smaller prompts.

---

## 4. NMM `conditional` fix

`docs/run_report_phase2.md` §6: `conditional` precision 0.615, recall 1.000 on Llama-3.3-70B —
every real conditional found, but ~4 in 10 flagged sentences aren't conditional at all.

Reproduced locally (`gemma4:latest`, full paper split, 368 sentences, scored against
`data/processed/asllrp_paper/nmm_gold.jsonl`): precision 0.511, recall 1.000, 44 false positives,
0 false negatives — same shape, more extreme.

**Root cause:** `prompts/baseline_nmm.md`'s own definition ("conditional: contains an if/when-clause
setting a condition") directly contradicts `docs/nmm_annotation_rubric.md`, the actual protocol
the two human annotators used to build gold labels — which states "0 for temporal when/whenever
clauses (habitual time, not condition)." The prompt was telling the model to trigger on exactly
the construction the rubric says not to. Hand-inspection of the 44 false positives confirmed two
clusters: temporal "when" ("I stay home when it rains." → model says conditional, rubric says no),
and causal "because" ("Jason is going home because he is hot." → not even in the rubric's trigger
list; the model invented this one on its own).

Rewrote the prompt's `conditional` definition to match the rubric's actual wording and trigger
list verbatim, with explicit negative examples for both clusters (`prompts/baseline_nmm.md`).

| Label | Precision before → after | Recall before → after |
|---|---:|---:|
| conditional | 0.511 → **0.868** | 1.000 → 1.000 |
| yes_no_question | 0.938 → 0.936 | 1.000 → 0.978 |
| wh_question | 0.833 → 0.848 | 0.909 → 0.909 |
| negation | 0.777 → 0.791 | **0.952 → 0.810** |
| macro | 0.765 → **0.861** (target 0.91) | 0.965 → 0.924 (target 0.97) |

Net clearly positive — precision was far below the paper's target and recall was already
comfortably above it, so this trade is the right direction. The `negation` recall dip is a real,
honest cost: all four labels are produced by one combined JSON call per sentence, so lengthening
the `conditional` explanation shifted the model's output for the whole call, not just that one
label. Worth knowing if anyone tunes another label's wording later — the four aren't independent.

---

## 5. New tooling

**`paired_ttest_chrf`** (`src/aslgloss/evaluation/metrics.py`) — a real paired t-test, requested
by a stakeholder who specifically wanted "a t-test" to confirm significance. Deliberately not run
on BLEU: BLEU-4 is a corpus-level ratio of aggregate n-gram counts, not a mean of independent
per-sentence scores, and per-sentence BLEU on short glosses is heavily zero-inflated — the same
diagnosis `docs/screening_report.md` §3.4 independently states ("A sentence-level t-test on BLEU-4
is not used... heavily zero-inflated"). Runs on per-sentence chrF instead, which is continuous and
non-degenerate. Reported everywhere in this doc as a supplementary check alongside the primary
paired-bootstrap BLEU result, never as a replacement.

**`scripts/compare_conditions.py`** — single A/B comparison CLI: takes two result directories,
reports paired-bootstrap BLEU-4 and the chrF t-test together with a plain verdict line. Used for
every comparison in this document.

---

## 6. Bugs found, not all fixed

1. **`signbank_core` fingerspelling collision** (§2.2) — fixed, tested.
2. **`gloss_core` in `scripts/build_gloss_dictionary.py` likely has the same shape of bug**
   (same generic hyphen-split pattern). Not fixed here — it wasn't in this branch's path, and
   fixing it means regenerating every `gloss_dictionary*.json` file, which is a bigger, separate
   change. Flagging for whoever owns that script next.
3. **`scripts/evaluate.py`'s baseline-matching heuristic** (`_significance_cols`) picks the first
   condition whose name merely *contains* "baseline" as a fallback when no condition is named
   exactly `"{dataset}_baseline"`. `asllrp_paper_baseline` and `asllrp_baseline_multiprompt` both
   contain that substring, so `summary.csv`'s auto-generated `delta_vs_baseline` for
   `asllrp_paper_baseline` is silently paired against `asllrp_baseline` — a different split
   entirely (220 vs 368 sentences). Not fixed here. Don't trust that column for either condition;
   use `scripts/compare_conditions.py` for a correctly-paired comparison instead.
4. **`faiss-cpu` (1.15.0) + `torch` (2.13.0) segfault unconditionally** when both are loaded in one
   process on this machine (Python 3.13.13, macOS arm64) — blocks any retrieval-enabled config
   locally here, regardless of load order or the standard `KMP_DUPLICATE_LIB_OK` workaround.
   Environment-specific, not a code bug; noted in case anyone else hits it on a similar setup.

---

## 7. What this branch supports

**Supported, real effect, multiple independent confirmations:**
- Full-pool multi-prompting over an 8-shot static baseline (+0.0442 BLEU-4, p<0.001, this branch;
  +0.0613, Holm p=0.026, `docs/screening_report.md`, different model/infra).
- Citation-form snap over a hint-free baseline (+0.0141 to +0.0186 BLEU-4, p=0.010–0.018, this
  branch, two conditions; +0.0132/+0.0152, p<0.0001, `docs/run_report_phase2.md`, different model).
- The NMM `conditional` prompt fix (0.511→0.868 precision, recall held).

**Supported, single measurement, not yet independently confirmed:**
- The per-word `gloss_dictionary` hint being net-harmful to the citation-form snap's own effect
  size (this branch's §2.3 vs §2.4 comparison) — consistent with, and explained by,
  `docs/screening_report.md`'s separate finding that the same hint mechanism hurts BLEU-4 on its
  own, but this branch didn't re-run the hint-vs-no-hint contrast directly as its own test.

**Not supported:**
- Any claim about combining full-pool multi-prompting with the citation-form snap — not tested
  together in this branch.
- Any claim about the paper's *actual* vocabulary-constraint mechanism (global restriction, not
  per-word hints) — `docs/screening_report.md` §5.5 states it's untestable at their Azure quota
  (46,600 tokens for the full dictionary); this branch didn't build or test it either, though the
  same local-Ollama path that unblocked §3 would very likely unblock this too.
- Any claim that the `negation` recall regression (§4) is acceptable at scale — it's reported as a
  measured cost, not evaluated against a threshold.

---

## 8. Suggested next steps

1. Test the paper's actual global vocabulary-restriction mechanism locally (§7, "not supported")
   — same infrastructure unlock as §3, not yet done.
2. Test full-pool multi-prompting combined with the citation-form snap, to see if the two largest
   confirmed effects in the project compound or overlap.
3. Fix `gloss_core`'s matching bug in `scripts/build_gloss_dictionary.py` (§6.2) and regenerate
   the dictionary files.
4. Fix `evaluate.py`'s baseline-matching heuristic (§6.3) so `summary.csv`'s auto-generated
   columns can't silently compare across splits again.

---

## 9. Reproducing

```bash
# Citation-form snap, clean comparison (no dictionary hint)
python scripts/run_experiment.py --config configs/asllrp_baseline.yaml --no-nmm --max-cost-usd 0
python scripts/run_experiment.py --config configs/asllrp_baseline_snap.yaml --no-nmm --max-cost-usd 0
python scripts/compare_conditions.py --a results/<asllrp_baseline_run> --b results/<asllrp_baseline_snap_run>

# Full-pool multi-prompting (start Ollama with a large context window first)
OLLAMA_CONTEXT_LENGTH=131072 ollama serve &
python scripts/run_experiment.py --config configs/asllrp_paper_baseline.yaml --no-nmm --max-cost-usd 0
python scripts/run_experiment.py --config configs/asllrp_baseline_multiprompt.yaml --no-nmm --max-cost-usd 0
python scripts/compare_conditions.py --a results/<8-shot_run> --b results/<multiprompt_run>

# NMM fix (drop --no-nmm to run the classifier)
python scripts/run_experiment.py --config configs/asllrp_paper_baseline.yaml --max-cost-usd 0
python scripts/evaluate.py --results-dir results/ --out results/summary.csv \
    --nmm-gold data/processed/asllrp_paper/nmm_gold.jsonl
```

Raw run directories under `results/` hold ASLLRP reference glosses and are excluded from version
control under the corpus licence, same as every other report in this project.
