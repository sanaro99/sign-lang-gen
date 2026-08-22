# Experiments in flight

Who is running what, right now. If you are about to start a run, **check this file first and add a
row** — two people running the same config against the same Azure credit is the failure this file
exists to prevent.

`PROGRESS.md` is the project's "you are here". This file is narrower and more perishable: it covers
only runs that are started, queued, or just-landed-but-not-yet-written-up.

**Last updated:** 2026-08-18 (3rd revision — Block A and Block B both COMPLETE) · **Split under test:** `data/processed/asllrp_strat` (643 test
sentences, 4 signers, pool 1,249) · **Floors for this split:** sign-F1 **0.3612**, BLEU-4 **0.0368**

> Read every score against those floors. A number above zero is not a result on this corpus.

---

## Legend

| Mark | Meaning |
|---|---|
| ✅ | Done, scored, and written into `paper/main.tex` |
| 🟡 | Run finished, scored, **not yet in the paper** |
| ▶ | Running now — do not start a second copy |
| ⏸ | Config exists, not started, no one assigned |
| 🚧 | Blocked on something named in the row |

---

## ▶ / ⏸ Right now

| Status | Condition | Config | Owner | Cost | Notes |
|---|---|---|---|---|---|
| ✅ | `rag_ord_asc` | `configs/asllrp_strat_rag_ord_asc.yaml` | Student 1 | $1.33 | Null. In paper Table 8. |
| ✅ | `rag_ord_random` | `configs/asllrp_strat_rag_ord_random.yaml` | Student 1 | $1.32 | Null. In paper Table 8. |
| ✅ | `rag_noanon` | `configs/asllrp_strat_rag_noanon.yaml` | Student 1 | $1.32 | **Null** (−0.0036, p=0.29). Anonymization does not replicate. In paper. |
| ✅ | `context_w1` | `configs/asllrp_strat_context_w1.yaml` | Student 1 | $0.73 | Leak 33.7%→**20.5%**, BLEU-4 recovers to 0.0465. Null on sign-F1. In paper. |
| ✅ | `context_w4` | `configs/asllrp_strat_context_w4.yaml` | Student 1 | $0.77 | Leakage keeps scaling (41.8%) but BLEU-4 **recovers**. Forced withdrawal of a paper claim — see below. |
| 🟡 | probe-set error taxonomy | `configs/probes_{baseline,rag,context,context_rag}.yaml` | Student 1 | $0.67 spent | **All 4 runs DONE. Now blocked on humans, not compute** — see "the probe set" below. |

**Total remaining API spend: $0** for gloss runs. Optional: two LLM annotator passes over the probe
sheets (`scripts/probe_llm_annotate.py`), which are a third opinion for adjudication, not a result.
What is left is human coding time, not budget.

> **Superseded 2026-08-21.** The `probes_*` runs above are in ASLG-PC12 notation, which cannot
> express what the probes ask about — see "The probe set moved notations" below. Use
> `configs/probes_asllrp_*.yaml`. The ASLG-PC12 runs are kept as the evidence for that finding
> and must not be coded.

---

## Run order (asked 2026-08-18)

The two blocks are **independent** — nothing in one feeds the other, so order between them is
free. Within each block, order does matter.

**Block A — the ablations.** Four of the five have landed; one is left. When several are queued they
are mutually independent and can go in any order (or in parallel, if you are willing to spend
concurrently). `make eval` goes **last**, once, after all of them — running it between experiments
just re-scans everything for nothing:

```bash
python scripts/run_experiment.py --config configs/asllrp_strat_context_w4.yaml
make eval          # see the HF_HUB_OFFLINE note below -- this hangs without it
```

**Block B — the probe set.** This one is strictly sequential; each step consumes the previous
step's output:

```bash
python scripts/build_probe_split.py --conditions baseline rag context_only context_rag   # writes data/processed/probes/
python scripts/build_index.py --config configs/probes_rag.yaml                            # needs the split above to exist
python scripts/run_experiment.py --config configs/probes_baseline.yaml
python scripts/run_experiment.py --config configs/probes_rag.yaml                         # needs the index above
python scripts/run_experiment.py --config configs/probes_context.yaml
python scripts/run_experiment.py --config configs/probes_context_rag.yaml
make eval
```

Steps 1 and 2 are the "setup" the two blocks differ on: Block A runs against `asllrp_strat`, whose
split and index already exist on disk; Block B's split does not exist until `build_probe_split.py`
creates it, and `probes_rag` cannot retrieve until an index is built **from that split's own pool**.

**Block A is now one run.** `context_w4` is the last ablation; everything else in that block has
landed. If you only have budget for one thing, run **Block B** instead — the probe set is the only
remaining item the paper calls a substantive gap, and at 54 items it is the cheapest thing left.

---

## Two operational gotchas

**1. `make eval` hangs unless you force offline mode.** The copy-floor step loads
`sentence-transformers`, which phones Hugging Face even though the model is already in your local
cache; on a flaky connection it stalls 10+ minutes with no output and then leaves `summary.csv`
untouched **while still exiting 0**. An unchanged file plus a zero exit code is the worst possible
failure shape — it looks like a successful no-op. Use this instead of bare `make eval`:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/evaluate.py   --results-dir results/ --out results/summary.csv
```

**On Windows/PowerShell this exact line fails twice over**: `make` is not installed, and the
`VAR=1 cmd` env-var prefix is bash-only syntax that PowerShell cannot parse. Use:

```powershell
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
python scripts/evaluate.py --results-dir results/ --out results/summary.csv
```

The `$env:` assignments persist for the rest of that terminal session, so set them once. Every other
`make` target is likewise just its underlying command: `pytest -q` for `make test`,
`ruff check src/ scripts/ tests/` for `make lint`, and `python scripts/run_experiment.py --config ...`
for the run targets.

That is the real fix and it keeps the floors. It still takes ~15 min for the bootstrap tests, so run
it in the background and wait for it rather than assuming it died. (`--no-floor` also unblocks the
hang, but skips the `copy_floor_*` columns, so don't use it for a run whose floors anyone will read.)
**Always `git diff results/` after evaluating** (decision log, 2026-08-12) — and confirm the row
count went up, not just that the command exited.

**2. Azure billing is safe, but the subscription can still stop you.** Everything runs on the
`Azure for Students` subscription (`4fc9bd5e-…`), which has `spendingLimit: On` — you **cannot** be
charged out of pocket; Azure disables the subscription instead. That is the risk to plan around: if
the $100 credit runs out mid-run, the run dies and leaves a truncated `predictions.jsonl`. As of
2026-08-18 the subscription has spent **$39.15** cumulative, **$33.28** of it in August. No budget
alerts are configured. Check remaining credit in Portal → Subscriptions → Credits before a big batch.

---

## ❗ Read this before you touch the probe set

**The four `probes_*` runs are finished and paid for. They are NOT scored, and `make eval` will
never score them.** Probe items carry an empty `reference` on purpose: there is no single correct
gloss for a probe, only a correct *answer to the probe's question*. They are scored by two humans,
not by BLEU.

What that means in practice:

1. `scripts/fill_probe_sheet.py` copies each condition's gloss into the split's
   `coding_sheet.csv`. It takes `--run-prefix` (default `probes_asllrp`) — pointing it at the old
   `probes` prefix fills an ASLLRP sheet from ASLG-PC12 runs and silently mixes notations.
2. `scripts/make_probe_sheets.py` turns that master sheet into **blind** per-coder sheets. The
   master sheet is not usable for coding: it labels the condition in the column header, shows the
   four conditions in the same order on every row, and prints `correct_answer` in column 5.
3. **The remaining work is 216 judgements (54 probes x 4 conditions) per coder, x2 coders**,
   answering the `coder_question` on each row against `docs/probe_coding_rubric.md`. Then
   `scripts/score_probes.py` → per-category accuracy by condition + Cohen's kappa.
4. `neg-005` is fixed. The 2026-08-21 re-run cleared the encoding corruption (verified: 0 corrupt
   records across all four new runs, against exactly 1 each in the 08-18 runs).

**Coders do not need to be signers.** The questions ask whether a discourse relation survived into
the notation, not whether the gloss is acceptable ASL — the same English-side scoping as the NMM
pass. The cost of that scoping is a hard limit: no number from these sheets may be described as a
quality judgement. See `docs/probe_coding_rubric.md`, "What this measures, and what it does not".

`evaluate.py` now **skips** reference-free splits rather than writing an all-zero row. It briefly
wrote four rows with `bleu4=0.0` *and* `copy_floor_sign_f1=0.0`; a floor of zero makes anything look
like it clears the bar, so those rows are gone and the guard stops them coming back.

A free result that fell out of the probe runs before any coding: retrieval changes 81-87% of probe
glosses, but adding context **on top of** retrieval changes only 30%. That independently reproduces
the main split's finding, on different content, without BLEU involved at all.

---

## The probe set moved notations (2026-08-21) — read before coding anything

The original `probes_*` configs ran on `baseline_gloss.md` / ASLG-PC12 pseudo-gloss. **That
notation cannot express what the probes ask about**, so the set could not discriminate between
conditions and would have returned a confident null for the wrong reason. Measured before any
human coding:

| Check | ASLG-PC12 (`probes_*`) | ASLLRP (`probes_asllrp_*`) |
|---|---|---|
| Glosses using an index mechanism | **0** of 72 | **30** of 54 |
| Bare `X-PRONOUN` retained | 69 of 72 | — |
| neg-001 context arm | `X-IT BE NOT .` (identical to baseline) | still fails, differently |
| ellip-001 context arm | `X-HIS MOTHER ALSO DO` | `POSS-3p MOTHER ALSO **FINISH**` |

`FINISH` appears nowhere in the target sentence "So did his mother." — it came from the context.
That is discourse recovery actually happening, which under the old notation essentially never did.

Root cause is a **task-specification conflict, not a context-buffer failure**: `baseline_gloss.md`
says "Keep the SOURCE ENGLISH WORD ORDER" and mandates word-by-word transduction, while every probe
rewards recovering material that is *not in the target sentence*. A model that won a probe would be
disobeying its prompt. `asllrp_gloss.md` supplies the missing machinery (`IX-3p`, `i:VERB:j`,
topic–comment order, overt `NOT`) and is the prompt behind every number in the paper, so the probe
evidence now sits in the same notation as the main split.

Counts as measurement bug #6 alongside the five in the paper's abstract. Full reasoning:
`docs/decision_log.md`, 2026-08-21 rows.

**Do not code the old `probes_*` runs.** They are kept as the evidence for this finding.

---

## ⚠️ The encoding bug (fixed 2026-08-18) -- what it means for your old runs

About 16 file reads across `src/` and `scripts/` had no `encoding=`, so on Windows they used cp1252.
Every prompt file was therefore **misdecoded before being sent to the model** -- 2-6 characters each
(dashes, `·`, `§`), all in prose; one lands inside a real instruction ("topic-comment order").

**This does not invalidate anything.** Every condition ran on the same machine with the same
misdecode, so it is a constant across all between-condition comparisons, and the paper's split
(`asllrp_strat/test.jsonl`) was clean at 0/643. Prompt hashes use `read_bytes()`, so the manifests
are honest about the files.

**The one thing to remember: a re-run today will not be bit-identical to a run recorded before
2026-08-18.** If you re-run a condition and get a slightly different number than `summary.csv` says,
this is why, and it is not a bug to chase.

---

## What `context_w4` changed in the paper

Block A's last run did not confirm what we expected -- it refuted it, and the paper now says so.

| Window | Leakage | BLEU-4 | Sign-F1 |
|---|---|---|---|
| none | — | 0.0426 | 0.5434 |
| 1 / 0 | 20.5% | 0.0465 | 0.5475 |
| 2 / 1 | 33.7% | 0.0325 | 0.5467 |
| 4 / 2 | **41.8%** | 0.0396 | 0.5445 |

Leakage scales cleanly with window size -- that part held, and it is a genuine finding. But we had
written the BLEU-4 dip at 2/1 into the paper as *confirmed leakage damage*, and the 4/2 arm is the
dose test of exactly that: more leakage, **better** BLEU. So that claim is withdrawn in
`sec:window`. Sign-F1 is null at every window (largest delta +0.0041, all CIs contain zero).

The rule this is a good advertisement for: **one significant p-value that fails to replicate at
higher dose is noise.** That p=0.024 was also only ~2x the spread between two identical reruns of
the baseline, and 1 of 3 comparisons (Bonferroni: 0.072).

---

## 🟡 Landed but not yet written up

*(no gloss-scored run is waiting — `rag_ord_asc`, `rag_ord_random`, `rag_noanon`, `context_w1` and
`context_w4` were all scored and written into the paper on 2026-08-18.)*

**The one exception is the probe set.** Its four runs have landed and are joined into the coding
sheet, but they cannot be written up until the human coding pass happens — that is the paper's last
substantive gap, and it is the only item on this page that is not waiting on money or compute.

---

## ✅ Recently landed

| Condition | Headline | Where it is written up |
|---|---|---|
| `rag_ord_asc`, `rag_ord_random` | Ordering is a **null** at k=50 (−0.0033, p=0.38; −0.0020, p=0.59). Confirms retrieval works by supplying vocabulary, not by demonstration. | `paper/main.tex` Table 8 + ceiling section |
| `rag_noanon` | Anonymization is a **null** (−0.0036, p=0.29; BLEU-4 0.1278→0.1288). Zhang et al.'s anonymization claim does not replicate as a quality effect on our split. | ceiling section |
| `context_w1` | Narrower window cuts `context_leak` 33.7%→20.5% and BLEU-4 recovers to 0.0465 (above baseline). Sign-F1 still null (+0.0041, p=0.35). The leak mechanism is confirmed; the null survives it. | new window section |
| gpt-5.4-mini confirmatory family, 2 reps | Full single-model 2×2. Retrieval large at both context levels; context null at both retrieval levels. | Tables 1–2 |
| k-sweep (8/25/50/100) | BLEU-4 still climbing at k=100 while sign-F1 flattens — the metrics disagree on the operating point. | Table 7 |
| retrieval ceiling | Coverage predicts BLEU-4, R²=0.989; ~+0.009 headroom left for *any* retriever. | Ceiling section |
| set-cover selector | Pre-specified **null** (+0.0084, CI [−0.0002,+0.0179], p=0.062). Retrieval line closed. | Ceiling section |

---

## Conventions worth not re-learning

- **A result without a manifest is not a result** (CLAUDE.md rule 5). Every run writes one; don't
  hand-edit `summary.csv`.
- **A condition name is not a unique experiment.** `evaluate.py` keys on
  `(condition, model, data_dir)`. Re-running the same name on the same model and split *replaces*
  the old row by design.
- **Never commit `data/` or `.env`**, and never put real names in a tracked file — the named build
  of the paper is `paper/main.named.*`, which is gitignored.
