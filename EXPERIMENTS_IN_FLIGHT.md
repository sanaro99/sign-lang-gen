# Experiments in flight

Who is running what, right now. If you are about to start a run, **check this file first and add a
row** — two people running the same config against the same Azure credit is the failure this file
exists to prevent.

`PROGRESS.md` is the project's "you are here". This file is narrower and more perishable: it covers
only runs that are started, queued, or just-landed-but-not-yet-written-up.

**Last updated:** 2026-08-18 · **Split under test:** `data/processed/asllrp_strat` (643 test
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
| ⏸ | `rag_noanon` | `configs/asllrp_strat_rag_noanon.yaml` | — | ~$1.33 | **Highest value left.** Tests Zhang et al.'s own anonymization claim. |
| ⏸ | `context_w1` | `configs/asllrp_strat_context_w1.yaml` | — | ~$0.74 | Window 1/0 vs default 2/1. |
| ⏸ | `context_w4` | `configs/asllrp_strat_context_w4.yaml` | — | ~$0.74 | Window 4/2. Watch `context_leak`, not just the score. |
| 🚧 | probe-set error taxonomy | `configs/probes_{baseline,rag,context,context_rag}.yaml` | — | ~$0.40 total | Needs 2 setup steps first — see below. Only 54 items, so it is cheap. |

**Total remaining spend if all of the above run: ~$4.60.**

---

## Run order (asked 2026-08-18)

The two blocks are **independent** — nothing in one feeds the other, so order between them is
free. Within each block, order does matter.

**Block A — the five ablations.** The three `run_experiment.py` lines are mutually independent and
can go in any order (or in parallel, if you are willing to spend concurrently). `make eval` must
come **last**, once, after all of them:

```bash
python scripts/run_experiment.py --config configs/asllrp_strat_rag_noanon.yaml
python scripts/run_experiment.py --config configs/asllrp_strat_context_w1.yaml
python scripts/run_experiment.py --config configs/asllrp_strat_context_w4.yaml
make eval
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

**If you only have budget for one thing, run `rag_noanon` from Block A.** It closes the last
retrieval ablation the paper still lists as outstanding, and it tests a claim the reference paper
makes about its own system.

---

## Two operational gotchas

**1. `make eval` currently hangs.** The copy-floor step loads `sentence-transformers`, which
retries against Hugging Face; on a flaky connection it can stall for 10+ minutes with no output and
then leave `summary.csv` untouched while still exiting 0. If that happens:

```bash
python scripts/evaluate.py --results-dir results/ --out results/summary.csv --no-floor
```

The floors for this split are already known and recorded at the top of this file, so `--no-floor`
loses nothing for `asllrp_strat` runs — but it does mean the `copy_floor_*` columns are not
refreshed, so do a floored run when the network is healthy before anyone writes floors into a
table. **Always `git diff results/` after `make eval`** (decision log, 2026-08-12).

**2. Azure billing is safe, but the subscription can still stop you.** Everything runs on the
`Azure for Students` subscription (`4fc9bd5e-…`), which has `spendingLimit: On` — you **cannot** be
charged out of pocket; Azure disables the subscription instead. That is the risk to plan around: if
the $100 credit runs out mid-run, the run dies and leaves a truncated `predictions.jsonl`. As of
2026-08-18 the subscription has spent **$39.15** cumulative, **$33.28** of it in August. No budget
alerts are configured. Check remaining credit in Portal → Subscriptions → Credits before a big batch.

---

## 🟡 Landed but not yet written up

*(nothing right now — `rag_ord_asc` and `rag_ord_random` were written into the paper on 2026-08-18)*

---

## ✅ Recently landed

| Condition | Headline | Where it is written up |
|---|---|---|
| `rag_ord_asc`, `rag_ord_random` | Ordering is a **null** at k=50 (−0.0033, p=0.38; −0.0020, p=0.59). Confirms retrieval works by supplying vocabulary, not by demonstration. | `paper/main.tex` Table 8 + ceiling section |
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
