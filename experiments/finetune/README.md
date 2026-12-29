# Fine-tune a local English to ASL gloss model

This trains a small open model on our human English-gloss pairs, then checks if it beats the translator GenSL
uses today. The question: **is a trained small model, with no examples in its prompt, better than the same model
shown 50 similar examples?** If yes, GenSL gets a better translator with a much shorter prompt.

**Status, December 2026:** the first runs are on a laptop, in the Unsloth Studio app (`studio/README.md`). Training on
rented cloud GPUs is a separate, later plan. The data and comparison steps are tested on made-up sentences.
The first full run finished on 2026-12-26 and has been scored on the validation pairs, on the 643 test sentences
and inside GenSL (below). **It does not replace GenSL's translator.** `train.py` is the same recipe as code, for that later stage; it has not run on a GPU.

## Rules for this experiment

- **The corpora are for research and education only** (ASLLRP, and NCSLGR treated the same way): no
  redistribution, no commercial use without permission. The data, the trained weights and all sentence-level
  outputs stay under `data/` or `results/`, which git ignores. Weights trained this way are **not for a product**.
  A product model needs our own pairs, best written by Deaf signers and paid for.
- **No glosses written by Claude in the training data.** Anthropic restricts training models on its output
  (https://support.claude.com/en/articles/12326764-can-i-use-my-outputs-to-train-an-ai-model). For machine-made
  pairs, use an open model whose licence allows it and label them as machine-made.
- **Decide what counts as a win before the run** (below), then report whatever comes out.

## Steps

Run everything from the repository root, with this package installed (`pip install -e .`).

**1. Build the training set** (any computer, no GPU):

```
python experiments/finetune/make_data.py \
    --pool data/processed/asllrp_strat/example_pool.jsonl data/processed/ncslgr/example_pool.jsonl data/processed/ncslgr/test.jsonl \
    --test data/processed/asllrp_strat/test.jsonl \
    --reserved ../signir/reports/heldout-v1/manifest.json \
    --out data/finetune/run-01 --write-final-test
```

It drops every test sentence and near copy of one, and SignIR's reserved documents. `stats.json` says how many rows
were dropped and why. `final/` holds the reserved pairs for one last test.

**2. Train** in Unsloth Studio: follow [`studio/README.md`](studio/README.md), which gives every setting and the reason for it.

**3. Serve and score.** Load the GGUF in the server you already use (Unsloth Studio, llama.cpp or Ollama), set
`OPEN_MODEL_BASE_URL`, and run the same 643 test sentences for each arm:

| Arm | Command (add `--no-nmm`) |
|---|---|
| A. today's model, no examples | `python scripts/run_experiment.py --config configs/asllrp_strat_local_bare.yaml --model <today's model>` |
| B. today's model + 50 similar examples | `python scripts/run_experiment.py --config configs/asllrp_strat_rag.yaml --provider open --model <today's model>` |
| C. trained model, no examples, its one-line prompt | `python scripts/run_experiment.py --config configs/asllrp_strat_local_finetuned.yaml --model <trained model>` |

```
python experiments/finetune/compare.py --against results/<run B> results/<run A> results/<run C>
```

A and B need no training, so they can be run first: they are the benchmark.
Serve all three at the same quantization (`Q4_K_M`), or the comparison measures compression as well as training.
B's prompt is about 3,000 tokens, so check that the server's context window is larger than that.

**4. In the whole pipeline.** `gensl/pipeline/service/tools/eval_translation.py` runs the real service. Point
`llm.model` at the trained model, run it on `eval/captions-dev.jsonl`, and compare SignIR alarms and unplayable
words with today's model. Set `gloss.promptFile` to `finetuned_gloss.md`, the prompt it was trained on. Turn `gloss.signLibrary`, `gloss.discourseMemory` and `gloss.retrieval` off for the
trained model first: it was not trained on prompts that contain them.

## First look: run 01 on the validation pairs (2026-12-26)

126 pairs from 4 ASLLRP documents, examples retrieved from the 1,343 training pairs, all served by llama.cpp from the same
4-bit Gemma 4 E4B file, with the adapter added for the trained arms. Differences are against B, with 95% paired bootstrap intervals.

| Arm | Sign F1 | Difference | Order | chrF | BLEU-4 | Prompt tokens | Median s |
|---|---|---|---|---|---|---|---|
| A. Plain, no examples | 0.575 | -0.090 (-0.115 to -0.066) | 0.852 | 0.298 | 0.061 | 832 | 0.8 |
| **B. Plain + 50 examples** | 0.665 | | 0.863 | 0.419 | 0.126 | 3,109 | 3.1 |
| C. Trained, no examples | 0.646 | -0.019 (-0.043 to +0.005) | 0.879 | 0.397 | 0.099 | 66 | 1.6 |
| **D. Trained + 50 examples, B's prompt** | 0.690 | +0.024 (+0.006 to +0.043) | 0.881 | 0.429 | 0.129 | 3,109 | 4.3 |
| E. Trained + 8 examples, short prompt | 0.679 | +0.013 (-0.010 to +0.036) | 0.900 | 0.399 | 0.117 | 410 | 1.9 |
| F. Plain, E's prompt | 0.625 | -0.040 (-0.062 to -0.018) | 0.881 | 0.367 | 0.091 | 410 | 1.4 |
| G. C with the adapter at 75% | 0.654 | -0.012 (-0.034 to +0.010) | 0.877 | 0.377 | 0.116 | 66 | 1.2 |

Copying the gloss of the most similar training sentence scores 0.346.

- **The planned win (C beats B) did not happen; it is a tie.** D was added after seeing that. Its lead is borderline once six
  comparisons on one small set are allowed for, and the same set also chose the checkpoint. It needs checking on other sentences.
- **The trained model drops a "no" that opens an answer.** 20 validation sentences start with "No" and all 20 references open with a
  negative sign: B does so in 12, C in 3, D in 10. Only 7 training sentences start with "No", and 2 of their glosses open with the sign. That is a gap in the data.
- **Repetition loops:** C on 2 sentences, D on 1, E on 2, the plain arms never. Serving needs a guard for this.

## Check on the 643 test sentences (2026-12-26)

Arms, data and the main question (D minus B) were fixed before the run. Examples come from the same 1,343 training pairs for every arm. The 643
sentences are from 15 documents, none of them in the training pairs.

| Arm | Sign F1 | Difference from B | Same, resampling documents | Order | chrF | BLEU-4 | Median s | 90th pct s |
|---|---|---|---|---|---|---|---|---|
| **B. Plain + 50 examples** | 0.644 | | | 0.895 | 0.399 | 0.100 | 3.1 | 5.0 |
| D. Trained + 50 examples | 0.655 | +0.012 (+0.003 to +0.020) | +0.002 to +0.022 | 0.898 | 0.413 | 0.117 | 4.1 | 7.0 |
| **E. Trained + 8 examples, short prompt** | 0.656 | +0.012 (+0.002 to +0.022) | +0.001 to +0.023 | 0.900 | 0.396 | 0.116 | 1.7 | 3.5 |

- **The lead holds and is small**, half of what the validation pairs suggested for D. E matches D at under half its time, so E is the version to develop.
- **Repetition:** 12 answers of D and 14 of E get stuck repeating (about 2%), none of B's. They are counted in the scores. GenSL's own sanity check
  (`voice/gloss_check.py`) looks for repeated signs; whether it catches these is untested.
- **Negation:** of 188 negative English sentences, the gloss has no negative sign in 10 references, 6 of B, 4 of D and 5 of E. Of 21 sentences
  that start with "No", the gloss opens with a negative sign in 15 references, 14 of B, 13 of D and 7 of E.
- One written gloss per sentence is the yardstick. This does not show that signers would notice or prefer the difference.

## Inside GenSL, on 48 caption sentences (2026-12-26)

`eval_translation.py` on `gensl/pipeline/eval/captions-dev.jsonl`, first gloss only, before GenSL picks among several.

| | L. GenSL as run on the laptop | E. Trained + 8 examples | P. Plain + 50 examples |
|---|---|---|---|
| Sentences with a SignIR alarm | **2** | 13 | 5 |
| of those, with a high-confidence alarm | 2 | 9 | 2 |
| Sentences failing the sanity check | 0 | 2 | 0 |
| Signs the avatar cannot play, per sentence | 0.54 | 1.02 | 0.96 |
| Seconds, median / 90th percentile | 1.8 / 2.3 | 2.2 / 3.3 | 3.4 / 4.4 |

After GenSL's rules and picking, 0, 7 and 2 sentences still have an alarm.

- **B above is not what GenSL runs.** GenSL on this laptop uses 8 examples plus the sign list and the memory of earlier sentences, with the rule
  sheet. The lead and the speed-up on the 643 are against plain + 50 examples only.
- **E fails the second win condition.** Some alarms are false ("FIVE THOUSAND" for 5,000). Read side by side by one reader who knew which was
  which, E was better on 9, worse on 9, the same on 30. Its worst errors lose people or an "or".
- The sentences are few, were used to develop GenSL, and SignIR is the main judge here.
- The sanity check caught 23 of the 26 repeating answers from the 643 run and wrongly flagged 3 of 1,260 others. The three it missed repeat a
  group of two or three signs.
- A likely reason, untested: run 01 never saw examples or sign hints in training. `make_data.py --examples 8 --sign-library <index.json>`
  builds a set that has them. Those rows need a context length of about 1,024 or more, so check first that they fit in memory.

## Run 02: trained on prompts like GenSL's (2026-12-28)

Every training prompt carried 4 similar training pairs and the avatar's sign hints (`studio/run-02.yaml`). This time the bar is the setup GenSL runs.

**48 caption sentences inside GenSL** (GenSL's and run 01's columns are the runs of 2026-12-26)

| | GenSL as run on the laptop | Run 02 | Plain, run 02's prompt | Run 01 + 8 examples |
|---|---|---|---|---|
| First gloss: sentences with a SignIR alarm | **2** | 7 | 2 | 13 |
| First gloss: stuck repeating | 0 | 2 | 0 | 2 |
| First gloss: seconds, median / 90th pct | 1.8 / 2.3 | 1.8 / 3.0 | 1.3 / 1.8 | 2.2 / 3.3 |
| After picking: sentences with a SignIR alarm | **0** | 1 | 1 | 7 |
| After picking: signs the avatar cannot play, per sentence | 0.44 | 0.77 | 0.54 | 0.96 |
| After picking: seconds, median / 90th pct | 1.8 / 3.7 | 2.0 / 6.4 | 1.2 / 3.6 | 2.5 / 7.1 |

On meaning after picking, run 02 read better on 9, worse on 8 and the same on 31. The pairs were unlabelled and in random order, but the reader had
seen GenSL's answers before and is not a fluent signer.

**126 validation pairs** (sign hints on in the first three rows, library swaps off)

| | Sign F1 | Against GenSL's prompt (95% interval) | "No" kept first, of 20 | Prompt tokens | Median s |
|---|---|---|---|---|---|
| GenSL's prompt, plain model | 0.612 | | 11 | 1,304 | 1.3 |
| **Run 02** | 0.656 | +0.044 (+0.018 to +0.069) | 5 | 367 | 1.5 |
| Plain, run 02's prompt | 0.551 | -0.061 (-0.083 to -0.041) | 19 | 367 | 1.1 |
| Run 01 + 8 examples, no hints | 0.679 | +0.067 (+0.039 to +0.094) | 11 | 410 | 1.9 |

- **Run 02 ties with GenSL on captions and does not replace it.** It is far better there than run 01.
- Training adds 0.106 sign F1 (+0.077 to +0.134) over the plain model with the same prompt. This set also chose the training step.
- Still open: repetition, and a "No" that opens an answer. Both point to the data, not to more passes. Run 02 was not scored on the 643.
- Next: a blind comparison by fluent signers, then more pairs (caption-style sentences, answers with "No") before any larger training.

## What counts as a win

1. C beats B on sign F1, and the 95% interval of the difference is above zero. (C only tied on the validation pairs and was not
   run on the 643. E, which adds 8 examples, does meet this on the 643; it was added after the validation result.)
2. SignIR raises no more alarms with the trained model than with today's on the caption sentences.
3. A fluent signer, not told which is which, prefers C's gloss at least as often as today's.

Only 1 and 2 can be automatic, and the 643 sentences have been used for development since the summer. So
after everything is fixed, score `final/` **once** (copy the config and set `data_dir` to it). It comes from
documents this translator was never tuned on, though SignIR's own scoring has used them.

## Where to train

Now: the laptop (Intel Arc 140T, 32 GB shared memory). E4B passed a 10-step check on it on 2026-12-24, with two settings described in `studio/README.md`.
Later: rented GPUs, once there is a result worth scaling. Do not upload the corpora to Colab, Kaggle or
similar: it may break their terms.

## Collecting our own pairs

Weights for a product need pairs we own. `collect/` has the two tools:

- `collect/form.html` is an entry form for signers. It runs in any browser with no server and sends nothing: the
  writer picks a sentence file, writes one gloss at a time, and saves a file to send back. A sentence file has one JSON
  object per line, `{"id": "1", "text": "Do you like tea?", "doc_id": "video-1", "before": "the sentence before"}`
  (`before` is optional). Use only sentences we may keep and train on. Give each video or topic its own `doc_id`,
  so whole videos can be held out.
- `collect/merge_pairs.py` merges the files, reports how far writers agree on sentences they share, and writes an
  `example_pool.jsonl` that `make_data.py --pool` reads.

Collect nothing before writers have agreed in writing to how their glosses will be used, and been told what they are paid.
Keep the list of names and codes, and the consent forms, out of this repository.
