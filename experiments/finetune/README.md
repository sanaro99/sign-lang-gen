# Fine-tune a local English to ASL gloss model

This trains a small open model on our human English-gloss pairs, then checks if it beats the translator GenSL
uses today. The question: **is a trained small model, with no examples in its prompt, better than the same model
shown 50 similar examples?** If yes, GenSL gets a better translator with a much shorter prompt.

**Status, December 2026:** the first runs are on a laptop, in the Unsloth Studio app (`studio/README.md`). Training on
rented cloud GPUs is a separate, later plan. The data and comparison steps are tested on made-up sentences.
The first full run finished on 2026-12-26 and has not been scored yet. `train.py` is the same recipe as code, for that later stage; it has not run on a GPU.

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

## What counts as a win

1. C beats B on sign F1, and the 95% interval of the difference is above zero.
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
