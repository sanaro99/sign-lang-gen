# Fine-tune a local English to ASL gloss model

This trains a small open model on our human English-gloss pairs, then checks if it beats the translator GenSL
uses today. The question: **is a trained small model, with no examples in its prompt, better than the same model
shown 50 similar examples?** If yes, GenSL gets a better translator with a much shorter prompt.

**Status, December 2026:** the data and comparison steps are tested on made-up sentences. `train.py` was checked
against the published Unsloth, TRL and Transformers code but has **not been run on a GPU yet**. Start with its smoke test.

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

**2. Train** (a GPU):

```
python experiments/finetune/train.py --data data/finetune/run-01 --out data/finetune/run-01/smoke --max-steps 20
python experiments/finetune/train.py --data data/finetune/run-01 --out data/finetune/run-01/e4b --gguf q4_k_m
```

**3. Serve and score.** Load the GGUF in the server you already use (Unsloth Studio, llama.cpp or Ollama), set
`OPEN_MODEL_BASE_URL`, and run the same 643 test sentences for each arm:

| Arm | Command (add `--no-nmm`) |
|---|---|
| A. today's model, no examples | `python scripts/run_experiment.py --config configs/asllrp_strat_local_bare.yaml --model <today's model>` |
| B. today's model + 50 similar examples | `python scripts/run_experiment.py --config configs/asllrp_strat_rag.yaml --provider open --model <today's model>` |
| C. trained model, no examples | `python scripts/run_experiment.py --config configs/asllrp_strat_local_bare.yaml --model <trained model>` |

```
python experiments/finetune/compare.py --against results/<run B> results/<run A> results/<run C>
```

Serve A, B and C at the same quantization, or the comparison measures compression as well as training.
B's prompt is about 3,000 tokens, so check that the server's context window is larger than that.

**4. In the whole pipeline.** `gensl/pipeline/service/tools/eval_translation.py` runs the real service. Point
`llm.model` at the trained model, run it on `eval/captions-dev.jsonl`, and compare SignIR alarms and unplayable
words with today's model. Turn `gloss.signLibrary`, `gloss.discourseMemory` and `gloss.retrieval` off for the
trained model first: it was not trained on prompts that contain them.

## What counts as a win

1. C beats B on sign F1, and the 95% interval of the difference is above zero.
2. SignIR raises no more alarms with the trained model than with today's on the caption sentences.
3. A fluent signer, not told which is which, prefers C's gloss at least as often as today's.

Only 1 and 2 can be automatic, and the 643 sentences have been used for development since the summer. So
after everything is fixed, score `final/` **once** (copy the config and set `data_dir` to it). It comes from
documents this translator was never tuned on, though SignIR's own scoring has used them.

## Where to train

| Where | Fits | Notes |
|---|---|---|
| DGX Spark | any size here | The advisor runs it. NVIDIA has an Unsloth guide: https://build.nvidia.com/spark/unsloth |
| UW Hyak | any size here | Through the Research Computing Club; access review takes up to 5 business days |
| Laptop (Intel Arc) | perhaps `unsloth/gemma-4-E2B-it` | Unsloth supports Intel GPUs (https://unsloth.ai/docs/get-started/install/intel) but does not name this chip. Untested |
| Colab or Kaggle, free | E2B, perhaps E4B | Uploading the corpora there may break their terms. Use it only for data we own |

Unsloth lists about 8 GB of GPU memory for Gemma 4 E2B and 10 to 17 GB for E4B
(https://unsloth.ai/docs/models/gemma-4/train).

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

## Install (training machine only)

Follow Unsloth's own install page for the machine; it pins matching versions of PyTorch, TRL and Transformers.
Then `pip install -e .` here. None of this is needed by the rest of the repository.
