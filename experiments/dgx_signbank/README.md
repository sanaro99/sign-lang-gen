# Full Sign Bank experiments on DGX Spark

For the complete visit/setup sequence, use the
**[DGX Spark run guide](../../docs/DGX_SPARK_RUN_GUIDE.md)**. This README provides
the detailed configuration, alternate layouts and implementation reference.

A standalone, gloss-focused experiment package for the follow-up to the retrieval draft. It runs the **entire prepared dictionary in the SYSTEM message**, not a per-sentence hint menu. It does not execute NMM or discourse-context experiments.

The source folder can be copied by itself. It snapshots suitable methods from `sign-lang-gen`: Step-2 cleaning, anonymization, historical sign-selection F1, prompt conventions, and the final study's run/manifest/prediction/ledger format. Source hashes and the MIT license are included. It does not depend on the repository's Windows `.venv` or node modules.

## What is run

| Arm | Retrieved examples | Instructions | Global dictionary |
|---|---:|---|---|
| A | 50 | Current project prompt | Off |
| B | 50 | Same current prompt | **All entries** |
| C | 50 | Minimal translation/notation instructions | Off |
| D | 50 | Same minimal instructions | **All entries** |

Defaults: three repetitions, seed 7/8/9 across rounds, one request at a time, no automatic retries, no item skipping. The same example IDs/order are frozen for every arm. The default local temperature is zero; repetitions can be identical and do not guarantee stochastic independent draws. This local model study is a separate experiment from the earlier hosted GPT results.

For a ten-round study matching the final project's repetition count, set `repeats: 10` before `prepare`. Use a new workspace for any changed schedule; do not extend an already frozen matrix by editing its config.

Extra conditions: `static8_1`, `static8_2`, `static8_3` use different collection-diverse fixed sets; `static50` uses a collection-diverse fixed set; `fullpool` uses every pool example with the minimal prompt and full dictionary. Change `conditions` and `comparisons` **before** preparing a fresh workspace. Keep `shots_as_messages` identical across comparisons. To examine the paper-style batched-assistant structure, set it to true for every relevant arm in a separate workspace. No dictionary or example list is shortened to fit a model.

## 1. DGX Spark prerequisites

Run on the Spark, using its normal Linux/ARM64 environment. The GPU is used by the model server; Python retrieval/evaluation can run on the CPU.

```bash
nvidia-smi
uname -m
```

Install/start a current Ollama build using NVIDIA's Spark instructions if it is not already installed. Do not start a second server on a port already used by a system service.

- [NVIDIA DGX Spark playbooks](https://build.nvidia.com/spark)
- [Official Ollama Linux installation](https://docs.ollama.com/linux)
- [NVIDIA vLLM on DGX Spark](https://build.nvidia.com/spark/vllm)

The default model is now [`qwen3.8:27b`](https://ollama.com/library/qwen3.8), with a published 256K context window. Current-family alternatives include Gemma 4 31B/26B, Qwen3.6 35B-A3B, and Nemotron 3.5. See [model choices and CUDA setup](docs/MODELS_AND_CUDA.md) for sources, sizes, priorities and preset commands. These are candidates to evaluate on our development data; none has a measured ASL gloss advantage here yet.

After entering the program directory and completing Python setup below, start Ollama in a separate terminal with its port available:

```bash
bash scripts/start_ollama_cuda.sh
```

The launcher selects the NVIDIA device, disables Vulkan, enables Flash Attention, uses f16 KV cache, and allows one model/inference slot. If Ollama runs as a service, apply those environment settings to that service before the experiment. The native API explicitly requests context on every call. The model, cache and OS must fit in the Spark's available unified memory; a published context limit does not establish runtime fit.

From the client terminal:

```bash
ollama pull qwen3.8:27b
ollama pull all-minilm:latest
```

`gpu_policy: full` is the new native default. `doctor` checks NVIDIA visibility and Ollama allocation. Preflight checks full GPU placement before a large corpus request, and every scored response records placement again. The server must also report allocated context and honor `truncate: false` and `shift: false`; older servers that ignore these flags are refused. Inspect `ollama ps` for `100% GPU` and retain the server startup log showing CUDA. API allocation checks are not a CUDA profiler trace. See the linked guide for the distinction.

## 2. Program and data location

### Existing repository checkout

The program is published on `feat/dgx-signbank-experiments` in [pull request #15](https://github.com/sanaro99/sign-lang-gen/pull/15). In a clean Spark checkout, fetch and switch to that branch (or pull `main` after the PR is merged):

```bash
cd ~/sign-lang-gen
git fetch origin
git switch --track origin/feat/dgx-signbank-experiments
cd experiments/dgx_signbank
bash scripts/setup.sh
source .venv-dgx/bin/activate
```

`configs/ollama.yaml` expects these existing, locally licensed files under the generation repository:

```text
data/processed/asllrp_strat/example_pool.jsonl
data/processed/asllrp_strat/test.jsonl
data/signbank/asllvd_signs_2024_06_27.csv
data/signbank/rit_signs_2024_06_27.csv
data/signbank/signbank_translations_2026_08_02.json
```

Use the **original translations JSON**, not `.lexical.json`, a capped merged dictionary, or a file created by splitting English phrases into individual words. The full global builder normalizes target labels using Step 2, retains multiword English keys and all candidates, and never derives mappings from held-out reference glosses. Exact duplicate source texts and recording-collection overlap are rejected. Input pool/test glosses are preserved as supplied, to keep the frozen benchmark unchanged.

### Source archive copied without a repository

On the source computer, build a source-only archive:

```bash
python3 scripts/package_source.py --output /tmp/dgx_signbank-source.tar.gz
scp /tmp/dgx_signbank-source.tar.gz USER@SPARK:~/
```

On Spark:

```bash
cd ~
tar -xzf dgx_signbank-source.tar.gz
cd dgx_signbank
bash scripts/setup.sh
source .venv-dgx/bin/activate
mkdir -p private/asllrp_strat private/signbank
```

Transfer the two processed JSONL files to `private/asllrp_strat/` and the three Sign Bank files above to `private/signbank/`. Keep these local research files private; the source archive excludes data, keys, virtual environments, and outputs. Use `configs/portable-ollama.yaml` for this layout.

All relative paths resolve from the YAML file's directory. Set paths/model before `prepare`; changing experiment settings later requires a new workspace. API secrets, if needed for a server, go in the environment variable named by `api_key_env`; they are never placed in YAML or manifests.

## 3. Development stage before the final test

First run the [small-model Ollama dry run](docs/DRY_RUN.md) to check real model requests and the complete pipeline on synthetic inputs. It supports explicit CPU-only testing without research data. Keep its results separate from the development and final experiments below.

Recommended: carve a development test from whole **original pool** collections. This command does not read the final test file:

```bash
python -m dgx_signbank --config configs/ollama.yaml make-dev --fraction 0.20
```

It prints the generated config path (normally `work-qwen38/development/config.yaml`). Use that config in every subsequent stage for the development experiment:

```bash
python -m dgx_signbank --config work-qwen38/development/config.yaml prepare
python -m dgx_signbank --config work-qwen38/development/config.yaml index
python -m dgx_signbank --config work-qwen38/development/config.yaml preflight
python -m dgx_signbank --config work-qwen38/development/config.yaml plan
python -m dgx_signbank --config work-qwen38/development/config.yaml run-next
```

Inspect results and formatting before running the full matrix. The dev pool is smaller; do not compare its scores directly with the old final-test scores. The dev split holds out documents but does not add a new near-duplicate filter. Inspect its nearest-example similarities separately. The 643-item test has already informed earlier choices, so follow-up results there remain exploratory; additional frozen splits/new collections are needed for stronger confirmation.

## 4. Freeze and index the final experiment

For the repository layout:

```bash
python -m dgx_signbank --config configs/ollama.yaml prepare
python -m dgx_signbank --config configs/ollama.yaml index
```

For the standalone transferred folder, substitute `configs/portable-ollama.yaml` throughout.

`prepare` freezes private copies and hashes of pool, test, dictionary, and both prompts. `index` embeds all pool/query English strings with the same anonymization, then freezes vectors and selected example IDs. Exact cosine ranking uses NumPy instead of FAISS. An Ollama MiniLM model is a separately identified embedding implementation, not asserted bit-identical to the earlier Hugging Face model.

To use the original encoder instead, configure `embedding.backend: sentence_transformers`, `embedding.model: sentence-transformers/all-MiniLM-L6-v2`, and `embedding.device: cpu`. Install `sentence-transformers` in a separate compatible Linux environment; use NVIDIA's ARM64/PyTorch setup if ordinary wheels are unavailable. Supply an explicit Hugging Face `revision` for reproducibility. This optional dependency is not required by the default Ollama path. Freeze the same index for all arms.

## 5. Inspect the full request and preflight

```bash
python -m dgx_signbank --config configs/ollama.yaml render \
  --condition B --item 0 --output work-qwen38/rendered-B.json
python -m dgx_signbank --config configs/ollama.yaml doctor
python -m dgx_signbank --config configs/ollama.yaml preflight
```

The rendered private JSON contains the entire dictionary and the exact messages. Preflight finds the largest request by bytes in each arm, probes its actual prompt-token count, verifies server/model identity and allocated context, and reserves the full output budget. First, a corpus-free synthetic Ollama request deliberately exceeds a 512-token window and must receive a context-overflow error. Successful generation here means the server has not established the required rejection behavior, and preflight stops. All native requests send both truncation/shift flags as false; these fields are defined in [Ollama's request types](https://github.com/ollama/ollama/blob/main/api/types.go).

Ollama size probes generate only one token and are not scored. vLLM uses the server's `/tokenize` endpoint with the same template options as generation and checks its count against generation usage. Every real request also checks its actual token count; the largest-by-bytes probe is not assumed to be the largest-by-tokens request. A server may reject a later request; the program stops and records the failure.

If context verification fails, **do not remove dictionary entries to make it pass**. Fix server/model/context capacity or choose another supported model and start a fresh workspace. No-GPU execution on the development host does not establish that the model fits a Spark: run this preflight on the actual device.

## 6. Run one experiment at a time, as in the final repetition study

```bash
python -m dgx_signbank --config configs/ollama.yaml plan
python -m dgx_signbank --config configs/ollama.yaml status
python -m dgx_signbank --config configs/ollama.yaml run-next
```

`run-next` performs exactly one full condition/repetition. Default order is round 1 A/B/C/D, then round 2 A/B/C/D, then round 3 A/B/C/D. It checks hashes and live model identity before starting and checks identity again before marking the run complete. The plan pins that identity across all arms: refreshing preflight cannot substitute different weights into a comparison. A detected change during a run invalidates its provenance and prevents resume. Evaluation independently checks every completed run against the pin. Separate run directories and run IDs prevent latest-wins overwrites.

For an explicitly requested complete batch:

```bash
python -m dgx_signbank --config configs/ollama.yaml run-all
```

Or, after `prepare` and `index`, use:

```bash
bash scripts/run_matrix.sh configs/ollama.yaml
```

The batch stops on the first failure. Empty, multiline, length-limited or abnormal completions are preserved in raw responses and rejected; no sentence is silently skipped. A missing prediction is not counted as a successful run. Interruptions leave the saved exact prefix available for explicit resume:

```bash
python -m dgx_signbank --config configs/ollama.yaml run-next --resume
```

Resume checks settings, source snapshot, prepared data, dependencies and model identity. Do not change the model, temperature, prompt, dictionary or output budget to repair an existing run: create a new workspace for the changed experiment. A malformed final JSONL line after a disk/power failure is surfaced for inspection rather than silently discarded.

## 7. Evaluate

```bash
python -m dgx_signbank --config configs/ollama.yaml evaluate
```

Outputs under `work-qwen38/`:

```text
prepared/                  frozen private data, dictionary and prompts + hashes
index/                     embedding identity, vectors, example IDs + hashes
hardware.json              local NVIDIA/placement diagnostic (when doctor is run)
preflight.json             model identity, context/GPU-probe evidence
plan.json                  exact condition/repetition schedule
source_snapshot.zip        Python and prompt source used for these runs
runs/<run-id>/manifest.json
runs/<run-id>/predictions.jsonl
runs/<run-id>/raw_responses.jsonl
ledger.csv                 one row per run ID, including failures
backups/<run-id>.zip        local archive of each completed run
evaluation/runs.csv         complete runs only
evaluation/summary.csv      means and SD across complete repetitions
evaluation/report.json      copy floor, paired comparisons, exclusions, signatures
```

Scoring reports historical `sign_f1` and a separately versioned `sign_f1_fs_v2` diagnostic that preserves full fingerspelled words. This is a measurement change, not an automatic translation gain. Both retain lossy conventions for compounds and some grammatical markers; neither validates ASL quality. Score the copy floor and all arms under both metrics. BLEU-4 is SacreBLEU with `tokenize=none`, on a 0–1 scale; chrF is also 0–1. Signature and package versions are saved.

Paired comparisons average per-item F1 across repetitions and bootstrap recording collections, not individual correlated sentences. Corpus BLEU uses aligned n-gram sufficient statistics with the same sampled collections. Holm correction uses the full declared comparison family for each metric separately, including when only some arms are available. Output is marked `preliminary` until all planned jobs finish. Incomplete runs are excluded and listed, never substituted for complete rows. Small pilot samples/few documents still give weak inference; review intervals and failure counts, not only means.

## vLLM alternative

Use NVIDIA's **current tested recipe for your exact Spark/model/precision**. Do not install the repository's old x86/FAISS environment on ARM64 or guess a generic image that lacks Blackwell support. The recipe supplies the container/model/quantization options; this program consumes its OpenAI-compatible endpoint.

1. Start that server with the required context and record its model revision/container digest.
2. Copy its exact served model ID into `configs/vllm.yaml`.
3. Configure any required thinking-disabling `request_extra` using the selected model's documented template.
4. Run the same commands with `--config configs/vllm.yaml`.

The endpoint must expose `/models`, `/chat/completions` under the configured base URL and `/tokenize` at the server root. An arbitrary hosted chat API without tokenization is not silently treated as a verified vLLM server. Set `model_revision` to your pinned weights and container provenance; placeholders are refused. Stable model-card fields are compared; volatile creation times and permission UUIDs are excluded. Model/server configuration can remain mutable behind an unchanged model ID; the declared revision cannot independently prove what a remote server loaded. Keep the pinned deployment unchanged during the study.

## Verification and reuse

```bash
python -m pytest -q tests
python -m compileall -q dgx_signbank
```

Tests run against synthetic corpora and an actual local HTTP test server. They cover full-dictionary delivery, all candidates/phrases, metric distinctions, leakage/hash checks, model adapters, context overflow, complete-only evaluation, source snapshots, archives and explicit resume. No model downloads or GPU are needed for tests. Hardware/model execution on DGX Spark remains a separate check; this package has not been benchmarked on the user's Spark.

See `docs/DESIGN.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/VALIDATION.md`, `docs/MODELS_AND_CUDA.md`, and `dgx_signbank/legacy/SOURCES.json` for architecture, implementation scope, validation evidence and reused source hashes. Never upload `private/` or `work*/` with the source package.
