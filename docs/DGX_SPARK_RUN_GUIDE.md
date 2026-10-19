# Run the full Sign Bank generation experiment on DGX Spark

Start here for the Spark visit. This is the runnable handoff for the standalone
program in `experiments/dgx_signbank/`: setup, data, first test, development run,
full comparison, and results to collect.

## What this experiment answers

Does putting the complete Sign Bank dictionary in the model's instructions help
gloss generation, and does the answer depend on prompt wording?

| Arm | Retrieved examples | Prompt | Full dictionary |
|---|---:|---|---|
| A | 50 | Current project prompt | Off |
| B | Same 50 | Current project prompt | On |
| C | Same 50 | Minimal prompt | Off |
| D | Same 50 | Minimal prompt | On |

The default plan runs A/B/C/D three times (12 jobs), one request at a time. The
index freezes the example selection for each input. This program generates gloss;
the separate [SignIR repository](https://github.com/sanaro99/signir) checks facts.
Schedule them separately so their models do not compete for Spark memory.

## Confirmed 128 GB run profile

The target Spark has **128 GB of unified memory**, shared by CPU, GPU and the
operating system. Use the existing quantized `qwen3.8:27b` configuration, one
loaded model and one generation request at a time. Keep Flash Attention enabled,
`f16` KV cache, `gpu_policy: full` and the **262,144-token context** across all
four arms. These are the initial settings to validate on the actual device.

The installed memory capacity and token context are different quantities. A
reference-tokenizer audit of the local inputs found:

| Sizing input | Reference prompt tokens | Including 2,048 output reserve |
|---|---:|---:|
| Full dictionary alone | 137,368 | Not a complete generation request |
| Current prompt, full dictionary, 50 long examples | 145,319 | 147,367 |
| Minimal prompt, full dictionary, 50 long examples | 144,590 | 146,638 |
| Optional full-pool stress condition | 201,459 | 203,507 |

This retains all 5,917 prepared English keys and 13,628 candidates. The 50-example
rows deliberately select long examples for sizing; they are not the frozen
retrieval selection or model-quality results. The
[aggregate audit](../experiments/dgx_signbank/docs/CONTEXT_SIZING_128GB.json)
records the frozen reference tokenizer and limits. No research text or dictionary
entries are included in it. Actual Ollama token counts and memory fit must still
pass the Spark preflight. A 131,072-token context is already too small for the
dictionary alone, so do not reduce it on the basis of the 128 GB capacity.

The [published Ollama tag](https://ollama.com/library/qwen3.8:27b) is an approximately
18 GB download; total runtime memory also includes caches and working buffers.
Start after the SignIR CUDA container exits, run the synthetic smoke, then the
development preflight and one development job. After inspecting those outputs,
finish development and the main A/B/C/D matrix. At the current 643-item main
split, 12 planned jobs produce **7,716 scored glosses** when every job completes.

If actual memory fit fails, release other models and inspect the server logs.
Use a fresh workspace for changed model/context/cache settings, keep those
settings identical across the corresponding arms, and retain the full dictionary.
Large 80–90 GB model downloads are outside this initial 128 GB run profile.

## 1. Before the visit

The machine owner can confirm Linux/ARM64, NVIDIA GPU visibility, available
system memory and disk space, internet access for model downloads, and whether
Ollama is already installed/running. Docker is used by SignIR; this guide uses
native Ollama. The research team brings the five licensed input files listed in
step 5. The first synthetic test needs none of those files.

On the Spark:

```bash
uname -m
nvidia-smi
free -h
df -h "$HOME"
python3 --version
ollama --version
```

Use Python 3.11 or newer and an Ollama build supporting the selected model, full
GPU placement reporting, and context-overflow rejection. Installation and ARM64
instructions are in the [official Ollama Linux guide](https://docs.ollama.com/linux).
The program's doctor/preflight checks the server's behavior before research runs.

## 2. Get the code and install the standalone runner

This GitHub repository is private. Use an account with repository read access
and GitHub authentication configured on the Spark before cloning. If Git reports
`Repository not found` or asks for a username, resolve that access first. A
browser link viewed while signed in does not grant access to another account.

The team can instead bring a source-only archive prepared on a machine that
already has the code. The
[source-archive instructions](../experiments/dgx_signbank/README.md#source-archive-copied-without-a-repository)
give the packaging command and the standalone `private/` data layout with
`configs/portable-ollama.yaml`. That route needs no GitHub login on the Spark;
use its directory/config commands rather than the repository paths below.

Use a fresh checkout of the published program:

```bash
git clone https://github.com/sanaro99/sign-lang-gen.git "$HOME/sign-lang-gen-spark"
cd "$HOME/sign-lang-gen-spark"
```

Install the standalone runner's Linux environment:

```bash
cd "$HOME/sign-lang-gen-spark/experiments/dgx_signbank"
bash scripts/setup.sh
source .venv-dgx/bin/activate
python -m dgx_signbank --help
```

All remaining client commands run from this directory with this environment
active. `setup.sh` installs the standalone requirements and runs its tests.
The old root-project environment and FAISS installation are unnecessary here.

## 3. Start or verify Ollama

If port 11434 is free, open **terminal A** and start the provided server launcher:

```bash
cd "$HOME/sign-lang-gen-spark/experiments/dgx_signbank"
bash scripts/start_ollama_cuda.sh
```

Leave terminal A open. The script requests NVIDIA CUDA, Flash Attention, one
loaded model/inference slot and the configured large context. Its startup log
should identify CUDA. If an existing Ollama service owns port 11434, use that
service with the settings below; do not launch a second server on its port.
Server settings belong to the server/service process.

For an existing systemd installation, the machine owner can open its override:

```bash
sudo systemctl edit ollama
```

Add these settings, matching `scripts/start_ollama_cuda.sh`:

```ini
[Service]
Environment="CUDA_VISIBLE_DEVICES=0"
Environment="OLLAMA_VULKAN=0"
Environment="OLLAMA_NUM_PARALLEL=1"
Environment="OLLAMA_MAX_LOADED_MODELS=1"
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=f16"
Environment="OLLAMA_CONTEXT_LENGTH=262144"
```

Then reload/restart that service and inspect its startup log:

```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
sudo journalctl -u ollama -n 80 --no-pager
```

Record CUDA backend messages; the later doctor/preflight verifies model placement
and allocated context. If the server is managed another way, set these same
variables in that server's environment. The official
[service customization instructions](https://docs.ollama.com/linux#customizing)
describe the systemd override.

In **terminal B**:

```bash
cd "$HOME/sign-lang-gen-spark/experiments/dgx_signbank"
source .venv-dgx/bin/activate
curl -fsS http://127.0.0.1:11434/api/version
ollama pull all-minilm:latest
ollama pull qwen3:0.6b
```

The 0.6B model is for the first synthetic test. The research config selects
`qwen3.8:27b`; pull that model before step 6. Model downloads and the server can be
reused across sessions.

## 4. First test: synthetic inputs on the GPU

```bash
python -m dgx_signbank smoke --output work-smoke-spark-01
cat work-smoke-spark-01/smoke-report.json
```

This uses a tiny synthetic dictionary, six pool examples and two test sentences.
Expected success fields: `status: passed`, `completed_runs: 4`, `predictions: 8`
and `research_result: false`. It exercises real embedding/generation requests,
context checks, all four arms and scoring. GPU enforcement stays on because
`--allow-cpu` is absent. Model-format failures are preserved and stop the test.

This establishes neither research-model capacity nor gloss quality. The full
dictionary is tested by the next stage's preflight.
Each smoke invocation requires a new output directory. If this attempt fails,
inspect `work-smoke-spark-01/smoke-report.json`, resolve the cause and rerun with
`--output work-smoke-spark-02`; do not overwrite the failed attempt.

## 5. Put the research inputs in place

The team supplies these files locally under the fresh repository:

```text
sign-lang-gen-spark/data/processed/asllrp_strat/example_pool.jsonl
sign-lang-gen-spark/data/processed/asllrp_strat/test.jsonl
sign-lang-gen-spark/data/signbank/asllvd_signs_2024_06_27.csv
sign-lang-gen-spark/data/signbank/rit_signs_2024_06_27.csv
sign-lang-gen-spark/data/signbank/signbank_translations_2026_08_02.json
```

These are existing licensed inputs, excluded from Git. Use the original
phrase-to-candidates translations JSON. The experiment retains all prepared
dictionary entries and candidates; it does not build a smaller per-sentence menu.

`configs/ollama.yaml` already points to this layout. Check it before preparing:

```bash
cat configs/ollama.yaml
ollama pull qwen3.8:27b
```

Choose any model, path, repetition or context changes before preparation. The
default workspace is `work-qwen38/`; changed studies need a fresh workspace.
Model alternatives and their configuration commands are in
[model/CUDA setup](../experiments/dgx_signbank/docs/MODELS_AND_CUDA.md).

## 6. Run a development experiment first

Create development data from whole collections in the original example pool:

```bash
python -m dgx_signbank --config configs/ollama.yaml make-dev --fraction 0.20
```

With the unchanged default config, this writes
`work-qwen38/development/config.yaml`. If a different workspace was selected,
use the config path printed by `make-dev` in the following commands:

```bash
python -m dgx_signbank --config work-qwen38/development/config.yaml prepare
python -m dgx_signbank --config work-qwen38/development/config.yaml index
python -m dgx_signbank --config work-qwen38/development/config.yaml doctor
python -m dgx_signbank --config work-qwen38/development/config.yaml preflight
python -m dgx_signbank --config work-qwen38/development/config.yaml plan
python -m dgx_signbank --config work-qwen38/development/config.yaml run-next
```

`make-dev` runs once per workspace. On a later session reuse the generated config
and continue below, rather than recreating the development directory.

`run-next` completes one condition/repetition. Development outputs live under
`work-qwen38/development/work/`, with the same result-file layout as step 8.
Check its predictions, GPU
placement, token counts and raw responses. After that inspection, finish the
development matrix and evaluate it:

```bash
python -m dgx_signbank --config work-qwen38/development/config.yaml run-all
python -m dgx_signbank --config work-qwen38/development/config.yaml evaluate
```

To resume an interrupted development job specifically:

```bash
python -m dgx_signbank --config work-qwen38/development/config.yaml run-next --resume
```

Preflight must verify full GPU placement and that the complete dictionary plus
examples and output reserve fit the real context budget. It deliberately tests
overflow rejection. If this fails, resolve model/server capacity before research
generation; do not trim the dictionary or disable the checks to obtain a score.

## 7. Freeze and run the main comparison

Once development inspection is satisfactory, use the original config for the
separate main workspace:

```bash
python -m dgx_signbank --config configs/ollama.yaml prepare
python -m dgx_signbank --config configs/ollama.yaml index
python -m dgx_signbank --config configs/ollama.yaml doctor
python -m dgx_signbank --config configs/ollama.yaml preflight
python -m dgx_signbank --config configs/ollama.yaml plan
python -m dgx_signbank --config configs/ollama.yaml status
python -m dgx_signbank --config configs/ollama.yaml run-next
```

Inspect the first job. Then run all remaining planned jobs and score them:

```bash
python -m dgx_signbank --config configs/ollama.yaml run-all
python -m dgx_signbank --config configs/ollama.yaml evaluate
```

The default schedule has 12 jobs (four arms times three repetitions). Runtime is
measured on the Spark; no completion time is assumed. Zero-temperature repeats
can be identical. The earlier 643-item test informed prior choices, so results
on that split remain exploratory rather than a new untouched confirmation.

## 8. Read and return the results

All main outputs are under `experiments/dgx_signbank/work-qwen38/`:

| File | What to use it for |
|---|---|
| `evaluation/summary.csv` | Metric means and variation across complete repetitions |
| `evaluation/report.json` | Copy baseline, paired comparisons, uncertainty and exclusions |
| `evaluation/runs.csv` | Per-run scores |
| `ledger.csv` | Completed/failed jobs and provenance |
| `runs/<run-id>/predictions.jsonl` | Exact generated glosses |
| `runs/<run-id>/raw_responses.jsonl` | Raw outputs and runtime evidence |
| `hardware.json`, `preflight.json`, `plan.json` | Hardware/context checks, frozen model identity and schedule |
| `backups/<run-id>.zip` | Per-run local archives |

Compare B versus A and D versus C to inspect dictionary effects. A versus C and
B versus D inspect prompt effects. Read differences against the copy baseline,
uncertainty and failure counts; a positive BLEU/sign-F1 change does not establish
ASL grammaticality. Incomplete jobs are listed/excluded and a partial study is
marked preliminary.

Return the complete workspace and the Git revision (`git rev-parse HEAD`) through
the agreed research storage. The workspace contains corpus text, so it remains
private. Keep the preparation/index files, manifests and raw outputs with scores.
Afterward, unload this model through the same Ollama service before starting
SignIR:

```bash
ollama stop qwen3.8:27b
ollama ps
```

## Resume and troubleshooting

Continue an interrupted/failed job explicitly, with unchanged files and settings:

```bash
python -m dgx_signbank --config configs/ollama.yaml run-next --resume
```

Repeat `run-next` for the remaining jobs, or use `run-all` after the interrupted
job completes. A changed model/config/source needs a fresh workspace.

| Symptom | Next action |
|---|---|
| Port 11434 already in use | Use the existing owner-configured service; do not start another on that port |
| Research input missing | Restore the five authorized files to the documented layout |
| CPU/partial model placement | Release other models and correct the NVIDIA/server setup before proceeding |
| Full-dictionary context overflow or unsupported truncation flags | Use a compatible server/model/context configuration in a fresh workspace |
| Empty, multiline or truncated output | Inspect the preserved raw response; the failed job is not a valid score |
| Model identity changed | Preserve the old workspace and prepare a new study |

For implementation details and alternate portable/vLLM layouts, use the
[experiment README](../experiments/dgx_signbank/README.md). For the documented
synthetic CPU check, use [dry-run instructions](../experiments/dgx_signbank/docs/DRY_RUN.md).
CUDA behavior and full-dictionary fit still need the Spark preflight.
