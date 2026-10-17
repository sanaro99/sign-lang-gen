# Small-model Ollama dry run

This checks the real HTTP/model path before running expensive experiments on DGX Spark. It creates a complete **synthetic** corpus and tiny synthetic dictionary. It does not use ASLLRP/Sign Bank research files or measure ASL quality. CPU mode is explicit and confined to this generated smoke configuration; the research configurations retain full-GPU enforcement.

From the repository:

```bash
cd experiments/dgx_signbank
bash scripts/setup.sh
source .venv-dgx/bin/activate
```

With a local Ollama service running:

```bash
ollama pull qwen3:0.6b
ollama pull all-minilm:latest
python -m dgx_signbank smoke --allow-cpu --output work-smoke-local
```

For a severely memory-limited CPU environment, an explicitly low-bit instruction model can be used with a smaller smoke-only context:

```bash
ollama pull qwen2.5:0.5b-instruct-q2_K
python -m dgx_signbank smoke --allow-cpu \
  --model qwen2.5:0.5b-instruct-q2_K --num-ctx 1536 \
  --output work-smoke-small
```

CPU smoke configs explicitly request memory-mapped model weights (`use_mmap: true`), including the overflow probe. In this Ollama 0.40.5 build and 512 MiB test container, the temporary CPU server also needed `LLAMA_ARG_CACHE_RAM=0` and `LLAMA_ARG_REPACK=0` to limit additional RAM allocations. Set these on the server before starting it, not in the client process. Ordinary laptops and the Spark should be measured separately. These are CPU smoke settings, not automatic changes to the research GPU configurations.

For example, start a separate CPU test service on a free loopback port in another terminal:

```bash
OLLAMA_HOST=127.0.0.1:11435 CUDA_VISIBLE_DEVICES=-1 OLLAMA_VULKAN=0 \
  OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 \
  LLAMA_ARG_CACHE_RAM=0 LLAMA_ARG_REPACK=0 ollama serve
```

Point both model pulls and the smoke client at that service (`OLLAMA_HOST=127.0.0.1:11435 ollama pull ...`; smoke `--base-url http://127.0.0.1:11435`). The extra flags depend on the selected server build. A model fitting in RAM may still fail the output contract. The smaller `smollm2:135m-instruct-q4_K_M` loaded in this environment but echoed the input on multiple lines; the parser correctly rejected it. The unqualified `smollm2:135m` tag is F16 and has a larger footprint. Context and formatting checks remain enabled; failures are preserved and reported.

The 0.6B model is an inexpensive software test model. Current-family research candidates are configured separately in the main README/model guide. The command does not install Ollama or download models automatically. If a model is already present, `ollama pull` need not download its layers again. Choose a new output directory for every smoke invocation; existing output directories are refused. Use `--base-url http://127.0.0.1:11435` for a service running on another port.

The default smoke uses one repetition of all four A/B/C/D arms, two test sentences, six pool examples and thirteen synthetic dictionary entries. It runs:

1. Input validation and frozen preparation.
2. Real MiniLM embedding requests, index construction and fixed example selection.
3. Exact rendering with the entire synthetic dictionary in the system message.
4. Model identity, context allocation and mandatory overflow-rejection checks.
5. Four separate real generation runs: eight scored model requests in total.
6. Prediction/raw-response files, manifests, checkpoints, source snapshots, backups and the ledger.
7. Complete-only BLEU/sign-F1 scoring and paired-bootstrap code paths.

Probe calls also execute but are not scored. A tiny model may generate invalid formatting; the normal parser rejects that, preserves its raw response and stops the smoke. It does not silently skip or trim output to force success.

Inspect `work-smoke-local/smoke-report.json`. Successful completion requires `status: passed`, `completed_runs: 4`, `predictions: 8`, and `research_result: false`. Detailed outputs live under `work-smoke-local/work/`. The CLI prints the scope of what passed and what remains unvalidated. Reports and synthetic outputs are ignored by Git.

For a GPU smoke on the Spark, use the same command without `--allow-cpu`. Then run the research configuration's `doctor` and full-dictionary `preflight` before starting the real matrix. A tiny synthetic smoke cannot establish that the full research dictionary fits the selected tokenizer/context, that ARM64/CUDA kernels work on GB10, or that a model produces good ASL glosses.

## Recorded execution

See [the recorded real run](DRY_RUN_RESULTS.md) for the working environment, result and issues exposed. Automated tests also exercise the smoke through a local HTTP test server, including explicit CPU opt-in, four-arm completion, full synthetic dictionary delivery, memory-mapping request options and no-overwrite behavior.
