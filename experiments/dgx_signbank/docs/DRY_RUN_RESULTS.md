# Real Ollama smoke: 2026-10-17

**Passed:** all four A/B/C/D arms completed, two synthetic test items per arm, eight predictions total. This is software validation, not an ASL result or a GPU benchmark.

| Setting | Recorded value |
|---|---|
| Server | Actual Ollama 0.40.5, temporary loopback service |
| Platform | Linux x86_64, CPU only, 512 MiB container RAM limit |
| Generation model | `qwen2.5:0.5b-instruct-q2_K` |
| Model digest | `fa66a85e7fe29fb1af484c97e9a366383004bb6e2ea6820743fb69ff07ff3f22` |
| Embedding model | `all-minilm:latest` via actual `/api/embed` requests |
| Context/output budget | 1,536 / 256 tokens |
| CPU permission | Explicit `--allow-cpu`; recorded allocation had zero GPU bytes |
| Weight loading | `use_mmap: true`, forwarded to normal and overflow-probe requests |
| Additional server settings | One model/slot; `LLAMA_ARG_CACHE_RAM=0`, `LLAMA_ARG_REPACK=0` |
| Inputs | Six synthetic pool sentences, two synthetic test sentences, thirteen synthetic dictionary entries |

Executed command, from the program directory after installing the two models:

```bash
python -m dgx_signbank smoke --allow-cpu \
  --base-url http://127.0.0.1:11435 \
  --model qwen2.5:0.5b-instruct-q2_K --num-ctx 1536 \
  --output work-smoke-mmap-20261017
```

Verified artifacts: a passed `smoke-report.json` with `research_result: false`; four complete run manifests with two predictions each; frozen inputs/index; the complete synthetic dictionary render; context/overflow evidence; source snapshot; raw responses; ledger; four backup archives; and evaluation results containing all four runs with no exclusions.

## Issues exposed before the Spark run

- The default 0.6B model and unqualified F16 tiny-model tag exceeded this host's RAM. Explicit quantization and memory-mapped weights were needed. Model download size alone did not establish runtime fit.
- This runtime's extra prompt RAM cache and CPU weight-repacking buffer also exceeded the limit. Their memory flags were checked against the installed runtime and disabled for this temporary CPU test service. These are not the research Spark defaults.
- A quantized 135M model loaded but echoed the English/Gloss template on multiple lines. The normal parser rejected it and preserved the raw response. A more capable 0.5B instruction model completed the smoke; parsing was not relaxed.
- OOM/process interruption can leave an incomplete `running` checkpoint. Only the explicit passed smoke report and complete manifests count as success. Earlier failed/incomplete directories were retained separately and are ignored by Git.

## Limits

No ASLLRP sentences or licensed Sign Bank files were used, uploaded or committed. The tiny synthetic dictionary was included in full. This does not verify full research-dictionary token capacity, research model quality, ARM64 installation, GB10 CUDA kernels, or the Spark's available memory. Run the chosen research model's `doctor` and full-data `preflight` on the Spark before scored experiments. Toy scores are intentionally not reported as research findings.
