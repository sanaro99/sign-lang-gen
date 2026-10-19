# Current model families and CUDA on DGX Spark

Checked against official publisher/library pages on 2026-10-16. Model tags can change; the program pins the actual Ollama digest once a plan is created. These are candidates for our ASL gloss task. Published general benchmarks do not establish their BLEU or sign-F1 here.

## Priority for this project

| Candidate | Approximate Ollama download | Published context | Why test it | Preset |
|---|---:|---:|---|---|
| [Qwen3.8 27B](https://ollama.com/library/qwen3.8) | 18 GB | 256K | Current Qwen dense model; default starting point | `qwen38` |
| [Gemma 4 31B](https://ollama.com/library/gemma4) | 19–20 GB | 256K | Current Google dense family; useful independent model family | `gemma4dense` |
| [Qwen3.6 35B-A3B](https://build.nvidia.com/spark/open-webui/agent-ready-models) | 23–24 GB | 256K | NVIDIA's current Spark recommendation; 35B total, 3B active per token | `qwen36` |
| [Nemotron 3.5 Lightning 30B](https://ollama.com/library/nemotron-3.5-lightning) | 25 GB | 1M | Current NVIDIA MoE family, 3B active; efficiency comparison | `nemotron35` |
| [Nemotron 3.5 Super 120B](https://ollama.com/library/nemotron-3.5-super) | 80–90 GB | 1M | Large current-family experiment after smaller models pass | `nemotron35super` |

Sizes are approximate download sizes for the listed tags, not total runtime memory. The Spark's memory must also hold the KV cache, model runtime and OS. The newest Super release needs particular runtime validation. Its advertised 1M window does not establish that a 1M-token run fits a single Spark. All these presets start at 262,144 tokens and require full GPU placement. Use the smallest verified context that holds every intended prompt plus output, and freeze it across the corresponding comparison arms.

Additional controls remain available: `gemma4moe` (`gemma4:26b`, about 16–19 GB, 256K, about 4B active), `qwen35`, `qwen27`, `llama70`, and `gptoss120`. Older families are historical controls, not the primary shortlist. `gptoss120` requests `think: low` and an 8,192-token output budget because its reasoning controls differ from the other presets. The main Qwen/Gemma/Nemotron presets request `think: false`. Confirm the selected tag's actual supported controls using `/api/show` and preflight.

Run Qwen3.8 and Gemma 4 on the collection-held-out **development** split first, with the same retrieval settings. Add the efficient MoE candidates if throughput matters. Select using BLEU, both sign-F1 versions, output failures, latency and GPU memory. Freeze the chosen settings before the final matrix. A higher-capacity model or newer family does not guarantee a gloss-score increase.

## Create an independent model configuration

From the extracted program directory:

```bash
python -m dgx_signbank --config configs/portable-ollama.yaml make-model-config \
  --preset gemma4dense --output configs/gemma4dense.yaml
ollama pull gemma4:31b
python -m dgx_signbank --config configs/gemma4dense.yaml doctor
```

Replace the preset and output filename for another model. Input paths are preserved, and each output configuration gets its own workspace beside that configuration, such as `configs/work-gemma4dense/`. The command refuses to overwrite configurations. The default portable/repository configs already select Qwen3.8 27B and use `work-qwen38/` under the program root. Use the repository config as the base when the inputs remain in the repository's data folders.

After `doctor`, use the selected config for `make-dev`, `prepare`, `index`, `preflight`, `plan`, `run-next`/`run-all`, and `evaluate` as described in the main README. No model or research-data downloads are performed by the preset command.

## Where CUDA is used

The Python program orchestrates HTTP requests. Ollama's NVIDIA backend performs the expensive model computation with CUDA. A PyTorch import in the client would not move a remote HTTP request onto the GPU. [Ollama lists GB10 / DGX Spark support](https://docs.ollama.com/gpu).

Earlier hosted API experiments ran inference at their provider; our local client cannot establish their CUDA details. The original SentenceTransformer calls chose devices automatically without saving evidence. In the first DGX package, allocated context was checked but GPU placement was not. The updated package requires and records GPU placement.

On the Spark, start the server in a separate terminal, with its port available:

```bash
bash scripts/start_ollama_cuda.sh
```

This selects the NVIDIA GPU through `CUDA_VISIBLE_DEVICES` (default `0`), disables Vulkan, enables Flash Attention, allows one loaded model and one inference slot, and starts with `f16` KV cache. If Ollama already runs as a service, apply those environment settings to that service and restart it before the experiment. Starting another server on its port will fail. Environment variables in a Python-client terminal do not reconfigure a running service.

Check the server startup logs for its CUDA backend and the device. In another terminal:

```bash
nvidia-smi
python -m dgx_signbank --config configs/portable-ollama.yaml doctor
ollama ps
```

`doctor` requires local NVIDIA visibility, sends a tiny corpus-free request, checks allocated context and full GPU placement, and writes `hardware.json` in the workspace. It does not read the dataset. `ollama ps` should report `100% GPU`. Preflight checks placement with a tiny public request before the large corpus prompt. Every scored response checks placement again and saves its evidence.

The API check uses `size`/`size_vram`, matching [Ollama's processor display](https://docs.ollama.com/faq#how-can-i-tell-if-my-model-was-loaded-onto-the-gpu). CPU fallback, partial offload, missing fields and inconsistent fields fail under `gpu_policy: full`. Diagnostic alternatives are `any` or `allow_cpu`; changing policy requires a fresh workspace and the final experiment should keep `full`. On a remote endpoint, client-side `nvidia-smi` cannot verify server hardware, so `doctor` accepts only loopback endpoints. Device visibility and allocation checks are not a profiler trace proving which kernels ran; retain the server's CUDA startup log for that backend evidence.

Flash Attention helps long-context memory use. Keep `f16` KV cache for the initial quality comparison. If memory prevents the full dictionary from fitting, `q8_0` is a separate, explicitly recorded cache-precision experiment; use a fresh workspace and hold that precision across its arms. See [Ollama's cache and attention guidance](https://docs.ollama.com/faq). The launcher supports setting `OLLAMA_FLASH_ATTENTION=0` or another supported cache type before starting if the selected tested build requires it. Do not silently shorten the dictionary to get a run through.

The small NumPy retrieval index and metrics remain on CPU. Ollama chooses its embedding backend; this update specifically verifies generation placement. The existing optional SentenceTransformer encoder accepts `embedding.device: cuda` when used in a Linux/ARM64 PyTorch environment compatible with GB10; its frozen embedding identity remains separate from the default Ollama encoder. CUDA changes execution speed and capacity; quality gains need model/prompt experiments measured on the data.

Actual Spark installation and CUDA execution remain to be validated on the user's device. No GPU was available on the development host.

## Confirmed 128 GB experiment target

The selected first experiment uses one 128 GB Spark, Qwen3.8 27B, full GPU
placement, one loaded model/request, Flash Attention and f16 KV cache. Keep the
existing 262,144-token context for A/B/C/D: the complete local dictionary alone
measured 137,368 reference tokens, exceeding a 131,072-token window. See the
[128 GB run profile](../../../docs/DGX_SPARK_RUN_GUIDE.md#confirmed-128-gb-run-profile)
and [aggregate sizing audit](CONTEXT_SIZING_128GB.json).

The audit uses a pinned Hugging Face tokenizer/template for planning. The real
Ollama tokenizer, memory allocation and CUDA execution remain subject to on-device
doctor/preflight. The first measured runs determine runtime capacity and speed;
installed memory and download size alone do not establish either.
