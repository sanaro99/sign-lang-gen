# DGX Sign Bank experiments

User-approved scope: implement the reviewed global-dictionary experiment and controls as a portable Python program for DGX Spark, reusing the final project's experiment format and suitable methods. Implementation stays in this new directory; existing code, data, results, branches and environments remain untouched.

## Structure and behavior

- A standalone Python package runs from this folder. Runtime paths are resolved relative to the selected YAML config, so transfer to Spark does not retain Windows or workspace absolute paths.
- `prepare` validates and freezes processed pool/test records and constructs a complete, cleaned dictionary from ASLLVD/RIT CSVs plus the original Related English Words JSON. No top-k candidate cap, no English phrase splitting, no held-out-reference-derived mappings.
- `index` freezes normalized embedding vectors and selected example IDs. Default native Ollama embeddings avoid ARM64 FAISS/PyTorch installation; an optional sentence-transformers backend preserves the earlier encoder. NumPy exhaustive cosine search is exact at this corpus size. Anonymization is the existing implementation, applied symmetrically to queries/pool only.
- Four main arms A/B/C/D hold retrieval at 50 and cross current/minimal prompt with global dictionary off/on. Optional diverse static-eight/static-50/full-pool controls use the same model. No discourse-context, citation snapping, or per-word menus.
- Native Ollama generation explicitly sends `num_ctx` through `/api/chat`. vLLM/OpenAI-compatible generation uses its native tokenization endpoint for preflight. All providers preserve raw responses, reject empty/multiline/truncated outputs, and fail instead of silently skipping a test item.
- Native Ollama defaults to full GPU placement. Preflight rejects CPU fallback using a tiny public request before the large prompt; each scored response records actual allocation. A local NVIDIA/placement diagnostic and current-family model presets support Spark execution. CUDA kernels run inside Ollama; the Python orchestration and small NumPy index remain separate.
- `preflight` probes actual server context metadata and the largest planned request. It never silently truncates the dictionary. `render` saves an exact request without inference. `plan` freezes round/condition/repetition jobs; `run-next` executes one job; `run-all` is an explicit batch command. Failed jobs require explicit resume.
- Per-run immutable provenance, append-only predictions/raw responses, safe workspace/run locks, resumable jobs and a run-ID-keyed ledger follow the final repetition study. Preparation/code/config/model identities must remain consistent on resume. Partial runs never replace complete aggregate rows. Credentials are taken from environment variables and never logged.
- Evaluation reports BLEU-4 (tokenize=none), chrF, historical sign-F1 and a separately versioned fingerspelling-preserving diagnostic. The copy floor uses the same frozen retrieval. Paired comparisons average repeated F1 per item and resample recording collections; BLEU uses aligned corpus sufficient statistics. New metric values are not presented as generation improvements.
- Private data, prepared artifacts, exact requests, outputs and environments are ignored. A source-only transfer archive excludes them. Documentation explains separately transferring licensed local data and gives Spark setup, smoke, full-matrix, resume and evaluation commands.

## Reuse

Snapshot the project's MIT-licensed cleaning/anonymization and historical F1 functions with original-file hashes and license in a vendored subpackage. This keeps a copied program folder usable without installing the repository's Windows environment or eager ML imports. Preserve the current prompt byte-for-byte. Reuse the final prediction/manifest/ledger schema and round ordering pattern, but remove hard-coded paid-model names, budgets, paths, and old filtering bugs.

## Verification

Synthetic dictionary and corpus tests must prove all mappings are included, correct source/target cleaning, no held-out reference leakage, stable selections and cache provenance, separate metric versions, strict generation parsing, context-overflow rejection, complete-run evaluation and safe resume. A local fake HTTP server exercises preparation through evaluation without a GPU. A local private-data preparation/render smoke check does not generate or export research data. Hardware/model execution on DGX remains explicitly unverified until performed there.
