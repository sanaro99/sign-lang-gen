# Validation record

## Real Ollama follow-up: 2026-10-17

The real CPU-only Ollama smoke passed all four arms with eight predictions, using Qwen2.5 0.5B Q2_K and a 1,536-token context in this host's 512 MiB RAM limit. It exercised actual embeddings, generation, complete manifests, backups and scoring with synthetic data. See [DRY_RUN_RESULTS.md](DRY_RUN_RESULTS.md) for settings, artifact checks, the memory/formatting failures encountered and verification limits. This supersedes the initial statement below about no real generation being tested; DGX/ARM64/CUDA and full research-context execution remain unverified. The package suite now contains 43 tests.

## GPU and current-family update

The 2026-10-16 follow-up adds native full-GPU placement enforcement, evidence in preflight/predictions/manifests, a corpus-free local `doctor` diagnostic and independent model-config generation. The current suite passed **41 tests**. CPU fallback is rejected before a large corpus prompt; partial/missing/inconsistent placement is refused. Tests also cover current Qwen/Gemma/Nemotron tags, preserved data paths, configuration no-overwrite, and distinct workspaces even when configurations use the same filename in sibling folders. A bounded independent review reproduced that last collision in the first preset implementation; it was corrected and regression-tested.

The default is now Qwen3.8 27B with 262,144-token context in a fresh `work-qwen38/` workspace. Older Gemma 3/Qwen3.5 settings remain historical context, not the current recommendation. CUDA is performed by the local model server; this host had no NVIDIA tooling/GPU, so no physical GPU execution, runtime memory fit or new model scores are claimed. The historical validation record below applies to the initial implementation and unchanged metric/helpers.

Validated on the development host on 2026-10-16. Actual DGX Spark hardware, ARM64 dependency installation, downloaded model weights, available unified memory, and a real Ollama/vLLM generation have **not** been validated here. Run `preflight` on the Spark before any scored job. No scores from a newly generated model run are claimed.

## Automated checks

The package suite passed **26 tests**, including local HTTP integration tests from preparation through all four arms and evaluation. Dependencies were installed separately under `/tmp/dgx-signbank-test-deps`; the repository's preserved Windows environment was not used.

```bash
python -m pytest -q tests
python -m compileall -q dgx_signbank scripts tests
bash -n scripts/setup.sh scripts/run_matrix.sh
```

The suite covers full dictionary phrases/all candidates and unused entries in the actual request, lexical normalization, the historical fingerspelling bug and separate v2 diagnostic, exact retrieval and diverse static selection, collection/source leakage, frozen artifact/settings changes, allocated context, native overflow rejection, vLLM request/tokenizer template parity, stable model identity, completed-run identity checks, fixed comparison families, one-job scheduling, source snapshots, archives, strict output parsing, and explicit resume. Test-server responses establish adapter behavior, not compatibility with every model-server version.

## Private-data offline check

Preparation and prompt rendering with the current local files succeeded without model calls:

- Pool: 1,249 items; test: 643 items.
- Prepared dictionary: 5,917 English keys and 13,628 candidate assignments.
- The dictionary was not capped or filtered by the input sentence.
- A full-dictionary request with 50 example records occupied 374,083 UTF-8 bytes. This measurement used the first 50 pool records for an offline render; it does not establish server token count or GPU fit. Actual retrieved IDs are generated/frozen by `index`.

Raw/private outputs stay in ignored `work-real-data-smoke/` and are excluded from the source archive.

## Historical scorer compatibility

Re-scored all 643 predictions from `asllrp_strat_rag_20260910T223300Z`. BLEU-4, chrF, and historical sign-F1 matched the existing repetition ledger to its eight decimal places:

| Metric | Recomputed |
|---|---:|
| BLEU-4 | 0.12797805283102576 |
| chrF | 0.4211092964078988 |
| Historical sign-F1 | 0.6648736317264302 |
| FS-preserving v2 diagnostic | 0.6801011249409428 |

The last row changes measurement for the same predictions. It is not a model improvement or a direct comparison to an external paper's metric. SacreBLEU signature: `nrefs:1|case:mixed|eff:no|tok:none|smooth:exp|version:2.6.0`.

The three helper snapshots' original/snapshot hashes were verified, and each extracted function's AST was compared with its original. The current prompt was verified byte-for-byte against `prompts/asllrp_gloss.md` in the project.

## Independent review and corrections

A separate read-only reviewer found five material issues in the initial implementation. Each was reproduced in a failing test before correction:

1. Potential Ollama prompt truncation: every generation now sends `truncate: false` and `shift: false`. Preflight requires a synthetic oversized request to receive an explicit context-overflow error, refusing older servers that ignore those settings.
2. Model changes between conditions after refreshed preflight: the plan now pins model identity; preparation of a new receipt, generation and evaluation enforce it. A detected change during a run marks its provenance invalid and prevents resume.
3. Volatile vLLM model-card timestamps/permission UUIDs: identity now uses stable fields and an explicit user-supplied pinned revision/container provenance.
4. Different tokenization/generation templates: template options are forwarded, truncation overrides refused, and expected versus actual prompt counts checked.
5. Changing multiple-comparison family as runs finish: Holm uses the complete declared family; intermediate reports are marked preliminary.

The source packager uses an explicit allowlist. Its 37-file archive was extracted into a new `/tmp` directory outside the repository. All 26 tests, Python compilation, shell syntax checks and CLI help checks passed there on Python 3.11.2. Archive members were checked to exclude private inputs, CSV/JSONL/NumPy outputs, run archives, virtual environments and cached bytecode. Keep licensed data, exact prompts with corpus examples, run outputs and credentials out of publicly shared archives.
