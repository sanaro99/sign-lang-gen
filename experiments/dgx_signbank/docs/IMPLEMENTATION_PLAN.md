# Implementation plan

1. Write failing tests for full dictionary construction, legacy/new metric distinction, and prompt invariants. Add portable data/config/I/O modules and snapshot the suitable existing helpers.
2. Add embedding/index preparation with NumPy cosine retrieval, symmetric anonymization, immutable data/config hashes and deterministic static controls. Test selection and provenance failures.
3. Add native Ollama and vLLM-compatible clients, exact prompt rendering, server/model identity and context preflight. Test actual HTTP wire shapes and invalid outputs using a fake server.
4. Add the explicit round plan, one-job/batch commands, append/checkpoint manifests, resume checks, locks and run ledger. Test interrupted jobs and no-overwrite behavior.
5. Add complete-only evaluation, copy floor, both sign-F1 versions, paired document bootstrap and summaries. Validate raw metrics against preserved historical runs where possible.
6. Add example configs, Spark scripts, synthetic fixtures, setup/run instructions and source-only packaging. Run unit/integration tests, compile/import/CLI checks and a real-data offline preparation/render check. Request an independent code review, resolve findings and rerun affected verification.
