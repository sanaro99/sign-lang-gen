# Experiment configs

One YAML fully describes one experimental condition. `scripts/run_experiment.py --config <file>`
runs it, and the manifest records the resolved config so a result is always traceable.

## Do not add a file just to change the model

Provider, model, seed and reasoning effort are all CLI overrides:

```bash
python scripts/run_experiment.py --config configs/asllrp_faithful_az.yaml \
    --provider azure_foundry --model llama-3-3-70b-instruct
```

The overrides do not mutate the tracked YAML, and the manifest records what actually ran.

**Why this matters.** Six of the files here are pure model variants of another file — identical
in every field except the `llm` block:

| condition | variants |
|---|---|
| `asllrp_faithful` | `_az` (gpt-5-mini), `_llama` |
| `asllrp_faithful_*_anon` | `_gptoss_anon`, `_llama_anon` |
| `baseline` | `_az`, `_llama` |
| `context_only` | `_az`, `_llama` |
| `context_plus_rag` | `_az`, `_llama` |
| `rag_only` | `_az`, `_llama` |

They are kept, not deleted: each one records a run that actually happened, and
`results/summary.csv` refers to them by name. Deleting them would orphan those rows. But **new**
model comparisons should use the flags.

`--reasoning-effort` exists because it was the last field that forced a duplicate: reasoning
families need their own vocabulary (`none` for gpt-oss, `minimal` for gpt-5), and without an
override a model swap could not be expressed on the command line alone.

## Naming

`<dataset>_<condition>[_<model>]`. The `condition` must match the `name:` field, because
`scripts/evaluate.py` groups and picks baselines by that name.
