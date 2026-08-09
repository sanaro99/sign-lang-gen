"""Embed the example pool and build the FAISS index (CONTRIBUTION 1).

With `retrieval.anonymize: true` in the config, pool sentences are name-anonymized
(names -> pronouns, Zhang et al. appendix) before embedding. Point `retrieval.index_path`
at a DISTINCT file (e.g. example_pool.anon.faiss) so the two index variants coexist.
"""
import argparse
import dataclasses
from pathlib import Path

from aslgloss.config import ExperimentConfig
from aslgloss.data.loaders import load_example_pool
from aslgloss.retrieval import build_index
from aslgloss.retrieval.anonymize import anonymize_text


def _check_pool_matches_split(cfg: ExperimentConfig) -> None:
    """Refuse to build an index from a pool that isn't this config's own split.

    `retrieval.pool_path` and `index_path` default to the ASLG-PC12 paths and every real config
    has to override them. A config with retrieval OFF has no reason to have overridden either, so
    running this script against one silently embeds the 20,000-sentence ASLG-PC12 pool and
    overwrites the shared `data/processed/example_pool.faiss` -- no error, plausible output, and
    the "index" bears no relation to the split the config names. Same failure class as the
    `dataset` vs `data_dir` mismatch in evaluate.py: a field that isn't required to agree with the
    actual split, failing quietly. (Hit live on 2026-08-09.)
    """
    if not cfg.retrieval.enabled:
        raise SystemExit(
            f"{cfg.name}: retrieval is disabled, so retrieval.pool_path / index_path are almost "
            f"certainly still the ASLG-PC12 defaults ({cfg.retrieval.pool_path}) rather than this "
            f"config's split ({cfg.data_dir}). Building from them would embed the wrong corpus and "
            f"overwrite the shared default index. Point this at a retrieval-enabled config."
        )
    pool_path, data_dir = Path(cfg.retrieval.pool_path), Path(cfg.data_dir)
    if data_dir not in pool_path.parents:
        raise SystemExit(
            f"{cfg.name}: retrieval.pool_path ({pool_path}) is not inside data_dir ({data_dir}). "
            f"The index would be built from a different split than the one this config evaluates "
            f"on -- which is leakage if the pool is larger, and a silent mismatch either way."
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    _check_pool_matches_split(cfg)
    pool = load_example_pool(cfg.retrieval.pool_path)
    if cfg.retrieval.anonymize:
        # Embed anonymized text; the pool file itself is untouched (shots keep original text).
        pool = [dataclasses.replace(e, text=anonymize_text(e.text)) for e in pool]
        print("Anonymization ON (names -> pronouns) for embeddings; "
              "ensure index_path differs from the un-anonymized index.")
    print(f"Embedding {len(pool)} examples with {cfg.retrieval.embedding_model} ...")
    build_index(pool, cfg.retrieval.embedding_model, cfg.retrieval.index_path,
                anonymize=cfg.retrieval.anonymize)
    print(f"Index written to {cfg.retrieval.index_path}")
    print("KATE (Liu et al. 2022): the embedding model matters. Try at least one alternative "
          "(e.g. all-mpnet-base-v2) and record both in the results table.")


if __name__ == "__main__":
    main()
