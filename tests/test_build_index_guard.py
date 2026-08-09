"""build_index.py must refuse a pool that isn't the config's own split.

`retrieval.pool_path`/`index_path` default to the ASLG-PC12 paths, so a config that never
overrode them (any config with retrieval off) silently embeds the 20,000-sentence ASLG-PC12 pool
and overwrites the shared `data/processed/example_pool.faiss`. Nothing errors, the output looks
right, and the resulting index has nothing to do with the split the config names. Hit live on
2026-08-09 while building the index for the stratified split.
"""
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from aslgloss.config import ExperimentConfig  # noqa: E402
from build_index import _check_pool_matches_split  # noqa: E402


def _cfg(**retrieval):
    cfg = ExperimentConfig(name="t", data_dir="data/processed/asllrp_strat")
    for k, v in retrieval.items():
        setattr(cfg.retrieval, k, v)
    return cfg


def test_refuses_when_retrieval_is_disabled():
    # The exact live case: a retrieval-off config still carries the ASLG-PC12 default paths.
    with pytest.raises(SystemExit, match="retrieval is disabled"):
        _check_pool_matches_split(_cfg(enabled=False))


def test_refuses_a_pool_from_a_different_split():
    with pytest.raises(SystemExit, match="not inside data_dir"):
        _check_pool_matches_split(
            _cfg(enabled=True, pool_path="data/processed/asllrp_paper/example_pool.jsonl")
        )


def test_accepts_a_pool_inside_the_configs_own_split():
    _check_pool_matches_split(
        _cfg(enabled=True, pool_path="data/processed/asllrp_strat/example_pool.jsonl")
    )


def test_every_retrieval_enabled_config_in_the_repo_passes_the_guard():
    """The guard is worthless if it rejects the configs the project actually runs."""
    checked = 0
    for path in sorted((REPO_ROOT / "configs").glob("*.yaml")):
        cfg = ExperimentConfig.from_yaml(path)
        if not cfg.retrieval.enabled:
            continue
        checked += 1
        _check_pool_matches_split(cfg)  # raises SystemExit on mismatch
    assert checked > 0, "no retrieval-enabled configs found -- test is not exercising anything"
