"""Every shipped config must actually load.

Regression (2026-07-30, PR #4 review): `split` was removed from `ExperimentConfig`, but
`from_yaml` passes every top-level YAML key straight through as a kwarg, so a config with a
leftover `split:` line raised `TypeError` at load time. Five tracked configs still had it. A
config that fails to load is a config nobody can run -- catch it here, not in someone's terminal.
"""
from pathlib import Path

import pytest

from aslgloss.config import ExperimentConfig

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=[p.name for p in CONFIGS])
def test_every_shipped_config_loads(path):
    ExperimentConfig.from_yaml(path)
