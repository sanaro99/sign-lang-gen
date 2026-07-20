"""Gloss vocabulary constraint.

Zhang et al. constrained Module 1's output to the vocabulary of their word-gloss
dictionary (3,915 entries derived from ASLLRP). We approximate that with the
corpus-derived dictionary (`scripts/build_gloss_dictionary.py`) when one exists,
falling back to a vocabulary built from the example pool, and we FLAG
out-of-vocabulary glosses rather than silently dropping them — the paper handled
43 OOV words via fingerspelling, and OOV handling is one of our error-analysis
categories.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from ..data.loaders import Example


def load_gloss_dictionary(path: str | Path) -> dict[str, list[str]]:
    """Load the word->gloss `entries` from a `gloss_dictionary.json` written by
    `scripts/build_gloss_dictionary.py` (its `vocab` field equals the pool token set,
    so `build_gloss_vocab` stays the single source for OOV flagging)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))["entries"]


def build_gloss_vocab(examples: list[Example], min_count: int = 1) -> set[str]:
    """Build the permitted gloss vocabulary from the example pool (our stand-in for the paper's
    3,915-entry word-gloss dictionary). Tokens appearing at least `min_count` times are kept."""
    counts = Counter(tok for e in examples for tok in e.gloss.split())
    return {tok for tok, c in counts.items() if c >= min_count}


def oov_tokens(gloss: str, vocab: set[str]) -> list[str]:
    """Tokens the model produced that are outside the permitted gloss vocabulary."""
    return [t for t in gloss.split() if t not in vocab and not t.startswith("fs-")]
