"""Gloss vocabulary constraint.

Zhang et al. constrained Module 1's output to the vocabulary of their word-gloss dictionary
(3,915 entries derived from the ASLLRP Sign Bank — Appendix B, Step 3). Two sources are
available here:

  - `build_gloss_vocab` — a POOL-DERIVED APPROXIMATION (our long-standing stand-in, used for
    ASLG-PC12 where no Sign Bank concept exists). Ceiling: only knows signs that happen to
    appear in the example pool.
  - `load_dictionary_vocab` — the real thing, once `scripts/build_gloss_dictionary.py
    --source signbank` has written a dictionary JSON from `data/aslgloss/data/signbank.py`
    (gap G5, closed 2026-07-29). Prefer this for asllrp/ncslgr runs.

A third loader, `load_gloss_dictionary`, reads the same dictionary JSON's `entries` field
(word -> candidate glosses) rather than its `vocab` field, for callers that inject per-sentence
gloss hints into the prompt instead of flagging OOV output after the fact.

Either way we FLAG out-of-vocabulary glosses rather than silently dropping them — the paper
handled 43 OOV words via fingerspelling, and OOV handling is one of our error-analysis categories.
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


def load_dictionary_vocab(path: str | Path) -> set[str]:
    """Load the permitted gloss vocabulary from a dictionary JSON's `vocab` list — written by
    `scripts/build_gloss_dictionary.py` from either source (corpus approximation or the real
    Sign Bank). Prefer the Sign Bank-sourced file for asllrp/ncslgr conditions once it exists."""
    return set(json.loads(Path(path).read_text(encoding="utf-8"))["vocab"])


def oov_tokens(gloss: str, vocab: set[str]) -> list[str]:
    """Tokens the model produced that are outside the permitted gloss vocabulary."""
    return [t for t in gloss.split() if t not in vocab and not t.startswith("fs-")]
