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

_VOWELS = frozenset("aeiou")


def base_forms(word: str):
    """Yield candidate base forms of an English word, cheapest first (the word itself first).

    The Sign Bank is a sign INVENTORY: it lists ACCEPT, RUN, GO, BOOK but not accepted, running,
    went, books. Exact-string lookup therefore misses every inflected word in running text --
    measured on the reconstructed corpus, exact match covers 35.3% of the vocabulary and this
    backoff lifts it to 55.5% (Sign Bank alone) / 67.9% (corpus-derived dictionary).

    Over-generating is safe BY CONSTRUCTION: callers accept the first candidate that is actually
    a dictionary key, so a wrong guess simply never matches and cannot invent an entry. That is
    why this is a suffix heuristic rather than a real lemmatizer -- it buys most of the coverage
    with no new dependency and no risk of a confident wrong lemma.

    Irregulars (went -> GO, children -> CHILD) are NOT handled; they stay OOV.
    """
    w = word.lower()
    yield w
    if w.endswith(("'s", "s'")):
        yield w[:-2]
    if len(w) > 4 and w.endswith("ies"):
        yield w[:-3] + "y"
    if len(w) > 4 and w.endswith("ves"):
        yield w[:-3] + "f"
        yield w[:-3] + "fe"
    if len(w) > 3 and w.endswith("es"):
        yield w[:-2]
        yield w[:-1]
    if len(w) > 2 and w.endswith("s") and not w.endswith("ss"):
        yield w[:-1]
    if len(w) > 4 and w.endswith("ied"):
        yield w[:-3] + "y"
    if len(w) > 3 and w.endswith("ed"):
        yield w[:-2]
        yield w[:-1]
        if len(w) > 4 and w[-3] == w[-4] and w[-3] not in _VOWELS:
            yield w[:-3]                      # stopped -> stop
    if len(w) > 4 and w.endswith("ing"):
        yield w[:-3]
        yield w[:-3] + "e"                    # making -> make
        if len(w) > 5 and w[-4] == w[-5] and w[-4] not in _VOWELS:
            yield w[:-4]                      # running -> run
    if len(w) > 3 and w.endswith("ly"):
        yield w[:-2]
    if len(w) > 3 and w.endswith("er"):
        yield w[:-2]
        yield w[:-1]
        if len(w) > 4 and w[-3] == w[-4] and w[-3] not in _VOWELS:
            yield w[:-3]                      # bigger -> big
    if len(w) > 4 and w.endswith("est"):
        yield w[:-3]
        yield w[:-2]
        if len(w) > 5 and w[-4] == w[-5] and w[-4] not in _VOWELS:
            yield w[:-4]                      # biggest -> big


def lookup_word(word: str, entries: dict[str, list[str]]) -> list[str]:
    """Candidate glosses for an English word, falling back through `base_forms`.

    Returns [] when nothing matches -- the caller decides what OOV means (the paper fingerspells).
    """
    for candidate in base_forms(word):
        if candidate in entries:
            return entries[candidate]
    return []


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
    return set(json.loads(Path(path).read_text())["vocab"])


def oov_tokens(gloss: str, vocab: set[str]) -> list[str]:
    """Tokens the model produced that are outside the permitted gloss vocabulary."""
    return [t for t in gloss.split() if t not in vocab and not t.startswith("fs-")]
