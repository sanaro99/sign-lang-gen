"""Tests for scripts/build_gloss_dictionary.py's merged-source + placebo control (gap G5)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_gloss_dictionary import build_placebo  # noqa: E402

from aslgloss.data.signbank import SIGNBANK_FILES  # noqa: E402

requires_signbank = pytest.mark.skipif(
    not all(p.exists() for p in SIGNBANK_FILES),
    reason="Sign Bank CSVs not present locally (gated download)",
)


def test_placebo_is_a_derangement_and_preserves_list_length_within_buckets():
    # >= 2 words per candidate-list length (as at real dictionary scale) so the length
    # guarantee actually holds for every word, not just the words that happen to have a partner
    entries = {
        "cat": ["CAT"], "dog": ["DOG"],
        "run": ["RUN", "RUN_2"], "sit": ["SIT", "SIT_2"],
        "eat": ["EAT", "EAT_2", "EAT_3"], "go": ["GO", "GO_2", "GO_3"],
    }
    placebo = build_placebo(entries, seed=13)
    assert set(placebo) == set(entries)
    for word in entries:
        assert len(placebo[word]) == len(entries[word]), f"{word}: list length must match"
        assert placebo[word] != entries[word], f"{word}: must not keep its own real mapping"


def test_placebo_singleton_length_bucket_falls_back_without_length_guarantee():
    # "b" is the only word with a 2-item list -> no same-length partner exists; documents the
    # fallback rather than asserting an invariant that's impossible to satisfy here
    entries = {"a": ["A"], "b": ["B1", "B2"], "c": ["C"]}
    placebo = build_placebo(entries, seed=13)
    assert set(placebo) == set(entries)
    for word in entries:
        assert placebo[word] != entries[word]


def test_placebo_deterministic_for_same_seed():
    entries = {"a": ["A"], "b": ["B"], "c": ["C"], "d": ["D"]}
    assert build_placebo(entries, seed=13) == build_placebo(entries, seed=13)


def test_placebo_single_entry_returns_unchanged():
    # a derangement needs >= 2 items; single-word input has no valid swap partner
    assert build_placebo({"only": ["ONLY"]}) == {"only": ["ONLY"]}


@requires_signbank
def test_build_merged_covers_more_than_either_source_alone():
    from build_gloss_dictionary import build, build_merged

    from aslgloss.data.signbank import load_signbank

    pool_path = Path("data/processed/asllrp/example_pool.jsonl")
    if not pool_path.exists():
        pytest.skip("ASLLRP example pool not built locally")
    import json
    pool = [json.loads(ln) for ln in pool_path.read_text().splitlines() if ln.strip()]

    pool_word2gloss, _ = build(pool)
    signbank = load_signbank()
    entries, vocab, source_meta = build_merged(pool, top_k=3)

    assert set(pool_word2gloss) <= set(entries)
    assert set(signbank["entries"]) <= set(entries)
    assert len(entries) >= max(len(pool_word2gloss), len(signbank["entries"]))
    assert "source_pool" in source_meta and "source_signbank" in source_meta
    # Sign Bank wins ties: any word present in both sources uses the Sign Bank's candidates
    overlap = set(pool_word2gloss) & set(signbank["entries"])
    assert overlap, "expected pool and Sign Bank to share at least one word for this check"
    sample = next(iter(overlap))
    assert entries[sample] == signbank["entries"][sample][:3]
