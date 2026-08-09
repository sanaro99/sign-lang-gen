"""The annotation sample must enrich rare labels WITHOUT destroying recall estimation.

Two failure modes this guards, both of which would silently manufacture a conclusion:

1. A prefix slice (the old behaviour) leaves rare labels with a handful of positives -- the
   existing gold has 3-5 on three of four labels, so per-label precision moves in ~20-point steps
   and cannot adjudicate a prompt change.
2. Sampling PURELY by regex cue fixes (1) but biases the set toward positives a regex can see. A
   regex baseline scored on such a set looks near-perfect, and an LLM's recall on cue-invisible
   cases is unmeasurable because those cases were never eligible for annotation. The random
   stratum is what prevents this, so its existence is a tested invariant, not a convention.
"""
import pytest

from aslgloss.config import NMM_LABELS
from aslgloss.evaluation.nmm_sampling import (
    CUES, RANDOM_STRATUM, cue_labels, stratify_sample,
)

# Rubric NEGATIVE cases: the cues must over-fire on these (they are candidates a human rules out),
# because a cue that misses positives silently removes them from the annotation pool entirely.
RUBRIC_NEGATIVES = [
    ("conditional", "When I go to the park, I feel calm."),
    ("conditional", "I don't know if he left."),
    ("negation", "The council voted against the measure."),
    ("negation", "She was unhappy about the result."),
    ("wh_question", "Tell me where he went."),
]

RUBRIC_POSITIVES = [
    ("conditional", "If John eats spinach, he will get sick."),
    ("conditional", "Unless it rains, we will go."),
    ("negation", "Mother isn't sick today."),
    ("negation", "I have no pets."),
    ("wh_question", "Which college did Mary go to?"),
    ("yes_no_question", "Is mom sick?"),
]


def _corpus(n=600):
    """Mixed corpus: cue-bearing sentences plus plain declaratives no cue should match."""
    texts = [t for _, t in RUBRIC_POSITIVES + RUBRIC_NEGATIVES]
    texts += [f"The man walked to the store on day {i} and bought bread." for i in range(n)]
    return texts


def test_cues_fire_on_rubric_positives():
    for label, text in RUBRIC_POSITIVES:
        assert label in cue_labels(text), f"{label} cue missed a rubric positive: {text!r}"


def test_cues_are_deliberately_over_inclusive_on_rubric_negatives():
    """A cue that misses positives is far worse than one that over-fires: over-firing costs a
    human a moment's reading, missing removes the item from the pool with no trace."""
    for label, text in RUBRIC_NEGATIVES:
        assert label in cue_labels(text), (
            f"{label} cue does not reach {text!r}. It is a rubric NEGATIVE, so a human must "
            f"still see it -- otherwise the gold contains only easy negatives for this label."
        )


@pytest.mark.parametrize("text", [
    "The car didn't break down.",    # straight apostrophe
    "The car didn`t break down.",    # BACKTICK -- what ASLLRP transcripts actually use
    "The car didn’t break down.",   # curly
    "The car didn´t break down.",   # acute accent
])
def test_negation_cue_handles_every_apostrophe_the_corpus_uses(text):
    """Regression: the cue required a straight quote, but ASLLRP writes "didn`t" with a backtick
    (27 pool / 9 test sentences). Six test sentences were missed outright. Caught only because
    two of them turned up as negation positives in the random stratum."""
    assert "negation" in cue_labels(text), f"negation cue missed {text!r}"


def test_plain_declaratives_match_no_cue():
    assert cue_labels("The man walked to the store and bought bread.") == []


def test_sample_always_contains_a_random_stratum():
    rows, _ = stratify_sample(_corpus(), n=200)
    strata = {r["stratum"] for r in rows}
    assert RANDOM_STRATUM in strata, (
        "no random stratum -- per-label recall would be unmeasurable and a regex baseline "
        "scored on this set would be guaranteed to look better than it is"
    )


def test_random_stratum_sentences_really_match_no_cue():
    """The stratum label has to mean what it says, or reweighting is wrong."""
    rows, _ = stratify_sample(_corpus(), n=200)
    for r in rows:
        if r["stratum"] == RANDOM_STRATUM:
            assert cue_labels(r["source"]) == [], f"cue-matched sentence in random stratum: {r}"


def test_every_label_gets_candidates_when_the_corpus_has_them():
    rows, _ = stratify_sample(_corpus(), n=300, per_label=5)
    drawn = {r["stratum"] for r in rows}
    for label in NMM_LABELS:
        assert f"cue:{label}" in drawn, f"{label} got no candidates -- it will stay unadjudicable"


def test_stratum_counts_describe_the_corpus_not_the_sample():
    """Reweighting to a population estimate needs corpus-level stratum sizes; sample sizes alone
    are not sufficient."""
    corpus = _corpus()
    rows, counts = stratify_sample(corpus, n=100)
    assert counts[RANDOM_STRATUM] > len([r for r in rows if r["stratum"] == RANDOM_STRATUM])
    assert counts[RANDOM_STRATUM] == sum(1 for t in corpus if not cue_labels(t))


def test_sample_is_seeded_and_the_seed_actually_matters():
    corpus = _corpus()
    a = [r["source"] for r in stratify_sample(corpus, n=150, seed=7)[0]]
    assert a == [r["source"] for r in stratify_sample(corpus, n=150, seed=7)[0]]
    assert set(a) != set(r["source"] for r in stratify_sample(corpus, n=150, seed=99)[0])


def test_requesting_more_than_the_corpus_holds_returns_what_exists():
    corpus = _corpus(n=20)
    rows, _ = stratify_sample(corpus, n=10_000)
    assert len(rows) == len({" ".join(t.split()) for t in corpus})


def test_no_duplicate_sentences_in_a_sheet():
    """A sentence matching several cues must be drawn once, or an annotator labels it twice and
    the duplicate silently doubles its weight in the gold."""
    rows, _ = stratify_sample(_corpus(), n=300)
    sources = [r["source"] for r in rows]
    assert len(sources) == len(set(sources))


def test_random_fraction_cannot_be_disabled():
    """Zero would remove the only unbiased stratum -- refuse loudly rather than silently."""
    for bad in (0.0, 1.0, -0.1, 1.5):
        try:
            stratify_sample(_corpus(), n=100, random_fraction=bad)
        except ValueError:
            continue
        raise AssertionError(f"random_fraction={bad} was accepted")


def test_cue_labels_covers_every_nmm_label():
    assert set(CUES) == set(NMM_LABELS)
