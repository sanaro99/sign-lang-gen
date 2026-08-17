"""Sign-selection F1 is the primary gloss metric, so its properties are contractual.

Two of these tests encode LIMITATIONS rather than capabilities (order-blindness,
decoration-blindness). They are here so the limitations are visible and cannot be quietly
"fixed" into something the reported numbers no longer describe -- a change that made the metric
order-sensitive would invalidate every sign-F1 figure and every copy floor in docs/decision_log.md.
"""
import pytest

from aslgloss.evaluation.sign_selection import (
    copy_floor, cores, lexical_core, order_score, sentence_order_score,
    sentence_sign_prf, sign_selection_f1,
)


@pytest.mark.parametrize("token,expected", [
    ("(S)BORN", "BORN"),
    ("(25)WHY", "WHY"),
    ("(1h)(25)WHY", "WHY"),      # stacked handshape prefixes
    ("MOTHER+FATHER", "MOTHER"),  # compound -> head
    ("NONE/NOTHING", "NONE"),     # alternates -> first
    ("AGE-THREE", "AGE"),
    ("IX:i", "IX"),
    ("TOTAL_2", "TOTAL"),
    ("fs-JOHN", "JOHN"),
    ("#NO", "NO"),
])
def test_lexical_core_strips_asllrp_decoration(token, expected):
    assert lexical_core(token) == expected


def test_prosody_tokens_have_no_lexical_core():
    # No sign to select, and not producible from English text -- must not be counted either way.
    assert lexical_core('"gesture"') is None


def test_cores_drops_non_lexical_tokens():
    assert cores('(S)BORN "gest" IX:i') == ["BORN", "IX"]


def test_identical_gloss_scores_one():
    assert sentence_sign_prf("MOTHER SICK", "MOTHER SICK")[2] == pytest.approx(1.0)


def test_metric_is_order_blind_BY_DESIGN():
    """A DOCUMENTED LIMITATION, not a bug: ASL order is freer than the single reference implies,
    so order is scored by the secondary metrics (BLEU-4, chrF) instead. If this test starts
    failing, the metric changed meaning and every reported sign-F1 and copy floor is stale."""
    assert sentence_sign_prf("A B C", "C B A")[2] == pytest.approx(1.0)


def test_metric_is_decoration_blind_BY_DESIGN():
    """Also documented: citation form is a notation convention, not a translation decision. This
    is exactly why the citation-form snap is nearly invisible here."""
    assert sentence_sign_prf("(25)WHY", "WHY")[2] == pytest.approx(1.0)


def test_repeated_signs_are_counted_as_a_multiset():
    """Set semantics would let one BOOK satisfy a reference needing two."""
    p, r, _ = sentence_sign_prf("BOOK", "BOOK BOOK")
    assert p == pytest.approx(1.0)
    assert r == pytest.approx(0.5)


def test_empty_hypothesis_scores_zero_rather_than_being_skipped():
    """Dropping empty predictions from the average would flatter a system that fails to answer."""
    assert sentence_sign_prf("", "MOTHER SICK")[2] == 0.0
    out = sign_selection_f1(["", "MOTHER"], ["MOTHER SICK", "MOTHER"])
    assert out["n"] == 2
    assert out["f1"] == pytest.approx(0.5)


def test_average_is_over_sentences_not_pooled_over_tokens():
    """Sentence-averaging is what makes a paired t-test valid on this metric; token-pooling would
    let one long sentence dominate and forfeit that."""
    hyps = ["A", "X X X X X X X X"]
    refs = ["A", "Y Y Y Y Y Y Y Y"]
    # Sentence-averaged: (1.0 + 0.0)/2. Token-pooled would be 1/9.
    assert sign_selection_f1(hyps, refs)["f1"] == pytest.approx(0.5)


def test_per_sentence_scores_are_returned_for_paired_testing():
    out = sign_selection_f1(["A B", "C"], ["A B", "D"])
    assert out["per_sentence_f1"] == [pytest.approx(1.0), pytest.approx(0.0)]


def test_misaligned_lists_raise_rather_than_silently_zipping_short():
    with pytest.raises(ValueError):
        sign_selection_f1(["A", "B"], ["A"])


def test_empty_input_does_not_crash():
    assert sign_selection_f1([], [])["n"] == 0


class _FakeEmbedder:
    """Deterministic stand-in: one-hot on first character, so nearest-neighbour is predictable."""
    def encode(self, texts, **kw):
        import numpy as np
        v = np.zeros((len(texts), 27), dtype="float32")
        for i, t in enumerate(texts):
            v[i, (ord(t[0].lower()) - 97) % 27] = 1.0
        return v


def test_copy_floor_retrieves_the_nearest_pool_gloss():
    out = copy_floor(
        test_texts=["apple story", "banana story"],
        test_glosses=["APPLE", "BANANA"],
        pool_texts=["apricot tale", "blueberry tale"],
        pool_glosses=["APPLE", "BANANA"],
        embedder=_FakeEmbedder(),
    )
    assert out["hypotheses"] == ["APPLE", "BANANA"]
    assert out["sign_f1"] == pytest.approx(1.0)


def test_copy_floor_is_not_trivially_perfect():
    """A floor that always scores 1.0 would be a broken test fixture, not a floor."""
    out = copy_floor(
        test_texts=["apple story"], test_glosses=["ORANGE"],
        pool_texts=["apricot tale"], pool_glosses=["APPLE"],
        embedder=_FakeEmbedder(),
    )
    assert out["sign_f1"] == 0.0


# --- order score -------------------------------------------------------------
# The companion to sign-F1's deliberate order-blindness (see the module docstring above).
# These tests pin the property that makes the pair meaningful: the order score must move ONLY
# when sequencing changes, never when selection does. If it ever responds to selection, the two
# metrics stop decomposing and reporting both becomes double-counting rather than a decomposition.

def test_order_score_is_one_for_correct_order():
    assert sentence_order_score("A B C", "A B C") == 1.0


def test_order_score_falls_when_signs_are_reordered():
    # Same multiset, fully reversed: LCS of (C,B,A) against (A,B,C) is 1 of 3.
    assert sentence_order_score("C B A", "A B C") == pytest.approx(1 / 3)
    assert sentence_order_score("A C B", "A B C") == pytest.approx(2 / 3)


def test_order_score_ignores_signs_only_one_side_has():
    # Selection errors belong to sign-F1. Adding a wrong sign, or missing a right one, must not
    # move the order score as long as the shared signs stay correctly sequenced.
    assert sentence_order_score("A Q B", "A B C") == 1.0
    assert sentence_order_score("A B", "A B C") == 1.0


def test_order_score_is_decoration_blind_like_sign_f1():
    assert sentence_order_score("(25)A B", "A:i B") == 1.0


def test_order_score_is_none_when_no_signs_are_shared():
    # Not 0.0: there is no ordering to judge, and scoring it 0 would fold a selection failure
    # into the order metric -- the exact conflation this metric exists to undo.
    assert sentence_order_score("X Y", "A B C") is None


def test_order_score_excludes_unscorable_sentences_from_the_average():
    r = order_score(["A B C", "X Y", "A C B"], ["A B C", "A B C", "A B C"])
    assert r["n_scored"] == 2          # the no-overlap sentence is skipped,
    assert r["n_total"] == 3           # but the caller can still see it was skipped,
    assert r["order"] == pytest.approx((1.0 + 2 / 3) / 2)


def test_order_score_rejects_misaligned_inputs():
    with pytest.raises(ValueError):
        order_score(["A"], ["A", "B"])
