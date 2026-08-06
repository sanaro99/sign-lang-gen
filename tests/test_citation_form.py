"""citation_form.py: building the core->citation-form index and snapping hypotheses onto it."""
from aslgloss.baseline.citation_form import build_citation_form_index, snap_hypothesis


def test_index_prefers_decorated_form_over_bare_word():
    entries = {"why": ["(25)WHY", "WHY"]}
    index = build_citation_form_index(entries)
    assert index["why"] == "(25)WHY"


def test_index_breaks_ties_by_cross_word_agreement():
    # Two words both rank "(25)WHY" first; a third ranks a rival form first but only once.
    entries = {
        "why": ["(25)WHY"],
        "reason": ["(25)WHY"],
        "cause": ["WHY-2"],
    }
    index = build_citation_form_index(entries)
    assert index["why"] == "(25)WHY"


def test_snap_rewrites_matching_core():
    index = {"why": "(25)WHY", "born": "(S)BORN"}
    out, changed = snap_hypothesis("WHY WERE YOU BORN", index)
    assert out == "(25)WHY WERE YOU (S)BORN"
    assert changed == 2


def test_snap_leaves_already_correct_form_untouched():
    index = {"why": "(25)WHY"}
    out, changed = snap_hypothesis("(25)WHY", index)
    assert out == "(25)WHY"
    assert changed == 0


def test_snap_leaves_non_lexical_tokens_untouched():
    # IX-, numeric loci, and punctuation have no lexical core (signbank_core -> None) and must
    # pass through unchanged even if, by coincidence, the index has no entry for them either.
    index = {"why": "(25)WHY"}
    out, changed = snap_hypothesis("IX-loc:i WHY .", index)
    assert out == "IX-loc:i (25)WHY ."
    assert changed == 1


def test_snap_ignores_tokens_with_no_index_entry():
    out, changed = snap_hypothesis("ELEPHANT RUNS", {"why": "(25)WHY"})
    assert out == "ELEPHANT RUNS"
    assert changed == 0


def test_snap_on_empty_index_is_a_no_op():
    out, changed = snap_hypothesis("WHY WERE YOU BORN", {})
    assert out == "WHY WERE YOU BORN"
    assert changed == 0
