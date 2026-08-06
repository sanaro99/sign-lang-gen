"""citation_form.py: building the core->citation-form index and snapping hypotheses onto it."""
from aslgloss.baseline.citation_form import build_citation_form_index, snap_hypothesis
from aslgloss.data.loaders import Example


def test_index_prefers_the_pools_most_frequent_form():
    pool = [
        Example(text="a", gloss="(25)WHY YOU"),
        Example(text="b", gloss="(25)WHY THERE"),
        Example(text="c", gloss="WHY NOT"),  # bare form appears once, decorated form twice
    ]
    index = build_citation_form_index(pool)
    assert index["why"] == "(25)WHY"


def test_index_counts_each_core_independently():
    pool = [
        Example(text="a", gloss="(25)WHY (S)BORN"),
        Example(text="b", gloss="(S)BORN WANT+"),
    ]
    index = build_citation_form_index(pool)
    assert index["why"] == "(25)WHY"
    assert index["born"] == "(S)BORN"
    assert index["want"] == "WANT+"


def test_index_skips_non_lexical_tokens():
    pool = [Example(text="a", gloss="IX-loc:i WHY .")]
    index = build_citation_form_index(pool)
    assert "IX-loc:i" not in index.values()
    assert index["why"] == "WHY"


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
