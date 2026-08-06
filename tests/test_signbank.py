"""Tests for the ASLLRP Sign Bank loader (gap G5): normalization + real-file sanity checks."""
import pytest

from aslgloss.data.signbank import SIGNBANK_FILES, load_signbank, signbank_core

_HAS_SIGNBANK = all(p.exists() for p in SIGNBANK_FILES)
requires_signbank = pytest.mark.skipif(
    not _HAS_SIGNBANK, reason="Sign Bank CSVs not present locally (gated download)"
)


# ---------- signbank_core: synthetic edge cases ----------

def test_strips_single_leading_parenthetical():
    assert signbank_core("(1)CHEAT") == "cheat"
    assert signbank_core("(elbow)CHEAT") == "cheat"


def test_strips_multiple_leading_parentheticals():
    assert signbank_core("(1h)(nd-flat-O)ABOUT") == "about"


def test_strips_numbered_variant_suffix():
    assert signbank_core("TOTAL_2") == "total"
    assert signbank_core("(A)BLUSH-BRUSH_3") == "blush"


def test_takes_first_alternate_or_compound_part():
    assert signbank_core("NOW+DAY") == "now"
    assert signbank_core("ADVISE/INFLUENCE") == "advise"


def test_known_letter_prefixes_stripped():
    assert signbank_core("fs-J-O-H-N") == "john"
    assert signbank_core("ns-GREECE_2") == "greece"


def test_whole_word_fingerspelling_keeps_a_distinct_core_per_word():
    # Regression: these must NOT all collapse to "fs" via the generic hyphen-compound rule --
    # that bug made every fingerspelled word in the corpus indistinguishable from every other.
    assert signbank_core("fs-HANGUPS") == "hangups"
    assert signbank_core("fs-RIT") == "rit"
    assert signbank_core("fs-IS") == "is"
    assert signbank_core("fs-HANGUPS") != signbank_core("fs-RIT")


def test_non_lexical_tokens_return_none():
    assert signbank_core("IX-honorific:i") is None
    assert signbank_core('(V)5"pause"') is None


def test_plain_label_unchanged():
    assert signbank_core("ANGRY") == "angry"
    assert signbank_core("CALCULUS") == "calculus"


# ---------- real Sign Bank files: sanity checks (skip if not present locally) ----------

@requires_signbank
def test_load_signbank_shape_and_scale():
    d = load_signbank()
    assert set(d) == {"entries", "vocab", "meta"}
    # sanity check against the paper's reported 3,915-entry dictionary (Appendix B) — same
    # ballpark, not exact, since we don't reproduce the paper's own cleaning pass
    assert 3000 < len(d["vocab"]) < 4500
    assert d["meta"]["source"].startswith("AUTHORITATIVE")


@requires_signbank
def test_load_signbank_finds_common_words():
    d = load_signbank()
    for word in ("college", "angry", "total"):
        assert word in d["entries"], f"expected {word!r} to have a Sign Bank entry"


@requires_signbank
def test_load_signbank_entries_are_ranked_and_real_labels():
    d = load_signbank()
    labels = d["entries"]["total"]
    assert labels, "TOTAL family should have at least one label"
    assert all(lbl in d["vocab"] for lbl in labels)
