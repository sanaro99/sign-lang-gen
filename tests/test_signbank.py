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


# --- "Related English Words" translation field (2026-08-03) ---------------------------

def test_english_keys_splits_phrases_and_drops_parentheticals():
    from aslgloss.data.signbank import english_keys
    assert english_keys("air conditioner") == ["air", "conditioner"]
    assert english_keys("all of them") == ["all", "of", "them"]
    assert english_keys("bill (money)") == ["bill"]
    assert english_keys("don't") == ["don't"]
    assert english_keys("") == []


def test_load_signbank_translations_reads_the_harvest(tmp_path):
    """Rows without related_english_words are skipped -- classifiers, name signs and spatial
    indices genuinely have no standalone English equivalent, so that is expected, not a failure."""
    from aslgloss.data.signbank import load_signbank_translations
    raw = tmp_path / "h.jsonl"
    raw.write_text(
        '{"variant_id":1,"variant_label":"ASK","related_english_words":["ask","inquire"]}\n'
        '{"variant_id":2,"variant_label":"ASK_2","related_english_words":["ask","query"]}\n'
        '{"variant_id":3,"variant_label":"DCL:1","related_english_words":[]}\n'
        '{"variant_id":4,"variant_label":"","related_english_words":["ignored"]}\n',
        encoding="utf-8")
    t = load_signbank_translations(raw)
    # the paper's own example: several English words reach the same sign family
    assert set(t["ask"]) == {"ASK", "ASK_2"}
    assert t["inquire"] == ["ASK"]
    assert t["query"] == ["ASK_2"]
    # an empty translation list contributes nothing, and a blank label is skipped entirely
    assert "ignored" not in t
    assert not any("DCL:1" in v for v in t.values())


def test_load_signbank_translations_ranks_by_how_many_words_point_at_a_label(tmp_path):
    from aslgloss.data.signbank import load_signbank_translations
    raw = tmp_path / "h.jsonl"
    raw.write_text(
        '{"variant_label":"COMMON","related_english_words":["x","y","z"]}\n'
        '{"variant_label":"RARE","related_english_words":["x"]}\n', encoding="utf-8")
    assert load_signbank_translations(raw)["x"] == ["COMMON", "RARE"]


def test_load_signbank_translations_says_where_to_get_the_file(tmp_path):
    """It is gitignored and non-redistributable, so a missing file is a copy-it-in problem,
    not a bug -- the error has to say so."""
    from aslgloss.data.signbank import load_signbank_translations
    import pytest
    with pytest.raises(FileNotFoundError, match="non-redistributable"):
        load_signbank_translations(tmp_path / "absent.jsonl")
