import json

from aslgloss.baseline.vocab import (
    base_forms, build_gloss_vocab, load_dictionary_vocab, lookup_word, oov_tokens,
)
from aslgloss.data.loaders import Example


def test_oov_detection_ignores_fingerspelling():
    pool = [Example(text="a", gloss="CAT SLEEP"), Example(text="b", gloss="DOG RUN")]
    vocab = build_gloss_vocab(pool)
    assert oov_tokens("CAT fs-SMITH RUN", vocab) == []
    assert oov_tokens("CAT ELEPHANT", vocab) == ["ELEPHANT"]


def test_load_dictionary_vocab_reads_vocab_list(tmp_path):
    path = tmp_path / "gloss_dictionary_signbank.json"
    path.write_text(json.dumps({"entries": {"cat": ["CAT"]}, "vocab": ["CAT", "DOG"],
                                "meta": {"source": "test"}}))
    assert load_dictionary_vocab(path) == {"CAT", "DOG"}


# --- morphological backoff for dictionary lookup (2026-08-02) -------------------------

def test_base_forms_yields_the_word_itself_first():
    assert next(iter(base_forms("BOOKS"))) == "books"


def test_base_forms_covers_regular_english_inflection():
    def can(w, target):
        return target in set(base_forms(w))
    assert can("books", "book")          # plural
    assert can("accepted", "accept")     # past
    assert can("running", "run")         # doubled consonant + -ing
    assert can("stopped", "stop")        # doubled consonant + -ed
    assert can("making", "make")         # -ing over a dropped 'e'
    assert can("studies", "study")       # -ies -> y
    assert can("quickly", "quick")       # adverb
    assert can("bigger", "big")


def test_lookup_word_falls_back_and_reports_oov():
    entries = {"accept": ["ACCEPT"], "run": ["RUN", "RUN-OUT"]}
    assert lookup_word("accept", entries) == ["ACCEPT"]     # exact wins
    assert lookup_word("accepted", entries) == ["ACCEPT"]   # backoff
    assert lookup_word("running", entries) == ["RUN", "RUN-OUT"]
    # irregulars are deliberately NOT handled -- they stay OOV rather than guessing
    assert lookup_word("went", entries) == []
    assert lookup_word("banana", entries) == []


def test_backoff_cannot_invent_an_entry_absent_from_the_dictionary():
    """Over-generation is only safe because a non-key candidate never matches."""
    assert lookup_word("cars", {}) == []
    assert lookup_word("cars", {"car": ["CAR"]}) == ["CAR"]
