"""Sign Bank CSV ingestion and merge for the word->gloss dictionary builder."""
import csv
import importlib.util
from pathlib import Path

import pytest

# scripts/ is not a package; load the builder module by path.
_SPEC = importlib.util.spec_from_file_location(
    "build_gloss_dictionary",
    Path(__file__).resolve().parents[1] / "scripts" / "build_gloss_dictionary.py",
)
bgd = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bgd)


HEADER = ["Video ID number", "main entry gloss label", "entry/variant gloss label",
          "occurrence label", "sign type", "Class Label"]
ROWS = [
    ["1", "COLLEGE", "COLLEGE", "COLLEGE", "Lexical Signs", "COLLEGE"],
    ["2", "BOOK", "BOOK_2", "BOOK_2", "Lexical Signs", "BOOK_2"],
    ["3", "(1)CHEAT", "(elbow)CHEAT", "(elbow)CHEAT", "Lexical Signs", "(1)CHEAT"],
]


@pytest.fixture()
def signbank_dir(tmp_path):
    """A minimal Sign Bank export, written with the BOM the real DAI exports carry."""
    path = tmp_path / "asllvd_signs_2024_06_27.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(ROWS)
    return tmp_path


def test_load_signbank_labels_collects_all_label_columns(signbank_dir):
    labels, files = bgd.load_signbank_labels(signbank_dir)
    assert labels == {"COLLEGE", "BOOK", "BOOK_2", "(1)CHEAT", "(elbow)CHEAT"}
    assert files == ["asllvd_signs_2024_06_27.csv"]


def test_load_signbank_labels_rejects_empty_dir(tmp_path):
    with pytest.raises(FileNotFoundError, match="No Sign Bank CSV exports"):
        bgd.load_signbank_labels(tmp_path)


def test_signbank_entries_keyed_by_lexical_core(signbank_dir):
    labels, _ = bgd.load_signbank_labels(signbank_dir)
    entries = bgd.signbank_entries(labels)
    assert entries["college"] == ["COLLEGE"]
    assert entries["book"] == ["BOOK", "BOOK_2"]      # variant kept alongside the lemma
    assert entries["cheat"] == ["(1)CHEAT", "(elbow)CHEAT"]   # handshape prefixes stripped


def test_merge_puts_pool_evidence_first_and_adds_new_words():
    pool = {"college": ["COLLEGE"]}
    sb = {"college": ["COLLEGE_2"], "book": ["BOOK"]}
    merged = bgd.merge_entries(pool, sb, top_k=3)
    # Corpus-observed gloss ranks above the bare lexicon match.
    assert merged["college"] == ["COLLEGE", "COLLEGE_2"]
    # Sign Bank supplies words the pool never contained.
    assert merged["book"] == ["BOOK"]


def test_merge_respects_top_k_and_dedupes():
    pool = {"a": ["A1", "A2"]}
    sb = {"a": ["A2", "A3", "A4"]}
    assert bgd.merge_entries(pool, sb, top_k=3)["a"] == ["A1", "A2", "A3"]


def test_placebo_preserves_shape_but_destroys_every_mapping():
    """The placebo is only a valid control if it holds prompt size constant per sentence while
    carrying no real lexical information. Both halves must hold, or the control proves nothing."""
    entries = {
        "college": ["COLLEGE", "COLLEGE-pl"],
        "deaf": ["DEAF", "deaf", "DEAF_2"],
        "mother": ["MOTHER", "MOTHER+", "MOTHER+FATHER"],
        "book": ["BOOK", "BOOK+"],
        "learn": ["LEARN"],
        "walk": ["WALK"],
    }
    placebo = bgd.derange_entries(entries)

    assert set(placebo) == set(entries)                       # same words match the same sentences
    for w in entries:
        assert len(placebo[w]) == len(entries[w])             # same block size, per word
        assert placebo[w] != entries[w]                       # no word keeps its own candidates


def test_placebo_is_deterministic_for_a_given_seed():
    entries = {f"w{i}": [f"G{i}", f"G{i}b"] for i in range(20)}
    assert bgd.derange_entries(entries, seed=7) == bgd.derange_entries(entries, seed=7)
    assert bgd.derange_entries(entries, seed=7) != bgd.derange_entries(entries, seed=8)
