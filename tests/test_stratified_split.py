"""The document holdout must span signers.

Regression cover for the defect these tests were written against: the previous splitter filled the
test set by walking documents in reverse load order, which silently produced single-signer test
sets (220/220 RIT on data/processed/asllrp, 248/248 Rachel on the faithful-cleaned variant). No
signer's idiolect should define the evaluation.
"""
import argparse
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from download_data import _choose_test_documents, _signer  # noqa: E402


def _args(**kw):
    base = dict(stratify=True, test_frac=0.3, seed=7, exclude_signer=["RIT"], test_size=200)
    base.update(kw)
    return argparse.Namespace(**base)


def _corpus():
    """Document -> sentence list, shaped like the real ASLLRP collection mix."""
    docs = {}
    for i in range(10):
        docs[f"Cory_2013-6-2{i}_sc10{i}_20"] = list(range(20))
    for i in range(19):
        docs[f"Rachel_2012-01-{i:02d}_sc{i}_15"] = list(range(15))
    for i in range(8):
        docs[f"Jonathan_2012-11-27_sc9{i}_17"] = list(range(17))
    for i in range(10):
        docs[f"{i}-Ben-Topic_10"] = list(range(10))
    for i in range(4):
        docs[f"RIT-P0{i}_s01_2"] = list(range(70))
    return docs


@pytest.mark.parametrize("doc_id,expected", [
    ("Cory_2013-6-25_sc0106_22", "Cory"),
    ("Rachel_2011-12-01_sc43_14", "Rachel"),
    ("Jonathan_2012-11-27_sc90_15", "Jonathan"),
    ("1-Ben-Introduction_32", "Ben"),
    ("10-Ben-Conclusion_6", "Ben"),
    ("RIT-P02-s02_1", "RIT"),
    ("RIT_P02_s03_2", "RIT"),
])
def test_signer_parses_every_dai_naming_form(doc_id, expected):
    assert _signer(doc_id) == expected


def test_unknown_doc_id_falls_back_without_misgrouping():
    # Must not silently collapse unrelated documents into one signer.
    assert _signer("weird-name") != _signer("other-name")


def test_test_set_spans_every_included_signer():
    docs = _corpus()
    chosen = _choose_test_documents(docs, _args())
    signers = {_signer(d) for d in chosen}
    assert signers == {"Cory", "Rachel", "Jonathan", "Ben"}


def test_excluded_signer_never_reaches_the_test_set():
    docs = _corpus()
    chosen = _choose_test_documents(docs, _args())
    assert not any(_signer(d) == "RIT" for d in chosen)


def test_every_signer_keeps_at_least_one_document_in_the_pool():
    docs = _corpus()
    chosen = set(_choose_test_documents(docs, _args(test_frac=0.95)))
    for signer in ("Cory", "Rachel", "Jonathan", "Ben"):
        owned = [d for d in docs if _signer(d) == signer]
        assert any(d not in chosen for d in owned), f"{signer} has no pool document left"


def test_holdout_is_roughly_proportional_per_signer():
    docs = _corpus()
    chosen = set(_choose_test_documents(docs, _args(test_frac=0.3)))
    for signer in ("Cory", "Rachel", "Jonathan", "Ben"):
        owned = [d for d in docs if _signer(d) == signer]
        total = sum(len(docs[d]) for d in owned)
        held = sum(len(docs[d]) for d in owned if d in chosen)
        assert 0.15 <= held / total <= 0.5, f"{signer} held out {held}/{total}"


def test_seed_is_deterministic_and_actually_varies_the_pick():
    docs = _corpus()
    a = _choose_test_documents(docs, _args(seed=7))
    assert a == _choose_test_documents(docs, _args(seed=7))
    assert set(a) != set(_choose_test_documents(docs, _args(seed=99)))


def test_no_stratify_reproduces_the_old_tail_slice():
    docs = _corpus()
    chosen = _choose_test_documents(docs, _args(stratify=False, test_size=200))
    # Old behaviour walked reverse insertion order, so the last-inserted documents win.
    assert chosen[0] == list(docs)[-1]
