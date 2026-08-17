"""An index must refuse to be queried differently from how it was built.

Raised in review as "build_index.py is missing anonymization at index time". That reading was
wrong -- scripts/build_index.py does anonymize before calling build_index(), and the raw
`[e.text for e in examples]` inside index.py receives already-anonymized examples. But the failure
it describes is reachable by another route: nothing tied the index ON DISK to the `anonymize`
setting used at QUERY time. Flip the config flag without rebuilding and the query is anonymized
while the index is not.

Nothing about that fails. The query embeds, FAISS returns k neighbours, the run completes, and the
numbers look like results -- retrieval has simply degraded toward noise because the two vector
spaces disagree about what the sentence says. The prior defence was a docstring asking for a
distinct filename, which is a convention, not a guard.
"""
import json

import pytest

from aslgloss.data.loaders import Example
from aslgloss.retrieval.index import _sidecar, build_index, load_index

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@pytest.fixture(scope="module")
def raw_index(tmp_path_factory):
    """A real index built from raw (non-anonymized) text."""
    path = tmp_path_factory.mktemp("idx") / "pool.faiss"
    pool = [Example(text=f"John went to the store on day {i}.", gloss=f"JOHN GO STORE DAY-{i}")
            for i in range(8)]
    build_index(pool, MODEL, path, anonymize=False)
    return path


def test_build_writes_provenance_next_to_the_index(raw_index):
    meta = json.loads(_sidecar(raw_index).read_text(encoding="utf-8"))
    assert meta == {"embedding_model": MODEL, "anonymize": False, "n_examples": 8}


def test_querying_a_raw_index_with_anonymization_on_is_refused(raw_index):
    """The exact mismatch the review described, reached by the route that is actually open."""
    with pytest.raises(SystemExit, match="anonymize"):
        load_index(raw_index, expect_anonymize=True)


def test_matching_settings_load_fine(raw_index):
    assert load_index(raw_index, expect_anonymize=False, expect_model=MODEL) is not None


def test_a_different_encoder_is_refused(raw_index):
    """Different encoders produce incomparable vectors; the index cannot tell you that itself."""
    with pytest.raises(SystemExit, match="incomparable|built with"):
        load_index(raw_index, expect_anonymize=False, expect_model="sentence-transformers/all-mpnet-base-v2")


def test_legacy_index_without_provenance_warns_but_still_loads(raw_index, capsys):
    """Indexes predating the sidecar must keep loading -- refusing them would break reproduction
    of runs that have already been reported."""
    _sidecar(raw_index).unlink()
    assert load_index(raw_index, expect_anonymize=True) is not None
    assert "predates build provenance" in capsys.readouterr().out
