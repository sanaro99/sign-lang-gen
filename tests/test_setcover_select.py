"""Greedy set-cover shot selection (CONTRIBUTION 1, selection strategy).

Top-k picks k examples that are each individually similar to the query, and therefore largely
redundant with one another. Set-cover instead picks the set that jointly COVERS the query's
content words, because `scripts/diagnostics/retrieval_ceiling.py` measured that coverage -- the
fraction of gold gloss tokens present anywhere in the shot set -- is what the k-sweep was
actually buying (BLEU-4 = 0.132 * coverage + 0.024, R^2 = 0.99).

The selector uses no gold information, so everything here is implementable at inference time.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from aslgloss.retrieval.select import content_words, greedy_set_cover

ROOT = Path(__file__).resolve().parents[1]


def test_returns_exactly_k_distinct_positions():
    cands = ["cat sits", "dog runs", "bird flies", "fish swims", "cat runs"]
    picks = greedy_set_cover("cat and dog run", cands, k=3, sim=[0.9, 0.8, 0.7, 0.6, 0.5])
    assert len(picks) == 3
    assert len(set(picks)) == 3
    assert all(0 <= p < len(cands) for p in picks)


def test_first_pick_is_the_nearest_neighbour_when_gains_tie():
    """The tie-break must preserve 1-NN: equal marginal gain -> highest similarity wins, so
    set-cover never throws away the nearest neighbour for no coverage reason."""
    cands = ["cat", "cat", "cat"]
    assert greedy_set_cover("cat", cands, k=1, sim=[0.9, 0.8, 0.7])[0] == 0
    # ...and the ordering of `sim` is what decides it, not the candidate's position.
    assert greedy_set_cover("cat", cands, k=1, sim=[0.7, 0.9, 0.8])[0] == 1


def test_wider_coverage_beats_higher_similarity():
    """The whole point: an example covering two uncovered query words is taken ahead of a more
    similar one covering only one."""
    picks = greedy_set_cover("cat dog", ["cat", "cat dog"], k=1, sim=[0.9, 0.5])
    assert picks == [1]


def test_exhausted_query_falls_back_to_rank_order():
    """Once every query word is covered there is nothing left to optimize, so the remaining
    slots are filled from the candidate ranking rather than arbitrarily."""
    cands = ["dog", "cat", "bird", "fish"]
    picks = greedy_set_cover("cat", cands, k=3, sim=[0.9, 0.8, 0.7, 0.6])
    assert picks[0] == 1              # the only candidate covering "cat"
    assert picks[1:] == [0, 2]        # then rank order, skipping what was already picked


def test_empty_query_degrades_to_top_k():
    """No content words -> no cover to optimize. Must not crash, must not reorder."""
    cands = ["cat", "dog", "bird"]
    assert greedy_set_cover("", cands, k=2, sim=[0.9, 0.8, 0.7]) == [0, 1]
    assert greedy_set_cover("the of and", cands, k=2, sim=[0.9, 0.8, 0.7]) == [0, 1]


def test_k_larger_than_candidate_pool_returns_every_candidate():
    picks = greedy_set_cover("cat dog bird", ["cat", "dog"], k=8, sim=[0.9, 0.8])
    assert sorted(picks) == [0, 1]


def test_single_candidate_and_zero_k():
    assert greedy_set_cover("cat", ["cat"], k=4, sim=[0.9]) == [0]
    assert greedy_set_cover("cat", ["cat", "dog"], k=0, sim=[0.9, 0.8]) == []
    assert greedy_set_cover("cat", [], k=3, sim=[]) == []


def test_content_words_drops_stopwords_and_casing():
    assert content_words("The Cat and a DOG.") == {"cat", "dog"}


def test_matches_the_diagnostic_reference_implementation():
    """`scripts/diagnostics/retrieval_ceiling.py::_setcover` produced the numbers in
    docs/setcover_retrieval_plan.md §2.5. This is a port of it, so it must agree with it on
    randomized input -- otherwise the plan's measured coverage does not describe what ships."""
    spec = importlib.util.spec_from_file_location(
        "_retrieval_ceiling", ROOT / "scripts/diagnostics/retrieval_ceiling.py")
    ref = importlib.util.module_from_spec(spec)
    sys.modules["_retrieval_ceiling"] = ref
    spec.loader.exec_module(ref)

    rng = np.random.default_rng(11)
    vocab = "cat dog bird fish tree house river school teacher student book table".split()
    pool = [" ".join(rng.choice(vocab, size=int(rng.integers(1, 6)), replace=False))
            for _ in range(40)]
    queries = [" ".join(rng.choice(vocab, size=int(rng.integers(0, 5)), replace=False))
               for _ in range(25)]

    pool_eng = [ref.content_words(s) for s in pool]
    for k in (1, 3, 8):
        for q in queries:
            sim = rng.random(len(pool)).astype("float32")
            order = np.argsort(-sim, kind="stable")            # candidates in rank order
            cands = [pool[j] for j in order]
            mine = greedy_set_cover(q, cands, k=k, sim=[float(sim[j]) for j in order])
            # The reference works on pool indices via a rank table; map its answer back.
            theirs = ref._setcover([order], k, sim[None, :], [ref.content_words(q)],
                                   pool_eng, 1, depth=len(pool))[0]
            pos = {int(j): r for r, j in enumerate(order)}
            assert mine == [pos[int(j)] for j in theirs]


@pytest.mark.parametrize("k", [1, 4, 12])
def test_never_covers_less_than_top_k(k):
    """Set-cover must not LOSE coverage relative to the ranking it reranks -- that is the whole
    claim being tested in the paid run, and it is checkable for free."""
    rng = np.random.default_rng(3)
    vocab = "cat dog bird fish tree house river school teacher student".split()
    pool = [" ".join(rng.choice(vocab, size=4, replace=False)) for _ in range(30)]
    sim = sorted(rng.random(30), reverse=True)
    for _ in range(20):
        q = " ".join(rng.choice(vocab, size=5, replace=False))
        qw = content_words(q)
        picks = greedy_set_cover(q, pool, k=k, sim=sim)
        got = set().union(*[content_words(pool[p]) for p in picks]) & qw
        topk = set().union(*[content_words(pool[p]) for p in range(k)]) & qw
        assert len(got) >= len(topk)


# --------------------------------------------------------------------- wiring into retrieval
# `selection` is a new RetrievalConfig field. The default MUST leave every existing run's
# behaviour untouched -- results/ is full of runs whose manifests record the old code path, and
# silently changing what `topk` means would invalidate them without any error.

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@pytest.fixture(scope="module")
def pool_and_index(tmp_path_factory):
    from aslgloss.data.loaders import Example
    from aslgloss.retrieval.index import build_index

    pool = [
        Example(text="The cat sleeps on the table.", gloss="CAT SLEEP TABLE"),
        Example(text="The cat runs to the river.", gloss="CAT RUN RIVER"),
        Example(text="A cat and a cat play.", gloss="CAT CAT PLAY"),
        Example(text="The dog barks at the river.", gloss="DOG BARK RIVER"),
        Example(text="A teacher reads a book.", gloss="TEACHER READ BOOK"),
        Example(text="The student writes a book.", gloss="STUDENT WRITE BOOK"),
        Example(text="A bird flies over the house.", gloss="BIRD FLY HOUSE"),
        Example(text="The fish swims in the river.", gloss="FISH SWIM RIVER"),
    ]
    path = tmp_path_factory.mktemp("sel") / "pool.faiss"
    build_index(pool, MODEL, path, anonymize=False)
    return pool, str(path)


def _retriever(pool, path, **kw):
    from aslgloss.retrieval import ExampleRetriever

    return ExampleRetriever(pool=pool, index_path=path, model_name=MODEL, **kw)


def test_topk_selection_is_unchanged_from_the_shipped_behaviour(pool_and_index):
    """Pins the OLD path: plain FAISS top-k, in index order. Not a comparison against the new
    code -- a comparison against what the index itself says, so the assertion still means
    something if both paths are edited together."""
    pool, path = pool_and_index
    r = _retriever(pool, path, k=3, selection="topk")
    q = r.encoder.encode(["The cat sleeps."], convert_to_numpy=True,
                         normalize_embeddings=True).astype("float32")
    _scores, idx = r.index.search(q, 3)
    assert r.retrieve("The cat sleeps.") == [pool[i] for i in idx[0]]


def test_topk_is_the_default_selection(pool_and_index):
    pool, path = pool_and_index
    assert _retriever(pool, path, k=3).retrieve("The cat sleeps.") == \
        _retriever(pool, path, k=3, selection="topk").retrieve("The cat sleeps.")


def test_setcover_selection_returns_k_distinct_pool_examples(pool_and_index):
    pool, path = pool_and_index
    hits = _retriever(pool, path, k=3, selection="setcover", candidate_depth=8) \
        .retrieve("The cat sleeps near the river.")
    assert len(hits) == 3
    assert len({h.gloss for h in hits}) == 3
    assert all(h in pool for h in hits)


def test_setcover_covers_at_least_as_many_query_words_as_topk(pool_and_index):
    """The mechanism, end to end: same k, same index, more of the query's content words present
    in the shot set. This is coverage measured on the ENGLISH side -- the gloss-side coverage the
    plan quotes needs gold glosses and is measured by the diagnostic, not here."""
    pool, path = pool_and_index
    query = "The cat and the dog sit by the river near a book."
    qw = content_words(query)
    top = _retriever(pool, path, k=3, selection="topk").retrieve(query)
    cov = _retriever(pool, path, k=3, selection="setcover", candidate_depth=8).retrieve(query)
    covered = lambda hits: len(set().union(*[content_words(h.text) for h in hits]) & qw)  # noqa: E731
    assert covered(cov) >= covered(top)


def test_unknown_selection_is_refused(pool_and_index):
    pool, path = pool_and_index
    with pytest.raises(ValueError, match="selection"):
        _retriever(pool, path, k=3, selection="mmr")


def test_retrieval_config_defaults_keep_existing_configs_on_the_old_path():
    from aslgloss.config import RetrievalConfig

    cfg = RetrievalConfig()
    assert cfg.selection == "topk"
    assert cfg.candidate_depth == 200
