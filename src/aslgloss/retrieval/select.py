"""Greedy set-cover shot selection. CONTRIBUTION 1 — how the k examples are picked, not how many.

Top-k by cosine picks k examples that are each individually similar to the query, and therefore
largely redundant with each other. This picks the set that jointly COVERS the query's content
words: take whichever candidate covers the most as-yet-uncovered query words, tie-broken on
similarity so the nearest neighbour is never dropped for no coverage reason.

Why coverage and not similarity: `scripts/diagnostics/retrieval_ceiling.py` measured that the
fraction of gold gloss tokens present ANYWHERE in the shot set — a sign in no shot is a sign the
generator cannot produce — predicts BLEU-4 at 0.132 * coverage + 0.024, R^2 = 0.99 across the four
k-sweep runs, and predicts the held-out static-8-shot baseline to within 0.003. At k=8 this
selector raises coverage 0.5785 -> 0.6534 (p < 0.0001) and is the only strategy measured that
gains coverage WITHOUT losing precision, which matters because `asllrp_dict_placebo` (a deranged
word->gloss map) scored −0.0239 BLEU-4: wrong vocabulary offered alongside right vocabulary is not
free. See docs/setcover_retrieval_plan.md §2.5.

Coverage is an upper bound, not an outcome: it is blind to word order and cannot tell whether the
model used what it saw. This is a COST result — the same quality for a fraction of the prompt
budget — not an accuracy result.

Ported from `scripts/diagnostics/retrieval_ceiling.py::_setcover`, which is the implementation the
plan's measured numbers came from; tests/test_setcover_select.py asserts the two still agree.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

# Kept in step with the diagnostic's list deliberately: change one and the measured coverage in
# docs/setcover_retrieval_plan.md no longer describes what ships.
STOP = set(
    "the a an of to in and or is are was were be been being it its this that these those "
    "for on at as with by from he she they we you i him her them us his their our your me "
    "my but not no so then than there here what which who whom will would can could shall "
    "should may might do does did have has had s t".split()
)


def content_words(s: str) -> set[str]:
    """The words a shot could usefully supply vocabulary for — lowercased, stopwords dropped."""
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP}


def greedy_set_cover(query: str, candidates: Sequence[str], k: int,
                     sim: Sequence[float]) -> list[int]:
    """Pick k of `candidates` covering as many of `query`'s content words as possible.

    `candidates` are the first-stage hits in rank order (best first) and `sim` is their aligned
    relevance score, used only to break ties. Returns POSITIONS into `candidates`, in the order
    the shots should be presented.

    Degenerate cases all fall back to the ranking rather than to something arbitrary: a query with
    no content words, a query already fully covered, and k beyond the candidate pool.
    """
    n = min(k, len(candidates))
    if n <= 0:
        return []

    qwords = sorted(content_words(query))
    if not qwords:
        return list(range(n))

    cand_words = [content_words(c) for c in candidates]
    col = {w: c for c, w in enumerate(qwords)}
    covers = np.zeros((len(candidates), len(qwords)), bool)
    for r, words in enumerate(cand_words):
        for w in words & set(qwords):
            covers[r, col[w]] = True

    covered = np.zeros(len(qwords), bool)
    alive = np.ones(len(candidates), bool)
    rel = np.asarray(sim, dtype="float64")
    picked: list[int] = []
    while len(picked) < n:
        gain = (covers & ~covered).sum(axis=1).astype("float64")
        gain[~alive] = -1
        if gain.max() <= 0:
            # Query exhausted (or nothing left to pick): keep the first-stage rank order.
            picked += [r for r in range(len(candidates)) if alive[r]][:n - len(picked)]
            break
        r = int(np.lexsort((rel, gain))[-1])   # max gain, ties broken on relevance
        picked.append(r)
        alive[r] = False
        covered |= covers[r]
    return picked[:n]
