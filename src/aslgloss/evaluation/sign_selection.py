"""Sign-selection F1 — this project's PRIMARY gloss metric — and the 1-NN copy floor it is read against.

WHY THIS IS PRIMARY AND BLEU-4 IS NOT. Measured on this corpus:

  - Mean reference gloss is 9.6 tokens and 46% are under 8, so BLEU-4's 4-gram term contributes on
    the order of 1% of the geometric mean. The headline number is dominated by unigram precision
    and the brevity penalty, and moves for reasons that have nothing to do with translation.
  - Only 9 of 2,277 ASLLRP sentences carry a second reference, so scoring is single-reference:
    one of several correct sign orders is scored as wrong.
  - Roughly 20% of reference tokens are articulatory/spatial notation no text-only system can
    emit, which caps BLEU-4 far below 1.0 for reasons unrelated to system quality.
  - BLEU-4 is a corpus-level ratio of aggregate n-gram counts, NOT a mean of per-sentence scores,
    so a paired t-test on it is invalid. Sign-selection F1 is a per-sentence average, so ordinary
    paired tests apply to it directly.

Sign-selection F1 asks the question the gloss stage is actually responsible for: **did the system
pick the right signs?** It is multiset overlap of lexical cores — order-independent (ASL word
order is freer than the single reference implies) and decoration-independent (ASLLRP's citation
forms are a notation convention, not a translation decision).

WHAT IT DELIBERATELY DOES NOT MEASURE. Order, and surface citation form. That is a real
limitation, not an oversight: a system that emits every correct sign in scrambled order scores
identically to one that gets the order right. Report an order-sensitive metric alongside it
(BLEU-4 and chrF are both retained as secondary) — never sign-F1 alone. The known concrete
consequence: the citation-form snap (`baseline/citation_form.py`) rewrites 12–14% of tokens but
only 1.2–3.9% of their lexical cores, so its measured BLEU-4 gain is very nearly invisible here.
That is the metric behaving as designed, and it is why both are reported.

ALWAYS AGAINST THE FLOOR. A sign-F1 number alone is uninterpretable, because the achievable score
depends enormously on how the split was built. Measured 1-NN copy floors on this corpus:

    asllrp_paper (random 80/20)   0.5117    <- near-duplicate leakage: copying is easy
    asllrp_doc_faithful (Rachel)  0.3240
    asllrp_strat (stratified)     0.3612

The same system scores very differently against those. `copy_floor` computes the floor for a given
split so every reported condition can be read as a margin above it.

The lexical-core reduction is a HEURISTIC, inherited from the `form_vs_concept` diagnostic (it is
not a validated linguistic parse of ASLLRP notation). Absolute values therefore carry a modelling
choice; comparisons between conditions scored the same way do not. Do not compare a sign-F1 number
here against one computed with a different core function.
"""
from __future__ import annotations

import re
from collections import Counter

from .metrics import _lcs_len

# ASLLRP decoration, stripped to reach the bare concept. Order matters: parenthesised handshape
# prefixes can stack ("(1h)(25)WHY"), so DECORATION is applied repeatedly before the rest.
_DECORATION = re.compile(r"^\([^)]*\)")        # (S)BORN, (25)WHY, (1h)TEND
_NAMING = re.compile(r"^(?:ns-|fs-|#)+")       # naming / fingerspelling / loan prefixes
_LOCUS = re.compile(r":[a-z](?:/[a-z])*$")     # spatial loci :i, :j, :i/j
_VARIANT = re.compile(r"_\d+$")                # TOTAL_2


def lexical_core(token: str) -> str | None:
    """Reduce one gloss token to its bare concept word, or None if it carries no lexical content.

    None for prosody/gesture tokens (quoted material): these have no sign to select, so counting
    them would credit or penalise a system for notation it cannot produce from English text.

    Compounds and alternates reduce to their FIRST element (MOTHER+FATHER -> MOTHER,
    NONE/NOTHING -> NONE, AGE-THREE -> AGE). That is lossy in a known direction: it treats a
    compound as its head, so a system emitting only the head scores as correct. Documented rather
    than fixed, because the alternative (treating each element separately) would over-credit a
    system that emits half a compound.
    """
    if '"' in token:
        return None
    t = token
    while _DECORATION.match(t):
        t = _DECORATION.sub("", t)
    t = _NAMING.sub("", t)
    t = _LOCUS.sub("", t)
    t = _VARIANT.sub("", t)
    t = re.split(r"[+/^]", t)[0]
    t = re.sub(r"[^A-Za-z-]", "", t)
    if "-" in t:
        t = t.split("-")[0]
    return t.upper() or None


def cores(gloss: str) -> list[str]:
    """Lexical cores of a gloss string, non-lexical tokens dropped."""
    return [c for c in (lexical_core(t) for t in gloss.split()) if c]


def sentence_sign_prf(hypothesis: str, reference: str) -> tuple[float, float, float]:
    """Multiset precision / recall / F1 of lexical cores for ONE sentence pair.

    Multiset, not set: a reference using a sign twice should not be satisfied by emitting it once.
    An empty hypothesis or reference scores 0 rather than raising — an empty prediction is a real
    (bad) outcome, and silently dropping those sentences would flatter the average.
    """
    h, r = Counter(cores(hypothesis)), Counter(cores(reference))
    overlap = sum((h & r).values())
    n_h, n_r = sum(h.values()), sum(r.values())
    p = overlap / n_h if n_h else 0.0
    rec = overlap / n_r if n_r else 0.0
    f = 2 * p * rec / (p + rec) if p + rec else 0.0
    return p, rec, f


def sign_selection_f1(hypotheses: list[str], references: list[str]) -> dict:
    """Per-sentence-averaged sign-selection precision / recall / F1.

    Averaged over SENTENCES, not pooled over tokens, so the result is a mean of independent
    per-sentence scores and an ordinary paired t-test is valid on it (unlike corpus BLEU-4).
    Pooling over tokens instead would let long sentences dominate and would forfeit that property.

    Returns per-sentence score lists too, so a paired test can be run without recomputing.
    """
    if len(hypotheses) != len(references):
        raise ValueError(f"aligned lists required: {len(hypotheses)} hyps vs {len(references)} refs")
    if not references:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "n": 0, "per_sentence_f1": []}

    triples = [sentence_sign_prf(h, r) for h, r in zip(hypotheses, references)]
    n = len(triples)
    return {
        "precision": sum(t[0] for t in triples) / n,
        "recall": sum(t[1] for t in triples) / n,
        "f1": sum(t[2] for t in triples) / n,
        "n": n,
        "per_sentence_f1": [t[2] for t in triples],
    }


def sentence_order_score(hypothesis: str, reference: str) -> float | None:
    """Of the signs this sentence got RIGHT, what fraction are also in the right order?

    Sign-selection F1 is deliberately order-blind (see module docstring), so a system that emits
    every correct sign scrambled scores identically to one that sequences them correctly. This is
    the companion that closes that gap: LCS over the lexical cores the two sides SHARE, divided by
    how many they share. Selection is already scored by sign-F1; dividing by the shared count
    removes it here, so this moves only when ordering changes.

    Returns None, not 0.0, when the two share no signs. There is no order to assess in that case,
    and scoring it 0 would silently fold a selection failure into the order metric -- exactly the
    conflation this function exists to undo. Callers must therefore skip Nones rather than average
    them in; `order_score` does.

    Scored against a SINGLE reference order, which ASL does not uniquely determine (only 9 of 2,277
    ASLLRP sentences carry a second reference). A low score here means "ordered differently from
    the one annotated rendering", not "ungrammatical". Read it as a relative comparison between
    conditions scored the same way, never as an absolute measure of word-order correctness.
    """
    h, r = Counter(cores(hypothesis)), Counter(cores(reference))
    shared = h & r
    n_shared = sum(shared.values())
    if not n_shared:
        return None
    # Restrict both sequences to the shared multiset, preserving each side's own order, so the LCS
    # measures sequencing alone and cannot be moved by tokens only one side has.
    def _restrict(gloss: str) -> list[str]:
        budget = Counter(shared)
        out = []
        for c in cores(gloss):
            if budget[c]:
                budget[c] -= 1
                out.append(c)
        return out

    return _lcs_len(_restrict(hypothesis), _restrict(reference)) / n_shared


def order_score(hypotheses: list[str], references: list[str]) -> dict:
    """Per-sentence-averaged order score, over the sentences where an order exists.

    `n_scored` is reported alongside because the denominator is not the test-set size: sentences
    sharing no signs with their reference are excluded (see `sentence_order_score`). A condition
    that selects signs badly therefore has this averaged over fewer sentences, and the two metrics
    must be read together -- a high order score on 40% of the test set is not better than a lower
    one on 90% of it.
    """
    if len(hypotheses) != len(references):
        raise ValueError(f"aligned lists required: {len(hypotheses)} hyps vs {len(references)} refs")
    per = [s for h, r in zip(hypotheses, references)
           if (s := sentence_order_score(h, r)) is not None]
    n = len(per)
    return {
        "order": sum(per) / n if n else 0.0,
        "n_scored": n,
        "n_total": len(references),
        "per_sentence_order": per,
    }


def copy_floor(
    test_texts: list[str],
    test_glosses: list[str],
    pool_texts: list[str],
    pool_glosses: list[str],
    embedder=None,
) -> dict:
    """1-NN copy baseline: for each test sentence, emit the gloss of the nearest POOL sentence.

    This is the zero-translation-ability floor. It writes no new gloss and understands nothing; it
    only retrieves. A system that does not beat it has not demonstrated translation ability on
    this split, whatever its absolute score looks like — and on the leaky random split, copying
    scores 0.0761 BLEU-4 / 0.5117 sign-F1, which is higher than several published-looking
    configurations in this project's own history. That is the entire reason this function exists.

    `embedder` must expose `encode(list[str]) -> ndarray` of L2-normalised row vectors (a
    sentence-transformers model does). Defaults to the project's retrieval encoder so the floor is
    computed with the same similarity notion the RAG condition uses — a floor built on a WEAKER
    retriever than the system under test would understate what copying achieves and flatter every
    condition scored against it.
    """
    if embedder is None:
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def enc(texts):
        return embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True,
                               batch_size=128, show_progress_bar=False)

    nn = (enc(test_texts) @ enc(pool_texts).T).argmax(axis=1)
    hyps = [pool_glosses[i] for i in nn]
    scores = sign_selection_f1(hyps, test_glosses)
    return {
        "sign_f1": scores["f1"],
        "sign_precision": scores["precision"],
        "sign_recall": scores["recall"],
        "hypotheses": hyps,
        "n": len(hyps),
    }
