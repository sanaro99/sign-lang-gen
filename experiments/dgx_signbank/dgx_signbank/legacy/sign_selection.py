"""Unchanged helper definitions from sign-lang-gen; see SOURCES.json and LICENSE."""
from __future__ import annotations
import re
from collections import Counter
_DECORATION = re.compile('^\\([^)]*\\)')
_NAMING = re.compile('^(?:ns-|fs-|#)+')
_LOCUS = re.compile(':[a-z](?:/[a-z])*$')
_VARIANT = re.compile('_\\d+$')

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
        t = _DECORATION.sub('', t)
    t = _NAMING.sub('', t)
    t = _LOCUS.sub('', t)
    t = _VARIANT.sub('', t)
    t = re.split('[+/^]', t)[0]
    t = re.sub('[^A-Za-z-]', '', t)
    if '-' in t:
        t = t.split('-')[0]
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
    h, r = (Counter(cores(hypothesis)), Counter(cores(reference)))
    overlap = sum((h & r).values())
    n_h, n_r = (sum(h.values()), sum(r.values()))
    p = overlap / n_h if n_h else 0.0
    rec = overlap / n_r if n_r else 0.0
    f = 2 * p * rec / (p + rec) if p + rec else 0.0
    return (p, rec, f)

def sign_selection_f1(hypotheses: list[str], references: list[str]) -> dict:
    """Per-sentence-averaged sign-selection precision / recall / F1.

    Averaged over SENTENCES, not pooled over tokens, so the result is a mean of independent
    per-sentence scores and an ordinary paired t-test is valid on it (unlike corpus BLEU-4).
    Pooling over tokens instead would let long sentences dominate and would forfeit that property.

    Returns per-sentence score lists too, so a paired test can be run without recomputing.
    """
    if len(hypotheses) != len(references):
        raise ValueError(f'aligned lists required: {len(hypotheses)} hyps vs {len(references)} refs')
    if not references:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'n': 0, 'per_sentence_f1': []}
    triples = [sentence_sign_prf(h, r) for h, r in zip(hypotheses, references)]
    n = len(triples)
    return {'precision': sum((t[0] for t in triples)) / n, 'recall': sum((t[1] for t in triples)) / n, 'f1': sum((t[2] for t in triples)) / n, 'n': n, 'per_sentence_f1': [t[2] for t in triples]}
