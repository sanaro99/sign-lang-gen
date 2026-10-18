"""Unchanged helper definitions from sign-lang-gen; see SOURCES.json and LICENSE."""
from __future__ import annotations
import re
import string
_CLASSIFIER_RE = re.compile('^(?:\\((?:2h|1h|alt\\.?)\\))?(?:D|L|S|B|I|BP|P)CL\\b')
_HAND_MARKER_RE = re.compile('\\((?:2h|1h|alt\\.?)\\)')
_FS_WORD_RE = re.compile('^fs-([A-Za-z]{2,})$')
_LOCUS_RE = re.compile(':([a-z](?:/[a-z])*)$')

def normalize_fingerspelling(token: str) -> str:
    """fs-JOHN -> fs-J-O-H-N (paper Step 2). Already-hyphenated fs-J-O-H-N passes through."""
    m = _FS_WORD_RE.match(token)
    if not m:
        return token
    word = m.group(1)
    return 'fs-' + '-'.join(word.upper())

def strip_hand_markers(token: str) -> str:
    """Remove (2h)/(1h)/(alt.) anywhere in the token — meaning-preserving articulation detail."""
    return _HAND_MARKER_RE.sub('', token)

def strip_repetition(token: str) -> str:
    """Strip trailing repetition '+'. Internal '+' (compounds) is meaningful and kept."""
    return token.rstrip('+')

def is_classifier(token: str) -> bool:
    """True for classifier/depiction signs (DCL:, BCL:, (2h)LCL: …) — dropped per Step 2."""
    return bool(_CLASSIFIER_RE.match(token))

def unify_spatial_indices(tokens: list[str]) -> list[str]:
    """Relabel locus letters to a canonical per-sentence sequence (first seen -> i, then j, k …).

    Keeps WHO corefers with whom (`IX-3p:i … SELF-3p:i` still share a locus) while removing the
    annotator's arbitrary choice of letters, so identical coreference structures compare equal.
    Interpretation of the paper's "unify spatial-location indices" — see module docstring.
    """
    canon: dict[str, str] = {}
    letters = string.ascii_lowercase[8:]

    def _relabel(match: re.Match) -> str:
        parts = []
        for locus in match.group(1).split('/'):
            if locus not in canon:
                canon[locus] = letters[len(canon)] if len(canon) < len(letters) else locus
            parts.append(canon[locus])
        return ':' + '/'.join(parts)
    return [_LOCUS_RE.sub(_relabel, t) for t in tokens]

def clean_gloss(gloss: str) -> str:
    """Apply the full Step-2 cleaning to one gloss string. Order matters:
    drop classifiers first (their markers would otherwise be half-stripped), then per-token
    normalization, then sentence-level locus unification."""
    tokens = [t for t in gloss.split() if not is_classifier(t)]
    tokens = [strip_repetition(strip_hand_markers(t)) for t in tokens]
    tokens = [normalize_fingerspelling(t) for t in tokens]
    tokens = unify_spatial_indices([t for t in tokens if t])
    return ' '.join(tokens)
