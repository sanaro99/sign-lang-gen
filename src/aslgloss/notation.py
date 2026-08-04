"""Canonical ASLLRP gloss-notation primitives — the single definition of each token category.

WHY THIS EXISTS. These patterns had been copy-pasted into eight files and had drifted apart, so
"what counts as a classifier" had three different answers at once:

    metrics.py          ^(?:\\(\\w+\\.?\\))?(?:D|L|S|B|I|BP|P)CL\\b     paren = any word chars
    asllrp_clean.py     ^(?:\\((?:2h|1h|alt\\.?)\\))?...CL\\b            paren = hand markers only
    diagnostics/*.py    ^(?:\\([^)]*\\))?...CL[:\\b]                     paren = anything, AND a bug

The last one is worth naming: inside a character class `\\b` is a BACKSPACE (\\x08), not a word
boundary, so `[:\\b]` silently meant "colon or backspace". It happened to behave correctly on our
data only because every classifier token in the corpus is followed by a colon.

WHAT THIS MODULE DOES AND DOES NOT UNIFY. It defines the token CATEGORIES. It deliberately does
not merge the transforms built on top of them, because those genuinely differ by stage:

  * `data/asllrp_clean.py`  — DATA PREP. Expands (fs-JOHN -> fs-J-O-H-N) so corpus and dictionary
    align, following the paper's Step 2.
  * `evaluation/metrics.py` — SCORING. Collapses in the opposite direction, to the tokens a
    text-only system could reach.
  * `scripts/diagnostics/`  — ANALYSIS. Reduces to a bare lexical core.

Merging those would be wrong. Sharing their definition of "is this a classifier" is not.

DISTINCTIONS THAT LOOK LIKE DRIFT BUT ARE INTENTIONAL, so they get separate names rather than
being quietly unified:

  * `is_name_or_loan` (ns-, #) vs `is_fingerspelled` (fs-). `missed_token_audit.py` counts a
    fingerspelled name as DERIVABLE from English text — you can spell a name you were given —
    while a name sign is not. Folding fs- into the naming pattern would change that audit's
    published numbers.
  * `HAND_MARKER` is unanchored and `HAND_PREFIX` is anchored. Step-2 cleaning strips the marker
    anywhere in a token; scoring only strips a leading one.
"""
from __future__ import annotations

import re

# --- suffixes ---------------------------------------------------------------------------
# Spatial locus set up in signing space: IX-3p:i, SELF-3p:j, IX-loc:i/j. The capture group is
# used by the Step-2 relabeler, which rewrites loci to a canonical per-sentence sequence.
LOCUS_SUFFIX = re.compile(r':([a-z](?:/[a-z])*)$')
# Numbered variant of one lexeme: TOTAL_2 -> TOTAL.
VARIANT_SUFFIX = re.compile(r'_\d+$')

# --- prefixes ---------------------------------------------------------------------------
# One-hand / two-hand / alternating-hands articulation markers. Anchored and unanchored forms
# are both real: Step 2 strips them anywhere, scoring strips only a leading one.
HAND_MARKER = re.compile(r'\((?:1h|2h|alt\.?)\)')
HAND_PREFIX = re.compile(r'^(?:\((?:1h|2h|alt\.?)\))+')
# Any leading parenthetical: handshape or variant decoration — (S)BORN, (25)WHY, (1h)TEND.
DECORATION_PREFIX = re.compile(r'^\([^)]*\)')
# Classifier / depiction families. `\b` (a real word boundary) matches the colon in DCL:1 and
# also a bare DCL, while correctly rejecting DCLX. BP is listed before B so the longer family
# wins without relying on backtracking.
CLASSIFIER_PREFIX = re.compile(r'^(?:\([^)]*\))?(?:BP|D|L|S|B|I|P)CL\b')
# Pointing signs — pronouns, possessives, reflexives. These exist only in signing space.
POINTING_PREFIX = re.compile(r'^(?:IX|POSS|SELF)\b')
# Name signs and fingerspelled loan signs.
NAME_OR_LOAN_PREFIX = re.compile(r'^(?:ns-|#)')
# Letter-by-letter fingerspelling. Separate from the above on purpose — see the module docstring.
FINGERSPELL_PREFIX = re.compile(r'^fs-')
# Discourse machinery with no lexical content of its own.
DISCOURSE_PREFIX = re.compile(r'^(?:part:|BUOY|QUOTE/TOPIC)')


def has_locus(token: str) -> bool:
    """True if the token carries a spatial locus suffix (`IX-3p:i`)."""
    return bool(LOCUS_SUFFIX.search(token))


def has_hand_marker(token: str) -> bool:
    """True if a one/two-hand or alternating-hands marker appears ANYWHERE in the token.

    Matches mid-token markers such as `OLD+(1h)MOST`. Step-2 cleaning wants this, because it
    strips the marker wherever it occurs.
    """
    return bool(HAND_MARKER.search(token))


def starts_with_hand_marker(token: str) -> bool:
    """True only if the token BEGINS with a hand marker (`(1h)WANT`, `(2h)ALL`).

    Kept separate from `has_hand_marker` on purpose. The missed-token audit categorises on the
    leading marker, so switching it to the anywhere-match moves compound tokens like
    `OLD+(1h)MOST` out of "ordinary lexical sign" and shifts a published figure (61.6% -> 61.2%).
    Whether the anywhere-match is the better categorisation is a real question, but it is a
    deliberate analysis change with a write-up to update — not something a refactor should do
    silently.
    """
    return bool(HAND_PREFIX.match(token))


def is_classifier(token: str) -> bool:
    """True for classifier / depiction signs (`DCL:`, `BCL:`, `(2h)LCL:`).

    The paper drops these at Step 2 as too sparse to learn from.
    """
    return bool(CLASSIFIER_PREFIX.match(token))


def is_prosody(token: str) -> bool:
    """True for gesture / prosody tokens, which quote their content: `5"pause"`.

    A quote anywhere is the marker — these are transcriptions of non-lexical behaviour and have
    no citation form, so no dictionary can supply them.
    """
    return '"' in token


def is_pointing(token: str) -> bool:
    """True for pointing signs (`IX-1p`, `POSS-3p:i`, `SELF-2p`)."""
    return bool(POINTING_PREFIX.match(token))


def is_name_or_loan(token: str) -> bool:
    """True for name signs (`ns-PARIS`) and fingerspelled loan signs (`#EARLY`)."""
    return bool(NAME_OR_LOAN_PREFIX.match(token))


def is_fingerspelled(token: str) -> bool:
    """True for letter-by-letter fingerspelling (`fs-J-O-H-N`).

    Deliberately NOT folded into `is_name_or_loan`: a fingerspelled word is derivable from the
    English input (you can spell what you were given), whereas a name sign is a lexical item you
    would have to already know. The missed-token audit depends on that distinction.
    """
    return bool(FINGERSPELL_PREFIX.match(token))


def is_discourse(token: str) -> bool:
    """True for discourse machinery (`part:indef`, `BUOY`, `QUOTE/TOPIC`)."""
    return bool(DISCOURSE_PREFIX.match(token))


def lexical_core(token: str) -> str | None:
    """Strip ASLLRP decoration down to the bare concept word, or None if there is none.

    `(25)WHY -> WHY`, `(S)BORN -> BORN`, `WANT+ -> WANT`, `fs-DANA -> DANA`,
    `FIND/FIND-OUT^#OUT -> FIND`, `IX-3p:i -> IX`.

    A fast heuristic for analysis, NOT a validated linguistic parse: it takes the first element
    of a compound or alternation and the first segment of a hyphenated multiword sign, both of
    which are approximations. Treat derived percentages as indicative and check the worked
    examples the diagnostics print.

    Distinct from `data/asllrp_clean.clean_gloss` (which expands notation for data prep) and from
    `evaluation/metrics.normalize_real_asl` (which collapses it for scoring). This one reduces to
    a concept for comparison. Three directions, three functions, one shared vocabulary.
    """
    if is_prosody(token):
        return None
    t = token
    while DECORATION_PREFIX.match(t):
        t = DECORATION_PREFIX.sub("", t)
    t = re.sub(r'^(?:ns-|fs-|#)+', "", t)
    t = LOCUS_SUFFIX.sub("", t)
    t = VARIANT_SUFFIX.sub("", t)
    t = re.split(r'[+/^]', t)[0]
    t = re.sub(r'[^A-Za-z-]', "", t)
    if "-" in t:
        t = t.split("-")[0]
    return t.upper() or None


def is_text_derivable(token: str) -> bool:
    """True if an English-only system could plausibly produce this token at all.

    False for the categories that encode articulation or signing space rather than word choice:
    classifiers, prosody/gesture, pointing signs, discourse machinery, and anything carrying a
    locus or hand marker. This is the predicate behind the "reachable token" analyses; it is a
    statement about the NOTATION, not about any particular model's competence.
    """
    return not (
        is_classifier(token)
        or is_prosody(token)
        or is_pointing(token)
        or is_discourse(token)
        or has_locus(token)
        or has_hand_marker(token)
    )
