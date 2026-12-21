"""Align Gloss tokens to English words (design section 6).

ASL reorders words (topics first, wh-signs last), so alignment is not
monotonic. Each token takes the nearest unused English word that matches by,
in order: exact form, stem, pronoun/index rule, number, small synonym table.
Unmatched tokens stay unaligned and receive no word cues.
"""
from __future__ import annotations

import re

NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}
NUMBER_WORDS.update({"thirty": "30", "forty": "40", "fifty": "50", "hundred": "100", "thousand": "1000"})

PRONOUNS = {
    "IX-1": {"i", "me", "myself"}, "IX-1P": {"i", "me", "myself"},
    "IX-2": {"you", "yourself"}, "IX-2P": {"you", "yourself"},
    "IX-3": {"he", "she", "it", "him", "her", "they", "them", "this", "that", "there"},
    "IX-3P": {"he", "she", "it", "him", "her", "they", "them"},
    "IX-1P-PL": {"we", "us"}, "IX-2P-PL": {"you"}, "IX-3P-PL": {"they", "them"},
    "POSS-1": {"my", "mine", "our"}, "POSS-1P": {"my", "mine"}, "POSS-2": {"your", "yours"},
    "POSS-2P": {"your", "yours"}, "POSS-3": {"his", "her", "their", "its"},
    "POSS-3P": {"his", "her", "their", "its"}, "POSS-1P-PL": {"our", "ours"},
    "SELF-1P": {"myself"}, "SELF-2P": {"yourself"}, "SELF-3P": {"himself", "herself", "itself", "themselves"},
    "WE": {"we", "us"}, "IX-LOC": {"here", "there"},
}
NEGATIVE_WORDS = {"not", "no", "never", "n't", "don't", "doesn't", "didn't", "isn't", "aren't",
                  "wasn't", "weren't", "won't", "can't", "cannot", "couldn't", "shouldn't", "wouldn't"}
SYNONYMS = {
    "NOT": NEGATIVE_WORDS - {"no", "never", "can't", "cannot", "won't"},
    "CAN'T": {"can't", "cannot", "couldn't"}, "CANNOT": {"can't", "cannot"},
    "WON'T": {"won't"}, "NONE": {"none", "nothing", "nobody"}, "NOTHING": {"nothing"},
    "FINISH": {"already", "done", "finished", "finish", "after"}, "WILL": {"will", "going", "gonna"},
    "WANT": {"want", "wants", "wanna"}, "LIKE": {"like", "likes"}, "GOOD": {"good", "well", "fine"},
    "BAD": {"bad", "terrible"}, "HAPPY": {"happy", "glad"}, "SAD": {"sad", "unhappy"},
    "BIG": {"big", "large", "huge"}, "SMALL": {"small", "little", "tiny"}, "MANY": {"many", "lots", "lot"},
    "HOW-MANY": {"many"}, "WHY": {"why"}, "WHAT": {"what"}, "WHERE": {"where"}, "WHO": {"who", "whom"},
    "WHEN": {"when"}, "HOW": {"how"}, "WHICH": {"which"}, "YES": {"yes", "yeah", "yep"},
    "NO": {"no", "nope"}, "HAVE": {"have", "has", "had", "got"}, "GO": {"go", "goes", "went", "going"},
    "SEE": {"see", "saw", "seen", "look", "watch"}, "KNOW": {"know", "knew", "known"},
}
SUFFIXES = ("ing", "ed", "es", "s", "ly")


def norm_word(text: str) -> str:
    return re.sub(r"^[^\w']+|[^\w']+$", "", text.lower())


def norm_token(token: str) -> str:
    """Canonical sign key for ASLLRP-style gloss tokens.

    `(2h)GROW-UP` -> GROW-UP, `1:GIVE:3` / `i:GIVE:j` -> GIVE, `fs-TONY` -> TONY, `ns-CHICAGO` -> CHICAGO,
    `#ALL` -> ALL, `IX-1p` -> IX-1P. Depicting constructions (DCL:..., 5"...") keep
    their prefix so they never match an English word.
    """
    t = token.strip().strip("*")
    t = re.sub(r"^\(2h\)", "", t, flags=re.IGNORECASE)
    parts = t.split(":")
    if len(parts) == 3 and parts[1]:
        t = parts[1]
    t = t.upper()
    t = re.sub(r"^NS-", "", t)   # ns-CHICAGO: ASLLRP's mark for a name sign
    t = re.sub(r"^(FS-|#)", "", t)
    return re.sub(r"[^\w'\-:\"]", "", t)


def stem(word: str) -> str:
    w = word.lower()
    for suf in SUFFIXES:
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _matches(token: str, word: str) -> int:
    """Rule rank: 1 exact, 2 stem, 3 pronoun, 4 number, 5 synonym, 0 none."""
    if not word:
        return 0
    if token.lower() == word:
        return 1
    if stem(token) == stem(word):
        return 2
    if word in PRONOUNS.get(token, ()):
        return 3
    if NUMBER_WORDS.get(word) == token or (token.isdigit() and word == token):
        return 4
    if word in SYNONYMS.get(token, ()):
        return 5
    return 0


def align(tokens: list[str], words: list[str]) -> list[list[int]]:
    """For each token, the English word indices it translates (possibly empty)."""
    nw = [norm_word(w) for w in words]
    used: set[int] = set()
    out: list[list[int]] = []
    n_tok = max(len(tokens), 1)
    for ti, raw in enumerate(tokens):
        tok = norm_token(raw)
        expected = ti * (len(words) - 1) / max(n_tok - 1, 1) if words else 0
        if "-" in tok and tok not in PRONOUNS:
            # Compound signs (HOW-MANY, NOT-YET) take all their parts when every part matches.
            idx: list[int] = []
            for part in tok.split("-"):
                b = _best(part, nw, used | set(idx), expected)
                if b is None:
                    break
                idx.append(b)
            else:
                out.append(sorted(idx))
                used.update(idx)
                continue
        best = _best(tok, nw, used, expected)
        if best is None:
            out.append([])
            continue
        used.add(best)
        out.append([best])
    return out


def _best(tok: str, nw: list[str], used: set[int], expected: float) -> int | None:
    scored = []
    for wi, w in enumerate(nw):
        if wi in used:
            continue
        rank = _matches(tok, w)
        if rank:
            scored.append((rank, abs(wi - expected), wi))
    return min(scored)[2] if scored else None
