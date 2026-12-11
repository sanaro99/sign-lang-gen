"""Steer the gloss toward signs the avatar can actually play.

The GenSL avatar (Bruce) plays recorded motion for a fixed list of glosses (the motion library's
`index.json`, about 2,500 glosses in Dec 2026). A gloss word outside that list is fingerspelled
or skipped, which reads as English, not ASL. This module does two things with that list:

  1. **Prompt hints** (`hint_block`): for each content word of the sentence, the library glosses
     that can express it (`automobile -> CAR`, `blue -> BLUE-COLOR | BLUE-SAD`), and the words
     that have no sign at all, so the model can rephrase. The model chooses; it is free to
     ignore a hint, which matters because only the model sees the meaning in context.
  2. **Swap after generation** (`snap`): a gloss token the library cannot play is replaced by a
     playable one when the mapping is unambiguous: another form of the same word (CARS -> CAR,
     BOUGHT -> BUY), the only sense-marked entry (DAUGHTER-IN-LAW), or a synonym from a
     prebuilt synonym file (AUTOMOBILE -> CAR). Every swap is returned so it can be logged and
     re-checked (SignIR runs after this step in the GenSL pipeline). Ambiguous words are left
     alone and reported, never guessed.

Notation tokens (IX-, POSS-, SELF-, fs-, classifiers, numbers) are never touched: they are
grammar, not vocabulary, and the avatar handles them separately.

The synonym file is optional and built offline by `scripts/build_sign_synonyms.py` (WordNet,
filtered to the library). Nothing here calls a model or needs a network.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_WORD = re.compile(r"[A-Za-z][A-Za-z']*")

# English words that ASL drops or expresses with grammar rather than a lexical sign. They get no
# hint line and are never reported as "no sign".
FUNCTION_WORDS = frozenset("""
a an the of to is am are was were be been being do does did 's 're 'm and or but if so as at by
for from in into on onto with it its this that these those there here i me my mine you your yours
he him his she her hers we us our ours they them their theirs myself yourself himself herself
itself ourselves themselves will would shall should can could may might must has have had
not no than then too very just also
""".split())  # noqa: SIM905

IRREGULAR = {
    "went": "go", "gone": "go", "goes": "go", "ate": "eat", "eaten": "eat", "saw": "see", "seen": "see",
    "did": "do", "done": "do", "had": "have", "has": "have", "bought": "buy", "thought": "think",
    "told": "tell", "gave": "give", "given": "give", "took": "take", "taken": "take", "came": "come",
    "made": "make", "said": "say", "knew": "know", "known": "know", "got": "get", "gotten": "get",
    "felt": "feel", "left": "leave", "met": "meet", "ran": "run", "sat": "sit", "slept": "sleep",
    "taught": "teach", "brought": "bring", "found": "find", "wrote": "write", "written": "write",
    "drove": "drive", "driven": "drive", "drank": "drink", "flew": "fly", "won": "win", "lost": "lose",
    "paid": "pay", "sold": "sell", "kept": "keep", "began": "begin", "begun": "begin", "stole": "steal",
    "children": "child", "men": "man", "women": "woman", "people": "person", "feet": "foot",
    "teeth": "tooth", "mice": "mouse", "better": "good", "best": "good", "worse": "bad", "worst": "bad",
}


def norm_token(token: str) -> str:
    """Canonical sign key, matching the GenSL pipeline's `voice/align.py:norm_token`.

    `(2h)GROW-UP` -> GROW-UP, `i:GIVE:j` -> GIVE, `fs-TONY` -> TONY, `#ALL` -> ALL.
    """
    t = token.strip().strip("*")
    t = re.sub(r"^\(2h\)", "", t, flags=re.IGNORECASE)
    parts = t.split(":")
    if len(parts) == 3 and parts[1]:
        t = parts[1]
    t = t.upper()
    t = re.sub(r"^(FS-|#)", "", t)
    return re.sub(r"[^\w'\-:\"]", "", t)


def is_notation(token: str) -> bool:
    """Grammar/notation tokens the library is not asked to cover."""
    raw = token.strip()
    if raw.lower().startswith("fs-") or raw.lower().startswith("ns-"):
        return True
    t = norm_token(raw)
    if not t or not any(c.isalpha() for c in t):
        return True  # numbers, punctuation
    return bool(re.match(r"^(IX|POSS|SELF|PART|CL|DCL|BCL|ICL|SCL|LCL|PCL|LOC|NS)(\b|[-:])", t)) or '"' in t


def word_forms(word: str) -> list[str]:
    """The word and plausible base forms (cars -> car, stopped -> stop, studies -> study)."""
    w = word.lower().strip("'")
    out = [w]
    if w in IRREGULAR:
        out.append(IRREGULAR[w])
    if w.endswith("'s"):
        out.append(w[:-2])
    for suf, rep in (("ies", "y"), ("ied", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"), ("d", ""),
                     ("ing", ""), ("ing", "e"), ("ly", "")):
        # Not -er/-est: "cater" -> CAT, "number" -> NUMB. Comparatives go through IRREGULAR or the model.
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            base = w[: -len(suf)] + rep
            out.append(base)
            if rep == "" and len(base) >= 4 and base[-1] == base[-2] and base[-1] not in "aeiouls":
                out.append(base[:-1])  # stopped -> stopp -> stop
    return list(dict.fromkeys(out))


def strip_decoration(token: str) -> list[str]:
    """ASLLRP corpus decoration the avatar does not use, removed: `(25)WHY` -> WHY,
    `WANT+` -> WANT, `FIND/FIND-OUT` -> FIND (first alternative), `PAST^NIGHT` -> PAST NIGHT
    (a compound, kept as its parts). Returns the cleaned word(s); [] if nothing is left."""
    t = re.sub(r"^(\([^)]*\))+", "", token.strip())
    t = t.split("/")[0]
    t = t.rstrip("+")
    return [p for p in t.split("^") if p]


@dataclass(frozen=True)
class Swap:
    original: str
    replacement: str
    how: str          # "notation" | "form" | "sense" | "synonym"

    def to_dict(self) -> dict:
        return {"from": self.original, "to": self.replacement, "how": self.how}


class SignLibrary:
    """The set of glosses the avatar can play, with English lookups into it."""

    def __init__(self, glosses: Iterable[str], synonyms: dict[str, list[str]] | None = None,
                 max_senses: int = 4):
        self.glosses = {g for g in (x.strip().upper() for x in glosses) if g}
        self.max_senses = max_senses
        self.direct: dict[str, str] = {}             # "thank you" -> THANK-YOU, "car" -> CAR
        self.senses: dict[str, list[str]] = {}       # "blue" -> [BLUE-COLOR, BLUE-SAD]
        for g in sorted(self.glosses):
            if g.startswith(("FS:", "NUM:")):
                continue
            phrase = g.lower().replace("-", " ")
            self.direct.setdefault(phrase, g)
            if "-" in g:
                self.senses.setdefault(g.split("-", 1)[0].lower(), []).append(g)
        self.synonyms = {w.lower(): [g for g in gs if g.upper() in self.glosses]
                         for w, gs in (synonyms or {}).items()}

    # ---- construction -------------------------------------------------------------------
    @classmethod
    def from_motion_index(cls, index_path: str | Path, synonyms_path: str | Path | None = None,
                          extra: Iterable[str] = ()) -> SignLibrary:
        """Load the avatar's motion library `index.json` (its `glosses` keys), plus optional
        synonym JSON (`{"synonyms": {word: [GLOSS, ...]}}`) and extra playable glosses."""
        index = json.loads(Path(index_path).read_text(encoding="utf-8"))
        glosses = list(index.get("glosses", {})) + list(extra)
        synonyms = None
        if synonyms_path:
            synonyms = json.loads(Path(synonyms_path).read_text(encoding="utf-8")).get("synonyms", {})
        return cls(glosses, synonyms)

    # ---- lookups ------------------------------------------------------------------------
    def playable(self, token: str) -> bool:
        return norm_token(token) in self.glosses

    def lookup(self, word: str) -> tuple[list[str], str]:
        """Library glosses for an English word (or a gloss core, lowercased) and how they were
        found: "direct", "form", "sense", "synonym", or "" when nothing matched."""
        word = word.lower().replace("-", " ").strip()
        forms = word_forms(word) if " " not in word else [word]
        for i, f in enumerate(forms):
            if f in self.direct:
                senses = [g for g in self.senses.get(f, []) if g != self.direct[f]]
                return [self.direct[f], *senses[: self.max_senses - 1]], "direct" if i == 0 else "form"
        for f in forms:
            if f in self.senses:
                return self.senses[f][: self.max_senses], "sense"
        for f in forms:
            if self.synonyms.get(f):
                return self.synonyms[f][: self.max_senses], "synonym"
        return [], ""

    def hint_block(self, text: str) -> str | None:
        """Prompt lines for this sentence's content words: the signs available for each, then
        the words with no sign at all."""
        lines, missing = [], []
        for w in dict.fromkeys(m.lower() for m in _WORD.findall(text)):
            if w in FUNCTION_WORDS or len(w) < 2:
                continue
            found, _ = self.lookup(w)
            if found:
                how = self.lookup(w)[1]
                tag = "(similar meaning, check it fits) " if how == "synonym" else ""
                lines.append(f"{w} -> {tag}{' | '.join(found)}")
            else:
                missing.append(w)
        if missing:
            lines.append("no sign: " + ", ".join(missing))
        return "\n".join(lines) or None

    def snap(self, gloss: str, synonyms: bool = False) -> tuple[str, list[Swap], list[str]]:
        """Replace unplayable gloss words with a playable one when the choice is unambiguous.

        By default only another form of the same word (CARS -> CAR) or a single sense-marked entry
        is used. `synonyms=True` also swaps in a synonym-file entry; off by default because
        dictionary synonyms are often wrong in context (measured on the Dec 2026 library even
        after filtering: miss -> GIRL, career -> CALL). The model sees synonyms as hints instead,
        where it can judge the meaning.

        Returns (new gloss, swaps made, tokens left unplayable)."""
        out, swaps, unplayable = [], [], []
        for tok in gloss.split():
            if is_notation(tok) or self.playable(tok):
                out.append(tok)
                continue
            parts = strip_decoration(tok)
            if parts and parts != [tok] and all(self.playable(p) for p in parts):
                out.extend(norm_token(p) for p in parts)
                swaps.append(Swap(tok, " ".join(norm_token(p) for p in parts), "notation"))
                continue
            core = norm_token(parts[0]) if len(parts) == 1 else norm_token(tok)
            found, how = self.lookup(core)
            if how in ("form", "direct") or (how == "synonym" and synonyms) or (how == "sense" and len(found) == 1):
                out.append(found[0])
                swaps.append(Swap(tok, found[0], how if how != "direct" else "form"))
            else:
                out.append(tok)
                unplayable.append(tok)
        return " ".join(out), swaps, unplayable

    def coverage(self, gloss: str) -> dict:
        """Lexical tokens (non-notation) and how many of them the avatar can play."""
        lexical = [t for t in gloss.split() if not is_notation(t)]
        played = sum(1 for t in lexical if self.playable(t))
        return {"lexical": len(lexical), "playable": played}


HINT_HEADING = ("### Signs the avatar can play (for words in this sentence)\n"
                "Prefer these exact gloss tokens. Where a word lists several, pick the one whose "
                "meaning fits this sentence. For a word marked \"no sign\", use another word that "
                "has a sign if the meaning survives, fingerspell it as fs-WORD if it is a name, or "
                "leave it out only if ASL would not sign it. Never change the meaning to fit the list.")
