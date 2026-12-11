"""Discourse memory: what the passage has set up so far, instead of the raw neighbouring sentences.

Why not the summer buffer (`buffer.py`)? On ASLLRP it did not change sign choice (sign-F1 null at
every window size) and it leaked: 20-42% of outputs copied words from the neighbouring sentences
into the target gloss, rising with window size (docs/decision_log.md, 2026-08-18). The neighbours'
full text is mostly material the target sentence does not say.

ASL uses earlier sentences for a few specific things: a person or place is introduced once (name
or fingerspelling), placed at a spot in signing space, and later sentences point to that spot
instead of repeating the name; and a topic that is already established does not need to be set up
again. So this builder passes only that state:

  - referents: names introduced earlier in the passage, each with the locus letter it was given
    (i, j, k, ... in order of first mention) and how it was glossed (fs-JOHN), plus how many
    sentences ago it was last mentioned;
  - ongoing topic: content words that recur across the last few sentences.

It never looks ahead (no later sentences), and it never shows earlier sentences' wording. Leakage
should therefore fall sharply; whether quality rises has to be measured (the discourse probe set,
`probes/`, and SignIR's checks), not assumed.

Two ways to feed it:
  - research runs: `DiscourseMemory(paragraphs)` reads preceding sentences of the same document,
    and their glosses from `prior_glosses`, exactly like the summer buffer;
  - live captions: `remember(doc_id, english, gloss)` after each sentence, and `add_referent(...)`
    when another component (e.g. SignIR's mention list) knows a name the capitalisation rule missed.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from ..data.loaders import Example

LOCI = "ijklmnop"
_TOKEN = re.compile(r"[A-Za-z][A-Za-z'\-]*")
# Capitalised words that are not names when they appear mid-sentence.
NOT_NAMES = frozenset("""
I I'm I've I'll I'd OK Mr Mrs Ms Dr Monday Tuesday Wednesday Thursday Friday Saturday Sunday January
February March April May June July August September October November December English ASL
""".split())  # noqa: SIM905
STOP = frozenset("""
a an the of to is am are was were be been being do does did and or but if so as at by for from in
into on onto with it its this that these those there here i me my you your he him his she her we us
our they them their will would shall should can could may might must has have had not no than then
too very just also what when where who why how which about after before because over under again
some any all more most other such only own same few many much one two said says say get got went
""".split())  # noqa: SIM905


@dataclass
class Referent:
    label: str
    locus: str
    gloss: str
    first: int
    last: int


def _names(text: str, known: frozenset[str] | set[str] = frozenset()) -> list[str]:
    """Capitalised words (and runs of them) that are not sentence-initial: 'John', 'New York'.
    A sentence-initial word counts when it is in `known` (seen mid-sentence before)."""
    words = _TOKEN.findall(text)
    out, run = [], []
    for i, w in enumerate(words):
        cap = w[0].isupper() and w not in NOT_NAMES and (i > 0 or w in known)
        if cap:
            run.append(w)
        else:
            if run:
                out.append(" ".join(run))
            run = []
    if run:
        out.append(" ".join(run))
    return out


def _content(text: str) -> set[str]:
    return {w.lower() for w in _TOKEN.findall(text) if w.lower() not in STOP and len(w) > 2}


def _gloss_for(label: str, gloss: str | None) -> str:
    """How the name was glossed earlier, if visible (fs-JOHN, ns-JOHN, JOHN), else fs-NAME."""
    key = label.upper().replace(" ", "-")
    for tok in (gloss or "").split():
        core = re.sub(r"^(fs-|ns-|#)+", "", tok, flags=re.IGNORECASE).upper()
        if core.replace("-", "") == key.replace("-", ""):
            return tok
    return "fs-" + key


class DiscourseMemory:
    def __init__(self, paragraphs=None, topic_window: int = 3, max_referents: int = len(LOCI)):
        self.by_doc = {p.doc_id: p.sentences for p in (paragraphs or [])}
        self.topic_window = topic_window
        self.max_referents = max_referents
        self.history: dict[str, list[tuple[str, str]]] = {}     # live mode: doc -> [(english, gloss)]
        self.extra: dict[str, list[tuple[str, str]]] = {}       # doc -> [(label, gloss)] added by caller

    # ---- live mode ------------------------------------------------------------------------
    def remember(self, doc_id: str, english: str, gloss: str = "") -> None:
        self.history.setdefault(doc_id, []).append((english, gloss))

    def add_referent(self, doc_id: str, label: str, gloss: str | None = None) -> None:
        self.extra.setdefault(doc_id, []).append((label, gloss or "fs-" + label.upper().replace(" ", "-")))

    # ---- shared ---------------------------------------------------------------------------
    def _previous(self, example: Example, prior_glosses: dict | None) -> list[tuple[str, str]]:
        if example.doc_id is None:
            return []
        if example.doc_id in self.by_doc and example.sent_idx is not None:
            sents = self.by_doc[example.doc_id][: example.sent_idx]
            return [(s.text, (prior_glosses or {}).get((example.doc_id, j), "")) for j, s in enumerate(sents)]
        return list(self.history.get(example.doc_id, []))

    def state(self, example: Example, prior_glosses: dict | None = None) -> tuple[list[Referent], list[str]]:
        prev = self._previous(example, prior_glosses)
        refs: dict[str, Referent] = {}
        n = len(prev)
        for label, gloss in self.extra.get(example.doc_id or "", []):
            if label.lower() not in refs and len(refs) < self.max_referents:
                refs[label.lower()] = Referent(label, LOCI[len(refs)], gloss, 0, n - 1)
        # Names seen mid-sentence anywhere earlier also count when they open a later sentence.
        known: set[str] = set()
        for text, gloss in prev:
            for name in _names(text):
                known.update(name.split())
            # A name that opens a sentence is caught when that sentence's gloss fingerspelled it.
            spelled = {re.sub(r"^(fs-|ns-)+", "", t, flags=re.IGNORECASE).upper()
                       for t in (gloss or "").split() if t.lower().startswith(("fs-", "ns-"))}
            known.update(w for w in _TOKEN.findall(text) if w[0].isupper() and w.upper() in spelled)
        for j, (text, gloss) in enumerate(prev):
            for name in _names(text, known):
                key = name.lower()
                if key in refs:
                    refs[key].last = j
                elif len(refs) < self.max_referents:
                    refs[key] = Referent(name, LOCI[len(refs)], _gloss_for(name, gloss), j, j)
        recent = [_content(t) for t, _ in prev[-self.topic_window:]]
        counts = Counter(w for s in recent for w in s)
        names = {w.lower() for r in refs.values() for w in r.label.split()}
        topic = sorted(w for w, c in counts.items() if c >= 2 and w not in names)
        return list(refs.values()), topic

    def build(self, example: Example, prior_glosses: dict | None = None) -> str | None:
        refs, topic = self.state(example, prior_glosses)
        if not refs and not topic:
            return None
        n = len(self._previous(example, prior_glosses))
        lines = []
        if refs:
            lines.append("People, places and things already introduced, with their spot in signing space:")
            for r in refs:
                ago = n - r.last
                when = "in the previous sentence" if ago == 1 else f"{ago} sentences ago"
                lines.append(f"- {r.label}: glossed {r.gloss}, placed at locus {r.locus} (last mentioned {when})")
            free = LOCI[len(refs)] if len(refs) < len(LOCI) else None
            lines.append("If a pronoun in this sentence clearly means one of them, point to its locus "
                         "(IX-3p:i) instead of repeating the name. A name mentioned again after a long "
                         "gap may be repeated with its point." +
                         (f" A newly introduced person or place goes at the next free locus ({free})." if free else ""))
        if topic:
            lines.append("Ongoing topic (already set up; no need to introduce it again): " + ", ".join(topic))
        lines.append("Gloss only what the target sentence says. Do not add anything from this memory "
                     "that the sentence does not mention or refer to.")
        return "\n".join(lines)
