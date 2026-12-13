"""Best of several glosses (the "n-best pick" step of the GenSL plan, 2026-12-12).

A small local model's first gloss is often fine and sometimes wrong in a way a check can see: a
negation added or dropped, a number changed, a sign repeated, words Bruce cannot sign. When the
first gloss shows such a problem (or always, if asked), a few more candidates are made and the
best one is signed:

  * **plain**: the gloss of a plain-English rewrite of the sentence (`voice/plain.py`), only for
    sentences that look hard and only when the rewrite keeps the facts;
  * **fix**: the translator asked again with the first gloss's problems named (the same note the
    gloss check's one retry sends), only when the first gloss has a high-confidence alarm or fails
    the sanity check;
  * **drop-not**: the first gloss with its NOT removed, only when SignIR says the gloss added a negation
    and no English word implies one (no model call);
  * **sample**: the same prompt again with some randomness (temperature), different seeds. With
    Ollama the repeated prompt is cached, so a sample costs only the writing of the gloss.

Every candidate is scored without a reference translation, by checks that do not need a model:

  1. SignIR's high-confidence meaning alarms (people/things, action, negation, numbers, roles),
  2. the sanity check (empty, cut off, loops, runaway length; `gloss_check.sanity`),
  3. SignIR's low-confidence alarms,
  4. facts SignIR could confirm (more is better: the gloss states the meaning openly),
  5. content signs Bruce has no recording for (they would be fingerspelled),
  6. agreement with the other candidates (a cheap form of minimum-Bayes-risk / self-consistency
     selection: the gloss most like the others is least likely to be a one-off mistake),
  7. and finally the first gloss wins a tie.

The order is lexicographic so the reason for a pick can be said in one line. Research behind it:
quality-estimation reranking of n-best lists improves MT (Fernandes et al. 2022, "Quality-Aware
Decoding"; QE reranking for documents, 2025), and the 2026 Mexican Sign Language text-to-gloss
shared task's best fine-tuned systems reranked 6 beams by length, repetition and gloss-vocabulary
fit. Caveat: SignIR both helps pick and later checks the pick, so SignIR verdicts alone cannot show
that picking helped; measure with references or people (tools/eval_translation.py).
"""
from __future__ import annotations

import asyncio
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from .align import norm_token
from .gloss_check import sanity

ALARMS = ("MISMATCH", "MISSING")
FREE = frozenset({"drop-not"})       # candidate kinds made without a model call


@dataclass
class Candidate:
    gloss: str
    outcome: str = "ok"
    source: str = "first"            # first | plain | sample-1 | sample-2 ...
    english: str = ""                # the English this gloss was made from
    latency_s: float = 0.0
    signir: dict | None = None
    sanity: list[str] = field(default_factory=list)
    unplayable: list[str] = field(default_factory=list)
    agreement: float = 0.0
    extras: dict | None = None
    usage: dict | None = None

    def counts(self) -> dict:
        checks = (self.signir or {}).get("checks", {}) if (self.signir or {}).get("status") == "ok" else {}
        st = [(v.get("status"), v.get("confidence")) for v in checks.values()]
        return {"high": sum(1 for s, c in st if s in ALARMS and c == "high"),
                "low": sum(1 for s, c in st if s in ALARMS and c != "high"),
                "match": sum(1 for s, _ in st if s == "MATCH"),
                "sanity": len(self.sanity), "unplayable": len(self.unplayable)}

    def key(self, index: int) -> tuple:
        c = self.counts()
        return (c["high"], c["sanity"], c["low"], -c["match"], c["unplayable"], -round(self.agreement, 2), index)

    def to_dict(self) -> dict:
        return {"gloss": self.gloss, "source": self.source, "english": self.english, "outcome": self.outcome,
                "latencyS": round(self.latency_s, 3), "sanity": self.sanity, "unplayable": self.unplayable,
                "agreement": round(self.agreement, 3), **{k: v for k, v in self.counts().items() if k != "sanity"},
                "signir": {k: v.get("status") for k, v in ((self.signir or {}).get("checks") or {}).items()}}


@dataclass
class Choice:
    gloss: str
    picked: Candidate
    candidates: list[Candidate]
    reason: str
    triggered: list[str]
    rewrite: dict | None = None

    def to_dict(self) -> dict:
        return {"picked": self.picked.source, "reason": self.reason, "triggered": self.triggered,
                "candidates": [c.to_dict() for c in self.candidates],
                **({"rewrite": self.rewrite} if self.rewrite else {})}


def _content(token: str) -> str | None:
    """The sign key of a content token, or None for grammar/notation (points, spelling, numbers)."""
    raw = token.strip()
    low = raw.lower()
    if not raw or low.startswith(("fs-", "ns-", "ix", "poss-", "self-", "dcl", "bcl", "icl", "lcl", "scl", "#")):
        return None
    t = norm_token(raw)
    if not t or not any(ch.isalpha() for ch in t) or t.startswith(("IX", "POSS", "SELF")):
        return None
    return t


def unplayable(gloss: str, playable: Callable[[str], bool] | None) -> list[str]:
    if playable is None:
        return []
    out = []
    for tok in gloss.split():
        key = _content(tok)
        if key and not playable(tok):
            out.append(key)
    return out


def _bag(gloss: str) -> Counter:
    return Counter(t for t in (norm_token(x) for x in gloss.split()) if t)


def overlap(a: str, b: str) -> float:
    """Token F1 between two glosses (order ignored)."""
    ca, cb = _bag(a), _bag(b)
    common = sum((ca & cb).values())
    if not common:
        return 0.0
    p, r = common / max(sum(cb.values()), 1), common / max(sum(ca.values()), 1)
    return 2 * p * r / (p + r)


def problems_of(c: Candidate, unplayable_trigger: int) -> list[str]:
    """Why the first gloss is worth a second look. Empty list: sign it as it is."""
    out = list(c.sanity)
    n = c.counts()
    if n["high"] or n["low"]:
        out.append(f"{n['high'] + n['low']} meaning alarm(s)")
    if unplayable_trigger and len(c.unplayable) >= unplayable_trigger:
        out.append(f"{len(c.unplayable)} word(s) Bruce cannot sign")
    return out


def _reason(best: Candidate, first: Candidate) -> str:
    if best is first:
        return "first gloss kept (no candidate scored better)"
    b, f = best.counts(), first.counts()
    for name, label in (("high", "fewer high-confidence meaning alarms"), ("sanity", "fewer sanity problems"),
                        ("low", "fewer low-confidence meaning alarms")):
        if b[name] < f[name]:
            return label
    if b["match"] > f["match"]:
        return "more facts confirmed"
    if b["unplayable"] < f["unplayable"]:
        return "more words Bruce can sign"
    return "agrees most with the other candidates"


async def score(c: Candidate, english: str, signir, playable, to_thread) -> Candidate:
    c.sanity = sanity(english, c.gloss, c.outcome)
    c.unplayable = unplayable(c.gloss, playable)
    if signir is None or not c.gloss:
        c.signir = {"status": "unavailable"}
    else:
        c.signir = await to_thread(signir.check, english, c.gloss)
    return c


async def choose(english: str, first: Candidate, make: Callable[[str], Awaitable[Candidate | None]],
                 sources: list[str], signir=None, playable: Callable[[str], bool] | None = None,
                 mode: str = "problems", unplayable_trigger: int = 2, to_thread=None) -> Choice:
    """Pick the best of `first` and the candidates `make(source)` produces for each of `sources`.

    `english`: the original sentence (asterisks removed); every candidate is checked against it, also
    the ones made from a rewrite. `mode`: "problems" makes more candidates only when the first one
    shows a problem, "always" always does, "off" never does. `make` may return None (for example
    when a rewrite was not safe); that source is then skipped."""
    to_thread = to_thread or asyncio.to_thread
    await score(first, english, signir, playable, to_thread)
    triggered = problems_of(first, unplayable_trigger)
    candidates = [first]
    if mode == "always" or (mode == "problems" and triggered):
        queue = list(sources)
        while queue:
            source = queue.pop(0)
            c = await make(source)
            if c is None and not source.startswith("sample") and source not in FREE:
                # Nothing to do for this source (a rewrite that was not safe, no alarm to fix):
                # spend the slot on a sample instead.
                queue.append(f"sample-{1 + sum(s.startswith('sample') for s in sources)}")
                sources = [*sources, queue[-1]]
                continue
            if c is None or not c.gloss:
                continue
            if any(c.gloss == x.gloss for x in candidates):
                c.signir, c.sanity, c.unplayable = {"status": "duplicate"}, [], []
                candidates.append(c)
                continue
            candidates.append(await score(c, english, signir, playable, to_thread))
    unique = [c for c in candidates if (c.signir or {}).get("status") != "duplicate"]
    for c in unique:
        others = [overlap(c.gloss, o.gloss) for o in candidates if o is not c]
        c.agreement = sum(others) / len(others) if others else 0.0
    best = min(unique, key=lambda c: c.key(candidates.index(c)))
    return Choice(best.gloss, best, candidates, _reason(best, first), triggered)


def pick(candidates: list[Candidate]) -> Candidate:
    """The pick among already-scored candidates (offline replays of `choose` in tools/eval_translation.py)."""
    unique = []
    for c in candidates:
        if c.gloss and all(c.gloss != u.gloss for u in unique):
            unique.append(c)
    for c in unique:
        others = [overlap(c.gloss, o.gloss) for o in candidates if o is not c]
        c.agreement = sum(others) / len(others) if others else 0.0
    return min(unique, key=lambda c: c.key(candidates.index(c)))


def plan_sources(n_candidates: int, order: list[str], hard: list[str]) -> list[str]:
    """Which extra candidates to make, in order. `order` names the kinds: "plain" (the gloss of a plain
    rewrite; hard sentences only), "fix" (asked again with the first gloss's problems named, as the
    gloss check's retry does) and "sample". Slots left over are filled with samples. "drop-not" needs no
    model call, so it never takes a slot."""
    extra = max(0, n_candidates - 1)
    free = [s for s in order if s in FREE]
    out = [s for s in order if s in ("plain", "fix") and (s != "plain" or hard)][:extra]
    out += [f"sample-{i}" for i in range(1, extra - len(out) + 1)]
    return free + out


# Words that carry negation without NOT, so a NOT in the gloss may be right (refuse -> NOT WANT).
IMPLIED_NEGATION = re.compile(
    r"\b(?:not|no|never|nothing|nobody|none|neither|nor|without|cannot|can't|won't|n't|refuse[sd]?|fail(?:s|ed)?|"
    r"lack(?:s|ed)?|miss(?:es|ed)?|den(?:y|ies|ied)|forb[ia]d|unable|hardly|barely|rarely|seldom|stop(?:s|ped)?|"
    r"quit|lose|lost|absent|instead|rather|except|only)\b|n't\b", re.IGNORECASE)
NOT_TOKENS = frozenset({"NOT", "#NOT", "NOT-YET", "NONE", "NEVER", "NO", "#NO"})


def drop_negation(english: str, first: Candidate) -> Candidate | None:
    """The first gloss without its negation signs, when SignIR says the gloss added a negation the English
    does not have and the English has no word that could imply one. Measured on gemma4: "Pepper is very shy,
    but he loves children" came back as PEPPER SHY NOT LOVE CHILDREN in all four candidates. No model call;
    the result is only a candidate and is scored like the others."""
    checks = (first.signir or {}).get("checks") or {}
    neg = checks.get("negation") or {}
    if neg.get("status") not in ALARMS or IMPLIED_NEGATION.search(english.replace("*", "")):
        return None
    kept = [t for t in first.gloss.split() if t.upper().strip("?!.,") not in NOT_TOKENS]
    if not kept or len(kept) == len(first.gloss.split()):
        return None
    return Candidate(" ".join(kept), first.outcome, "drop-not", first.english, 0.0,
                     extras=first.extras, usage=first.usage)


def strip_marks(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("*", "")).strip()
