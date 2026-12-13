"""Plain English before translation (the "plain-English rewrite" step of the GenSL plan, 2026-12-12).

Spoken captions are long, informal and full of idioms; the translator does best on short, literal
sentences. Two steps, both optional:

  1. **Rules** (`rule_rewrite`, no model, microseconds): spell out contractions so negation is a
     separate word ("don't" -> "do not"), and informal forms ("gonna" -> "going to"). Nothing is
     dropped and nothing is guessed: an ambiguous contraction ("he'd" = had/would) is left alone.
  2. **Model rewrite** (`REWRITE_SYSTEM`, one short model call): only for sentences that look hard
     (`is_hard`: long, several clauses, passive voice, idiom-like phrasing). The model is asked for
     short, literal, active sentences that keep every fact.

Research behind it: rewriting the input into simpler English improves LLM translation, but easier
rewrites also drift from the meaning, so a rewrite is only safe when something checks it and the
better translation is *selected* (Ki & Carpuat, "Automatic Input Rewriting Improves Translation
with Large Language Models", NAACL 2025: simplification helped, paraphrasing hurt, and quality-
aware selection gave the gains). Here `preserves` is a deterministic fact check of the rewrite
(numbers, negation, question, names, length), and the gloss made from the rewrite is only one
candidate in `voice/choose.py`, which picks between it and the gloss of the original English.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from .align import NUMBER_WORDS

# --------------------------------------------------------------------------- rules
_A = r"\*?"   # emphasis asterisks may wrap a word ("*don't*")
# A negative contraction before its subject ("Why didn't you", "Can't we") stays as it is: spelled out it reads
# "Why did you not", and measured on gemma4 the translator then dropped the NOT (2026-12-12).
_NOT_BEFORE_SUBJECT = r"(?!\s+\*?(?:I|you|he|she|it|we|they|there)\b)"
CONTRACTIONS = [
    # negation first: can't / won't / shan't are irregular
    (r"\b([Cc])an't\b" + _NOT_BEFORE_SUBJECT, r"\1annot"),
    (r"\b([Ww])on't\b" + _NOT_BEFORE_SUBJECT, r"\1ill not"),
    (r"\b([Ss])han't\b" + _NOT_BEFORE_SUBJECT, r"\1hall not"),
    (r"\b([Aa])in't\b" + _NOT_BEFORE_SUBJECT, r"\1m not"),
    (r"\b(\w+)n't\b" + _NOT_BEFORE_SUBJECT, r"\1 not"),
    (r"\b([Ii])'m\b", r"\1 am"),
    (r"\b(\w+)'re\b", r"\1 are"),
    (r"\b(\w+)'ve\b", r"\1 have"),
    (r"\b(\w+)'ll\b", r"\1 will"),
    (r"\b([Ll])et's\b", r"\1et us"),
    # 's after these pronouns is "is", except before "been"/"got", where it is "has".
    (r"\b(it|that|what|there|here|he|she|who|where|how)'s(?=\s+\*?(?:been|got)\b)", r"\1 has"),
    (r"\b(It|That|What|There|Here|He|She|Who|Where|How)'s(?=\s+\*?(?:been|got)\b)", r"\1 has"),
    (r"\b(it|that|what|there|here|he|she|who|where|how)'s\b", r"\1 is"),
    (r"\b(It|That|What|There|Here|He|She|Who|Where|How)'s\b", r"\1 is"),
]
INFORMAL = [
    (r"\b([Gg])onna\b", r"\1oing to"), (r"\b([Ww])anna\b", r"\1ant to"), (r"\b([Gg])otta\b", r"\1ot to"),
    (r"\b([Hh])afta\b", r"\1ave to"), (r"\b([Ll])emme\b", r"\1et me"), (r"\b([Gg])imme\b", r"\1ive me"),
    (r"\b([Kk])inda\b", r"\1ind of"), (r"\b([Ss])orta\b", r"\1ort of"), (r"\b([Dd])unno\b", r"\1o not know"),
    (r"\b([Yy])eah\b", r"\1es"), (r"\b([Yy])a\b(?=\s+know\b)", r"\1ou"),
]
# "am/is/are going to <verb>" is the future: "will <verb>". Left as "going to", the translator and the sign
# library's synonym hints turned it into GO or DEPARTURE (measured 2026-12-12). Not after "was/were" (a past
# plan), and not before a place or a noun phrase ("going to the store", "going to school").
FUTURE = [
    (r"\b(?:am|is|are)\s+going\s+to\s+(?!(?:the|a|an|my|your|his|her|its|our|their|this|that|these|those|"
     r"school|work|bed|church|class|college|town|court|jail|prison|sleep\s+over)\b)(?=\*?[a-z])", "will "),
]
RULES_VERSION = "plain-rules-v2"


def rule_rewrite(text: str) -> tuple[str, list[str]]:
    """Spell out contractions and informal forms. Returns (text, list of changes)."""
    out, changes = text.replace("’", "'"), []
    for pattern, repl in CONTRACTIONS + INFORMAL + FUTURE:
        new = re.sub(pattern, repl, out)
        if new != out:
            changes.extend(m.group(0) for m in re.finditer(pattern, out))
            out = new
    return out, changes


# --------------------------------------------------------------------------- when to ask the model
PASSIVE = re.compile(r"\b(?:is|are|was|were|be|been|being|get|got|gets)\s+(?:\w+ly\s+)?\w+(?:ed|en|wn|ght|lt)\b"
                     r"(?:\s+by\b)?", re.IGNORECASE)
CLAUSE = re.compile(r"\b(?:which|whom|whose|although|though|whereas|unless|whether|despite|because|since)\b", re.IGNORECASE)
# Phrases that usually mean something other than their words. A hint only; the model decides.
IDIOM_HINTS = re.compile(
    r"\b(?:break a leg|piece of cake|under the weather|hit the (?:road|sack|books)|on the fence|"
    r"spill the beans|call it a day|cut corners|the last straw|once in a blue moon|out of the blue|"
    r"no big deal|a big deal|get the hang|figure(?:d|s)? (?:it |this |that )?out|pull(?:ed|ing|s)? (?:it |this |that )?off|"
    r"wrap(?:ped)? (?:it |this )?up|end(?:ed)? up|turn(?:ed|s)? out|come(?:s)? up with|"
    r"blow(?:s|n)? (?:my|your|his|her|their) mind|by the way|at the end of the day|"
    r"to be honest|kind of|sort of|a lot of|tons of|in a nutshell|so far so good|"
    r"keep (?:an )?eye on|on the other hand|make sense|made sense|makes sense)\b", re.IGNORECASE)


def is_hard(text: str, min_words: int = 14) -> list[str]:
    """Reasons a sentence may be worth rewriting. Empty list: leave it as it is."""
    words = re.findall(r"[A-Za-z0-9']+", text)
    reasons = []
    if len(words) >= min_words:
        reasons.append(f"{len(words)} words")
    if len(re.findall(r"[,;:—]|\s-\s", text)) >= 2:
        reasons.append("several clauses")
    if CLAUSE.search(text):
        reasons.append("subordinate clause")
    if PASSIVE.search(text) and re.search(r"\bby\b", text, re.IGNORECASE):
        reasons.append("passive voice")
    if IDIOM_HINTS.search(text):
        reasons.append("idiom or figure of speech")
    return reasons


REWRITE_SYSTEM = (
    "You rewrite spoken English so it is easy to translate into American Sign Language.\n"
    "Rules:\n"
    "- Use short, plain sentences in active voice, in the order things happen. Split long sentences.\n"
    "- Replace idioms and figures of speech with their literal meaning.\n"
    "- Keep every person, name, thing, number, time, place, negation (not, never, no) and question, "
    "and who does what to whom. Do not add anything and do not explain.\n"
    "- Keep words wrapped in *asterisks* wrapped the same way.\n"
    "- If the English is already plain, return it unchanged.\n"
    "Output only the rewritten English, on one line.")
REWRITE_VERSION = "plain-rewrite-v1"
REWRITE_SHA256 = hashlib.sha256(REWRITE_SYSTEM.encode("utf-8")).hexdigest()


def clean_rewrite(raw: str) -> str:
    """First non-empty line of the model's answer, without a label or quotes."""
    for line in (raw or "").splitlines():
        line = re.sub(r"^\s*(?:rewrite|rewritten(?: english)?|english|output)\s*:\s*", "", line.strip(), flags=re.IGNORECASE)
        line = line.strip().strip('"').strip()
        if line:
            return line
    return ""


# --------------------------------------------------------------------------- is the meaning kept?
NEGATION = re.compile(r"\b(?:not|no|never|nothing|nobody|none|neither|nor|without|cannot|n't)\b|n't\b", re.IGNORECASE)
_NUM_WORD = re.compile(r"\b(" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")\b", re.IGNORECASE)
SENTENCE_START = re.compile(r"(?:^|[.!?]\s+)\*?([A-Z][a-z]+)")
NOT_NAMES = frozenset(["I", "I'm", "I'll", "I've", "I'd", "Hi", "Hello", "Hey", "Yes", "No", "Ok", "Okay", "Today", "Tomorrow", "Yesterday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December", "Mr", "Mrs", "Ms", "Dr", "English", "ASL"])


def numbers(text: str) -> list[str]:
    plain = text.replace("*", "")
    digits = re.findall(r"\d+(?:[.,]\d+)?", plain)
    return sorted(digits + [NUMBER_WORDS[w.lower()] for w in _NUM_WORD.findall(plain)])


def names(text: str) -> set[str]:
    """Capitalised words that are not at the start of a sentence: likely names and places."""
    plain = text.replace("*", "")
    starts = {m.start(1) for m in SENTENCE_START.finditer(plain)}
    return {m.group(0) for m in re.finditer(r"\b[A-Z][a-zA-Z'-]+\b", plain)
            if m.start() not in starts and m.group(0) not in NOT_NAMES}


@dataclass
class Rewrite:
    original: str
    text: str                        # what the translator gets
    rules: list[str] = field(default_factory=list)
    model: str | None = None         # the model's rewrite, if one was asked for
    kept: bool = False               # was the model rewrite used
    why: list[str] = field(default_factory=list)       # why the model was asked
    rejected: list[str] = field(default_factory=list)  # why the model rewrite was thrown away
    latency_s: float = 0.0

    def to_dict(self) -> dict:
        return {"text": self.text, "rules": self.rules, "model": self.model, "kept": self.kept,
                "why": self.why, "rejected": self.rejected, "latencyS": round(self.latency_s, 3)}


def preserves(original: str, rewrite: str) -> list[str]:
    """Problems with a rewrite, checked without a model. Empty list: no fact visibly lost or added.

    Checks numbers (as digits), negation present or absent, question kept, names kept, and that the
    rewrite is not much shorter or longer. Contractions are spelled out on both sides first."""
    a, _ = rule_rewrite(original)
    b, _ = rule_rewrite(rewrite)
    problems = []
    if not b.strip():
        return ["empty rewrite"]
    if numbers(a) != numbers(b):
        problems.append(f"numbers changed ({' '.join(numbers(a)) or 'none'} -> {' '.join(numbers(b)) or 'none'})")
    na, nb = len(NEGATION.findall(a)), len(NEGATION.findall(b))
    if (na > 0) != (nb > 0) or (na != nb and min(na, nb) == 0):
        problems.append("negation added or dropped")
    if ("?" in a) != ("?" in b):
        problems.append("question added or dropped")
    lost = sorted(n for n in names(a) if n.lower() not in b.lower())
    if lost:
        problems.append("names dropped: " + ", ".join(lost))
    wa, wb = len(re.findall(r"\w+", a)), len(re.findall(r"\w+", b))
    if wb > 1.4 * wa + 3:
        problems.append(f"grew from {wa} to {wb} words")
    if wb < 0.45 * wa:
        problems.append(f"shrank from {wa} to {wb} words")
    return problems
