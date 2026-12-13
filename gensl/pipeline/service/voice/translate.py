"""Translation with delivery in mind (design section 6, task 2.3).

Prominent words are wrapped in *asterisks* in the English sent to the
existing GlossGenerator. A short, versioned addition to the system prompt
tells the model what the asterisks mean. Fillers never reach the model.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .delivery import Delivery
from .plain import REWRITE_SHA256, REWRITE_SYSTEM, REWRITE_VERSION, RULES_VERSION, Rewrite, clean_rewrite, \
    preserves, rule_rewrite

EMPHASIS_NOTE = ("Words in *asterisks* were emphasised by the speaker. Keep that emphasis in the gloss; "
                 "if exactly one word is strongly emphasised, place its sign at the end of the sentence. "
                 "Never output asterisks.")
EMPHASIS_NOTE_VERSION = "emphasis-v1"
EMPHASIS_NOTE_SHA256 = hashlib.sha256(EMPHASIS_NOTE.encode("utf-8")).hexdigest()


def marked_text(d: Delivery) -> str:
    """English for the translator: fillers removed, prominent words marked."""
    out = []
    for w in d.words:
        if w.filler:
            continue
        if w.prominent:
            m = re.match(r"^(\W*)(.*?)(\W*)$", w.text)
            lead, core, tail = m.groups() if m else ("", w.text, "")
            out.append(f"{lead}*{core}*{tail}" if core else w.text)
        else:
            out.append(w.text)
    return " ".join(out)


def clean_gloss(gloss: str) -> str:
    return re.sub(r"\s+", " ", gloss.replace("*", "")).strip()


@dataclass(frozen=True)
class Translation:
    english: str
    gloss: str
    outcome: str          # "ok", "empty_gloss" or "truncated"
    usage: dict
    extras: dict | None = None   # what the generator used: shots, memory text, library swaps


class Translator:
    """Wraps LocalGenerator (any OpenAI-style model server, Ollama by default).

    `plain_rules`: spell out contractions and informal forms before translating (voice/plain.py)."""

    def __init__(self, generator, plain_rules: bool = False) -> None:
        self.generator = generator
        self.plain_rules = plain_rules
        if hasattr(generator, "system_addition"):
            generator.system_addition = EMPHASIS_NOTE

    def info(self) -> dict:
        out = {"promptAddition": EMPHASIS_NOTE_VERSION, "promptAdditionSha256": EMPHASIS_NOTE_SHA256,
               "plainRules": RULES_VERSION if self.plain_rules else None}
        if hasattr(self.generator, "rewrite"):
            out.update(rewritePrompt=REWRITE_VERSION, rewritePromptSha256=REWRITE_SHA256)
        return out

    def english_for(self, d: Delivery) -> tuple[str, list[str]]:
        """The English the translator gets for this utterance, and the rule changes made to it."""
        english = marked_text(d)
        return rule_rewrite(english) if self.plain_rules else (english, [])

    @property
    def can_rewrite(self) -> bool:
        return hasattr(self.generator, "rewrite")

    async def rewrite(self, english: str) -> Rewrite:
        """Ask the model for a plain-English version and keep it only if `preserves` finds no lost fact."""
        rw = Rewrite(original=english, text=english)
        result = await self.generator.rewrite(REWRITE_SYSTEM, english)
        model = clean_rewrite(result.text)
        model, rules = rule_rewrite(model) if self.plain_rules else (model, [])
        rw.model, rw.rules = model, rules
        rw.latency_s = getattr(result, "latency_s", 0.0)
        if not model or re.sub(r"\W+", " ", model).strip().lower() == re.sub(r"\W+", " ", english).strip().lower():
            rw.rejected = ["no change"]
            return rw
        rw.rejected = preserves(english, model)
        if not rw.rejected:
            rw.text, rw.kept = model, True
        return rw

    def remember(self, doc_id: str, english: str, gloss: str) -> None:
        """The accepted gloss for a sentence, for the generator's discourse memory (if it has one)."""
        if hasattr(self.generator, "remember"):
            self.generator.remember(doc_id, english, gloss)

    def forget(self, doc_id: str) -> None:
        if hasattr(self.generator, "forget"):
            self.generator.forget(doc_id)

    async def translate(self, doc_id: str, d: Delivery, note: str = "", *, english: str | None = None,
                        temperature: float | None = None, seed: int | None = None) -> Translation:
        """`note`: extra instructions for this one request (the gloss check's retry). `english`: translate
        this text instead of the utterance's (a plain rewrite). `temperature`/`seed`: a sampled candidate."""
        rules: list[str] = []
        if english is None:
            english, rules = self.english_for(d)
        if not english.strip():
            return Translation(english, "", "empty_gloss", {})
        sentence = {"index": 0, "text": english, **({"note": note} if note else {}),
                    **({"temperature": temperature} if temperature is not None else {}),
                    **({"seed": seed} if seed is not None else {})}
        record = await self.generator.generate(doc_id, [sentence], 0)
        gloss = clean_gloss(record["gloss"])
        outcome = "empty_gloss" if not gloss else "truncated" if record["rawLineCount"] > 1 else "ok"
        extras = {k: record[k] for k in ("shots", "context", "librarySwaps", "libraryUnplayable") if k in record}
        if rules:
            extras["plainRules"] = rules
        return Translation(english, gloss, outcome, record["usage"], extras)
