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


class Translator:
    """Wraps LocalGenerator (any OpenAI-style model server, Ollama by default)."""

    def __init__(self, generator) -> None:
        self.generator = generator
        if hasattr(generator, "system_addition"):
            generator.system_addition = EMPHASIS_NOTE

    def info(self) -> dict:
        return {"promptAddition": EMPHASIS_NOTE_VERSION, "promptAdditionSha256": EMPHASIS_NOTE_SHA256}

    async def translate(self, doc_id: str, d: Delivery, note: str = "") -> Translation:
        """`note`: extra instructions for this one request (the gloss check's retry)."""
        english = marked_text(d)
        if not english.strip():
            return Translation(english, "", "empty_gloss", {})
        sentence = {"index": 0, "text": english, **({"note": note} if note else {})}
        record = await self.generator.generate(doc_id, [sentence], 0)
        gloss = clean_gloss(record["gloss"])
        outcome = "empty_gloss" if not gloss else "truncated" if record["rawLineCount"] > 1 else "ok"
        return Translation(english, gloss, outcome, record["usage"])
