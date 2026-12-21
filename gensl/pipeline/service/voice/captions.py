"""Sentences and a text-only Delivery from a video's captions, for preparation without downloading audio.

A hosted server cannot download YouTube audio (YouTube asks cloud servers to sign in), but the viewer's own
browser already loads the video's captions. The extension sends them here (see app.py, /v1/prepare with
`captions`), and preparation then works from the caption text: every sentence is translated and planned
ahead of time, even while the video is paused, with no speech recognition.

The cost is the voice. Captions carry words and their times, not how they were said, so each sentence gets a
neutral Delivery: normal voice level, the speaker's usual rate, no emphasis. Questions and negation still
come from the words (voice/plan.py reads English question word order when captions lose the "?").

Captions come in two kinds. Speech-recognition captions ("asr") have a time for every word but usually no
punctuation, so sentences are split at pauses. Uploaded captions ("manual") have punctuation but only a time
per caption line, so the words of a line share its time evenly.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .delivery import (BRIEF_PAUSE_MS, CLAUSE_PUNCT, FILLERS, FUNCTION_WORDS, LONG_PAUSE_MS, MIN_RECORDED_PAUSE_MS,
                       Delivery, Pause, Word, WordDelivery, clean, default_valence, syllables)
from .segment import Span

MAX_CUES = 40_000              # about 3 hours of speech-recognition captions
MAX_WORDS_PER_CUE = 100
MAX_CUE_TEXT = 600
MAX_VIDEO_MS = 3 * 3600_000
SENTENCE_GAP_MS = 700          # a pause this long ends a sentence when captions have no punctuation
MAX_SENTENCE_WORDS = 28
MAX_SENTENCE_MS = 12_000
SENTENCE_END = re.compile(r"[.?!]+[\"')\]]*$")
NOT_SPEECH = re.compile(r"^[\[(♪].*[\])♪]$|^♪+$")      # [Music], (applause), ♪


class CaptionError(ValueError):
    """The captions sent by the extension are not usable."""


@dataclass(frozen=True)
class Captions:
    kind: str                  # "asr" or "manual"
    words: list[Word]


def parse(raw: object) -> Captions:
    """Checks the extension's caption payload and flattens it to timed words.

    {"kind": "asr"|"manual", "cues": [{"startMs": n, "endMs": n, "text": str, "words": [[offsetMs, str], ...]?}]}
    `words` gives each word's offset from the cue's start; without it the cue's words share its time evenly."""
    if not isinstance(raw, dict) or set(raw) - {"kind", "cues", "lang"}:
        raise CaptionError("fields")
    kind, cues = raw.get("kind"), raw.get("cues")
    if kind not in ("asr", "manual") or not isinstance(cues, list) or not 0 < len(cues) <= MAX_CUES:
        raise CaptionError("cues")
    if "lang" in raw and not (isinstance(raw["lang"], str) and len(raw["lang"]) <= 20):
        raise CaptionError("lang")
    words: list[Word] = []
    for c in cues:
        if not isinstance(c, dict) or set(c) - {"startMs", "endMs", "text", "words"}:
            raise CaptionError("cue fields")
        s, e, text = c.get("startMs"), c.get("endMs"), c.get("text", "")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (s, e)):
            raise CaptionError("cue times")
        if not 0 <= s <= e <= MAX_VIDEO_MS or not isinstance(text, str) or len(text) > MAX_CUE_TEXT:
            raise CaptionError("cue span")
        parts = c.get("words")
        if parts is not None:
            if not isinstance(parts, list) or len(parts) > MAX_WORDS_PER_CUE:
                raise CaptionError("cue words")
            timed = []
            for p in parts:
                if not (isinstance(p, list) and len(p) == 2 and isinstance(p[0], (int, float))
                        and not isinstance(p[0], bool) and math.isfinite(p[0]) and 0 <= p[0] <= MAX_VIDEO_MS
                        and isinstance(p[1], str) and len(p[1]) <= 100):
                    raise CaptionError("cue word")
                timed += [(s + p[0], t) for t in p[1].split()]
        else:
            tokens = text.split()
            step = (e - s) / max(1, len(tokens))
            timed = [(s + i * step, t) for i, t in enumerate(tokens)]
        for i, (t0, w) in enumerate(timed):
            t1 = timed[i + 1][0] if i + 1 < len(timed) else e
            words.append(Word(w, int(t0), int(max(t0, min(t1, e)))))
    return Captions(kind, _tidy(words))


def _tidy(words: list[Word]) -> list[Word]:
    """Time order, no repeats (speech-recognition captions roll each line twice), no [Music]-style labels, and
    each word ending no later than the next one starts."""
    seen, out = set(), []
    for w in sorted(words, key=lambda w: (w.start_ms, w.text)):
        if (w.start_ms, w.text) in seen or NOT_SPEECH.match(w.text):
            continue
        seen.add((w.start_ms, w.text))
        out.append(w)
    for i in range(len(out) - 1):
        nxt = out[i + 1].start_ms
        if out[i].end_ms > nxt or out[i].end_ms <= out[i].start_ms:
            out[i] = Word(out[i].text, out[i].start_ms, max(out[i].start_ms, nxt))
    if out and out[-1].end_ms <= out[-1].start_ms:
        last = out[-1]
        out[-1] = Word(last.text, last.start_ms, last.start_ms + 400)
    return out


def sentences(words: list[Word]) -> list[list[Word]]:
    """Splits caption words into sentences: at sentence punctuation, at pauses of SENTENCE_GAP_MS or more, and
    before a sentence grows past MAX_SENTENCE_WORDS words or MAX_SENTENCE_MS."""
    out: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur:
            gap = w.start_ms - cur[-1].end_ms
            long = len(cur) >= MAX_SENTENCE_WORDS or w.end_ms - cur[0].start_ms > MAX_SENTENCE_MS
            if SENTENCE_END.search(cur[-1].text) or gap >= SENTENCE_GAP_MS or long:
                out.append(cur)
                cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return out


def span(words: list[Word]) -> Span:
    return Span(words[0].start_ms, words[-1].end_ms)


def text_delivery(words: list[Word], utterance_id: str, speaker: str = "s0") -> Delivery:
    """A neutral Delivery for one caption sentence: the words and their times, nothing about the voice."""
    wds = [WordDelivery(i, w.text, w.start_ms, w.end_ms, syllables(clean(w.text)),
                        clean(w.text) in FILLERS, clean(w.text) in FUNCTION_WORDS)
           for i, w in enumerate(words)]
    pauses = []
    for i in range(len(words) - 1):
        ms = words[i + 1].start_ms - words[i].end_ms
        if ms >= MIN_RECORDED_PAUSE_MS:
            cls = "brief" if ms < BRIEF_PAUSE_MS else "long" if ms > LONG_PAUSE_MS else "medium"
            pauses.append(Pause(i, ms, cls, words[i].text.rstrip().endswith(CLAUSE_PUNCT)))
    talk_s = max((words[-1].end_ms - words[0].start_ms - sum(p.ms for p in pauses if p.ms >= BRIEF_PAUSE_MS))
                 / 1000.0, 0.2)
    syll = sum(w.syllables for w in wds if not w.filler)
    question = words[-1].text.rstrip().endswith("?")
    text = " ".join(w.text for w in wds if not w.filler)
    return Delivery(utterance_id, words[0].start_ms, words[-1].end_ms, speaker, 0.0,
                    "normal", 0.0, syll / talk_s if syll else 4.5, 1.0, 0.0, default_valence(text),
                    "rising" if question else "level", 3.0 if question else 0.0, 1.0, False,
                    wds, pauses, [], {"fromCaptions": 1.0})
