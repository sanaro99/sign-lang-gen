"""Delivery analysis for one Utterance (design sections 5.3-5.11).

Inputs: frame features, speech activity, recognised words and the speaker
baseline. Output: a `Delivery` describing how the words were spoken, with
the measurements behind every value.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from .baseline import SpeakerBaseline
from .features import Frames
from .segment import Activity, Span

FILLERS = frozenset({"um", "umm", "uh", "uhh", "uhm", "er", "erm", "hmm", "mm", "ah", "eh"})
FUNCTION_WORDS = frozenset("""
a an the and or but nor so yet if then than that this these those to of in on at by for
from with as into onto over under about i me my you your he him his she her it its we us
our they them their is am are was were be been being do does did have has had will would
shall should can could may might must not no just
""".split())
CLAUSE_PUNCT = (",", ".", ";", ":", "?", "!")

# Thresholds (design 5.4-5.8). Initial values for Deaf review.
PROMINENT_P = 1.0
STRONG_P = 1.8
MAX_PROMINENT_SHARE = 0.25
BRIEF_PAUSE_MS, LONG_PAUSE_MS = 200, 1000
MIN_RECORDED_PAUSE_MS = 50
CONTOUR_WINDOW_MS, CONTOUR_EDGE_MS, CONTOUR_ST, CONTOUR_MIN_FRAMES = 300, 100, 2.5, 15
LENGTHENED_DUR_Z = 2.0
WHISPER_VOICED_FRACTION = 0.25
WHISPER_COLD_FRACTION = 0.08


@dataclass(frozen=True)
class Word:
    text: str
    start_ms: int
    end_ms: int
    prob: float = 1.0


def clean(text: str) -> str:
    return re.sub(r"^[^\w']+|[^\w']+$", "", text.lower())


def syllables(word: str) -> int:
    """Vowel-group count with corrections for silent final e and -le."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1 if any(ch.isdigit() for ch in word) else 0
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and n > 1:
        n -= 1
    if w.endswith("le") and len(w) > 2 and w[-3] not in "aeiouy":
        n = max(n, 1)
    return max(1, n)


@dataclass
class WordDelivery:
    index: int
    text: str
    start_ms: int
    end_ms: int
    syllables: int
    filler: bool
    function: bool
    prominence: float = 0.0
    prominent: str | None = None          # None, "prominent" or "strong"
    measures: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Pause:
    after_word: int
    ms: int
    cls: str
    clause_boundary: bool


@dataclass(frozen=True)
class Hesitation:
    kind: str           # "filler", "pause" or "lengthening"
    word_index: int
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class SoundEvent:
    label: str          # "music", "laughter" or "applause"
    start_ms: int
    end_ms: int
    confidence: float
    mood: str | None = None


@dataclass
class Delivery:
    utterance_id: str
    start_ms: int
    end_ms: int
    speaker: str
    speaker_confidence: float
    voice_level: str
    effort: float
    rate_sps: float
    rate_ratio: float
    arousal: float
    valence: float
    contour: str
    contour_delta_st: float
    voiced_fraction: float
    contrastive: bool
    words: list[WordDelivery]
    pauses: list[Pause]
    hesitations: list[Hesitation]
    measures: dict[str, float]
    sounds: list[SoundEvent] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words if not w.filler)

    def to_dict(self) -> dict:
        r = lambda v: round(float(v), 3) if isinstance(v, (float, np.floating)) else v
        return {
            "utteranceId": self.utterance_id, "startMs": self.start_ms, "endMs": self.end_ms,
            "speaker": self.speaker, "speakerConfidence": r(self.speaker_confidence),
            "voiceLevel": self.voice_level, "effort": r(self.effort), "rateSps": r(self.rate_sps),
            "rateRatio": r(self.rate_ratio), "arousal": r(self.arousal), "valence": r(self.valence),
            "contour": self.contour, "contourDeltaSt": r(self.contour_delta_st),
            "voicedFraction": r(self.voiced_fraction), "contrastive": self.contrastive,
            "measures": {k: r(v) for k, v in self.measures.items()},
            "words": [{"index": w.index, "text": w.text, "startMs": w.start_ms, "endMs": w.end_ms,
                       "syllables": w.syllables, "filler": w.filler, "function": w.function,
                       "prominence": r(w.prominence), "prominent": w.prominent,
                       "measures": {k: r(v) for k, v in w.measures.items()}} for w in self.words],
            "pauses": [{"afterWord": p.after_word, "ms": p.ms, "class": p.cls,
                        "clauseBoundary": p.clause_boundary} for p in self.pauses],
            "hesitations": [{"kind": h.kind, "wordIndex": h.word_index, "startMs": h.start_ms,
                             "endMs": h.end_ms} for h in self.hesitations],
            "sounds": [{"label": s.label, "startMs": s.start_ms, "endMs": s.end_ms,
                        "confidence": r(s.confidence), "mood": s.mood} for s in self.sounds],
        }


def default_valence(text: str) -> float:
    """Text valence from VADER (MIT); 0 when it is not installed."""
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError:
        return 0.0
    global _VADER
    try:
        _VADER
    except NameError:
        _VADER = SentimentIntensityAnalyzer()
    return float(_VADER.polarity_scores(text)["compound"]) if text.strip() else 0.0


def _stats(values: np.ndarray) -> tuple[float, float]:
    v = values[np.isfinite(values)]
    if v.size == 0:
        return math.nan, math.nan
    return float(v.mean()), float(v.std())


def analyze(frames: Frames, activity: Activity, words: Iterable[Word], span: Span,
            baseline: SpeakerBaseline, utterance_id: str, speaker: str = "s0",
            speaker_confidence: float = 0.0, sounds: Iterable[SoundEvent] = (),
            valence_fn: Callable[[str], float] = default_valence, update_baseline: bool = True) -> Delivery:
    words = sorted(words, key=lambda w: w.start_ms)
    loud, st, tilt, t = frames.loudness_db, frames.semitones, frames.tilt_db, frames.t_ms
    in_utt = frames.span(span.start_ms, span.end_ms)
    speech_u = in_utt & activity.speech
    voiced_u = speech_u & frames.voiced
    speech_s, voiced_s = speech_u.sum() / 100.0, voiced_u.sum() / 100.0

    loud_mean, loud_sd = _stats(loud[speech_u])
    pitch_mean, pitch_sd = _stats(st[voiced_u])
    tilt_mean, tilt_sd = _stats(tilt[speech_u])
    pv = st[voiced_u]
    pitch_range = float(np.percentile(pv, 95) - np.percentile(pv, 5)) if pv.size >= 10 else math.nan
    # Voicing is judged inside recognised words only: music or noise between
    # words is unvoiced to YIN and would otherwise make normal speech look whispered.
    in_words = np.zeros(len(frames), dtype=bool)
    for w in words:
        in_words |= frames.span(w.start_ms, w.end_ms)
    word_speech = in_words & activity.speech if (in_words & activity.speech).any() else speech_u
    voiced_fraction = float((word_speech & frames.voiced).sum() / max(1, word_speech.sum()))

    # Pauses first: articulation rate excludes pauses of 200 ms or more.
    pauses: list[Pause] = []
    for i in range(len(words) - 1):
        a, b = words[i], words[i + 1]
        if b.start_ms <= a.end_ms:
            continue
        gap = frames.span(a.end_ms, b.start_ms)
        ms = int((gap & ~activity.raw).sum() * 10)
        if ms >= MIN_RECORDED_PAUSE_MS:
            cls = "brief" if ms < BRIEF_PAUSE_MS else "long" if ms > LONG_PAUSE_MS else "medium"
            pauses.append(Pause(i, ms, cls, a.text.rstrip().endswith(CLAUSE_PUNCT)))

    wds = [WordDelivery(i, w.text, w.start_ms, w.end_ms, syllables(clean(w.text)),
                        clean(w.text) in FILLERS, clean(w.text) in FUNCTION_WORDS)
           for i, w in enumerate(words)]
    content_syll = sum(w.syllables for w in wds if not w.filler)
    if words:
        talk_ms = (words[-1].end_ms - words[0].start_ms) - sum(p.ms for p in pauses if p.ms >= BRIEF_PAUSE_MS)
        talk_ms -= sum(w.end_ms - w.start_ms for w in wds if w.filler)
        rate = content_syll / max(talk_ms / 1000.0, 0.2) if content_syll else math.nan
    else:
        rate = math.nan

    utt = {"pitch_st": (pitch_mean, voiced_s), "loud_db": (loud_mean, speech_s), "tilt_db": (tilt_mean, speech_s)}
    if math.isfinite(pitch_range):
        utt["range_st"] = (pitch_range, voiced_s)
    if math.isfinite(rate):
        utt["rate_sps"] = (rate, speech_s)
    ref = baseline.reference(utt)

    expected_syll_s = 1.0 / ref["rate_sps"].mean
    for w in wds:
        wm = frames.span(w.start_ms, w.end_ms)
        sm = wm & activity.speech
        if not sm.any():
            sm = wm
        vm = wm & frames.voiced
        dur_s = max((w.end_ms - w.start_ms) / 1000.0, 0.05)
        m = {
            "loud_z": ref["loud_db"].z(float(loud[sm].mean())) if sm.any() else 0.0,
            "pitch_z": ref["pitch_st"].z(float(np.nanmax(st[vm]))) if vm.sum() >= 2 else 0.0,
            "excursion_st": float(np.nanmax(st[vm]) - np.nanmin(st[vm])) if vm.sum() >= 2 else 0.0,
            "dur_z": math.log(dur_s / (max(w.syllables, 1) * expected_syll_s)) / 0.25,
            "tilt_z": ref["tilt_db"].z(float(tilt[sm].mean())) if sm.any() else 0.0,
        }
        w.measures = m

    _mark_prominence([w for w in wds if not w.filler])
    strong = [w for w in wds if w.prominent == "strong"]
    contrastive = len(strong) == 1 and all(w.prominence < PROMINENT_P for w in wds if w is not strong[0])

    z = {"loud_z": ref["loud_db"].z(loud_mean), "pitch_z": ref["pitch_st"].z(pitch_mean),
         "tilt_z": ref["tilt_db"].z(tilt_mean), "range_z": ref["range_st"].z(pitch_range),
         "rate_z": ref["rate_sps"].z(rate)}
    # Pitch is capped so an excited but not louder voice raises arousal, not effort.
    effort = 0.5 * z["loud_z"] + 0.3 * max(-3.0, min(3.0, z["pitch_z"])) + 0.4 * z["tilt_z"]
    voice_level = _voice_level(effort, z, voiced_fraction, int(word_speech.sum()), baseline.warm)
    rate_ratio = rate / ref["rate_sps"].mean if math.isfinite(rate) else 1.0
    contour, delta = _contour(t[voiced_u], st[voiced_u])
    arousal = math.tanh((0.35 * z["pitch_z"] + 0.25 * z["range_z"] + 0.25 * z["loud_z"]
                         + 0.15 * z["rate_z"]) / 1.5)
    text = " ".join(w.text for w in wds if not w.filler)
    valence = valence_fn(text)

    hesitations: list[Hesitation] = []
    for w in wds:
        if w.filler:
            hesitations.append(Hesitation("filler", w.index, w.start_ms, w.end_ms))
        elif w.function and w.measures["dur_z"] >= LENGTHENED_DUR_Z:
            hesitations.append(Hesitation("lengthening", w.index, w.start_ms, w.end_ms))
    for p in pauses:
        if p.cls == "long" and not p.clause_boundary:
            a = words[p.after_word]
            hesitations.append(Hesitation("pause", p.after_word, a.end_ms, words[p.after_word + 1].start_ms))
    hesitations.sort(key=lambda h: h.start_ms)

    measures = {**z, "loud_db": loud_mean, "pitch_st": pitch_mean, "range_st": pitch_range,
                "tilt_db": tilt_mean, "speech_s": speech_s, "voiced_s": voiced_s}
    if update_baseline:
        baseline.update(utt, speech_s, voiced_s)
    return Delivery(utterance_id, span.start_ms, span.end_ms, speaker, speaker_confidence, voice_level,
                    effort, rate if math.isfinite(rate) else 0.0, rate_ratio, arousal, valence, contour,
                    delta, voiced_fraction, contrastive, wds, pauses, hesitations,
                    {k: (v if math.isfinite(v) else 0.0) for k, v in measures.items()}, list(sounds))


def _mark_prominence(words: list[WordDelivery]) -> None:
    """Design 5.4: loudness and duration carry most weight (Kochanski et al. 2005)."""
    if len(words) < 2:
        return
    def local(key: str) -> list[float]:
        vals = [w.measures[key] for w in words]
        mu = sum(vals) / len(vals)
        return [v - mu for v in vals]
    loud_l, dur_l, pitch_l = local("loud_z"), local("dur_z"), local("pitch_z")
    for w, lo, du, pi in zip(words, loud_l, dur_l, pitch_l):
        w.prominence = 0.40 * lo + 0.35 * du + 0.25 * pi - (0.5 if w.function else 0.0)
        w.measures.update(loud_local=lo, dur_local=du, pitch_local=pi)
    cands = []
    for i, w in enumerate(words):
        neighbours = [words[j].prominence for j in (i - 1, i + 1) if 0 <= j < len(words)]
        if w.prominence >= PROMINENT_P and all(w.prominence >= p for p in neighbours):
            cands.append(w)
    cap = max(1, round(MAX_PROMINENT_SHARE * len(words)))
    for w in sorted(cands, key=lambda w: -w.prominence)[:cap]:
        w.prominent = "strong" if w.prominence >= STRONG_P else "prominent"


def _voice_level(effort: float, z: dict[str, float], voiced_fraction: float, speech_frames: int,
                 warm: bool) -> str:
    # Whispered speech is unvoiced and quieter than the speaker's usual level.
    # Before the baseline is warm, only near-total lack of voicing counts.
    if speech_frames >= 20 and voiced_fraction < WHISPER_VOICED_FRACTION:
        if (z["loud_z"] <= -0.5) if warm else (voiced_fraction < WHISPER_COLD_FRACTION):
            return "whisper"
    # Raised and shouted voices are louder or brighter, not only higher.
    louder = max(z["loud_z"], z["tilt_z"])
    if effort >= 3.0 and louder >= 1.5:
        return "shout"
    if effort >= 1.0 and louder >= 0.5:
        return "raised"
    if effort <= -1.0:
        return "soft"
    return "normal"


def _contour(t: np.ndarray, st: np.ndarray) -> tuple[str, float]:
    if t.size < CONTOUR_MIN_FRAMES:
        return "unknown", 0.0
    end = t[-1]
    win = t >= end - CONTOUR_WINDOW_MS
    if win.sum() < CONTOUR_MIN_FRAMES:
        return "unknown", 0.0
    tw, sw = t[win], st[win]
    first = sw[tw < tw[0] + CONTOUR_EDGE_MS]
    last = sw[tw > end - CONTOUR_EDGE_MS]
    if first.size == 0 or last.size == 0:
        return "unknown", 0.0
    delta = float(np.nanmean(last) - np.nanmean(first))
    if delta >= CONTOUR_ST:
        return "rising", delta
    if delta <= -CONTOUR_ST:
        return "falling", delta
    return "level", delta
