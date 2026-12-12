"""Synthetic speech-like signals for tests and demos.

Each word is a harmonic tone with a pitch contour and an amplitude envelope.
Vocal effort is modelled by level, pitch and harmonic roll-off (a slower
roll-off puts more energy in the high band, as in louder speech).
Whispered words are band-limited noise with no harmonics.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .delivery import Word
from .features import SAMPLE_RATE


@dataclass(frozen=True)
class WordSpec:
    text: str
    ms: int = 300
    f0: float = 140.0
    f0_end: float | None = None      # glide target, Hz
    db: float = -20.0                # RMS level, dBFS
    rolloff: float = 1.6             # harmonic amplitude ~ k^-rolloff
    pause_after_ms: int = 60
    whisper: bool = False
    am_db: float = 8.0               # syllable-rate loudness modulation, peak to peak
    vibrato_st: float = 1.0          # slow pitch movement within the word, peak


def _word(spec: WordSpec, rng: np.random.Generator) -> np.ndarray:
    n = int(SAMPLE_RATE * spec.ms / 1000)
    t = np.arange(n) / SAMPLE_RATE
    if spec.whisper:
        x = rng.normal(0, 1, n)
        x = np.convolve(x, np.ones(3) / 3, mode="same")
    else:
        f_end = spec.f0_end if spec.f0_end is not None else spec.f0
        f = np.geomspace(spec.f0, f_end, n) if n else np.zeros(0)
        f = f * 2 ** (spec.vibrato_st * np.sin(2 * np.pi * 3.0 * t) / 12)
        phase = 2 * np.pi * np.cumsum(f) / SAMPLE_RATE
        x = np.zeros(n)
        for k in range(1, 30):
            if k * max(spec.f0, f_end) > 7000:
                break
            x += k ** (-spec.rolloff) * np.sin(k * phase)
    env = 10 ** ((spec.am_db / 2) * np.cos(2 * np.pi * 4.5 * t) / 20)
    ramp = min(n // 4, int(0.02 * SAMPLE_RATE))
    if ramp:
        env[:ramp] = np.linspace(0, 1, ramp)
        env[-ramp:] = np.linspace(1, 0, ramp)
    x *= env
    rms = np.sqrt(np.mean(x ** 2)) or 1.0
    return x / rms * 10 ** (spec.db / 20)


def utterance(specs: list[WordSpec], lead_ms: int = 300, tail_ms: int = 300, start_ms: int = 0,
              noise_db: float = -70.0, seed: int = 0) -> tuple[np.ndarray, list[Word]]:
    """Render words with pauses; returns audio and Word timings (video clock)."""
    rng = np.random.default_rng(seed)
    parts = [np.zeros(int(SAMPLE_RATE * lead_ms / 1000))]
    words: list[Word] = []
    t = start_ms + lead_ms
    for i, spec in enumerate(specs):
        w = _word(spec, rng)
        parts.append(w)
        words.append(Word(spec.text, t, t + spec.ms))
        t += spec.ms
        gap = spec.pause_after_ms if i < len(specs) - 1 else tail_ms
        parts.append(np.zeros(int(SAMPLE_RATE * gap / 1000)))
        t += gap
    x = np.concatenate(parts)
    x += rng.normal(0, 10 ** (noise_db / 20), len(x))
    return x, words
