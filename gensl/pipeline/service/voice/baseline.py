"""Running per-speaker baseline (design section 5.2).

Each quantity keeps an exponentially decaying weighted mean (time constant
30 s of speech). Deviations are scored in fixed physical units rather than
learned spreads: frame-level spread is too wide to judge utterance means, and
a monotone speaker would otherwise turn tiny changes into large scores.

One unit ("z") is 4 dB of loudness, 2 semitones of pitch, 3 dB of spectral
tilt, 2 semitones of pitch range, or a 20% change in speaking rate (log).
A raised voice is roughly +6-10 dB and a few semitones higher; shouting is
+15 dB or more (Traunmuller and Eriksson 2000), which maps to about 1-2 and
3+ units of effort respectively.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

TAU_S = 30.0
WARMUP_S = 3.0


@dataclass
class Running:
    prior_mean: float
    scale: float
    prior_weight_s: float
    log: bool = False          # score log ratios instead of differences
    w: float = 0.0
    s1: float = 0.0

    def __post_init__(self) -> None:
        self.w = self.prior_weight_s
        self.s1 = self.prior_mean * self.prior_weight_s

    def add(self, value: float, weight_s: float) -> None:
        if weight_s <= 0 or not math.isfinite(value):
            return
        decay = math.exp(-weight_s / TAU_S)
        self.w = self.w * decay + weight_s
        self.s1 = self.s1 * decay + value * weight_s

    @property
    def mean(self) -> float:
        return self.s1 / self.w

    def z(self, value: float) -> float:
        if not math.isfinite(value):
            return 0.0
        if self.log:
            return math.log(max(value, 1e-6) / self.mean) / self.scale
        return (value - self.mean) / self.scale

    def copy(self) -> "Running":
        r = Running(self.prior_mean, self.scale, self.prior_weight_s, self.log)
        r.w, r.s1 = self.w, self.s1
        return r


def _prior() -> dict[str, Running]:
    # Pitch, loudness and tilt differ so much between speakers and videos that
    # their priors carry almost no weight: a new speaker's first utterance
    # reads as their normal voice. Rate and range priors are more universal.
    return {
        "pitch_st": Running(7.0, 2.0, 0.05),          # about 150 Hz
        "loud_db": Running(-24.0, 4.0, 0.05),
        "tilt_db": Running(-12.0, 3.0, 0.05),
        "range_st": Running(6.0, 2.0, 1.0),
        "rate_sps": Running(4.5, 0.2, 1.0, log=True),  # articulation rate, syllables/s
    }


@dataclass
class SpeakerBaseline:
    stats: dict[str, Running] = field(default_factory=_prior)
    speech_seen_s: float = 0.0
    voiced_seen_s: float = 0.0

    @property
    def warm(self) -> bool:
        return self.voiced_seen_s >= WARMUP_S

    def reference(self, utterance: dict[str, tuple[float, float]] | None = None) -> dict[str, Running]:
        """Baseline to score against.

        During warm-up (under 3 s of voiced speech) the current utterance is
        blended in, so a new speaker is not judged against the prior alone.
        `utterance` maps a key to (value, weight in seconds).
        """
        if utterance is None or self.warm:
            return self.stats
        ref = {k: v.copy() for k, v in self.stats.items()}
        for key, (value, weight) in utterance.items():
            if key in ref:
                ref[key].add(value, weight)
        return ref

    def update(self, utterance: dict[str, tuple[float, float]], speech_s: float, voiced_s: float) -> None:
        for key, (value, weight) in utterance.items():
            if key in self.stats:
                self.stats[key].add(value, weight)
        self.speech_seen_s += speech_s
        self.voiced_seen_s += voiced_s


class Baselines:
    """One baseline per speaker label."""

    def __init__(self) -> None:
        self._by_speaker: dict[str, SpeakerBaseline] = {}

    def get(self, speaker: str) -> SpeakerBaseline:
        return self._by_speaker.setdefault(speaker, SpeakerBaseline())
