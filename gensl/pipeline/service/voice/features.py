"""Frame-level voice features every 10 ms (design section 5.1).

Loudness is RMS over 25 ms in dBFS. Pitch uses YIN (de Cheveigne and
Kawahara 2002) over a 25 ms integration window, 60-500 Hz. Spectral tilt
is high-band minus low-band energy, which rises with vocal effort even when
the overall level is normalised (Traunmuller and Eriksson 2000).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16_000
HOP = 160                 # 10 ms
RMS_WIN = 400             # 25 ms
YIN_WIN = 400             # 25 ms integration window
F0_MIN, F0_MAX = 60.0, 500.0
YIN_THRESHOLD = 0.15
VOICING_LIMIT = 0.25
ABS_SILENCE_DB = -60.0    # never voiced below this level
TILT_FFT = 512
SEMITONE_REF_HZ = 100.0


@dataclass(frozen=True)
class Frames:
    """Per-frame measurements. Index i describes the 10 ms starting at t_ms[i]."""
    t_ms: np.ndarray          # int64
    loudness_db: np.ndarray   # dBFS
    f0_hz: np.ndarray         # 0.0 where unvoiced
    voiced: np.ndarray        # bool
    aperiodicity: np.ndarray  # YIN minimum, 0 = perfectly periodic
    tilt_db: np.ndarray       # high-band minus low-band energy

    def __len__(self) -> int:
        return int(self.t_ms.shape[0])

    @property
    def semitones(self) -> np.ndarray:
        """Pitch in semitones relative to 100 Hz; NaN where unvoiced."""
        st = np.full(self.f0_hz.shape, np.nan)
        v = self.voiced & (self.f0_hz > 0)
        st[v] = 12.0 * np.log2(self.f0_hz[v] / SEMITONE_REF_HZ)
        return st

    def span(self, start_ms: float, end_ms: float) -> np.ndarray:
        """Boolean mask of frames whose start lies in [start_ms, end_ms)."""
        return (self.t_ms >= start_ms) & (self.t_ms < end_ms)


def to_float(pcm: np.ndarray) -> np.ndarray:
    """Accept int16 or float audio and return float64 in [-1, 1]."""
    a = np.asarray(pcm)
    if a.dtype == np.int16:
        return a.astype(np.float64) / 32768.0
    return a.astype(np.float64)


def resample(pcm: np.ndarray, sr: int) -> np.ndarray:
    """Linear resampling to 16 kHz. Adequate for prosody, not for ASR."""
    if sr == SAMPLE_RATE:
        return pcm
    n_out = int(round(len(pcm) * SAMPLE_RATE / sr))
    x_old = np.arange(len(pcm)) / sr
    x_new = np.arange(n_out) / SAMPLE_RATE
    return np.interp(x_new, x_old, pcm)


def _frame_matrix(x: np.ndarray, frames: np.ndarray, width: int, offset: int) -> np.ndarray:
    """Rows of `width` samples starting at frame*HOP + offset, zero padded at both ends."""
    starts = frames * HOP + offset
    idx = starts[:, None] + np.arange(width)[None, :]
    inside = (idx >= 0) & (idx < len(x))
    out = np.zeros(idx.shape)
    out[inside] = x[idx[inside]]
    return out


def _loudness(x: np.ndarray, frames: np.ndarray) -> np.ndarray:
    m = _frame_matrix(x, frames, RMS_WIN, (HOP - RMS_WIN) // 2)
    rms = np.sqrt(np.mean(m * m, axis=1))
    return 20.0 * np.log10(rms + 1e-10)


def _yin(x: np.ndarray, frames: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(frames)
    tau_min = int(sr / F0_MAX)
    tau_max = int(np.ceil(sr / F0_MIN))
    width = YIN_WIN + tau_max + 1
    m = _frame_matrix(x, frames, width, (HOP - YIN_WIN) // 2)
    base = m[:, :YIN_WIN]
    d = np.zeros((n, tau_max + 1))
    for tau in range(1, tau_max + 1):
        diff = base - m[:, tau:tau + YIN_WIN]
        d[:, tau] = np.einsum("ij,ij->i", diff, diff)
    # Cumulative mean normalised difference.
    cum = np.cumsum(d[:, 1:], axis=1)
    taus = np.arange(1, tau_max + 1)
    dprime = np.ones_like(d)
    with np.errstate(divide="ignore", invalid="ignore"):
        dprime[:, 1:] = np.where(cum > 0, d[:, 1:] * taus / cum, 1.0)
    search = dprime[:, tau_min:tau_max + 1]
    below = search < YIN_THRESHOLD
    has = below.any(axis=1)
    first = np.where(has, below.argmax(axis=1), search.argmin(axis=1))
    # Walk forward to the local minimum after the first dip.
    rows = np.arange(n)
    for _ in range(40):
        nxt = np.minimum(first + 1, search.shape[1] - 1)
        step = has & (search[rows, nxt] < search[rows, first])
        if not step.any():
            break
        first = np.where(step, nxt, first)
    tau = first + tau_min
    ap = dprime[rows, tau]
    # Parabolic interpolation for sub-sample accuracy.
    left = dprime[rows, np.maximum(tau - 1, 1)]
    right = dprime[rows, np.minimum(tau + 1, tau_max)]
    denom = left - 2 * ap + right
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where(np.abs(denom) > 1e-12, 0.5 * (left - right) / denom, 0.0)
    shift = np.clip(shift, -0.5, 0.5)
    f0 = sr / (tau + shift)
    return f0, ap


def _tilt(x: np.ndarray, frames: np.ndarray, sr: int) -> np.ndarray:
    m = _frame_matrix(x, frames, TILT_FFT, (HOP - TILT_FFT) // 2)
    spec = np.abs(np.fft.rfft(m * np.hanning(TILT_FFT), axis=1)) ** 2
    freqs = np.fft.rfftfreq(TILT_FFT, 1.0 / sr)
    low = spec[:, (freqs >= 80) & (freqs < 1000)].sum(axis=1)
    high = spec[:, (freqs >= 1000) & (freqs < 4000)].sum(axis=1)
    return 10.0 * np.log10((high + 1e-12) / (low + 1e-12))


LEFT_CONTEXT = 2                                     # frames of audio needed before a frame
RIGHT_SAMPLES = (HOP - YIN_WIN) // 2 + YIN_WIN + int(np.ceil(SAMPLE_RATE / F0_MIN)) + 1   # after its start


def concat(a: Frames, b: Frames) -> Frames:
    return Frames(*(np.concatenate([getattr(a, f), getattr(b, f)]) for f in
                    ("t_ms", "loudness_db", "f0_hz", "voiced", "aperiodicity", "tilt_db")))


def take(frames: Frames, i0: int, i1: int | None = None) -> Frames:
    return Frames(*(getattr(frames, f)[i0:i1] for f in
                    ("t_ms", "loudness_db", "f0_hz", "voiced", "aperiodicity", "tilt_db")))


class IncrementalFrames:
    """Features for a growing 16 kHz buffer, computing only new frames.

    A frame is final once the buffer extends RIGHT_SAMPLES past its start;
    new frames are computed from a slice with LEFT_CONTEXT frames of history,
    so results match `compute_frames` on the whole buffer.
    """

    def __init__(self, start_ms: int = 0) -> None:
        self.start_ms = start_ms
        self.frames = compute_frames(np.zeros(0), start_ms=start_ms)

    def update(self, buf: np.ndarray) -> Frames:
        x = to_float(buf)
        final_n = max(0, (len(x) - RIGHT_SAMPLES) // HOP + 1)
        done = len(self.frames)
        if final_n > done:
            first = max(0, done - LEFT_CONTEXT)
            part = compute_frames(x[first * HOP:], start_ms=self.start_ms + first * 10)
            new = take(part, done - first, final_n - first)
            self.frames = concat(self.frames, new)
        return self.frames

    def drop_front(self, n_frames: int) -> None:
        if n_frames > 0:
            self.frames = take(self.frames, n_frames)
            self.start_ms += n_frames * 10


def compute_frames(pcm: np.ndarray, sr: int = SAMPLE_RATE, start_ms: int = 0,
                   chunk_frames: int = 2000) -> Frames:
    """Compute features for mono audio. `start_ms` offsets the frame times."""
    x = resample(to_float(pcm), sr)
    n = len(x) // HOP
    if n == 0:
        empty = np.zeros(0)
        return Frames(np.zeros(0, dtype=np.int64), empty, empty, np.zeros(0, bool), empty, empty)
    all_frames = np.arange(n)
    loud = _loudness(x, all_frames)
    f0 = np.zeros(n)
    ap = np.ones(n)
    # YIN in chunks of frames keeps memory bounded on long inputs.
    for c0 in range(0, n, chunk_frames):
        c1 = min(n, c0 + chunk_frames)
        f0[c0:c1], ap[c0:c1] = _yin(x, all_frames[c0:c1], SAMPLE_RATE)
    voiced = (ap < VOICING_LIMIT) & (loud > ABS_SILENCE_DB) & (f0 >= F0_MIN) & (f0 <= F0_MAX)
    f0 = np.where(voiced, f0, 0.0)
    tilt = _tilt(x, all_frames, SAMPLE_RATE)
    t = start_ms + np.arange(n, dtype=np.int64) * 10
    return Frames(t, loud, f0, voiced, ap, tilt)
