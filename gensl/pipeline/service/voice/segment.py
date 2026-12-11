"""Speech activity and Utterance segmentation (design section 3).

Energy-and-voicing rule against an adaptive noise floor. It sits behind the
`speech_activity` function so a learned VAD (for example Silero, MIT) can
replace it for videos with background music.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import Frames

FLOOR_WINDOW = 500          # frames, 5 s
FLOOR_PERCENTILE = 10
FLOOR_CAP_DB = -35.0        # a loud bed (music) never raises the floor above this
LOUD_MARGIN_DB = 10.0
VOICED_MARGIN_DB = 4.0
HANGOVER = 20               # frames, 200 ms
MIN_BURST = 5               # frames, 50 ms
UTTERANCE_GAP = 50          # frames, 500 ms
# Conversation often runs on without 500 ms gaps. A 12 s Utterance measured
# 15-20 s from speech start to plan, too late for a 3 s signing delay, so
# long stretches are split at the longest short pause.
MAX_UTTERANCE = 600         # frames, 6 s
SPLIT_SEARCH = 300          # frames, last 3 s
MIN_SPLIT_PAUSE = 10        # frames, 100 ms


@dataclass(frozen=True)
class Activity:
    raw: np.ndarray       # speech decision per frame before smoothing
    speech: np.ndarray    # after hangover and burst removal
    floor_db: np.ndarray


def _runs(mask: np.ndarray, value: bool) -> list[tuple[int, int]]:
    """[start, end) index runs where mask == value."""
    m = np.concatenate([[False], mask == value, [False]]).astype(np.int8)
    d = np.diff(m)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def noise_floor(loudness_db: np.ndarray) -> np.ndarray:
    """Trailing 5 s, 10th-percentile loudness, capped (design section 3).

    The percentile is evaluated every 10 frames (100 ms) and held in between,
    which keeps a 30 s buffer under 10 ms per scan. The floor moves slowly,
    so the hold changes no speech decision that matters.
    """
    n = len(loudness_db)
    if n == 0:
        return np.zeros(0)
    step = 10
    idx = np.arange(0, n, step)
    vals = np.empty(len(idx))
    for k, i in enumerate(idx):
        if i < FLOOR_WINDOW - 1:
            vals[k] = np.percentile(loudness_db[:i + 1], FLOOR_PERCENTILE)
    late = idx >= FLOOR_WINDOW - 1
    if late.any():
        windows = np.lib.stride_tricks.sliding_window_view(loudness_db, FLOOR_WINDOW)
        vals[late] = np.percentile(windows[idx[late] - (FLOOR_WINDOW - 1)], FLOOR_PERCENTILE, axis=1)
    floor = np.repeat(vals, step)[:n]
    return np.clip(floor, -90.0, FLOOR_CAP_DB)


def speech_activity(frames: Frames) -> Activity:
    floor = noise_floor(frames.loudness_db)
    loud = frames.loudness_db
    raw = (loud >= floor + LOUD_MARGIN_DB) | (frames.voiced & (loud >= floor + VOICED_MARGIN_DB))
    speech = raw.copy()
    for s, e in _runs(speech, False):          # bridge short gaps
        if 0 < s and e < len(speech) and e - s < HANGOVER:
            speech[s:e] = True
    for s, e in _runs(speech, True):           # drop clicks
        if e - s < MIN_BURST:
            speech[s:e] = False
    return Activity(raw, speech, floor)


@dataclass(frozen=True)
class Span:
    start_ms: int
    end_ms: int


def utterances(frames: Frames, activity: Activity | None = None) -> list[Span]:
    """Split speech into Utterances at 500 ms pauses, forcing a split past 15 s."""
    act = activity or speech_activity(frames)
    speech = act.speech
    spans: list[tuple[int, int]] = []
    for s, e in _runs(speech, True):
        if spans and s - spans[-1][1] < UTTERANCE_GAP:
            spans[-1] = (spans[-1][0], e)
        else:
            spans.append((s, e))
    out: list[tuple[int, int]] = []
    for s, e in spans:
        while e - s > MAX_UTTERANCE:
            cut = _split_point(act.raw, s, s + MAX_UTTERANCE)
            out.append((s, cut))
            s = cut
        out.append((s, e))
    t = frames.t_ms
    return [Span(int(t[s]), int(t[e - 1]) + 10) for s, e in out if e > s]


def _split_point(raw: np.ndarray, s: int, limit: int) -> int:
    lo = max(s + 1, limit - SPLIT_SEARCH)
    best, best_len = limit, 0
    for ps, pe in _runs(raw[lo:limit], False):
        if pe - ps >= MIN_SPLIT_PAUSE and pe - ps > best_len:
            best, best_len = lo + (ps + pe) // 2, pe - ps
    return best
