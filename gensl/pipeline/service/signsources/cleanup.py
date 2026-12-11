"""Shared clean-up for every motion source: the steps a take goes through between its source adapter and the
library (see finish()). Each source turns its data into a Mixamo pose JSON; from there on all sources are
treated alike, so a fix here helps every source.
"""
from __future__ import annotations

import re

import numpy as np


def _swap_sides(bones: list[str]) -> list[int]:
    """For each stored bone, the index of its other-side twin (itself for spine, neck and head)."""
    other = {"_l": "_r", "_r": "_l"}
    return [bones.index(b[:-2] + other[b[-2:]]) if b[-2:] in other else i for i, b in enumerate(bones)]


def dominant_side(hands: np.ndarray, span: tuple[int, int], rel: np.ndarray | None = None) -> str:
    """'left' or 'right': the dominant hand of a take (ties go to right).

    With `rel` (each hand's height per frame, in torso lengths), the hand held clearly higher on average during
    the sign wins: in a one-handed sign the other hand rests low. Otherwise, or when both are about as high,
    the hand that travels further wins. Travel alone misleads on video, where a resting hand jitters."""
    a, b = span
    if rel is not None and b > a:
        up = rel[a:b].mean(0)                                                 # [left, right]
        if abs(up[0] - up[1]) > 0.15:
            return "left" if up[0] > up[1] else "right"
    path = np.linalg.norm(np.diff(hands[a:b], axis=0), axis=-1).sum(0)        # [left, right]
    return "left" if path[0] > 1.25 * path[1] else "right"


def mirror(q: np.ndarray, hands: np.ndarray, rel: np.ndarray, rest: np.ndarray, bones: list[str]):
    """Mirror a stored clip left-right (canonical frame: +X is the signer's left), so a left-handed take
    plays right-handed. Rotations reflect across the body's midline: (x, y, z, w) -> (x, -y, -z, w)."""
    twin = _swap_sides(bones)
    q = q[:, twin] * np.array([1, -1, -1, 1], np.float32)
    rest = rest[twin] * np.array([-1, 1, 1], np.float32)
    hands = hands[:, ::-1] * np.array([-1, 1, 1], np.float32)
    return q, hands, rel[:, ::-1], rest


def trim_snaps(q: np.ndarray, hands: np.ndarray, rel: np.ndarray, max_deg: float = 90.0):
    """Drop frames at either end of a take that jump more than `max_deg` from their neighbour in one frame.

    These exports often end on a key that snaps every joint back to the file's static pose (up to 180 degrees
    in 1/30 s), which no hand can do; resampling smears it over two or three frames. Only the last and first
    few frames are looked at; the take itself is left as recorded."""
    step = np.degrees(2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(-1)), 0, 1))).max(1)
    n, edge = len(q), min(8, len(q) // 4)          # a snap and its resampling tail sit in the last few frames
    a, b = 0, n
    late = np.flatnonzero(step[n - 1 - edge:] > max_deg)
    if late.size:
        b = n - 1 - edge + int(late[0]) + 1          # keep frames up to the one before the snap
    early = np.flatnonzero(step[:edge] > max_deg)
    if early.size:
        a = int(early[-1]) + 1
    return q[a:b], hands[a:b], rel[a:b], (a, len(q) - b)


FINGER = re.compile(r"^(thumb|index|middle|ring|pinky)_0\d_[lr]$")


def _ang(a, b):
    return np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


def despike_fingers(q: np.ndarray, bones: list[str], jump: float = 60.0, back: int = 8) -> int:
    """Repair glove glitches in place: a finger joint that jumps more than `jump` degrees in one frame (over
    1,800 degrees a second at 30 fps) and comes back within `back` frames (about a quarter second) is replaced
    by a smooth turn between the frames on either side. A jump that does not come back is left alone.
    Returns the number of frames repaired."""
    fixed = 0
    for j, name in enumerate(bones):
        if not FINGER.match(name):
            continue
        x = q[:, j]
        f = 1
        while f < len(x) - 1:
            if _ang(x[f], x[f - 1]) > jump:
                end = next((e for e in range(f + 1, min(len(x), f + back + 1))      # first frame back near
                            if _ang(x[e], x[f - 1]) < jump / 2                        # the pre-jump pose and
                            and (e + 1 == len(x) or _ang(x[e + 1], x[e]) < jump)), None)  # settled there
                if end is not None:
                    a, b = x[f - 1].copy(), x[end] * (1.0 if (x[end] * x[f - 1]).sum() >= 0 else -1.0)
                    for k in range(f, end):
                        u = (k - f + 1) / (end - f + 1)
                        v = a * (1 - u) + b * u
                        x[k] = v / np.linalg.norm(v)
                    fixed += end - f
                    f = end
            f += 1
    return fixed


def max_finger_step(q: np.ndarray, bones: list[str], span: tuple[int, int]) -> float:
    a, b = span
    idx = [j for j, n in enumerate(bones) if FINGER.match(n)]
    seg = q[a:b][:, idx]
    return float(_ang(seg[1:], seg[:-1]).max()) if len(seg) > 1 else 0.0


def smooth_track(q: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing of one quaternion track (n, 4): signs aligned frame to frame, weighted average,
    renormalised."""
    q = q.astype(np.float64).copy()
    for t in range(1, len(q)):
        if np.dot(q[t], q[t - 1]) < 0:
            q[t] = -q[t]
    r = max(1, int(3 * sigma))
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    out = np.empty_like(q)
    for t in range(len(q)):
        lo, hi = max(0, t - r), min(len(q), t + r + 1)
        v = np.tensordot(w[lo - t + r: hi - t + r], q[lo:hi], 1)
        out[t] = v / np.linalg.norm(v)
    return out


def smooth_hands(q: np.ndarray, bones: list[str], sigma: float) -> None:
    """Smooth every finger and hand track in place (stored clip, frames x bones x 4)."""
    for j, name in enumerate(bones):
        if FINGER.match(name) or name.startswith("hand_"):
            q[:, j] = smooth_track(q[:, j], sigma).astype(q.dtype)
