"""Bruce's skeleton in numbers (bruce_rest.json, read off the avatar by gensl/tools/bruce_rest.mjs).

The page turns a library clip into Bruce's pose with `delta * K * rest`, where K brings Bruce's rest bone onto the
clip's rest bone. `Bruce.adopt` applies the same K here, so a clip from any recording becomes plain turns of Bruce's
own bones: finger poses can then be moved from one clip to another, and a fingertip's place on Bruce can be worked
out while a sign is being built. Everything is in the library's frame (metres, +Y up, facing +Z, +X = his left).
"""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np

from .base import HERE, bml

REST = HERE / "bruce_rest.json"
BONES = bml.BONES
IX = {b: i for i, b in enumerate(BONES)}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
qmul, qinv, qrot = bml.qmul, bml.qinv, bml.qrot


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def arc(a, b):
    """Shortest turn taking unit vectors `a` onto `b` (like three.js setFromUnitVectors)."""
    a, b = np.broadcast_arrays(np.asarray(a, np.float64), np.asarray(b, np.float64))
    w = 1 + (a * b).sum(-1, keepdims=True)
    q = np.concatenate([np.cross(a, b), w], -1)
    flat = w[..., 0] < 1e-9                                   # opposite: any axis across `a`
    if flat.any():
        side = np.where(np.abs(a[..., :1]) > np.abs(a[..., 2:]), np.stack([-a[..., 1], a[..., 0], 0 * a[..., 0]], -1),
                        np.stack([0 * a[..., 0], -a[..., 2], a[..., 1]], -1))
        q = np.where(flat[..., None], np.concatenate([side, 0 * w], -1), q)
    return unit(q)


class Bruce:
    def __init__(self, rest: Path = REST) -> None:
        doc = json.loads(rest.read_text(encoding="utf-8"))
        at = {b: np.array(p) for b, p in doc["joints"].items()}
        self.places = {n: np.array(p) for n, p in doc["places"].items()}   # [toward the hand's own side, height, front]
        self.hips = at["pelvis"]
        self.pos = np.stack([at[b] for b in BONES])
        across = unit((at["upperarm_l"] - at["upperarm_r"]) * [1, 0, 1])
        if across[0] < 0.999:
            raise ValueError("Bruce does not face +Z in his rest pose")
        up = ["spine_01", "spine_03", "spine_05"]
        self.parent = np.array([-1 if b == "spine_01" else IX[up[up.index(b) - 1]] if b in up else IX["spine_05"]
                                if b == "neck_01" or b.startswith("clavicle") else IX[bml.PARENT[b]] if b in bml.PARENT
                                else IX["hand_" + b[-1]] for b in BONES])
        dirs = []
        for b in BONES:
            a, c = (b, bml.CHILD[b]) if b in bml.CHILD else (bml.PARENT[b], b)
            dirs.append(unit(at[c] - at[a]) if b != "head" else np.zeros(3))
        self.dirs = np.array(dirs)                            # rest directions, as the page works them out

    @cached_property
    def scale(self) -> float:
        return float(np.linalg.norm(self.pos[IX["neck_01"]] - self.hips))

    def adopt(self, q, rest) -> np.ndarray:
        """A library clip as turns of Bruce's own bones (frames x bones x 4)."""
        rest = np.asarray(rest, np.float64)
        if rest[IX["clavicle_l"], 0] < -0.5:
            raise ValueError("this recording faces backwards")
        q = np.asarray(q, np.float64)
        K = np.tile([0, 0, 0, 1.0], (len(BONES), 1))
        ok = (np.linalg.norm(rest, axis=1) > 0.7) & (np.linalg.norm(self.dirs, axis=1) > 0.5)
        K[ok] = arc(self.dirs[ok], unit(rest[ok]))
        return unit(qmul(q, K[None]))

    def joints(self, E) -> np.ndarray:
        """Where every joint is (frames x bones x 3)."""
        out = np.empty(E.shape[:2] + (3,))
        for b, p in enumerate(self.parent):
            out[:, b] = self.pos[b] if p < 0 else out[:, p] + qrot(E[:, p], np.broadcast_to(self.pos[b] - self.pos[p], (len(E), 3)))
        return out

    def hand_axes(self, side: str):
        """(fingers, palm normal, thumb side) of a hand at rest: unit vectors."""
        p = {f: self.pos[IX[f"{f}_01_{side}"]] for f in FINGERS}
        along = unit(p["middle"] - self.pos[IX["hand_" + side]])
        across = p["index"] - p["pinky"]
        across = unit(across - along * (across @ along))
        palm = np.cross(across, along) * (-1 if side == "l" else 1)
        return along, unit(palm), across

    def clip(self, E):
        """E -> (q, hands, rel, rest), the arrays a library clip is stored as."""
        at = self.joints(E)
        hands = np.stack([at[:, IX["hand_l"]], at[:, IX["hand_r"]]], 1) - self.hips
        hands /= self.scale
        q = E * np.where(E[..., 3:4] < 0, -1.0, 1.0)
        return tuple(x.astype(np.float32) for x in (q, hands, hands[..., 1], self.dirs))
