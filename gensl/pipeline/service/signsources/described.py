"""Signs built from a written description, alone or together with a recording (descriptions.yaml).

Signs estimated from video keep the signer's timing and path, but the hands are guesses: fingers fold the wrong way,
palms twist, fingertips miss. People can write down exactly those things. This source reads such a description and

  1. takes the arms' movement and timing from the recording (or from the description, when there is none),
  2. gives each hand the described handshape, copied from a clean studio recording of another sign,
  3. turns the hand the way the description says,
  4. puts it at the described place, or where it touches the other hand, on Bruce's own body, and bends the arm to it.

The result is an ordinary library clip under its own source, ahead of the video signs. The recording it started
from stays in the library untouched. All arithmetic is on Bruce's skeleton (bruce.py).
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .base import ASSETS, HERE, Finish, SignSource, Take, bml
from .bruce import BONES, FINGERS, IX, Bruce, arc, qinv, qmul, qrot, unit

FPS = bml.FPS
DESCRIPTIONS = HERE / "descriptions.yaml"
WAYS = {"up": (0, 1, 0), "down": (0, -1, 0), "forward": (0, 0, 1), "back": (0, 0, -1), "in": (-1, 0, 0), "out": (1, 0, 0)}
A_LITTLE = 0.4
HAND_KEYS = {"handshape", "fingers point", "palm faces", "place", "touches", "taps", "moves", "circles", "elbow", "still", "wiggle"}
SIGN_KEYS = {"recording", "recording frames", "studio recording", "studio frames", "strong", "weak", "both", "takes", "asl-lex", "seen", "sources"}
PARTS = ("index tip", "middle tip", "thumb tip", "pinky tip", "fingertips", "palm", "heel", "back", "wrist", "pinky side", "thumb side",
         "pinky side of the wrist", "thumb side of the wrist")
SMOOTH = 2.0                                # frames: the arms of a video recording jitter
SETTLED = 0.015                             # metres: the hands count as together when this close to how they end up
ELBOWS = {"down": (.25, -1, -.1), "out": (1, -.5, 0), "forward": (.9, -1, .6)}   # forward: a hand close to its own shoulder
WIGGLE_HZ, WIGGLE_DEG = 2.2, 16.0
SKIN = 0.008                                # metres: half a fingertip, between its bone and what it touches
OFF_THE_SKIN = {"temple": "out", "ear": "out", "side of the neck": "out", "side": "out", "under the chin": "down"}   # else forward
CIRCLE_ENDS = 0.7                           # share of a sign from words alone that its circles take, before the touch


class DescriptionError(ValueError):
    """Something in the description that is not understood. Says what, and what would be."""


# ---------- reading the words ----------
def direction(text: str) -> np.ndarray:
    """"in and a little up" -> unit vector [out, up, forward] for the hand on its own side of the body."""
    v = np.zeros(3)
    for bit in re.split(r"\s+and\s+|\s*,\s*", text.strip()):
        m = re.fullmatch(r"(a little\s+)?(\w+)", bit)
        if not m or m[2] not in WAYS:
            raise DescriptionError(f"direction {bit!r} in {text!r}; use {', '.join(WAYS)}, joined with 'and'")
        v += np.array(WAYS[m[2]], float) * (A_LITTLE if m[1] else 1)
    if np.linalg.norm(v) < 0.1:
        raise DescriptionError(f"direction {text!r} points nowhere")
    return unit(v)


def change(text, read) -> tuple:
    """"x to y" -> (x, y) read with `read`; "x" -> (x, x)."""
    a, *b = re.split(r"\s+to\s+", str(text).strip(), maxsplit=1)
    return read(a), read(b[0] if b else a)


def step(text: str) -> np.ndarray:
    """"5 cm in" or "in 5 cm" -> metres [out, up, forward]."""
    m = re.fullmatch(r"(?:([\d.]+)\s*cm\s+(\w+)|(\w+)\s+([\d.]+)\s*cm)", text.strip())
    way = m and (m[2] or m[3])
    if way not in WAYS:
        raise DescriptionError(f"step {text!r}; write it like '5 cm in'")
    return np.array(WAYS[way], float) * float(m[1] or m[4]) / 100


def read_touch(text: str, places) -> Touch:
    """"thumb tip on forehead, 1 cm up, first" """
    first, *rest = [b.strip() for b in str(text).split(",")]
    when = rest.pop() if rest and rest[-1] in ("all along", "first") else "last"
    own_part, _, other = (b.strip() for b in first.partition(" on "))
    if own_part not in PARTS:
        raise DescriptionError(f"touches {text!r}: {own_part!r} is not a part; known: {', '.join(PARTS)}")
    if other not in PARTS and other not in places:
        raise DescriptionError(f"touches {text!r}: {other!r} is neither a part of the other hand ({', '.join(PARTS)}) nor a place ({', '.join(places)})")
    if rest and other in PARTS:
        raise DescriptionError(f"touches {text!r}: steps only go with a place on the body")
    return Touch(own_part, other, when, other in places, sum((step(b) for b in rest), np.zeros(3)))


def read_circles(text: str) -> tuple:
    """"2 circles, 5 cm wide, up then forward" """
    m = re.fullmatch(r"(\d+) circles?, ([\d.]+) cm wide, (.+?) then (.+)", str(text).strip())
    if not m:
        raise DescriptionError(f"circles {text!r}; write it like '1 circle, 6 cm wide, up then forward'")
    a, b = direction(m[3]), direction(m[4])
    if abs(a @ b) > 0.1:
        raise DescriptionError(f"circles {text!r}: the two directions must be at right angles")
    return int(m[1]), float(m[2]) / 200, a, b


@dataclass
class Touch:
    mine: str
    other: str                                          # a part of the other hand, or a place on the body
    when: str                                           # last, first, all along
    body: bool
    off: np.ndarray                                     # steps from the place


@dataclass
class Hand:
    shape: tuple[str, str] | None = None
    points: tuple | None = None
    faces: tuple | None = None
    place: tuple[str, np.ndarray] | None = None
    touches: Touch | None = None
    taps: int = 0
    circles: tuple | None = None                        # how many, radius, first direction, second direction
    moves: np.ndarray = field(default_factory=lambda: np.zeros(3))
    elbow: str | None = None
    still: bool = False
    wiggle: bool = False


def _yes(v, what):
    if not isinstance(v, bool):
        raise DescriptionError(f"{what}: {v!r}; write yes or no")
    return v


def read_hand(d: dict, shapes, places) -> Hand:
    bad = set(d) - HAND_KEYS
    if bad:
        raise DescriptionError(f"unknown: {', '.join(sorted(map(str, bad)))}; use {', '.join(sorted(HAND_KEYS))}")
    h = Hand(still=_yes(d.get("still", False), "still"), wiggle=_yes(d.get("wiggle", False), "wiggle"))
    if "handshape" in d:
        h.shape = change(d["handshape"], str.strip)
        for s in h.shape:
            if s not in shapes:
                raise DescriptionError(f"handshape {s!r}; known: {', '.join(shapes)}")
    if ("fingers point" in d) != ("palm faces" in d):
        raise DescriptionError("'fingers point' and 'palm faces' go together: one alone leaves the hand free to roll")
    if "fingers point" in d:
        h.points, h.faces = change(d["fingers point"], direction), change(d["palm faces"], direction)
        for a, b in zip(h.points, h.faces):
            if abs(a @ b) > 0.95:
                raise DescriptionError("the palm cannot face the way the fingers point")
    if "place" in d:
        name, *steps = [s.strip() for s in d["place"].split(",")]
        if name not in places:
            raise DescriptionError(f"place {name!r}; known: {', '.join(places)}")
        h.place = name, sum((step(s) for s in steps), np.zeros(3))
    if "touches" in d:
        h.touches = read_touch(d["touches"], places)
    if "moves" in d:
        h.moves = sum((step(s) for s in re.split(r"\s+and\s+|\s*,\s*", d["moves"])), np.zeros(3))
    if "circles" in d:
        h.circles = read_circles(d["circles"])
    if "taps" in d:
        if not isinstance(d["taps"], int) or not 1 <= d["taps"] <= 4:
            raise DescriptionError(f"taps {d['taps']!r}; write 1 to 4")
        if not h.touches or not h.moves.any():
            raise DescriptionError("'taps' needs 'touches', and 'moves' for the way each tap comes in")
        h.taps = d["taps"]
    if "elbow" in d:
        if d["elbow"] not in ELBOWS:
            raise DescriptionError(f"elbow {d['elbow']!r}; write {', '.join(ELBOWS)}")
        h.elbow = d["elbow"]
    return h


@dataclass
class Description:
    gloss: str
    hands: dict[str, Hand]                              # "r" strong, "l" weak
    recording: str | None = None
    studio: str | None = None
    frames: tuple[int, int] | None = None               # the part of the studio clip that is the sign
    part: tuple[int, int] | None = None                 # the same, of the recording
    takes: float | None = None
    asl_lex: str | None = None
    sources: tuple[str, ...] = ()                       # the pages a sign without a recording was written from


def read_sign(gloss: str, d: dict, shapes, places) -> Description:
    try:
        bad = set(d) - SIGN_KEYS
        if bad:
            raise DescriptionError(f"unknown: {', '.join(sorted(map(str, bad)))}; use {', '.join(sorted(SIGN_KEYS))}")
        hands = {}
        for side, name in (("r", "strong"), ("l", "weak")):
            if name in d or "both" in d:
                hands[side] = read_hand({**d.get("both", {}), **d.get(name, {})}, shapes, places)
        if not hands:
            raise DescriptionError("no hand described: give strong, weak or both")
        meets = sum(h.touches is not None and not h.touches.body for h in hands.values())
        if meets > 1:
            raise DescriptionError("only one hand can have 'touches' with the other: it is the one moved to meet it")
        if meets and len(hands) < 2:
            raise DescriptionError("'touches' needs the other hand described too")
        if d.get("recording") is None:
            if not d.get("takes"):
                raise DescriptionError("without a recording, say how many seconds it takes")
            if any(h.points is None or not (h.place or h.touches) or h.shape is None for h in hands.values()):
                raise DescriptionError("without a recording, each hand needs handshape, fingers point, palm faces and a place")
        elif d.get("takes"):
            raise DescriptionError("'takes' is only for signs without a recording; the recording sets the time")
        frames = {}
        for which in ("studio frames", "recording frames"):
            m = re.fullmatch(r"(\d+) to (\d+)", str(d.get(which, "0 to 9")))
            if not m or int(m[2]) - int(m[1]) < 5:
                raise DescriptionError(f"{which} {d[which]!r}; write it like '26 to 60'")
            frames[which] = (int(m[1]), int(m[2])) if which in d else None
        return Description(gloss, hands, d.get("recording"), d.get("studio recording"), frames["studio frames"],
                           frames["recording frames"], d.get("takes"), d.get("asl-lex"), tuple(d.get("sources", ())))
    except DescriptionError as e:
        raise DescriptionError(f"{gloss}: {e}") from None


def read_file(path: Path = DESCRIPTIONS, bruce: Bruce | None = None) -> tuple[dict, dict[str, Description]]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    shapes = {str(k): v for k, v in doc["handshapes"].items()}
    places = (bruce or Bruce()).places
    return shapes, {g: read_sign(g, d, shapes, places) for g, d in doc["signs"].items()}


# ---------- building the motion ----------
def blur(x, sigma):
    """Gaussian smoothing over time (axis 0), the ends held."""
    r = int(np.ceil(4 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    p = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    return sum(w * p[i:i + len(x)] for i, w in enumerate(k / k.sum()))


def smooth_quats(q, sigma):
    q = q.copy()
    for f in range(1, len(q)):
        q[f] *= np.where((q[f] * q[f - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    return unit(blur(q, sigma))


def slerp(a, b, t):
    """From `a` to `b` (single turns) at each t."""
    d = qmul(qinv(a), b)
    d = d if d[3] >= 0 else -d
    ang = 2 * np.arctan2(np.linalg.norm(d[:3]), d[3])
    ax = d[:3] / max(np.linalg.norm(d[:3]), 1e-12)
    h = np.asarray(t)[:, None] * ang / 2
    return qmul(np.broadcast_to(a, (len(h), 4)), np.concatenate([ax * np.sin(h), np.cos(h)], 1))


def about(axis, deg):
    h = np.radians(np.asarray(deg, float))[..., None] / 2
    return np.concatenate([np.asarray(axis) * np.sin(h), np.cos(h)], -1)


def own(v, side):
    """[out, up, forward] for one hand -> the library's axes (+X = the signer's left)."""
    return np.asarray(v) * [1 if side == "l" else -1, 1, 1]


def fingers_of(side):
    return [[IX[f"{f}_0{k}_{side}"] for k in (1, 2, 3)] for f in FINGERS]


def handshape(E, side) -> np.ndarray:
    """The held hand of a clip, as turns of its 15 finger bones against the hand, written for a right hand."""
    n = len(E)
    mid = E[n // 4: max(n // 4 + 1, 3 * n // 4)]
    loc = qmul(qinv(mid[:, IX["hand_" + side]])[:, None], mid[:, np.ravel(fingers_of(side))])
    loc = loc * np.where((loc * loc[:1]).sum(-1, keepdims=True) < 0, -1, 1)
    loc = unit(np.median(loc, 0))
    return loc if side == "r" else loc * [1, -1, -1, 1]


def progress(xy) -> np.ndarray:
    """How far along the movement each frame is, 0 to 1, from the path of the recorded hands (frames x k)."""
    v = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    v = np.where(v > 0.2 * v.max(), v, 0) if len(v) and v.max() > 1e-4 else np.zeros_like(v)
    if v.sum() < 0.02:                                    # hardly moves: spread the change evenly over the sign
        return smooth5(np.linspace(-0.15, 1.15, len(xy)))
    s = np.concatenate([[0], np.cumsum(v)]) / v.sum()
    return np.clip(blur(s, 1.5), 0, 1)


def smooth5(u):
    u = np.clip(u, 0, 1)
    return u ** 3 * (10 - 15 * u + 6 * u * u)


class Builder:
    """Descriptions -> motion on Bruce, given the clips handshapes and recordings come from."""

    def __init__(self, shapes: dict, clip, bruce: Bruce | None = None) -> None:
        """`clip(id)` returns a clip's (q, rest) over its core, or raises KeyError."""
        self.bruce, self.clip, self.shapes, self._made = bruce or Bruce(), clip, shapes, {}

    def shape(self, name: str, side: str) -> np.ndarray:
        if name not in self._made:
            src = self.shapes[name]
            self._made[name] = handshape(self.bruce.adopt(*self.clip(src["clip"])), src["hand"][0])
        q = self._made[name]
        return q if side == "r" else q * [1, -1, -1, 1]

    # -- points on a hand --
    def part(self, name: str, side: str, E, J) -> np.ndarray:
        """Where a part of the hand's surface is, frame by frame."""
        B, n = self.bruce, len(E)
        along, palm, thumb = B.hand_axes(side)
        if name == "fingertips":
            return np.mean([self.part(f"{f} tip", side, E, J) for f in ("index", "middle", "ring")], 0)
        if name.endswith(" tip"):
            f = name.split()[0]
            a, b = IX[f"{f}_02_{side}"], IX[f"{f}_03_{side}"]
            size = np.linalg.norm(B.pos[b] - B.pos[a]) * 0.9
            return J[:, b] + qrot(E[:, b], np.broadcast_to(B.dirs[b] * size, (n, 3)))
        w = B.pos[IX["hand_" + side]]
        knuckles = np.linalg.norm(B.pos[IX["middle_01_" + side]] - w)
        at = {"palm": along * knuckles * .65 + palm * .018, "heel": along * knuckles * .2 + palm * .02,
              "back": along * knuckles * .65 - palm * .015, "wrist": palm * .02,
              "pinky side": B.pos[IX["pinky_01_" + side]] - w - thumb * .018 - along * .01,
              "thumb side": B.pos[IX["index_01_" + side]] - w + thumb * .018 - along * .01,
              "pinky side of the wrist": -thumb * .028, "thumb side of the wrist": thumb * .028}[name]
        h = IX["hand_" + side]
        return J[:, h] + qrot(E[:, h], np.broadcast_to(at, (n, 3)))

    def spot(self, name: str, off, side: str, E, J) -> np.ndarray:
        """Where a place on the body is, frame by frame: the face goes with the head, the rest with the chest."""
        B = self.bruce
        bone = IX["head" if B.places[name][1] > B.pos[IX["neck_01"]][1] + .04 else "spine_05"]
        return J[:, bone] + qrot(E[:, bone], np.broadcast_to(own(B.places[name] + off, side) - B.pos[bone], (len(E), 3)))

    def turned(self, side, points, faces) -> np.ndarray:
        """The hand's turn that points its fingers and palm the described way."""
        along, palm, _ = self.bruce.hand_axes(side)
        return qmul(qinv(bml.basis_quat(own(points, side), own(faces, side))), bml.basis_quat(along, palm))

    def reach(self, E, side, wrist, elbow=None) -> None:
        """Bend the arm so the wrist is at `wrist`. The elbow stays on the side the recording had it, or where the
        description says. The hand keeps its turn."""
        B = self.bruce
        J = B.joints(E)
        u, lo, h = (IX[f"{n}_{side}"] for n in ("upperarm", "lowerarm", "hand"))
        S = J[:, u]
        a, b = np.linalg.norm(B.pos[lo] - B.pos[u]), np.linalg.norm(B.pos[h] - B.pos[lo])
        line = wrist - S
        d = np.linalg.norm(line, axis=1, keepdims=True)
        way = line / np.maximum(d, 1e-9)
        d = np.clip(d, abs(a - b) + .02, a + b - .004)
        pole = J[:, lo] - S if elbow is None else np.broadcast_to(own(ELBOWS[elbow], side), S.shape)
        pole = pole - way * (pole * way).sum(1, keepdims=True)
        pole = unit(blur(unit(pole), SMOOTH))
        c = (a * a + d * d - b * b) / (2 * a * d)
        el = S + way * a * c + pole * a * np.sqrt(np.maximum(0, 1 - c * c))
        wr = S + way * d
        for bone, p0, p1 in ((u, S, el), (lo, el, wr)):
            now = qrot(E[:, bone], np.broadcast_to(B.dirs[bone], S.shape))
            E[:, bone] = qmul(arc(now, unit(p1 - p0)), E[:, bone])

    def hang(self, E, side) -> None:
        turn = [arc(self.bruce.dirs[IX[f"{b}_{side}"]], unit(own(way, side)))
                for b, way in (("upperarm", (.26, -1, 0)), ("lowerarm", (.06, -1, .16)), ("hand", (.02, -1, .16)))]
        for b, q in zip(("upperarm", "lowerarm", "hand"), turn):
            E[:, IX[f"{b}_{side}"]] = q
        E[:, np.ravel(fingers_of(side))] = turn[2]

    def build(self, d: Description) -> np.ndarray:
        """Bruce's bone turns (frames x bones x 4) for one description."""
        B = self.bruce
        if d.recording:
            E = smooth_quats(B.adopt(*self.clip(d.recording)), SMOOTH)
            E = E[slice(*d.part)] if d.part else E
            if len(E) < 4:
                raise ValueError(f"recording frames {d.part}: the recording is shorter")
        else:
            E = np.tile([0, 0, 0, 1.0], (max(4, round(d.takes * FPS)), len(BONES), 1))
        for side in {"l", "r"} - set(d.hands):                # a hand the sign does not use hangs: a video only guesses it
            self.hang(E, side)
        n, J = len(E), B.joints(E)
        path = {s: J[:, IX["hand_" + s]].copy() for s in "lr"}
        both = np.concatenate([path[s][:, :2] for s in d.hands if not d.hands[s].still] or [np.zeros((n, 1))], 1)
        s = progress(both) if d.recording else smooth5(np.linspace(-.15, 1.15, n))

        # 1. handshape and hand direction
        for side, h in d.hands.items():
            hand, fingers = IX["hand_" + side], fingers_of(side)
            old = E[:, hand].copy()
            if h.points is not None:
                E[:, hand] = slerp(self.turned(side, h.points[0], h.faces[0]), self.turned(side, h.points[1], h.faces[1]), s)
            if h.shape:
                a, b = (self.shape(x, side) for x in h.shape)
                loc = np.stack([slerp(a[i], b[i], s) for i in range(15)], 1)
            else:
                loc = qmul(qinv(old)[:, None], E[:, np.ravel(fingers)])
            if h.wiggle:
                loc = self.wiggled(loc, side)
            E[:, np.ravel(fingers)] = qmul(E[:, hand][:, None], loc)

        # 2. where the hands are: a video shows movement across and up well, and only guesses depth
        for side in sorted(d.hands, key=lambda k: bool(d.hands[k].touches and not d.hands[k].touches.body)):
            h, hand = d.hands[side], IX["hand_" + side]
            J = B.joints(E)
            wrist = path[side].copy()
            if h.place or h.touches:
                wrist[:, 2] = np.median(wrist[:, 2])
            if h.still:
                wrist[:] = np.median(wrist, 0)
            come = s
            if h.taps:                                        # away, there, away, there: the recording gives only the length
                wrist[:] = np.median(wrist, 0)
                come = .5 - .5 * np.cos(np.pi * (2 * h.taps - 1) * np.clip(np.linspace(0, 1.1, n), 0, 1))
            if h.circles:
                times, r, one, two = h.circles
                last = 1.0 if h.touches is None or h.touches.when == "all along" else CIRCLE_ENDS
                turn = 2 * np.pi * times * smooth5(np.linspace(0, 1 / last, n))[:, None]
                wrist = wrist + own(r * (np.sin(turn) * one + (1 - np.cos(turn)) * two), side)
                come = smooth5((np.linspace(0, 1, n) - last) / max(1 - last, .01) * 1.15) if last < 1 else come
            wrist = wrist + own(h.moves, side) * come[:, None]
            if h.place:
                name, off = h.place
                spot = self.spot(name, off, side, E, J)
                palm = self.part("palm", side, E, J) - J[:, hand]
                wrist = wrist - wrist[0] + spot - palm[:1]
            if h.touches:
                to, o = h.touches, "l" if side == "r" else "r"
                if to.body:
                    skin = direction(OFF_THE_SKIN.get(to.other, "forward")) * (SKIN if "tip" in to.mine else 0)
                    there = self.spot(to.other, to.off + skin, side, E, J)
                else:
                    there = self.part(to.other, o, E, J)
                gap = there - (self.part(to.mine, side, E, J) - J[:, hand]) - wrist
                if to.when == "first":                        # from where they part on: the recorded path away
                    t = n - 1 - self.meeting({k: v[::-1] for k, v in path.items()}, side, None if to.body else o) if d.recording else 0
                    t = min(t, int(np.argmax(come > .02))) if h.moves.any() else t
                    gap[t:] = gap[t]
                elif to.when == "last":                       # before they meet: the recorded path, ending at the touch
                    t = (int(np.argmax(come > .98)) if h.taps or h.circles or not d.recording
                         else self.meeting(path, side, None if to.body else o))
                    gap[:t] = gap[t]
                    if h.taps:
                        gap[:] = gap[t]
                wrist = wrist + gap
            if h.place or h.touches or h.still or h.moves.any() or h.circles or h.elbow:
                self.reach(E, side, wrist, h.elbow)
        return E

    @staticmethod
    def meeting(path, a, b) -> int:
        """The frame from which hand `a` stays where it ends up, seen from hand `b` (or on its own): the touch."""
        rel = (path[a] - (path[b] if b else 0))[:, :2]
        end = np.median(rel[-max(3, len(rel) // 3):], 0)
        apart = np.flatnonzero(np.linalg.norm(rel - end, axis=1) > SETTLED)
        return min(int(apart[-1]) + 1, len(rel) - 1) if apart.size else 0

    def wiggled(self, loc, side):
        """The four fingers bend a little and open again, one after another."""
        _, _, thumb = self.bruce.hand_axes(side)
        loc, t = loc.copy(), np.arange(len(loc)) / FPS
        for i in range(1, 5):
            deg = WIGGLE_DEG * (0.5 - 0.5 * np.cos(2 * np.pi * (WIGGLE_HZ * t - i * .22)))
            for k, share in ((0, 1.0), (1, 1.5), (2, 1.9)):   # turns add up along the finger
                loc[:, 3 * i + k] = qmul(about(thumb * (-1 if side == "l" else 1), deg * share), loc[:, 3 * i + k])
        return loc


# ---------- the library source ----------
class Described(SignSource):
    id = "described"
    name = "Written descriptions combined with recordings"
    kind = "described"
    licence = "mixed: movement from the recording named on each clip (WLASL: non-commercial); handshapes CC0"
    commercial_ok = False
    credit = "Descriptions by the project team; see each clip's `madeFrom`"
    provenance = ("Built, not recorded: handshape, hand direction, place and touch come from signsources/descriptions.yaml, "
                  "movement and timing from the named recording. Not checked by Deaf signers.")
    key_prefix = "d"
    finish = Finish(dominant=None, trim_snaps=False, despike_fingers=False)

    def __init__(self, library: Path = ASSETS / "library", file: Path = DESCRIPTIONS, studio: bool = True) -> None:
        """`library` already holds the recordings. `studio=False` builds every sign from its description, even one
        with a studio recording (to compare the two)."""
        self.library, self.file, self.studio = library, file, studio

    def available(self) -> bool:
        return (self.library / "index.json").is_file()

    def _clips(self):
        index = json.loads((self.library / "index.json").read_text(encoding="utf-8"))
        return {c["id"]: (k, c) for k, c in index["clips"].items() if c.get("source") != self.id}

    def check(self) -> None:
        read_file(self.file)                                  # a mistake in the words: keep the signs built before it

    def takes(self) -> Iterator[Take]:
        clips = self._clips()

        def clip(cid, span=None):
            key, meta = clips[cid]
            a, b = span or meta.get("core") or meta["active"]
            z = np.load(self.library / f"{key}.npz")
            return z["q"][a:b], z["rest"]
        bruce = Bruce()
        shapes, signs = read_file(self.file, bruce)
        make = Builder(shapes, clip, bruce)
        for gloss, d in signs.items():
            studio = self.studio and d.studio in clips
            take = Take(clip_id=f"described {gloss}", gloss=gloss, meta={"madeFrom": {
                "recording": d.studio if studio else d.recording, "description": not studio,
                **({"sources": list(d.sources)} if d.sources else {})}, "checkedByDeafSigner": False})
            try:
                if studio:
                    take.motion = bruce.clip(bruce.adopt(*clip(d.studio, d.frames)))
                else:
                    take.motion = bruce.clip(make.build(d))
            except KeyError as e:
                take.error = f"needs clip {e}, which this library does not have"
            except (ValueError, OSError) as e:                # e.g. a recording that faces backwards
                take.error = str(e)
            yield take
