"""Motion handoff `slg-motion/1`: what Bruce should do for one Utterance (design §8).

Input: the SigningPlan (timing, holds, size, tension, signing space, Grammar_Track and
Affect_Track), the ordered transcript, SignIR facts and the discourse resolution. Output: a
self-contained, versioned JSON object the avatar plays without further lookups:

- `signs`: one entry per planned sign with its timing, hold, size, tension, space offset, aim
  (yaw toward a referent locus), direction (for directional verbs) and the motion source:
  `clip` (recorded motion, embedded), `fingerspell` (letter clips), `procedural` (the avatar's
  own hand-made signs) or `missing`;
- `face`: sampled face and head tracks (ARKit weights, brow, head yaw/pitch, body yaw), computed
  with the planner's grammar-protecting combination rule, plus blinks and nods at boundaries;
- `transcript`, `gloss`, `signir`, `referents`, `ambiguous`, `unsupported`: kept alongside so
  every choice can be traced and nothing unsupported is hidden.
"""
from __future__ import annotations

import base64
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .align import norm_token
from .discourse import DIRECTIONAL, Resolution
from .plan import SigningPlan, face_at

VERSION = "slg-motion/1"
LABEL = "Experimental machine signing, pending Deaf ASL review"
PROCEDURAL = {"HELLO", "ME", "YOU", "DEAF", "NOT", "UNDERSTAND", "THANK-YOU", "I-LOVE-YOU"}
POINTING = {"IX-1P": "ME", "IX-1": "ME", "I": "ME", "ME": "ME", "IX-2P": "YOU", "IX-2": "YOU",
            "IX-3P": "IX-3", "IX-3": "IX-3", "IX-LOC": "IX-3"}
POSSESSIVE = {"POSS-1P": "MY", "POSS-1": "MY", "MY": "MY"}
LETTER_MS = 280
LETTER_MIN_MS = 230
PROCEDURAL_MS = 700
PROCEDURAL_MIN_MS = 500
MISSING_MS = 300
FACE_STEP_MS = 50
# The clips are slow dictionary citations. Planned at 0.6 of their core span (1.67x the recorded speed),
# never faster than MAX_SPEEDUP. Measured before this limit: median 2.6x, up to 3.25x, which put Bruce's
# wrist at a median 1.7 m/s against the recorded signer's 0.6 m/s. Starting points for Deaf review.
CITATION_TEMPO = 0.6
MAX_SPEEDUP = 1.8
CLIP_MIN_MS = 450
CLIP_MAX_MS = 1400
# Greetings the library has under another name.
ALIASES = {"HI": "HELLO", "HEY": "HELLO"}
# Glove glitches: a finger joint that jumps away for a frame or two and comes straight back. Measured over the
# library: 8,257 such out-and-back spikes of more than 15 degrees, in 62 of 2,508 clips. A real handshape change
# moves one way and stays, so only out-and-back frames are replaced; everything else is played as recorded.
SPIKE_DEG = 15.0
FINGER_BONE = re.compile(r"^(thumb|index|middle|ring|pinky)_")


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(a * b, -1)), 0.0, 1.0)))


def despike(q: np.ndarray, bones: list[int], width: int = 2) -> tuple[np.ndarray, int]:
    """Replace out-and-back finger spikes (up to `width` frames long) with the blend of the frames around them.

    q: frames x bones x 4 quaternions. Returns the cleaned copy and the number of frames replaced."""
    q = q.copy()
    fixed = 0
    n = q.shape[0]
    for b in bones:
        for w in range(1, width + 1):
            i = 1
            while i + w < n:
                before, after = q[i - 1, b], q[i + w, b]
                inside = q[i:i + w, b]
                out = _angle(inside, before[None]).max()
                if out > SPIKE_DEG and _angle(before, after) < 0.5 * out and _angle(inside, after[None]).max() > SPIKE_DEG:
                    after_aligned = after if float(np.dot(before, after)) >= 0 else -after
                    for k in range(w):
                        t = (k + 1) / (w + 1)
                        v = (1 - t) * before + t * after_aligned
                        q[i + k, b] = v / np.linalg.norm(v)
                    fixed += w
                    i += w
                else:
                    i += 1
    return q, fixed
THIRD_POINT_YAW = 40.0          # a point to a place or a third person with no referent yet


def _library_dir() -> Path:
    import config
    return config.path("motionLibrary") or config.PIPELINE / "motion-assets" / "library"


def _point_form(tok: str) -> str | None:
    """Index and possessive glosses carry extra marks (IX-2P-PL, IX-3P-PL, POSS-1P-PL, IX-LOC-A). Map them to the
    base point the library can play, so they are pointed rather than spelled out letter by letter."""
    m = re.match(r"^(IX|POSS)-?(1|2|3|LOC)", tok)
    if not m or tok in POINTING or tok in POSSESSIVE:
        return None
    kind, person = m.groups()
    if kind == "POSS":
        return "POSS-1P" if person == "1" else "POSS-OTHER"
    return {"1": "IX-1P", "2": "IX-2P", "3": "IX-3P", "LOC": "IX-LOC"}[person]


@dataclass
class Source:
    kind: str                       # clip | fingerspell | procedural | missing
    gloss: str
    keys: list[str]
    reason: str = ""
    approximation: str = ""


class MotionLibrary:
    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder or _library_dir()
        self.index = json.loads((self.folder / "index.json").read_text(encoding="utf-8")) if (self.folder / "index.json").is_file() else None
        self._cache: dict[str, dict] = {}

    @property
    def available(self) -> bool:
        return self.index is not None

    def info(self) -> dict:
        if not self.index:
            return {"available": False}
        return {"available": True, "version": self.index["version"], "clips": len(self.index["clips"]),
                "glosses": len(self.index["glosses"]), "source": self.index["source"]}

    def _lookup(self, gloss: str) -> list[str]:
        return (self.index or {}).get("glosses", {}).get(gloss, [])

    def resolve(self, raw: str, form: str | None = None, names: frozenset[str] = frozenset()) -> Source:
        """The motion for one gloss token.

        Order: names are fingerspelled (an `fs-` token, or a word capitalised mid-sentence in the English,
        passed in `names`), even when a recorded sign shares the spelling ("Bully" is a name, not BULLY).
        Then directional forms, possessives, points, recorded signs, aliases and the hand-made signs.
        A common word with no sign is `missing`: signers do not fingerspell words like FROM or WHAT, so
        spelling them out reads as English, not ASL.
        """
        tok = norm_token(raw)
        letters = [c for c in tok if c.isalpha()]
        if letters and (raw.lower().startswith("fs-") or tok in names):
            keys = [self._lookup("FS:" + c.upper()) for c in letters]
            if all(keys):
                return Source("fingerspell", tok, [k[0] for k in keys])
            missing = "".join(c for c, k in zip(letters, keys) if not k)
            return Source("missing", tok, [], reason=f"no motion for letters {missing}")
        if form and tok in DIRECTIONAL:
            g = DIRECTIONAL[tok][form]
            if self._lookup(g):
                return Source("clip", g, self._lookup(g)[:1])
        tok_point = _point_form(tok)
        if tok_point == "POSS-OTHER":
            return Source("missing", tok, [], reason="no recorded possessive for this person")
        if tok_point:
            tok = tok_point
        if tok in POSSESSIVE and self._lookup(POSSESSIVE[tok]):
            return Source("clip", POSSESSIVE[tok], self._lookup(POSSESSIVE[tok])[:1])
        if tok in POINTING:
            p = POINTING[tok]
            if p == "YOU" and self._lookup("YOU"):
                return Source("clip", "YOU", self._lookup("YOU")[:1])
            if p == "IX-3" and self._lookup("YOU"):
                return Source("clip", "YOU", self._lookup("YOU")[:1],
                              approximation="third-person point made with the recorded YOU point, aimed at the referent")
            if p in PROCEDURAL:
                return Source("procedural", p, [], approximation="hand-made avatar sign (no recorded motion)")
        if self._lookup(tok):
            return Source("clip", tok, self._lookup(tok)[:1])
        if tok in ALIASES and self._lookup(ALIASES[tok]):
            return Source("clip", ALIASES[tok], self._lookup(ALIASES[tok])[:1])
        if tok in PROCEDURAL:
            return Source("procedural", tok, [], approximation="hand-made avatar sign (no recorded motion)")
        if tok.isdigit() and self._lookup("NUM:" + str(int(tok))):
            return Source("clip", "NUM:" + str(int(tok)), self._lookup("NUM:" + str(int(tok)))[:1])
        # Project decision: a word with no sign is fingerspelled, marked as such, rather than left blank.
        # Spelling an everyday word reads as English, so every such case is reported for the sign library.
        if letters and re.fullmatch(r"[A-Z][A-Z'-]*", tok):   # a word, not notation such as CL:3 or IX-LOC
            keys = [self._lookup("FS:" + c.upper()) for c in letters]
            if all(keys):
                return Source("fingerspell", tok, [k[0] for k in keys],
                              approximation="no recorded sign; fingerspelled in its place")
        return Source("missing", tok, [], reason="no recorded sign and no letters to spell")

    def span(self, key: str) -> tuple[int, int]:
        meta = self.index["clips"][key]
        return tuple(meta.get("core") or meta["active"])

    def timing(self, gloss: str, names: frozenset[str] = frozenset()) -> tuple[int, int]:
        """(natural, minimum) duration in ms the planner uses for a sign.

        The clips are slow citation forms from a dictionary (median core span 2.1 s). The planner
        budgets CITATION_TEMPO of the core span within [CLIP_MIN_MS, CLIP_MAX_MS] and never less than
        the core span / MAX_SPEEDUP; the avatar time-warps the clip to fit.
        """
        if not self.available:
            return 500, 0
        s = self.resolve(gloss, names=names)
        if s.kind == "clip":
            a, b = self.span(s.keys[0])
            core = (b - a) / self.index["fps"] * 1000
            floor = core / MAX_SPEEDUP
            return int(max(floor, min(CLIP_MAX_MS, max(CLIP_MIN_MS, core * CITATION_TEMPO)))), int(floor)
        if s.kind == "fingerspell":
            return LETTER_MS * len(s.keys) + 200, LETTER_MIN_MS * len(s.keys)
        if s.kind == "procedural":
            return PROCEDURAL_MS, PROCEDURAL_MIN_MS
        return MISSING_MS, MISSING_MS

    def duration_ms(self, gloss: str) -> int:
        return self.timing(gloss)[0]

    def lookup_for(self, raw_gloss: str, words: list[str]) -> "callable":
        """The planner's duration lookup for one Utterance, aware of its names (see `names_in`)."""
        names = names_in(raw_gloss, words)
        return lambda g: self.timing(g, names)

    def _finger_bones(self) -> list[int]:
        return [i for i, name in enumerate(self.index["bones"]) if FINGER_BONE.match(name)]

    def clip(self, key: str, letter: bool = False) -> dict:
        """Embedded motion for one clip: its active span, int16-quantised [x,y,z,w] per bone."""
        if key in self._cache:
            return self._cache[key]
        meta = self.index["clips"][key]
        a, b = self.span(key)
        data = np.load(self.folder / f"{key}.npz")
        q, cleaned = despike(data["q"][a:b], self._finger_bones())
        if letter:                       # the held handshape: middle 60% of the raised span
            n = q.shape[0]
            q = q[int(n * 0.2): max(int(n * 0.2) + 2, int(n * 0.8))]
        q16 = np.clip(np.round(q * 32767), -32767, 32767).astype("<i2")
        out = {"key": key, "id": meta["id"], "frames": int(q.shape[0]), "fps": self.index["fps"],
               "bones": len(self.index["bones"]), "q16": base64.b64encode(q16.tobytes()).decode("ascii"),
               "handsUsed": meta["handsUsed"], "despikedFrames": int(cleaned)}
        if "rest" in data:               # the source rest pose: unit bone directions, bones x 3 (canonical frame)
            out["rest"] = [round(float(v), 4) for v in data["rest"].reshape(-1)]
        self._cache[key] = out
        return out


def names_in(raw_gloss: str, words: list[str]) -> frozenset[str]:
    """Gloss tokens to fingerspell as names: `fs-` tokens, and English words capitalised mid-sentence
    (the recogniser capitalises proper nouns). "I" and sentence-initial words do not count."""
    out = {norm_token(r) for r in raw_gloss.split() if r.lower().startswith("fs-")}
    start = True
    for w in words:
        core = re.sub(r"[^\w'-]", "", w)
        if core and not start and core[0].isupper() and core != "I" and not core.startswith("I'"):
            out.add(core.upper())
        start = w.rstrip().endswith((".", "?", "!"))
    return frozenset(t for t in out if t)


def raw_tokens(gloss: str) -> list[str]:
    """Raw gloss tokens in the same order and filtering as build_plan's tokens."""
    return [raw for raw in gloss.split() if norm_token(raw)]


def build_motion(plan: SigningPlan, raw_gloss: str, delivery, signir: dict, resolution: Resolution,
                 library: MotionLibrary, utterance_text: str) -> dict:
    raws = raw_tokens(raw_gloss)
    words = [w for w in delivery.words]
    names = names_in(raw_gloss, [w.text for w in words])
    verb_by_word = {v["wordIndex"]: v for v in resolution.verbs}
    clips: dict[str, dict] = {}
    signs, unsupported = [], []
    for s in plan.signs:
        raw = raws[s.token_index] if s.token_index < len(raws) else s.gloss
        verb = next((verb_by_word[i] for i in s.word_indices if i in verb_by_word), None)
        if verb is None and norm_token(raw) in DIRECTIONAL:
            verb = next(iter(v for v in resolution.verbs if v["verb"] == norm_token(raw)), None)
        form = verb.get("form") if verb else None
        src = library.resolve(raw, form, names)
        aim, direction, notes = 0.0, None, []
        ref_ids = [resolution.pronouns[i] for i in s.word_indices if i in resolution.pronouns]
        if verb and form:
            direction = {"verb": verb["verb"], "form": form, "agent": verb["agent"], "recipient": verb["recipient"],
                         "fromYawDeg": verb["fromYawDeg"], "toYawDeg": verb["toYawDeg"], "basis": verb["basis"]}
            aim = verb["toYawDeg"] if form == "away" else verb["fromYawDeg"]
        elif src.gloss in ("YOU",) and ref_ids:
            ref = next((r for r in resolution.referents if r["id"] == ref_ids[0]), None)
            aim = ref["locus"]["yawDeg"] if ref else 0.0
        elif src.gloss == "YOU" and POINTING.get(norm_token(raw)) == "IX-3":
            # a point to a place or person with no referent yet: to the side, not at the addressee
            aim = THIRD_POINT_YAW
            notes.append(f"pointed {THIRD_POINT_YAW:.0f} degrees to the side; the place is not tracked")
        if src.approximation:
            notes.append(src.approximation)
        entry = {"gloss": s.gloss, "raw": raw, "kind": src.kind, "startMs": round(s.start_ms, 1),
                 "durationMs": round(s.duration_ms, 1), "holdMs": round(s.hold_ms, 1),
                 "size": round(s.size, 3), "tension": round(s.tension, 3),
                 "space": [round(v, 3) for v in s.space], "aimYawDeg": round(aim, 1),
                 "direction": direction, "referents": ref_ids, "mouth": s.mouth,
                 "cues": s.cues + [f"motion:{src.kind}({src.gloss})"], "notes": notes}
        if src.kind == "clip":
            k = src.keys[0]
            clips.setdefault(k, library.clip(k))
            entry["clip"] = k
        elif src.kind == "fingerspell":
            for k in src.keys:
                clips.setdefault(k, library.clip(k, letter=True))
            entry["letters"] = src.keys
        elif src.kind == "procedural":
            entry["procedural"] = src.gloss
        if src.kind == "missing":
            unsupported.append({"gloss": raw, "kind": src.kind, "reason": src.reason or "missing"})
        signs.append(entry)

    end = plan.end_ms
    face = _face_track(plan, end)
    kinds = [s["kind"] for s in signs]
    return {
        "version": VERSION, "label": LABEL, "utteranceId": plan.utterance_id,
        "durationMs": round(end, 1), "rest": True,
        "transcript": {"text": utterance_text, "words": [
            {"index": w.index, "text": w.text, "startMs": w.start_ms - delivery.start_ms,
             "endMs": w.end_ms - delivery.start_ms, "prominent": w.prominent, "filler": w.filler} for w in words]},
        "gloss": raw_gloss, "signir": signir,
        "speaker": {"id": delivery.speaker, "referent": resolution.current, "addressee": resolution.addressee,
                    "roleShift": plan.role_shift},
        "referents": resolution.referents, "ambiguous": resolution.ambiguous,
        "signs": signs, "clips": clips, "bones": library.index["bones"] if library.index else [],
        "face": face,
        "grammar": [{"type": g.type, "startMs": round(g.start_ms, 1), "endMs": round(g.end_ms, 1),
                     "intensity": round(g.intensity, 3)} for g in plan.grammar],
        "boundaries": [{"tMs": round(b.t_ms, 1), "type": b.type} for b in plan.boundaries],
        "unsupported": unsupported,
        "coverage": {k: kinds.count(k) for k in ("clip", "fingerspell", "procedural", "missing")},
    }


def _face_track(plan: SigningPlan, end_ms: float) -> dict:
    times = np.arange(-100.0, end_ms + 300.0 + 1e-9, FACE_STEP_MS)
    rows = [face_at(plan, float(t)) for t in times]
    body = float((plan.role_shift or {}).get("bodyYawDeg", 0.0))
    for t, row in zip(times, rows):
        blink = nod = 0.0
        for b in plan.boundaries:
            dt = t - b.t_ms
            if b.type == "blink" and 0 <= dt <= 150:
                blink = max(blink, math.sin(math.pi * dt / 150))
            if b.type == "nod" and 0 <= dt <= 300:
                nod = max(nod, 6.0 * math.sin(math.pi * dt / 300))
        row["eyeBlinkLeft"] = max(row.get("eyeBlinkLeft", 0.0), blink)
        row["eyeBlinkRight"] = max(row.get("eyeBlinkRight", 0.0), blink)
        row["headPitchDeg"] = row.get("headPitchDeg", 0.0) + nod
        row["bodyYawDeg"] = body
    channels = sorted({k for r in rows for k in r})
    return {"stepMs": FACE_STEP_MS, "startMs": float(times[0]), "channels": channels,
            "frames": [[round(float(r.get(c, 0.0)), 3) for c in channels] for r in rows]}
