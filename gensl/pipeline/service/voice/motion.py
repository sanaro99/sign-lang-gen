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
from .wordforms import CLEANER, CONTRACTED, related_sign

VERSION = "slg-motion/1"
LABEL = "Experimental machine signing, pending Deaf ASL review"
PROCEDURAL = {"HELLO", "ME", "YOU", "DEAF", "NOT", "UNDERSTAND", "THANK-YOU", "I-LOVE-YOU"}
POINTING = {"IX-1P": "ME", "IX-1": "ME", "I": "ME", "ME": "ME", "IX-2P": "YOU", "IX-2": "YOU",
            "IX-3P": "IX-3", "IX-3": "IX-3", "IX-LOC": "IX-3",
            # English pronouns the library has no sign for: ASL points to the person or thing (they used to be
            # fingerspelled, I-T, which reads as English)
            "IT": "IX-3", "HE": "IX-3", "HIM": "IX-3"}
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
# The country, as English and glosses write it: U.S., #US, ns-#US (US alone is the word "us")
COUNTRY_US = re.compile(r"(NS-|FS-)*#?U\.S\.?|(NS-)?(FS-)?#US|NS-US", re.IGNORECASE)
# Greetings the library has under another name, and English words ASL signs with the same sign as another
# (US = WE; ITS = HIS, the possessive flat hand toward the thing).
ALIASES = {"HI": "HELLO", "HEY": "HELLO", "US": "WE", "ITS": "HIS"}
# Numbers in words, signed as numbers rather than spelled out.
NUMBER_WORDS = {w: n for n, w in enumerate(
    "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN FOURTEEN FIFTEEN SIXTEEN "
    "SEVENTEEN EIGHTEEN NINETEEN".split())} | {w: 10 * (k + 2) for k, w in enumerate(
    "TWENTY THIRTY FORTY FIFTY SIXTY SEVENTY EIGHTY NINETY".split())}
# Capitalised words that are not names: signers sign them (when the library has the sign) instead of spelling them.
SIGNED_PROPER = frozenset(
    "MONDAY TUESDAY WEDNESDAY THURSDAY FRIDAY SATURDAY SUNDAY EARTH MOON SUN GOD CHRISTMAS EASTER THANKSGIVING "
    "HALLOWEEN DEAF ENGLISH AMERICA AMERICAN AMERICANS CANADA MEXICO ENGLAND FRANCE FRENCH SPAIN SPANISH GERMANY "
    "GERMAN ITALY CHINA CHINESE JAPAN JAPANESE INDIA AFRICA EUROPE ASIA".split())
THIRD_POINT_YAW = 40.0          # a point to a place or a third person with no referent yet
HELD = "~held"                  # handoff key suffix of a clip's held middle (letters, digits spelled one by one)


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
        # A recording that came through empty (CAMPING, in the first library) is no sign: its word is looked up as if it were missing.
        self._glosses = {} if not self.index else {
            g: [k for k in keys if self.span(k)[1] > self.span(k)[0]] for g, keys in self.index["glosses"].items()}

    @property
    def available(self) -> bool:
        return self.index is not None

    def info(self) -> dict:
        if not self.index:
            return {"available": False}
        return {"available": True, "version": self.index["version"], "clips": len(self.index["clips"]),
                "glosses": len(self.index["glosses"]), "source": self.index["source"]}

    def _lookup(self, gloss: str) -> list[str]:
        return self._glosses.get(gloss, [])

    def _from_video(self, gloss: str) -> bool:
        keys = self._lookup(gloss)
        return bool(keys) and self.index["clips"][keys[0]].get("sourceKind") == "video"

    def _cleaner(self, gloss: str) -> str | None:
        """The word whose studio take plays instead of this one's take estimated from video, or None."""
        twin = CLEANER.get(gloss, "")
        return twin if self._from_video(gloss) and self._lookup(twin) and not self._from_video(twin) else None

    def resolve(self, raw: str, form: str | None = None, names: frozenset[str] = frozenset()) -> Source:
        """The motion for one gloss token.

        Order: names are fingerspelled (an `fs-` token, or a word capitalised mid-sentence in the English,
        passed in `names`), even when a recorded sign shares the spelling ("Bully" is a name, not BULLY).
        Then directional forms, possessives, points, recorded signs, aliases and the hand-made signs.
        A common word with no sign is `missing`: signers do not fingerspell words like FROM or WHAT, so
        spelling them out reads as English, not ASL.
        """
        tok = norm_token(raw)
        tok = CONTRACTED.get(tok, tok)
        if COUNTRY_US.fullmatch(raw.strip()):      # the country is spelled U-S; without the dots it would be the word "us"
            names = names | {tok}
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
        twin = self._cleaner(tok)
        if twin:
            return Source("clip", twin, self._lookup(twin)[:1], approximation=f"plays {twin}: the same sign, recorded more cleanly than {tok}")
        if self._lookup(tok):
            return Source("clip", tok, self._lookup(tok)[:1])
        if tok in ALIASES and self._lookup(ALIASES[tok]):
            return Source("clip", ALIASES[tok], self._lookup(ALIASES[tok])[:1])
        # English forms (QUICKLY, CHILDREN) and words ASL signs with another word's sign (BEAUTIFUL = PRETTY):
        # play that sign, marked, rather than spell the word out.
        rel = related_sign(tok, self._lookup) if tok not in PROCEDURAL else None
        if rel and self._cleaner(rel[0]):          # BUILT -> BUILD -> CONSTRUCT
            twin = self._cleaner(rel[0])
            return Source("clip", twin, self._lookup(twin)[:1], approximation=f"{rel[1]}, as {twin}: recorded more cleanly")
        if rel:
            return Source("clip", rel[0], self._lookup(rel[0])[:1], approximation=rel[1])
        if tok in PROCEDURAL:
            return Source("procedural", tok, [], approximation="hand-made avatar sign (no recorded motion)")
        num = int(tok) if tok.isdigit() else NUMBER_WORDS.get(tok)
        if num is not None and self._lookup("NUM:" + str(num)):
            return Source("clip", "NUM:" + str(num), self._lookup("NUM:" + str(num))[:1])
        if num is not None:
            # 60, SIXTY, 2000: the digits one after another, in one place (as letters are spelled), instead of
            # spelling the English word or leaving the number out
            keys = [self._lookup("NUM:" + c) for c in str(num)]
            if all(keys):
                return Source("fingerspell", tok, [k[0] for k in keys], approximation="number signed digit by digit")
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

    def clip(self, key: str, letter: bool = False) -> dict:
        """Embedded motion for one clip: its active span, int16-quantised [x,y,z,w] per bone. With `letter`, only
        the held middle of it (for spelling), keyed `key + HELD` so the same clip can also play whole."""
        ck = key + HELD if letter else key
        if ck in self._cache:
            return self._cache[ck]
        meta = self.index["clips"][key]
        a, b = self.span(key)
        data = np.load(self.folder / f"{key}.npz")
        q = data["q"][a:b]
        if letter:                       # the held handshape: middle 60% of the raised span
            n = q.shape[0]
            q = q[int(n * 0.2): max(int(n * 0.2) + 2, int(n * 0.8))]
        q16 = np.clip(np.round(q * 32767), -32767, 32767).astype("<i2")
        out = {"key": ck, "id": meta["id"], "frames": int(q.shape[0]), "fps": self.index["fps"],
               "bones": len(self.index["bones"]), "q16": base64.b64encode(q16.tobytes()).decode("ascii"),
               "handsUsed": meta["handsUsed"],
               # mocap or video: the avatar cleans video-derived joints (estimated fingers) more strongly
               "sourceKind": meta.get("sourceKind", "mocap")}
        if "rest" in data:               # the source rest pose: unit bone directions, bones x 3 (canonical frame)
            out["rest"] = [round(float(v), 4) for v in data["rest"].reshape(-1)]
        self._cache[ck] = out
        return out


def names_in(raw_gloss: str, words: list[str]) -> frozenset[str]:
    """Gloss tokens to fingerspell as names: `fs-` tokens, and English words capitalised mid-sentence
    (the recogniser capitalises proper nouns). "I", sentence-initial words, all-capitals words (TV) and words
    the translator marked as a name sign (`ns-CHICAGO`) do not count."""
    out = {norm_token(r) for r in raw_gloss.split() if r.lower().startswith("fs-")}
    # ns-X: the translator wrote a name sign, so X is signed even though it is capitalised in the English
    name_signs = {norm_token(r) for r in raw_gloss.split() if r.lower().startswith("ns-") and not r.lower().startswith("ns-fs-")}
    start = True
    for w in words:
        core = re.sub(r"[^\w'-]", "", w)
        if COUNTRY_US.match(w.strip("\"'(")):       # the English says U.S.: a gloss US is then the country, not WE
            out.add("US")
        # an all-capitals word (TV, NASA) is an abbreviation, not a name: it plays its sign when the library has
        # one, and is spelled when it has none
        acronym = len(core) > 1 and core.isupper()
        if core and not start and core[0].isupper() and core != "I" and not core.startswith("I'") \
                and not acronym and core.upper() not in SIGNED_PROPER:
            out.add(core.upper())
        start = w.rstrip().endswith((".", "?", "!"))
    return frozenset(t for t in out if t and t not in name_signs)


def tidy_gloss(gloss: str, library: "MotionLibrary", names: frozenset[str] = frozenset()) -> str:
    """Rewrites gloss tokens the avatar could only spell, where they can be signed or spelled shorter:

    - ASLLRP name notation the translator copies: `ns-fs-MARY` (a name spelled) -> `fs-MARY`, so the letters
      N-S-F-S are not spelled too; `ns-CHICAGO` (a name sign) stays, and plays CHICAGO, when the library has
      that sign, else becomes `fs-CHICAGO`;
    - plural and negation marks glued to a sign: STUDENT-PL -> STUDENT, HAVENEG -> HAVE NOT;
    - OF, which ASL does not sign (the translator sometimes leaves it in, and it was spelled O-F);
    - a word and a number run together by the recogniser (NOVEMBER2000 -> NOVEMBER 2000; the number was lost);
    - a hyphenated compound with no recorded sign whose parts all have one (FOR-FUN -> FOR FUN).

    Other notation (IX-, POSS-, CL:, fs-, #) and names are left alone. Runs before planning, so the plan and the
    motion see the same tokens.
    """
    if not library.available:
        return gloss

    def signable(t: str) -> bool:
        return library.resolve(t, names=names).kind in ("clip", "procedural")

    out = []
    for raw in gloss.split():
        low = raw.lower()
        if low.startswith("ns-fs-"):
            out.append("fs-" + raw[6:])
            continue
        if low.startswith("ns-") and len(raw) > 3:
            # kept as ns-X when the library has the sign: names_in then does not spell X as a name
            out.append(raw if library.resolve(raw[3:]).kind in ("clip", "procedural") else "fs-" + raw[3:])
            continue
        tok = norm_token(raw)
        spelled = (tok and tok not in names and not low.startswith(("fs-", "#"))
                   and library.resolve(raw, names=names).kind in ("fingerspell", "missing"))
        if spelled and tok == "OF":
            continue
        mark = re.fullmatch(r"(.+?)-?(PL|NEG)", tok) if spelled else None
        if mark and signable(mark.group(1)):
            out += [mark.group(1)] + (["NOT"] if mark.group(2) == "NEG" else [])
            continue
        m = re.fullmatch(r"([A-Z]{2,})(\d+)|(\d+)([A-Z]{2,})", tok) if tok else None
        if m and not raw.lower().startswith("fs-"):
            word = m.group(1) or m.group(4)
            if library.resolve(word, names=names).kind in ("clip", "procedural"):   # not 20TH or MP3
                out += [x for x in m.groups() if x]
                continue
        if (tok and "-" in tok and raw == tok and tok not in names and not re.match(r"(IX|POSS|CL|DCL|FS)\b", tok)
                and library.resolve(raw, names=names).kind == "fingerspell"):
            parts = [x for x in tok.split("-") if x]
            if len(parts) > 1 and all(library.resolve(x, names=names).kind in ("clip", "procedural") for x in parts):
                out += parts
                continue
        out.append(raw)
    return " ".join(out)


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
        elif src.gloss == "YOU" and POINTING.get(_point_form(norm_token(raw)) or norm_token(raw)) == "IX-3":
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
            # the held middle of each clip, under its own key: a digit clip can also play as a whole sign (2 and 2000)
            for k in src.keys:
                clips.setdefault(k + HELD, library.clip(k, letter=True))
            entry["letters"] = [k + HELD for k in src.keys]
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
