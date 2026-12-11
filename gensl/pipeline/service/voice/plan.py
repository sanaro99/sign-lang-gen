"""Voice-to-signing algorithm (design section 7).

Turns a translated Utterance (Gloss) and its Delivery into a SigningPlan:
per-sign kinematics, a Grammar_Track from syntax, a slow Affect_Track,
boundaries, role shift, sound descriptions and a time-budget fit. Every
value records the cues that produced it. All numbers live in
PlanParameters; they are starting points for Deaf review, not findings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping

from .align import align, norm_token, norm_word
from .delivery import CLAUSE_PUNCT, Delivery, SoundEvent

WH_SIGNS = frozenset({"WHAT", "WHERE", "WHO", "WHY", "HOW", "WHEN", "WHICH", "HOW-MANY", "HOW-MUCH", "WHAT-FOR"})
NEG_SIGNS = frozenset({"NOT", "NONE", "NEVER", "NOTHING", "NO", "CAN'T", "CANNOT", "DON'T", "DOESN'T",
                       "WON'T", "NOT-YET", "NOBODY", "NO-ONE"})
COND_SIGNS = frozenset({"IF", "SUPPOSE"})
AUX_WORDS = frozenset({"do", "does", "did", "is", "are", "was", "were", "am", "can", "could", "will",
                       "would", "should", "shall", "have", "has", "had", "may", "might"})
WH_WORDS = frozenset({"what", "where", "who", "whom", "whose", "why", "how", "when", "which"})
# A subject right after an initial auxiliary marks English question word order ("did you", "is it").
SUBJECT_WORDS = frozenset({"i", "you", "he", "she", "it", "we", "they", "there", "that", "this", "the", "your",
                           "my", "his", "her", "our", "their", "anyone", "anybody", "someone", "somebody",
                           "everyone", "everybody"})
# An auxiliary or contracted auxiliary after an initial wh-word marks a wh-question ("where are", "what's").
WH_FOLLOWERS = AUX_WORDS | frozenset({"do", "does", "did"})
BIG_WORDS = frozenset({"huge", "enormous", "big", "large", "giant", "massive"})
SMALL_WORDS = frozenset({"tiny", "little", "small"})
MOUTH_SHAPES = {"CHA": {"jawOpen": 0.4, "mouthStretchLeft": 0.3, "mouthStretchRight": 0.3},
                "OO": {"mouthPucker": 0.6}}
THINKING_FACE = {"brow": -0.15, "eyeLookUpLeft": 0.3, "eyeLookUpRight": 0.3,
                 "mouthPressLeft": 0.2, "mouthPressRight": 0.2}


@dataclass(frozen=True)
class Kinematics:
    size: float
    tempo: float
    tension: float
    space: tuple[float, float, float]   # metres: forward, down, side


def _levels() -> dict[str, Kinematics]:
    # Signing space by voice level. `space` is where the hands work, as an offset from the recorded sign in metres:
    # (forward toward the viewer, down, side toward the dominant hand); a negative "down" is up.
    # Shouting (Emmorey, Gertsberg, Korpics and Wright 2009, Applied Psycholinguistics 30:187-203; 9 Deaf
    # signers, motion capture): the arm extends, so signs move forward (forward extent 79 -> 168 mm), up (median
    # height +101 mm), toward the dominant side (+82 mm) and grow (volume x3.5); speed rises 53% while duration
    # grows 11%, so a shouted sign is bigger and faster but not shorter (tempo 1, size carries the speed).
    # Whispering (Crasborn 2003, as summarised by Emmorey et al. 2009): a smaller space, moved down and to one
    # side, out of others' view, and pulled in toward the body. Middle rows are interpolated. The shouted rise is
    # kept to 70 mm (measured: 101) so raised hands do not cover the face, which carries the grammar.
    # Starting points for Deaf review, not findings about this avatar.
    return {
        "whisper": Kinematics(0.60, 0.95, 0.30, (-0.04, 0.08, 0.06)),
        "soft":    Kinematics(0.85, 0.97, 0.40, (-0.02, 0.03, 0.0)),
        "normal":  Kinematics(1.00, 1.00, 0.50, (0.0, 0.0, 0.0)),
        "raised":  Kinematics(1.15, 1.00, 0.65, (0.045, -0.035, 0.04)),
        "shout":   Kinematics(1.35, 0.95, 0.85, (0.09, -0.07, 0.08)),
    }


# Face by voice level: how tense and open the face is, not what it means. No brow channels, so these never
# touch the grammatical brows. Loud: eyes wider, lips parted and stretched with effort; whisper: lips held
# close, eyes narrowed, shoulders drawn in (`shoulderHunch`, 0-1, read by the avatar). `gain` scales the emotion
# layer (louder voices show feeling more strongly). Starting points for Deaf review.
REGISTER_FACE: dict[str, dict[str, float]] = {
    "whisper": {"gain": 0.7, "mouthPressLeft": 0.3, "mouthPressRight": 0.3, "mouthPucker": 0.12,
                "eyeSquintLeft": 0.1, "eyeSquintRight": 0.1, "shoulderHunch": 0.6},
    "soft":    {"gain": 0.85, "mouthPressLeft": 0.12, "mouthPressRight": 0.12, "shoulderHunch": 0.15},
    "normal":  {"gain": 1.0},
    "raised":  {"gain": 1.15, "eyeWideLeft": 0.15, "eyeWideRight": 0.15, "jawOpen": 0.05,
                "mouthStretchLeft": 0.08, "mouthStretchRight": 0.08},
    "shout":   {"gain": 1.3, "eyeWideLeft": 0.3, "eyeWideRight": 0.3, "jawOpen": 0.12,
                "mouthStretchLeft": 0.18, "mouthStretchRight": 0.18, "mouthUpperUpLeft": 0.12,
                "mouthUpperUpRight": 0.12, "noseSneerLeft": 0.08, "noseSneerRight": 0.08},
}


@dataclass(frozen=True)
class PlanParameters:
    levels: Mapping[str, Kinematics] = field(default_factory=_levels)
    rate_exponent: float = 0.6
    rate_bounds: tuple[float, float] = (0.8, 1.3)
    arousal_tension: float = 0.2
    arousal_size: float = 0.1
    size_bounds: tuple[float, float] = (0.5, 1.5)
    tempo_bounds: tuple[float, float] = (0.7, 1.4)
    prominent: tuple[float, float, int] = (1.15, 0.15, 120)   # size x, tension +, hold ms
    strong: tuple[float, float, int] = (1.25, 0.15, 200)
    # Stressed signs are raised in signing space (Wilbur and Schick 1987) and reach a little toward the viewer.
    prominent_space: tuple[float, float, float] = (0.01, -0.015, 0.0)
    strong_space: tuple[float, float, float] = (0.02, -0.03, 0.0)
    final_lengthening: float = 1.2
    medium_pause_share: float = 0.5
    medium_pause_cap_ms: int = 400
    long_pause_hold_ms: int = 500
    rest_after_ms: int = 1500
    hesitation_cap_ms: int = 600
    max_hold_ms: int = 800
    grammar_ramp_ms: int = 100
    affect_tau_ms: float = 400.0
    affect_step_ms: int = 50
    opposite_affect_share: float = 0.2
    grammar_floor: float = 0.8
    transition_ms: float = 120.0
    default_sign_ms: int = 500
    budget_extra_ms: int = 1000
    # Consecutive interpreting (decision D3) signs after the speaker, so a short, fast sentence may
    # take longer to sign than to say. Never budget less than this per sign. Measured: "Where are you
    # from?" (1.2 s) lost 2 of 3 signs at 0. Recorded signs (Phase 4) need about 0.6-1.2 s each:
    # at 700, "Please bring my book." (1.2 s of speech) lost BRING from MY BOOK BRING.
    min_budget_per_sign_ms: int = 900
    min_compression: float = 0.7
    # Start each sign no earlier than its English word was spoken. Useful when signing in sync with the
    # video; in consecutive interpreting (D3) it only adds waits, so the live service turns it off.
    anchor_to_words: bool = True
    # Drop low-priority signs when a sentence will not fit its budget (design 7.9 step 3). The live
    # service turns it off: signs keep a minimum duration and the sentence runs longer instead.
    drop_to_fit: bool = True
    role_angles_deg: tuple[float, ...] = (0.0, 12.0, -12.0)
    role_confidence: float = 0.8
    music_min_ms: int = 5000
    sound_min_ms: int = 1000
    brow: Mapping[str, float] = field(default_factory=lambda: {
        "wh_question": -0.6, "yn_question": 0.7, "conditional": 0.6, "topic": 0.5, "negation": -0.2})


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


@dataclass
class PlannedSign:
    gloss: str
    token_index: int
    word_indices: list[int]
    library_ms: int
    size: float
    tempo: float
    tension: float
    space: tuple[float, float, float]
    hold_ms: float = 0.0
    lengthening: float = 1.0
    mouth: str | None = None
    priority: float = 1.0
    protected: bool = False
    anchor_ms: float | None = None
    floor_ms: float = 0.0               # never shorter than this (recorded motion played no faster than a limit)
    hold_base_ms: float = 0.0           # holds before fitting
    start_ms: float = 0.0
    duration_ms: float = 0.0
    cues: list[str] = field(default_factory=list)

    @property
    def end_ms(self) -> float:
        return self.start_ms + self.duration_ms + self.hold_ms


@dataclass
class TrackSegment:
    type: str
    first: int          # token indices spanned (inclusive)
    last: int
    intensity: float
    cues: list[str]
    start_ms: float = 0.0
    end_ms: float = 0.0
    ramp_ms: float = 100.0


@dataclass(frozen=True)
class Boundary:
    t_ms: float
    type: str           # "blink", "nod" or "rest"
    cues: tuple[str, ...]


@dataclass(frozen=True)
class Omission:
    gloss: str
    token_index: int
    priority: float
    cues: tuple[str, ...]


@dataclass
class SigningPlan:
    utterance_id: str
    kind: str                               # "speech" or "sound"
    video_start_ms: int
    video_end_ms: int
    gloss: str
    kinematics: dict
    signs: list[PlannedSign]
    grammar: list[TrackSegment]
    affect: list[dict]                      # keyframes {tMs, weights}
    affect_state: dict[str, float]          # final filtered state, for the next plan
    boundaries: list[Boundary]
    role_shift: dict | None
    omitted: list[Omission]
    fit: dict
    budget_ms: float
    hesitation_spans: list[tuple[float, float]] = field(default_factory=list)
    voice_level: str = "normal"

    @property
    def end_ms(self) -> float:
        return max((s.end_ms for s in self.signs), default=0.0)

    def to_dict(self) -> dict:
        r = lambda v: round(float(v), 3)
        return {
            "utteranceId": self.utterance_id, "kind": self.kind,
            "videoStartMs": self.video_start_ms, "videoEndMs": self.video_end_ms, "gloss": self.gloss,
            "voiceLevel": self.voice_level, "kinematics": self.kinematics, "budgetMs": r(self.budget_ms), "endMs": r(self.end_ms),
            "signs": [{"gloss": s.gloss, "tokenIndex": s.token_index, "wordIndices": s.word_indices,
                       "startMs": r(s.start_ms), "durationMs": r(s.duration_ms), "holdMs": r(s.hold_ms),
                       "size": r(s.size), "tempo": r(s.tempo), "tension": r(s.tension),
                       "spaceOffset": [r(v) for v in s.space], "mouth": s.mouth,
                       "priority": r(s.priority), "cues": s.cues} for s in self.signs],
            "grammar": [{"type": g.type, "startMs": r(g.start_ms), "endMs": r(g.end_ms),
                         "rampMs": r(g.ramp_ms), "intensity": r(g.intensity), "cues": g.cues}
                        for g in self.grammar],
            "affect": [{"tMs": k["tMs"], "weights": {n: r(v) for n, v in k["weights"].items()}}
                       for k in self.affect],
            "boundaries": [{"tMs": r(b.t_ms), "type": b.type, "cues": list(b.cues)} for b in self.boundaries],
            "roleShift": self.role_shift,
            "omitted": [{"gloss": o.gloss, "tokenIndex": o.token_index, "priority": r(o.priority),
                         "cues": list(o.cues)} for o in self.omitted],
            "fit": self.fit,
        }


# A lookup returns the natural duration in ms, or (natural, minimum) when the sign must not be compressed below
# a limit (recorded motion), or None for the default.
DurationLookup = Callable[[str], "int | tuple[int, int] | None"]


def _lookup(durations: DurationLookup | Mapping[str, int] | None) -> DurationLookup:
    if durations is None:
        return lambda g: None
    if callable(durations):
        return durations
    return lambda g: durations.get(g)


def utterance_kinematics(d: Delivery, p: PlanParameters) -> tuple[Kinematics, list[str]]:
    base = p.levels[d.voice_level]
    rate_factor = clamp(max(d.rate_ratio, 1e-3) ** p.rate_exponent, *p.rate_bounds)
    size = clamp(base.size * (1 + p.arousal_size * d.arousal), *p.size_bounds)
    tempo = clamp(base.tempo * rate_factor, *p.tempo_bounds)
    tension = clamp(base.tension + p.arousal_tension * d.arousal, 0.0, 1.0)
    cues = [f"voice:{d.voice_level}(effort={d.effort:.2f})", f"rate:x{d.rate_ratio:.2f}",
            f"arousal:{d.arousal:.2f}"]
    return Kinematics(size, tempo, tension, base.space), cues


def affect_target(arousal: float, valence: float) -> dict[str, float]:
    """Design 7.5. 'brow' is signed: + raises, - lowers."""
    a, v = arousal, valence
    w: dict[str, float] = {}
    if v > 0.05:
        smile = 0.5 * v * (0.6 + 0.4 * max(a, 0.0))
        w.update(mouthSmileLeft=smile, mouthSmileRight=smile, cheekSquintLeft=0.3 * v, cheekSquintRight=0.3 * v)
    elif v < -0.05 and a > 0:
        w.update(brow=-0.4 * abs(v) * a, noseSneerLeft=0.2 * abs(v), noseSneerRight=0.2 * abs(v),
                 mouthPressLeft=0.2 * abs(v), mouthPressRight=0.2 * abs(v))
    elif v < -0.05:
        w.update(browInnerOnly=0.3 * abs(v), mouthFrownLeft=0.4 * abs(v), mouthFrownRight=0.4 * abs(v))
    if a > 0.5 and abs(v) <= 0.2:
        w.update(eyeWideLeft=0.3 * a, eyeWideRight=0.3 * a)
        w["brow"] = w.get("brow", 0.0) + 0.2 * a
    return w


def combine(g: float, a: float, p: PlanParameters = PlanParameters()) -> float:
    """Design 7.6: affect may strengthen a grammatical value but never reverse it."""
    if g == 0:
        c = a
    elif math.copysign(1, a) == math.copysign(1, g):
        c = g + a
    else:
        c = g + p.opposite_affect_share * a
    if g != 0:
        c = math.copysign(max(abs(c), p.grammar_floor * abs(g)), g)
    return clamp(c, -1.0, 1.0)


def build_plan(d: Delivery, gloss: str, durations: DurationLookup | Mapping[str, int] | None = None,
               params: PlanParameters | None = None, next_gap_ms: float | None = None,
               affect_start: Mapping[str, float] | None = None, speaker_slot: int | None = None,
               topic_spans: list[tuple[int, int]] = ()) -> SigningPlan:
    p = params or PlanParameters()
    dur = _lookup(durations)
    raw_tokens = gloss.split()
    tokens: list[str] = []
    q_after: set[int] = set()
    for raw in raw_tokens:
        t = norm_token(raw)
        if t:
            tokens.append(t)
            if "?" in raw:
                q_after.add(len(tokens) - 1)
        elif "?" in raw and tokens:
            q_after.add(len(tokens) - 1)

    content = [w for w in d.words if not w.filler]
    aligned = align(tokens, [w.text for w in content])
    word_idx = [[content[i].index for i in a] for a in aligned]
    by_index = {w.index: w for w in d.words}

    kin, kin_cues = utterance_kinematics(d, p)
    signs: list[PlannedSign] = []
    for ti, tok in enumerate(tokens):
        lib = dur(tok)
        cues = [f"gloss:{tok}", *kin_cues]
        floor = 0.0
        if isinstance(lib, tuple):          # (natural duration, minimum duration)
            lib, floor = lib
        if lib is None:
            lib = p.default_sign_ms
            cues.append("duration:default")
        s = PlannedSign(tok, ti, word_idx[ti], int(lib), kin.size, kin.tempo, kin.tension, kin.space,
                        floor_ms=float(floor), cues=cues)
        ws = [by_index[i] for i in s.word_indices]
        if ws and p.anchor_to_words:
            s.anchor_ms = min(w.start_ms for w in ws) - d.start_ms
        levels = [w for w in ws if w.prominent]
        if levels:
            top = max(levels, key=lambda w: w.prominence)
            mult, tens, hold = p.strong if top.prominent == "strong" else p.prominent
            s.size = clamp(s.size * mult, *p.size_bounds)
            s.tension = clamp(s.tension + tens, 0.0, 1.0)
            s.hold_ms += hold
            dv = p.strong_space if top.prominent == "strong" else p.prominent_space
            s.space = tuple(a + b for a, b in zip(s.space, dv))
            s.cues.append(f"{top.prominent}:{norm_word(top.text)}(P={top.prominence:.2f})")
            word = norm_word(top.text)
            if word in BIG_WORDS:
                s.mouth = "CHA"
                s.cues.append(f"mouth:CHA({word})")
            elif word in SMALL_WORDS:
                s.mouth = "OO"
                s.cues.append(f"mouth:OO({word})")
        s.protected = tok in NEG_SIGNS or tok in WH_SIGNS
        if tok.startswith(("IX", "POSS")):
            s.priority = 0.6
        if ti > 0 and tokens[ti - 1] == tok:
            s.priority = 0.3
        if levels:
            s.priority += 0.5
        signs.append(s)

    grammar = _grammar(tokens, signs, d, q_after, p, topic_spans)
    boundaries_rel = _pauses_and_hesitations(signs, d, p)
    if signs:
        signs[-1].lengthening = p.final_lengthening
        signs[-1].cues.append(f"boundary:final(x{p.final_lengthening})")
    for s in signs:
        s.hold_ms = min(s.hold_ms, p.max_hold_ms)

    budget = (d.end_ms - d.start_ms) + min(next_gap_ms if next_gap_ms is not None else p.budget_extra_ms,
                                           p.budget_extra_ms)
    budget = max(budget, len(signs) * p.min_budget_per_sign_ms)
    active, omitted, fit = _fit(signs, budget, p)

    # Grammar spans in time, over the signs that remain.
    pos = {s.token_index: s for s in active}
    kept_grammar = []
    for g in grammar:
        spanned = [pos[i] for i in range(g.first, g.last + 1) if i in pos]
        if not spanned:
            continue
        g.start_ms = spanned[0].start_ms - p.grammar_ramp_ms
        g.end_ms = spanned[-1].end_ms + p.grammar_ramp_ms
        g.ramp_ms = p.grammar_ramp_ms
        kept_grammar.append(g)

    boundaries: list[Boundary] = []
    for kind, ti, cues in boundaries_rel:
        if ti in pos:
            boundaries.append(Boundary(pos[ti].end_ms, kind, tuple(cues)))
    if active:
        last = active[-1]
        boundaries += [Boundary(last.end_ms, "blink", ("boundary:utterance_end",)),
                       Boundary(last.end_ms, "nod", ("boundary:utterance_end",))]
    boundaries.sort(key=lambda b: b.t_ms)

    hes_spans = []
    for h in d.hesitations:
        anchor = _sign_before_word(active, h.word_index if h.kind != "filler" else h.word_index - 1)
        if anchor is not None:
            hes_spans.append((anchor.start_ms + anchor.duration_ms, anchor.end_ms))

    gain = REGISTER_FACE.get(d.voice_level, {}).get("gain", 1.0)
    target = {n: v * gain for n, v in affect_target(d.arousal, d.valence).items()}
    end = (active[-1].end_ms if active else 0.0) + p.affect_tau_ms
    keyframes, state = _affect_keyframes(target, hes_spans, end, affect_start or {}, p)

    role = None
    if speaker_slot is not None and d.speaker_confidence >= p.role_confidence:
        angle = p.role_angles_deg[speaker_slot % len(p.role_angles_deg)]
        role = {"speaker": d.speaker, "bodyYawDeg": angle, "gazeYawDeg": angle,
                "cues": [f"speaker:{d.speaker}(confidence={d.speaker_confidence:.2f})"]}

    return SigningPlan(d.utterance_id, "speech", d.start_ms, d.end_ms, " ".join(tokens),
                       {"size": round(kin.size, 3), "tempo": round(kin.tempo, 3), "tension": round(kin.tension, 3),
                        "spaceOffset": list(kin.space), "cues": kin_cues},
                       active, kept_grammar, keyframes, state, boundaries, role, omitted, fit, budget, hes_spans,
                       d.voice_level)


VOCATIVE_MAX_WORDS = 2


def _clause_of_words(d: Delivery) -> dict[int, int]:
    """Clause number of each word, split at clause punctuation.

    A short tail after a comma that ends the question ("Where are you from, Charlie?") is a vocative,
    not a clause of its own: it joins the clause before it, so the question face covers the whole
    question and not only the name.
    """
    groups: list[list] = [[]]
    for w in d.words:
        groups[-1].append(w)
        if w.text.rstrip().endswith(CLAUSE_PUNCT):
            groups.append([])
    merged: list[list] = []
    for g in groups:
        content = [w for w in g if not w.filler]
        if (merged and content and len(content) <= VOCATIVE_MAX_WORDS and content[-1].text.rstrip().endswith("?")
                and merged[-1] and merged[-1][-1].text.rstrip().endswith(",")):
            merged[-1].extend(g)
        else:
            merged.append(g)
    return {w.index: c for c, g in enumerate(merged) for w in g}


def _clauses(tokens: list[str], signs: list[PlannedSign], d: Delivery) -> list[int]:
    clause_of_word = _clause_of_words(d)
    out, prev = [], 0
    for s in signs:
        prev = clause_of_word[min(s.word_indices)] if s.word_indices else prev
        out.append(prev)
    return out


def _grammar(tokens, signs, d, q_after, p, topic_spans) -> list[TrackSegment]:
    if not signs:
        return []
    clause = _clauses(tokens, signs, d)
    clause_of_word = _clause_of_words(d)
    words_by_clause: dict[int, list] = {}
    for w in d.words:
        if not w.filler:
            words_by_clause.setdefault(clause_of_word[w.index], []).append(w)
    segs: list[TrackSegment] = []
    last_clause = max(clause)
    for cid in sorted(set(clause)):
        idx = [i for i, ci in enumerate(clause) if ci == cid]
        cw = words_by_clause.get(cid, [])
        has_q = any(i in q_after for i in idx) or (bool(cw) and cw[-1].text.rstrip().endswith("?"))
        wh = [i for i in idx if tokens[i] in WH_SIGNS]
        first = norm_word(cw[0].text) if cw else ""
        second = norm_word(cw[1].text) if len(cw) > 1 else ""
        aux_initial = first in AUX_WORDS
        aux_subject = aux_initial and second in SUBJECT_WORDS
        # Captions from speech often lose the "?". English question word order still shows it: a wh-word then an
        # auxiliary ("where are you from", "what's that"), or an auxiliary then its subject ("did you eat").
        wh_initial = bool(wh) and (first in WH_WORDS and (second in WH_FOLLOWERS or "'" in cw[0].text))
        rising_here = d.contour == "rising" and cid == last_clause
        if wh and (has_q or wh_initial):
            cues = [f"gloss:{tokens[wh[0]]}", "punctuation:?" if has_q else f"syntax:wh-initial({first} {second})"]
            segs.append(TrackSegment("wh_question", idx[0], idx[-1], 1.0, cues))
        elif not wh and (has_q or aux_subject or (aux_initial and rising_here)):
            cues = ["punctuation:?"] if has_q else [f"syntax:aux-initial({first} {second})"]
            intensity = 1.0
            if rising_here:
                intensity = 1.1
                cues.append(f"contour:rising(+{d.contour_delta_st:.1f}st)")
            segs.append(TrackSegment("yn_question", idx[0], idx[-1], intensity, cues))
        neg = [i for i in idx if tokens[i] in NEG_SIGNS]
        if neg:
            segs.append(TrackSegment("negation", neg[0], idx[-1], 1.0, [f"gloss:{tokens[neg[0]]}"]))
    for ti, tok in enumerate(tokens):
        if tok in COND_SIGNS:
            end = _conditional_end(ti, signs, d)
            segs.append(TrackSegment("conditional", ti, end, 1.0, [f"gloss:{tok}"]))
    for a, b in topic_spans:
        segs.append(TrackSegment("topic", a, b, 1.0, ["gloss:topic-marker"]))
    return segs


def _conditional_end(ti: int, signs: list[PlannedSign], d: Delivery) -> int:
    trig = signs[ti].word_indices
    start_word = min(trig) if trig else -1
    comma = next((w.index for w in d.words if w.index > start_word and w.text.rstrip().endswith(",")), None)
    if comma is not None:
        before = [s.token_index for s in signs[ti:] if s.word_indices and max(s.word_indices) <= comma]
        if before:
            return max(before)
    return max(ti, (len(signs) - 1) // 2)


def _sign_before_word(signs: list[PlannedSign], word_index: int) -> PlannedSign | None:
    best = None
    for s in signs:
        if s.word_indices and max(s.word_indices) <= word_index:
            if best is None or max(s.word_indices) > max(best.word_indices):
                best = s
    return best


def _pauses_and_hesitations(signs: list[PlannedSign], d: Delivery, p: PlanParameters):
    """Holds and boundary markers (design 7.3, 7.8). Returns (kind, token_index, cues)."""
    out = []
    for pause in d.pauses:
        s = _sign_before_word(signs, pause.after_word)
        if s is None or pause.cls == "brief":
            continue
        if pause.cls == "medium":
            hold = min(p.medium_pause_share * pause.ms, p.medium_pause_cap_ms)
        else:
            hold = p.long_pause_hold_ms
        s.hold_ms += hold
        cue = f"pause:{pause.cls}({pause.ms}ms)"
        s.cues.append(cue)
        if pause.clause_boundary:
            out.append(("blink", s.token_index, [cue, "boundary:clause"]))
        if pause.cls == "long" and pause.ms > p.rest_after_ms:
            out.append(("rest", s.token_index, [cue]))
    for h in d.hesitations:
        target = h.word_index - 1 if h.kind == "filler" else h.word_index
        s = _sign_before_word(signs, target)
        if s is None:
            continue
        if h.kind == "pause":
            length = 0.0                  # the long-pause rule already added the hold
        elif h.kind == "lengthening":
            length = min(200, p.hesitation_cap_ms)
        else:
            length = min(h.end_ms - h.start_ms, p.hesitation_cap_ms)
        s.hold_ms += length
        s.cues.append(f"hesitation:{h.kind}")
    return out


def _schedule(signs: list[PlannedSign], scale: float, holds_share: float, p: PlanParameters) -> float:
    prev_end = 0.0
    for i, s in enumerate(signs):
        s.duration_ms = max(s.floor_ms, s.library_ms / s.tempo * s.lengthening * scale)
        hold = s.hold_base_ms * holds_share * scale
        anchor = (s.anchor_ms or 0.0) * scale if s.anchor_ms is not None else 0.0
        start = prev_end + (p.transition_ms / s.tempo * scale if i else 0.0)
        s.start_ms = max(start, anchor)
        s.hold_ms = hold
        prev_end = s.end_ms
    return prev_end


def _fit(signs: list[PlannedSign], budget: float, p: PlanParameters):
    """Design 7.9: halve holds, compress to 70%, then omit lowest-priority signs."""
    for s in signs:
        s.hold_base_ms = s.hold_ms
    active = list(signs)
    fit = {"scale": 1.0, "holdsHalved": False, "overBudget": False}
    holds = 1.0
    end = _schedule(active, 1.0, holds, p)
    if end > budget:
        holds = 0.5
        fit["holdsHalved"] = True
        end = _schedule(active, 1.0, holds, p)
    scale = 1.0
    if end > budget:
        scale = max(p.min_compression, budget / end)
        end = _schedule(active, scale, holds, p)
    fit["scale"] = round(scale, 3)
    omitted: list[Omission] = []
    if end > budget + 1e-6 and not p.drop_to_fit:
        fit["overBudget"] = True
        fit["overMs"] = round(end - budget)
    while end > budget + 1e-6 and p.drop_to_fit:
        droppable = [s for s in active if not s.protected]
        if not droppable:
            fit["overBudget"] = True
            break
        victim = min(droppable, key=lambda s: (s.priority, -s.token_index))
        active.remove(victim)
        omitted.append(Omission(victim.gloss, victim.token_index, victim.priority,
                                (f"budget:{budget:.0f}ms", f"planned:{end:.0f}ms", f"priority:{victim.priority:.1f}")))
        end = _schedule(active, scale, holds, p) if active else 0.0
    for s in active:
        if fit["holdsHalved"] or scale < 1.0:
            s.cues.append(f"fit:scale={scale:.2f},holds={'half' if holds < 1 else 'full'}")
    return active, omitted, fit


def _affect_keyframes(target, hes_spans, end_ms, start, p: PlanParameters):
    names = sorted(set(target) | set(THINKING_FACE) | set(start))
    state = {n: float(start.get(n, 0.0)) for n in names}
    alpha = 1.0 - math.exp(-p.affect_step_ms / p.affect_tau_ms)
    frames = []
    t = 0.0
    while t <= end_ms + 1e-9:
        thinking = any(a <= t < b for a, b in hes_spans)
        goal = dict(target)
        if thinking:
            for n, v in THINKING_FACE.items():
                goal[n] = goal.get(n, 0.0) + v
        for n in names:
            state[n] += (goal.get(n, 0.0) - state[n]) * alpha
        frames.append({"tMs": int(t), "weights": dict(state)})
        t += p.affect_step_ms
    return frames, dict(state)


def _ramp(g: TrackSegment, t: float) -> float:
    if t <= g.start_ms or t >= g.end_ms:
        return 0.0
    up = (t - g.start_ms) / g.ramp_ms if g.ramp_ms else 1.0
    down = (g.end_ms - t) / g.ramp_ms if g.ramp_ms else 1.0
    return clamp(min(up, down), 0.0, 1.0)


def grammar_brow(plan: SigningPlan, t: float, p: PlanParameters = PlanParameters()) -> float:
    """Signed grammatical brow value at plan time t: questions, then conditional/topic, then negation."""
    for group in (("wh_question", "yn_question"), ("conditional", "topic"), ("negation",)):
        vals = [clamp(p.brow[g.type] * g.intensity, -1.0, 1.0) * _ramp(g, t)
                for g in plan.grammar if g.type in group]
        vals = [v for v in vals if v != 0]
        if vals:
            return max(vals, key=abs)
    return 0.0


def affect_at(plan: SigningPlan, t: float) -> dict[str, float]:
    if not plan.affect:
        return {}
    i = min(int(max(t, 0) // PlanParameters().affect_step_ms), len(plan.affect) - 1)
    return plan.affect[i]["weights"]


def face_at(plan: SigningPlan, t: float, p: PlanParameters = PlanParameters()) -> dict[str, float]:
    """ARKit weights plus head angles at plan time t (design 7.4-7.7)."""
    aff = dict(affect_at(plan, t))
    g = grammar_brow(plan, t, p)
    brow = combine(g, aff.pop("brow", 0.0), p)
    inner_only = aff.pop("browInnerOnly", 0.0)
    out = {n: v for n, v in aff.items()}
    if brow >= 0:
        out.update(browInnerUp=max(brow, inner_only), browOuterUpLeft=brow, browOuterUpRight=brow)
    else:
        out.update(browDownLeft=-brow, browDownRight=-brow, browInnerUp=inner_only)
    out["brow"] = brow
    head_yaw = head_pitch = 0.0
    for seg in plan.grammar:
        k = _ramp(seg, t)
        if not k:
            continue
        if seg.type == "negation":
            head_yaw += 8.0 * k * math.sin(2 * math.pi * 2.5 * (t - seg.start_ms) / 1000.0)
        elif seg.type == "wh_question":
            head_pitch = max(head_pitch, 4.0 * k)
            # Cheek raise with the furrow: 79% of ASL wh-questions (Dachkovsky, Healy and Sandler 2013).
            out["cheekSquintLeft"] = max(out.get("cheekSquintLeft", 0.0), 0.3 * k)
            out["cheekSquintRight"] = max(out.get("cheekSquintRight", 0.0), 0.3 * k)
            out["eyeSquintLeft"] = max(out.get("eyeSquintLeft", 0.0), 0.2 * k)
            out["eyeSquintRight"] = max(out.get("eyeSquintRight", 0.0), 0.2 * k)
        elif seg.type == "yn_question":
            head_pitch = max(head_pitch, 5.0 * k)
            out["eyeWideLeft"] = max(out.get("eyeWideLeft", 0.0), 0.2 * k)
            out["eyeWideRight"] = max(out.get("eyeWideRight", 0.0), 0.2 * k)
    out["headYawDeg"], out["headPitchDeg"] = head_yaw, head_pitch
    # Voice level: face tension and shoulders, added under the grammar (no brow channels) and ramped in and out
    # with the signing so the face does not jump at the first frame.
    reg = REGISTER_FACE.get(plan.voice_level, {})
    if reg and plan.signs:
        t0, t1 = plan.signs[0].start_ms, plan.end_ms
        k = clamp(min((t - t0 + 200.0) / 200.0, (t1 + 300.0 - t) / 300.0), 0.0, 1.0)
        for n, v in reg.items():
            if n != "gain" and k:
                out[n] = clamp(out.get(n, 0.0) + v * k, 0.0, 1.0)
    for s in plan.signs:
        if s.mouth and s.start_ms <= t < s.start_ms + s.duration_ms:
            for n in [n for n in out if n.startswith(("mouth", "jaw"))]:
                out[n] = 0.0
            out.update(MOUTH_SHAPES[s.mouth])
    return out


def sound_plan(event: SoundEvent, durations: DurationLookup | Mapping[str, int] | None = None,
               params: PlanParameters | None = None) -> SigningPlan | None:
    """Design 7.8: describe meaningful non-speech sound (DCMP rules)."""
    p = params or PlanParameters()
    length = event.end_ms - event.start_ms
    if event.label == "music":
        if length < p.music_min_ms:
            return None
        glosses = ["MUSIC"] + ([norm_token(event.mood)] if event.mood else [])
    elif event.label in ("laughter", "applause"):
        if length < p.sound_min_ms:
            return None
        glosses = ["LAUGH"] if event.label == "laughter" else ["APPLAUSE"]
    else:
        return None
    dur = _lookup(durations)
    signs, t = [], 0.0
    for i, g in enumerate(glosses):
        ms = dur(g) or p.default_sign_ms
        s = PlannedSign(g, i, [], int(ms), 1.0, 1.0, 0.5, (0.0, 0.0, 0.0),
                        cues=[f"sound:{event.label}(confidence={event.confidence:.2f})", f"gloss:{g}"])
        s.start_ms, s.duration_ms = t, float(ms)
        t = s.end_ms + p.transition_ms
        signs.append(s)
    return SigningPlan(f"sound-{event.start_ms}", "sound", event.start_ms, event.end_ms, " ".join(glosses),
                       {"size": 1.0, "tempo": 1.0, "tension": 0.5, "spaceOffset": [0, 0, 0], "cues": ["sound"]},
                       signs, [], [], {}, [], None, [], {"scale": 1.0, "holdsHalved": False, "overBudget": False},
                       float(length))
