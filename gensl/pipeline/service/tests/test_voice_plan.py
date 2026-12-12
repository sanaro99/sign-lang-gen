"""Voice-to-signing algorithm: rules and invariants (tasks 1.5, 1.6, 1.8)."""
import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice.align import align
from voice.delivery import FILLERS, FUNCTION_WORDS, Delivery, Hesitation, Pause, SoundEvent, WordDelivery, clean
from voice.plan import (NEG_SIGNS, WH_SIGNS, PlanParameters, affect_at, build_plan, combine, face_at,
                        grammar_brow, sound_plan)


def delivery(text, level="normal", arousal=0.0, valence=0.0, contour="level", rate=1.0, word_ms=300,
             gap_ms=60, prominent=None, pauses=(), hesitations=(), speaker_confidence=0.0, start_ms=10_000):
    words, t = [], start_ms
    for i, w in enumerate(text.split()):
        wd = WordDelivery(i, w, t, t + word_ms, 1, clean(w) in FILLERS, clean(w) in FUNCTION_WORDS)
        if prominent and i in prominent:
            wd.prominent = prominent[i]
            wd.prominence = 2.0 if prominent[i] == "strong" else 1.2
        words.append(wd)
        t += word_ms + gap_ms
    return Delivery("u1", start_ms, t, "s1", speaker_confidence, level, 0.0, 4.5 * rate, rate, arousal, valence,
                    contour, 0.0, 0.9, False, words, list(pauses), list(hesitations), {})


def sign(plan, gloss):
    return next(s for s in plan.signs if s.gloss == gloss)


# Alignment --------------------------------------------------------------

def test_asllrp_notation_is_normalised_before_alignment():
    from voice.align import norm_token
    assert [norm_token(t) for t in ["(2h)GROW-UP", "1:GIVE:3", "i:GIVE:j", "fs-TONY", "#ALL", "IX-1p", "*NEVER*"]] \
        == ["GROW-UP", "GIVE", "GIVE", "TONY", "ALL", "IX-1P", "NEVER"]
    assert align(["POSS-2p", "NAME", "WHAT"], "What is your name?".split()) == [[2], [3], [0]]


def test_alignment_handles_reordering_pronouns_and_negation():
    words = "What is your name ?".split()
    assert align(["POSS-2", "NAME", "WHAT"], words) == [[2], [3], [0]]
    assert align(["IX-1", "NOT", "LIKE"], "I don't like it".split()) == [[0], [1], [2]]
    assert align(["HOW-MANY", "CHILDREN"], "how many children".split()) == [[0, 1], [2]]
    assert align(["2", "CAT"], "two cats".split()) == [[0], [1]]
    assert align(["BANANA"], "I want an apple".split()) == [[]]


# Kinematics (Requirement 6.1, 6.3) -------------------------------------

def test_shout_is_larger_forward_and_higher_whisper_smaller_lower_and_closer():
    shout = build_plan(delivery("Stop that now.", level="shout"), "STOP THAT NOW")
    normal = build_plan(delivery("Stop that now.", level="normal"), "STOP THAT NOW")
    whisper = build_plan(delivery("Stop that now.", level="whisper"), "STOP THAT NOW")
    s, n, w = sign(shout, "STOP"), sign(normal, "STOP"), sign(whisper, "STOP")
    assert s.size > n.size > w.size
    # Emmorey et al. 2009: shouted signs travel further at higher speed, and last slightly longer, not shorter.
    assert s.tempo <= n.tempo
    assert s.space[0] > 0 and s.space[1] < 0 and s.space[2] > 0       # forward, up, toward the dominant side
    assert w.space[0] < 0 and w.space[1] > 0 and w.space[2] > 0       # in toward the body, down, to the side
    assert any(c.startswith("voice:shout") for c in s.cues)


def test_speaking_rate_scales_tempo_within_bounds():
    fast = build_plan(delivery("go home now", rate=2.5), "GO HOME NOW")
    slow = build_plan(delivery("go home now", rate=0.3), "GO HOME NOW")
    p = PlanParameters()
    assert sign(fast, "GO").tempo == pytest.approx(p.rate_bounds[1])
    assert sign(slow, "GO").tempo == pytest.approx(p.rate_bounds[0])


# Emphasis (Requirement 6.2, 7.7) --------------------------------------

def short(_gloss):
    return 280    # sign durations comparable to the 300 ms test words


def test_prominent_sign_is_bigger_tenser_and_held():
    plan = build_plan(delivery("I never said that.", prominent={1: "strong"}), "IX-1 NEVER SAY THAT",
                      durations=short)
    never, say = sign(plan, "NEVER"), sign(plan, "SAY")
    assert never.size > say.size and never.tension > say.tension
    assert never.hold_ms == pytest.approx(PlanParameters().strong[2])
    assert not plan.fit["holdsHalved"]
    assert any(c.startswith("strong:never") for c in never.cues)


def test_prominent_size_word_gets_mouth_shape():
    plan = build_plan(delivery("It was huge", prominent={2: "prominent"}), "IX-3 HUGE")
    assert sign(plan, "HUGE").mouth == "CHA"
    face = face_at(plan, sign(plan, "HUGE").start_ms + 10)
    assert face["jawOpen"] == pytest.approx(0.4)


# Grammar (Requirement 6.5, 6.6) ----------------------------------------

def test_wh_question_lowers_brows_over_the_clause():
    plan = build_plan(delivery("What is your name?"), "POSS-2 NAME WHAT?")
    g = [x for x in plan.grammar if x.type == "wh_question"]
    assert len(g) == 1
    mid = sign(plan, "NAME")
    assert grammar_brow(plan, mid.start_ms + mid.duration_ms / 2) < 0


def test_yes_no_question_raises_brows():
    plan = build_plan(delivery("Do you like coffee?"), "IX-2 LIKE COFFEE?")
    assert [x.type for x in plan.grammar] == ["yn_question"]
    s = sign(plan, "LIKE")
    assert grammar_brow(plan, s.start_ms + 50) > 0


def test_rising_pitch_alone_never_makes_a_question():
    plan = build_plan(delivery("You like coffee.", contour="rising"), "IX-2 LIKE COFFEE")
    assert not plan.grammar


def test_aux_initial_with_rising_contour_is_a_yes_no_question():
    plan = build_plan(delivery("Do you like coffee", contour="rising"), "IX-2 LIKE COFFEE")
    g = plan.grammar[0]
    assert g.type == "yn_question" and g.intensity > 1.0
    assert any(c.startswith("contour:rising") for c in g.cues)


def test_wh_initial_statement_is_not_a_question():
    plan = build_plan(delivery("When I was young, I played."), "WHEN IX-1 YOUNG, IX-1 PLAY")
    assert not any(x.type.endswith("question") for x in plan.grammar)


def test_negation_spans_from_negative_sign_to_clause_end():
    plan = build_plan(delivery("I don't like it."), "IX-1 NOT LIKE IX-3")
    g = next(x for x in plan.grammar if x.type == "negation")
    assert (g.first, g.last) == (1, 3)
    mid = sign(plan, "LIKE")
    assert abs(face_at(plan, mid.start_ms + 100)["headYawDeg"]) > 0


def test_conditional_marks_the_if_clause():
    plan = build_plan(delivery("If it rains, we stay home."), "IF RAIN, WE STAY HOME")
    g = next(x for x in plan.grammar if x.type == "conditional")
    assert (g.first, g.last) == (0, 1)


def test_grammar_edges_within_150ms_of_spanned_signs():
    plan = build_plan(delivery("Do you not want any?"), "IX-2 NOT WANT ANY?")
    pos = {s.token_index: s for s in plan.signs}
    for g in plan.grammar:
        assert abs(g.start_ms - pos[g.first].start_ms) <= 150
        assert abs(g.end_ms - pos[g.last].end_ms) <= 150


# Affect (Requirement 6.7, 6.8) -----------------------------------------

def test_affect_never_reverses_grammar():
    rng = random.Random(1)
    p = PlanParameters()
    for _ in range(20_000):
        g = rng.choice([0.0, rng.uniform(-1, 1)])
        a = rng.uniform(-1, 1)
        c = combine(g, a, p)
        assert -1 <= c <= 1
        if g:
            assert math.copysign(1, c) == math.copysign(1, g)
            assert abs(c) >= min(1.0, p.grammar_floor * abs(g)) - 1e-12


def test_angry_yes_no_question_keeps_raised_brows():
    plan = build_plan(delivery("Are you serious?", arousal=0.9, valence=-0.8), "IX-2 SERIOUS?")
    s = sign(plan, "SERIOUS")
    t = s.start_ms + s.duration_ms / 2
    g = grammar_brow(plan, t)
    assert g > 0
    assert face_at(plan, t)["brow"] >= 0.8 * g


def test_affect_changes_gradually():
    plan = build_plan(delivery("This is wonderful news", arousal=0.9, valence=0.95), "THIS WONDERFUL NEWS")
    frames = plan.affect
    step = PlanParameters().affect_step_ms
    k = 300 // step
    final = frames[-1]["weights"]
    for name, v in final.items():
        if abs(v) < 0.05:
            continue
        for i in range(len(frames) - k):
            delta = abs(frames[i + k]["weights"][name] - frames[i]["weights"][name])
            assert delta < 0.9 * abs(v), name


def test_affect_continues_from_previous_plan():
    first = build_plan(delivery("Great job", valence=0.9, arousal=0.6), "GOOD WORK")
    second = build_plan(delivery("ok", valence=0.0), "OK", affect_start=first.affect_state)
    assert affect_at(second, 0)["mouthSmileLeft"] > 0.1


# Boundaries, hesitation, role shift, sounds ---------------------------

def test_medium_pause_at_clause_boundary_adds_hold_and_blink():
    d = delivery("Well, I agree.", pauses=[Pause(0, 500, "medium", True)])
    plan = build_plan(d, "WELL IX-1 AGREE", durations=short)
    assert sign(plan, "WELL").hold_ms == pytest.approx(250)
    assert any(b.type == "blink" and "boundary:clause" in b.cues for b in plan.boundaries)
    assert plan.boundaries[-1].type in ("blink", "nod")


def test_final_sign_is_lengthened():
    plan = build_plan(delivery("see you"), "SEE IX-2", durations={"SEE": 400, "IX-2": 400})
    assert sign(plan, "IX-2").duration_ms == pytest.approx(400 * PlanParameters().final_lengthening)


def test_fillers_are_not_signed_and_add_a_thinking_hold():
    d = delivery("I um think so", hesitations=[Hesitation("filler", 1, 10_360, 10_660)])
    plan = build_plan(d, "IX-1 THINK SO")
    assert "UM" not in plan.gloss
    assert sign(plan, "IX-1").hold_ms > 0
    assert plan.hesitation_spans
    a, b = plan.hesitation_spans[0]
    assert affect_at(plan, b)["eyeLookUpLeft"] > 0.05


def test_role_shift_only_when_speaker_is_confident():
    sure = build_plan(delivery("hello", speaker_confidence=0.9), "HELLO", speaker_slot=1)
    unsure = build_plan(delivery("hello", speaker_confidence=0.5), "HELLO", speaker_slot=1)
    assert sure.role_shift["bodyYawDeg"] == pytest.approx(12.0)
    assert unsure.role_shift is None


def test_sound_descriptions_follow_dcmp_minimums():
    assert sound_plan(SoundEvent("music", 0, 3000, 0.9)) is None
    music = sound_plan(SoundEvent("music", 0, 6000, 0.9, mood="calm"))
    assert music.gloss == "MUSIC CALM" and music.kind == "sound"
    assert sound_plan(SoundEvent("laughter", 0, 1500, 0.8)).gloss == "LAUGH"


# Fitting the time budget (Requirement 6.12) ----------------------------

def test_overlong_plan_is_compressed_then_trimmed_never_over_budget():
    rng = random.Random(7)
    vocab = ["HOUSE", "CAR", "IX-3", "NOT", "WHAT", "GO", "GO", "STORE", "BIG", "NEVER", "POSS-1", "FRIEND"]
    for trial in range(300):
        n = rng.randint(1, 12)
        toks = [rng.choice(vocab) for _ in range(n)]
        words = " ".join(t.lower().replace("ix-3", "it").replace("poss-1", "my") for t in toks)
        d = delivery(words, word_ms=rng.randint(80, 400), gap_ms=rng.randint(0, 120),
                     prominent={i: "prominent" for i in range(n) if rng.random() < 0.2})
        durs = {t: rng.randint(300, 1200) for t in vocab}
        plan = build_plan(d, " ".join(toks), durations=durs, next_gap_ms=rng.choice([0, 200, 5000]))
        kept = {s.token_index for s in plan.signs}
        for i, t in enumerate(toks):
            if t in NEG_SIGNS or t in WH_SIGNS:
                assert i in kept, (trial, toks)
        if plan.fit["overBudget"]:
            assert all(s.protected for s in plan.signs)
        else:
            assert plan.end_ms <= plan.budget_ms + 1e-6, (trial, plan.end_ms, plan.budget_ms)
        assert plan.fit["scale"] >= PlanParameters().min_compression
        for a, b in zip(plan.signs, plan.signs[1:]):
            assert b.start_ms >= a.end_ms - 1e-6


def test_short_fast_question_keeps_all_its_signs():
    d = delivery("Where are you from?", word_ms=240, gap_ms=20, rate=1.2)
    plan = build_plan(d, "WHERE IX-2p FROM?", next_gap_ms=0)
    assert [s.gloss for s in plan.signs] == ["WHERE", "IX-2P", "FROM"]
    assert not plan.omitted


def test_omissions_are_recorded_with_cues():
    d = delivery("my friend went to the big store", word_ms=100, gap_ms=0)
    plan = build_plan(d, "POSS-1 FRIEND GO STORE BIG", durations={g: 1500 for g in
                      ["POSS-1", "FRIEND", "GO", "STORE", "BIG"]}, next_gap_ms=0)
    assert plan.omitted
    assert plan.omitted[0].gloss == "POSS-1"
    assert all(o.cues for o in plan.omitted)


def test_every_value_has_cues_and_serialises():
    d = delivery("Do you not like big dogs?", level="raised", arousal=0.5, valence=-0.3,
                 prominent={4: "strong"}, pauses=[Pause(1, 300, "medium", False)])
    plan = build_plan(d, "IX-2 NOT LIKE BIG DOG?")
    out = plan.to_dict()
    assert all(s["cues"] for s in out["signs"])
    assert all(g["cues"] for g in out["grammar"])
    assert all(b["cues"] for b in out["boundaries"])
    assert out["kinematics"]["cues"]


# Voice level on the face and shoulders --------------------------------

def test_voice_level_face_never_touches_the_brows():
    from voice.plan import REGISTER_FACE
    for level, face in REGISTER_FACE.items():
        assert not any(n.startswith("brow") for n in face), level


def test_shouted_face_is_open_and_wide_whispered_face_is_closed_and_hunched():
    shout = build_plan(delivery("Stop that now.", level="shout"), "STOP THAT NOW")
    whisper = build_plan(delivery("Stop that now.", level="whisper"), "STOP THAT NOW")
    normal = build_plan(delivery("Stop that now.", level="normal"), "STOP THAT NOW")
    mid = lambda plan: face_at(plan, sign(plan, "THAT").start_ms + 50)
    fs, fw, fn = mid(shout), mid(whisper), mid(normal)
    assert fs["eyeWideLeft"] > fn.get("eyeWideLeft", 0) and fs["jawOpen"] > 0
    assert fw["mouthPressLeft"] > 0 and fw["shoulderHunch"] > 0.3
    assert fn.get("shoulderHunch", 0) == 0 and fn.get("jawOpen", 0) == 0
    assert shout.to_dict()["voiceLevel"] == "shout"


def test_voice_level_face_keeps_question_brows():
    q = "Do you like coffee?"
    shout = build_plan(delivery(q, level="shout"), "IX-2 LIKE COFFEE")
    whisper = build_plan(delivery(q, level="whisper"), "IX-2 LIKE COFFEE")
    for plan in (shout, whisper):
        t = sign(plan, "LIKE").start_ms + 50
        assert face_at(plan, t)["brow"] >= 0.6


def test_louder_voice_shows_emotion_more_strongly():
    loud = build_plan(delivery("I won the prize!", level="shout", arousal=0.6, valence=0.8), "IX-1 WIN PRIZE")
    soft = build_plan(delivery("I won the prize!", level="whisper", arousal=0.6, valence=0.8), "IX-1 WIN PRIZE")
    assert loud.affect_state["mouthSmileLeft"] > soft.affect_state["mouthSmileLeft"]


def test_stressed_sign_is_raised_and_reaches_forward():
    plan = build_plan(delivery("I never said that.", prominent={1: "strong"}), "IX-1 NEVER SAY THAT")
    assert sign(plan, "NEVER").space[1] < sign(plan, "SAY").space[1]
    assert sign(plan, "NEVER").space[0] > sign(plan, "SAY").space[0]


# Questions without a question mark (speech captions often lose it) -----

def test_wh_word_then_auxiliary_is_a_wh_question_without_question_mark():
    plan = build_plan(delivery("where are you from"), "IX-2 FROM WHERE")
    g = [g for g in plan.grammar if g.type == "wh_question"]
    assert g and any(c.startswith("syntax:wh-initial") for c in g[0].cues)


def test_auxiliary_then_subject_is_a_yes_no_question_even_with_flat_pitch():
    plan = build_plan(delivery("did you eat already", contour="level"), "IX-2 EAT FINISH")
    assert [g.type for g in plan.grammar] == ["yn_question"]


def test_statements_and_relative_wh_clauses_get_no_question_face():
    for text, gloss in [("I know where you live.", "IX-1 KNOW WHERE IX-2 LIVE"),
                        ("what I mean is simple", "IX-1 MEAN WHAT SIMPLE"),
                        ("Have a nice day", "NICE DAY")]:
        plan = build_plan(delivery(text), gloss)
        assert not [g for g in plan.grammar if g.type.endswith("question")], text


def test_wh_question_raises_the_cheeks_with_the_furrow():
    plan = build_plan(delivery("Where are you from?"), "IX-2 FROM WHERE")
    f = face_at(plan, sign(plan, "FROM").start_ms + 50)
    assert f["brow"] < 0 and f["cheekSquintLeft"] > 0.1
