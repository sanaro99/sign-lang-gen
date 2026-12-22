"""Motion handoff slg-motion/1, referents across sentences and directional verbs (Phase 4)."""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from build_motion_library import BONES
from voice.delivery import Delivery, WordDelivery, clean, FILLERS, FUNCTION_WORDS
from voice.discourse import Discourse
from voice.motion import VERSION, MotionLibrary, build_motion
from voice.plan import build_plan, combine


def make_library(tmp_path, glosses=("BRING", "BRING-TO-ME", "YOU", "BOOK", "MY", "PLEASE", "FS:T", "FS:I", "FS:M")):
    clips, index = {}, {}
    for i, g in enumerate(glosses):
        key = f"c{i:04d}"
        n = 40
        q = np.zeros((n, len(BONES), 4), np.float32)
        q[..., 3] = 1
        ang = np.linspace(0, 0.6, n)                          # a smooth arm motion
        ui = BONES.index("upperarm_r")
        q[:, ui, 0], q[:, ui, 3] = np.sin(ang / 2), np.cos(ang / 2)
        np.savez_compressed(tmp_path / f"{key}.npz", q=q, hands=np.zeros((n, 2, 3), np.float32), rel=np.ones((n, 2), np.float32))
        clips[key] = {"id": f"SG ASL {g} 2024-1-1", "display": g, "gloss": g, "aliases": [], "variant": "", "section": "x",
                      "frames": n, "fps": 30, "active": [5, 35], "handsUsed": ["right"], "audited": "no", "folder": ""}
        index.setdefault(g, []).append(key)
    (tmp_path / "index.json").write_text(json.dumps({"version": "slg-motion-library/1", "fps": 30, "bones": BONES,
        "clips": clips, "glosses": index, "source": {"licence": "CC0-1.0"}, "problems": []}), encoding="utf-8")
    return MotionLibrary(tmp_path)


def delivery(text, speaker="s0", conf=0.95, level="normal", arousal=0.0, valence=0.0, uid="u1", prominent=None):
    words, t = [], 1000
    for i, w in enumerate(text.split()):
        wd = WordDelivery(i, w, t, t + 300, 1, clean(w) in FILLERS, clean(w) in FUNCTION_WORDS)
        if prominent and i in prominent:
            wd.prominent, wd.prominence = "strong", 2.0
        words.append(wd)
        t += 360
    return Delivery(uid, 1000, t, speaker, conf, level, 0.0, 4.5, 1.0, arousal, valence, "level", 0.0, 0.9, False,
                    words, [], [], {})


SIGNIR_OK = {"status": "ok", "graph": {"mentions": [], "events": []}}


def handoff(lib, disc, text, gloss, speaker, uid, **kw):
    d = delivery(text, speaker=speaker, uid=uid, **kw)
    plan = build_plan(d, gloss, durations=lib.duration_ms, speaker_slot=0)
    res = disc.resolve(uid, [w.text for w in d.words], speaker, 0.95, SIGNIR_OK)
    return build_motion(plan, gloss, d, SIGNIR_OK, res, lib, text)


def test_handoff_is_versioned_and_carries_transcript_signir_and_gloss(tmp_path):
    lib = make_library(tmp_path)
    m = handoff(lib, Discourse(), "Please bring my book.", "PLEASE BRING POSS-1p BOOK", "s0", "u1")
    assert m["version"] == VERSION == "slg-motion/1"
    assert "pending Deaf ASL review" in m["label"]
    assert [w["text"] for w in m["transcript"]["words"]] == ["Please", "bring", "my", "book."]
    assert m["gloss"] == "PLEASE BRING POSS-1p BOOK" and m["signir"] is SIGNIR_OK
    assert [s["kind"] for s in m["signs"]] == ["clip", "clip", "clip", "clip"]
    q = np.frombuffer(base64.b64decode(m["clips"][m["signs"][0]["clip"]]["q16"]), dtype="<i2")
    assert q.size == 30 * len(BONES) * 4                    # the active span only
    for s in m["signs"]:
        assert {"startMs", "durationMs", "holdMs", "size", "tension", "space", "aimYawDeg"} <= set(s)


def test_loud_emphatic_delivery_changes_size_tension_tempo_and_holds(tmp_path):
    lib = make_library(tmp_path)
    calm = handoff(lib, Discourse(), "Please bring my book.", "PLEASE BRING POSS-1p BOOK", "s0", "u1")
    loud = handoff(lib, Discourse(), "Please bring my book.", "PLEASE BRING POSS-1p BOOK", "s0", "u1",
                   level="shout", arousal=0.8, prominent={3: "strong"})
    a, b = calm["signs"][3], loud["signs"][3]
    assert b["size"] > a["size"] and b["tension"] > a["tension"] and b["holdMs"] > a["holdMs"]
    # Shouted signs are bigger (so faster over a longer path) but not shorter (Emmorey et al. 2009).
    assert loud["signs"][0]["durationMs"] >= calm["signs"][0]["durationMs"]
    assert loud["signs"][0]["space"][0] > calm["signs"][0]["space"][0]           # signing space forward
    assert loud["signs"][0]["space"][1] < calm["signs"][0]["space"][1]           # and up


def test_missing_and_fingerspelled_glosses_are_explicit(tmp_path):
    lib = make_library(tmp_path)
    m = handoff(lib, Discourse(), "Tim waits.", "fs-TIM WAIT", "s0", "u1")
    kinds = {s["raw"]: s["kind"] for s in m["signs"]}
    assert kinds == {"fs-TIM": "fingerspell", "WAIT": "missing"}
    assert m["signs"][0]["letters"] and m["coverage"] == {"clip": 0, "fingerspell": 1, "procedural": 0, "missing": 1}
    assert any(u["gloss"] == "WAIT" and u["kind"] == "missing" for u in m["unsupported"])


def test_two_person_referents_persist_and_directional_verb_reverses(tmp_path):
    """Sian: "Hello." Tim: "Can you bring me the book?" Sian: "Yes. I will bring you the book."

    The same two referents carry across sentences. Sian brings the book to Tim both times, but
    the signer takes the current speaker's place (role shift), so BRING moves toward the signer
    when Tim asks and away from the signer when Sian answers.
    """
    lib = make_library(tmp_path)
    disc = Discourse()
    hello = handoff(lib, disc, "Hello.", "HELLO", "sian", "u1")
    ask = handoff(lib, disc, "Can you bring me the book?", "IX-2p BRING IX-1p BOOK?", "tim", "u2")
    answer = handoff(lib, disc, "Yes. I will bring you the book.", "YES IX-1p BRING IX-2p BOOK", "sian", "u3")
    assert hello["ambiguous"] == [] and ask["ambiguous"] == [] and answer["ambiguous"] == []
    ids_ask = {r["id"] for r in ask["referents"]}
    ids_answer = {r["id"] for r in answer["referents"]}
    assert ids_ask == ids_answer and len(ids_ask) == 2           # same referent IDs across sentences
    sian, tim = hello["speaker"]["referent"], ask["speaker"]["referent"]
    v1 = next(s for s in ask["signs"] if s["gloss"] == "BRING")
    v2 = next(s for s in answer["signs"] if s["gloss"] == "BRING")
    assert (v1["direction"]["agent"], v1["direction"]["recipient"]) == (sian, tim)
    assert (v2["direction"]["agent"], v2["direction"]["recipient"]) == (sian, tim)
    assert v1["direction"]["form"] == "toward" and v2["direction"]["form"] == "away"   # reversed
    assert v1["clip"] != v2["clip"]                                    # the recorded "bring to me" form
    loci = {r["id"]: r["locus"]["yawDeg"] for r in ask["referents"]}
    assert v1["aimYawDeg"] == loci[sian] and v2["aimYawDeg"] == loci[tim]
    assert loci[sian] != loci[tim]
    you = next(s for s in ask["signs"] if s["raw"] == "IX-2p")
    assert you["aimYawDeg"] == loci[sian]                            # the point goes to the addressee


def test_ambiguous_references_are_reported_not_guessed(tmp_path):
    lib = make_library(tmp_path)
    m = handoff(lib, Discourse(), "I will bring you the book.", "IX-1p BRING IX-2p BOOK", "s0", "u1")
    assert any(a["word"] == "you" for a in m["ambiguous"])
    v = next(s for s in m["signs"] if s["gloss"] == "BRING")
    assert v["direction"] is None and v["aimYawDeg"] == 0.0


def test_face_track_keeps_grammar_brows_under_negative_affect(tmp_path):
    lib = make_library(tmp_path)
    m = handoff(lib, Discourse(), "Will you bring my book?", "IX-2p BRING POSS-1p BOOK?", "s0", "u1",
                arousal=0.9, valence=-0.9)
    face = m["face"]
    brow = face["channels"].index("brow")
    mid = (m["grammar"][0]["startMs"] + m["grammar"][0]["endMs"]) / 2
    i = int((mid - face["startMs"]) / face["stepMs"])
    assert m["grammar"][0]["type"] == "yn_question" and face["frames"][i][brow] > 0.5
    assert combine(0.7, -0.6) > 0


def test_clips_carry_their_source_rest_pose_when_the_library_has_it(tmp_path):
    lib = make_library(tmp_path)
    assert "rest" not in lib.clip("c0000")                 # older library: the avatar uses its own rest
    d = dict(np.load(tmp_path / "c0001.npz"))
    d["rest"] = np.tile(np.array([0.0, 1.0, 0.0], np.float32), (len(BONES), 1))
    np.savez_compressed(tmp_path / "c0001.npz", **d)
    rest = MotionLibrary(tmp_path).clip("c0001")["rest"]
    assert len(rest) == len(BONES) * 3 and rest[:3] == [0.0, 1.0, 0.0]


def test_an_empty_recording_is_not_a_sign(tmp_path):
    make_library(tmp_path)
    index = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    index["clips"]["c0008"].update(frames=0, active=[0, 0])                    # FS:M
    index["glosses"]["TIM"] = ["c0008", "c0003"]
    index["glosses"]["MIT"] = ["c0008"]
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    lib = MotionLibrary(tmp_path)
    assert lib.resolve("TIM").keys == ["c0003"]              # the next recording of the same sign
    assert lib.resolve("MIT").kind == "missing"              # no recording, and no letter M to spell it with


def test_motion_library_info_and_durations_come_from_the_clips(tmp_path):
    lib = make_library(tmp_path)
    assert lib.info()["clips"] == 9
    assert lib.duration_ms("BOOK") == 600                     # 30 active frames at 30 fps, citation tempo 0.6
    assert lib.duration_ms("fs-TIM") > 3 * 250
    assert MotionLibrary(tmp_path / "missing").available is False


# ---- added in sign-lang-gen-avatar ----


def test_a_word_with_no_sign_is_fingerspelled_and_reported_as_such(tmp_path):
    lib = make_library(tmp_path)
    s = lib.resolve("TIM")                                   # no recorded sign, letters T, I, M exist
    assert s.kind == "fingerspell" and len(s.keys) == 3 and "fingerspelled" in s.approximation
    assert lib.resolve("FROM").kind == "missing"             # no F, R, O in this small library: cannot spell


def test_marked_points_are_pointed_not_spelled(tmp_path):
    lib = make_library(tmp_path)
    for raw in ("IX-2p-pl", "IX-3p-PL", "IX-loc-a"):
        s = lib.resolve(raw)
        assert s.kind == "clip" and s.gloss == "YOU", raw
    assert lib.resolve("POSS-1p-pl").gloss == "MY"
    assert lib.resolve("POSS-2p").kind == "missing"          # never spelled as letters P-O-S-S-P


def test_marked_third_person_points_aim_to_the_side_not_at_the_viewer(tmp_path):
    lib = make_library(tmp_path)
    m = handoff(lib, Discourse(), "They like it there.", "IX-3p-PL LIKE IX-loc-a", "s0", "u1")
    aims = {s["raw"]: s["aimYawDeg"] for s in m["signs"]}
    assert aims["IX-3p-PL"] != 0 and aims["IX-loc-a"] != 0


def test_clips_say_whether_they_come_from_motion_capture_or_video(tmp_path):
    # the avatar cleans video-derived joints (estimated fingers) more strongly, so each clip names its kind
    lib = make_library(tmp_path)
    assert lib.clip("c0000")["sourceKind"] == "mocap"          # older libraries (Studio Galt) carry no kind
    lib.index["clips"]["c0001"]["sourceKind"] = "video"
    assert lib.clip("c0001")["sourceKind"] == "video"


# ---- missing common signs (word forms and same-sign words) ----


def test_english_word_forms_play_the_base_sign_marked_not_spelled(tmp_path):
    lib = make_library(tmp_path, ("QUICK", "BOOK", "WALK", "RUN", "STORY", "MAKE", "EASY", "STOP", "FS:T", "FS:I", "FS:M"))
    for raw, base in (("QUICKLY", "QUICK"), ("BOOKS", "BOOK"), ("WALKING", "WALK"), ("RUNNING", "RUN"),
                      ("STORIES", "STORY"), ("MAKING", "MAKE"), ("EASILY", "EASY"), ("STOPPED", "STOP")):
        s = lib.resolve(raw)
        assert s.kind == "clip" and s.gloss == base and base in s.approximation, raw
    assert lib.resolve("BOOK").approximation == ""                # a word with its own clip is not marked


def test_same_sign_words_play_that_sign(tmp_path):
    lib = make_library(tmp_path, ("PRETTY", "MAYBE", "NOT", "LOOK-AT", "DID"))
    assert lib.resolve("DO").gloss == "DID" and lib.resolve("DOING").gloss == "DID"
    assert lib.resolve("BEAUTIFUL").gloss == "PRETTY"
    assert lib.resolve("PROBABLY").gloss == "MAYBE"
    assert lib.resolve("DON'T").gloss == "NOT"
    assert lib.resolve("LOOK").gloss == "LOOK-AT"
    assert "same sign" in lib.resolve("BEAUTIFUL").approximation


def test_irregular_forms_play_the_base_sign(tmp_path):
    lib = make_library(tmp_path, ("SEE", "TAKE", "WOMAN", "HIGH", "SAW-TOOL", "LEFT", "LOSE", "THINK", "BASED-ON"))
    for raw, base in (("SAW", "SEE"), ("TOOK", "TAKE"), ("WOMEN", "WOMAN"), ("HIGHER", "HIGH"), ("LOST", "LOSE"),
                      ("THOUGHT", "THINK"), ("BASED", "BASED-ON")):
        s = lib.resolve(raw)
        assert s.kind == "clip" and s.gloss == base and base in s.approximation, raw
    assert lib.resolve("LEFT").gloss == "LEFT"                  # the direction, not LEAVE


def test_irregular_forms_are_not_words_of_their_own():
    from voice.wordforms import IRREGULAR
    assert len(IRREGULAR) > 140 and all(k != v for k, v in IRREGULAR.items())
    assert not {"LEFT", "ROSE", "GROUND", "LAY", "BIT", "WOUND", "FELT-TIP"} & set(IRREGULAR)


def test_contractions_with_to_be_are_signed_as_the_pronoun(tmp_path):
    lib = make_library(tmp_path, ("YOU", "THAT", "WE"))
    assert lib.resolve("I'M").gloss == "ME" and lib.resolve("YOU'RE").gloss == "YOU"
    assert lib.resolve("HE'S").approximation.startswith("third-person point")
    assert lib.resolve("THAT'S").gloss == "THAT" and lib.resolve("WE'RE").gloss == "WE"


def test_a_studio_take_of_the_same_sign_replaces_a_video_take_only(tmp_path):
    lib = make_library(tmp_path, ("BIKE", "BICYCLE", "MARCH", "DRAMA", "ACT"))
    clip = lib.index["clips"]
    assert lib.resolve("BIKE").gloss == "BIKE"                  # a clean take of its own
    clip["c0000"]["sourceKind"] = clip["c0002"]["sourceKind"] = "video"
    s = lib.resolve("BIKE")
    assert s.gloss == "BICYCLE" and s.keys == ["c0001"] and "same sign" in s.approximation
    assert lib.resolve("MARCH").gloss == "MARCH"                # PARADE is not in this library
    clip["c0000"]["sourceKind"] = "described"                   # corrected with a description: keep it
    assert lib.resolve("BIKE").gloss == "BIKE"
    clip["c0001"]["sourceKind"] = clip["c0000"]["sourceKind"] = "video"
    assert lib.resolve("BIKE").gloss == "BIKE"


def test_words_that_only_look_inflected_are_not_cut_down(tmp_path):
    lib = make_library(tmp_path, ("NEW", "EVEN", "NEE", "TIRE", "THIS", "FS:N", "FS:E", "FS:W", "FS:S", "FS:V", "FS:I",
                                  "FS:G", "FS:D", "FS:R", "FS:T"))
    assert lib.resolve("NEWS").kind == "fingerspell"            # not NEW
    assert lib.resolve("EVENING").kind == "fingerspell"         # not EVEN
    assert lib.resolve("NEED").kind == "fingerspell"            # not NEE
    assert lib.resolve("TIRED").kind == "fingerspell"           # not TIRE
    assert lib.resolve("THIS").gloss == "THIS"


def test_a_recorded_sign_wins_over_a_related_one(tmp_path):
    lib = make_library(tmp_path, ("BEAUTIFUL", "PRETTY", "QUICKLY", "QUICK"))
    assert lib.resolve("BEAUTIFUL").gloss == "BEAUTIFUL" and lib.resolve("QUICKLY").gloss == "QUICKLY"


# ---- signed, not spelled (2026-12-21, from a real video: about 7 s of a 66 s clip was spelled needlessly) ----


def test_pronouns_with_no_sign_are_pointed_and_same_sign_words_play_that_sign(tmp_path):
    lib = make_library(tmp_path, ("YOU", "WE", "HIS", "FS:I", "FS:T", "FS:H", "FS:E", "FS:U", "FS:S"))
    for raw in ("IT", "HE", "HIM"):
        s = lib.resolve(raw)
        assert s.kind == "clip" and s.gloss == "YOU", raw    # a point, aimed to the side, not I-T
    assert lib.resolve("US").gloss == "WE" and lib.resolve("ITS").gloss == "HIS"
    m = handoff(lib, Discourse(), "It works.", "IT", "s0", "u1")
    assert m["signs"][0]["aimYawDeg"] != 0


def test_numbers_are_signed_digit_by_digit_not_spelled_or_lost(tmp_path):
    lib = make_library(tmp_path, ("NUM:0", "NUM:2", "NUM:6", "NUM:10", "FS:S", "FS:I", "FS:X", "FS:T", "FS:Y"))
    assert lib.resolve("10").kind == "clip"                  # a number with its own sign keeps it
    for raw, digits in (("SIXTY", "60"), ("60", "60"), ("2000", "2000")):
        s = lib.resolve(raw)
        want = [lib._lookup("NUM:" + d)[0] for d in digits]
        assert s.kind == "fingerspell" and s.keys == want and "digit by digit" in s.approximation, raw


def test_capitalised_words_that_are_not_names_are_signed(tmp_path):
    from voice.motion import names_in
    lib = make_library(tmp_path, ("EARTH", "PEPPER", "FS:E", "FS:A", "FS:R", "FS:T", "FS:H", "FS:P"))
    names = names_in("LOOK-AT EARTH PEPPER", "They look at Earth with Pepper .".split())
    assert "EARTH" not in names and "PEPPER" in names
    assert lib.resolve("EARTH", names=names).kind == "clip"
    assert lib.resolve("PEPPER", names=names).kind == "fingerspell"   # a name is still spelled


def test_glued_and_compound_tokens_are_split_when_their_parts_can_be_signed(tmp_path):
    from voice.motion import tidy_gloss
    lib = make_library(tmp_path, ("NOVEMBER", "FOR", "FUN", "LOOK-AT", "NUM:2", "NUM:0", "YOU",
                                  "FS:F", "FS:O", "FS:R", "FS:U", "FS:N", "FS:J", "FS:E", "FS:A", "FS:L", "FS:C"))
    assert tidy_gloss("SINCE NOVEMBER2000", lib) == "SINCE NOVEMBER 2000"
    assert tidy_gloss("FOR-FUN LOOK-AT", lib) == "FOR FUN LOOK-AT"      # a compound with its own sign stays whole
    assert tidy_gloss("JEAN-LUC IX-3p-pl fs-FOR-FUN", lib) == "JEAN-LUC IX-3p-pl fs-FOR-FUN"
    assert tidy_gloss("FOR-FUN", lib, frozenset({"FOR-FUN"})) == "FOR-FUN"   # a name is left alone


def test_a_digit_played_whole_and_spelled_in_one_sentence_keeps_both_forms(tmp_path):
    lib = make_library(tmp_path, ("NUM:0", "NUM:2", "YOU"))
    whole, held = lib.clip(lib._lookup("NUM:2")[0]), lib.clip(lib._lookup("NUM:2")[0], letter=True)
    assert whole["frames"] > held["frames"] and whole["key"] != held["key"]
    m = handoff(lib, Discourse(), "Two, then 2000.", "2 2000", "s0", "u1")
    two, year = m["signs"]
    assert two["kind"] == "clip" and m["clips"][two["clip"]]["frames"] == whole["frames"]
    assert year["kind"] == "fingerspell" and all(m["clips"][k]["frames"] == held["frames"] for k in year["letters"][:1])


def test_only_a_signable_word_is_split_from_its_number(tmp_path):
    from voice.motion import tidy_gloss
    lib = make_library(tmp_path, ("NOVEMBER", "NUM:2", "NUM:0"))
    assert tidy_gloss("20TH MP3 NOVEMBER2", lib) == "20TH MP3 NOVEMBER 2"


def test_translator_name_plural_and_negation_marks_are_not_spelled(tmp_path):
    from voice.motion import names_in, tidy_gloss
    letters = tuple("FS:" + c for c in "MARYSEATLNOFHVEWCIGUD")
    lib = make_library(tmp_path, ("CHICAGO", "STUDENT", "HAVE", "WANT", "NOT", "YOU") + letters)
    english = "Mary went to Chicago and Seattle , but the students of the school have none .".split()
    raw = "ns-fs-MARY GO ns-CHICAGO ns-SEATTLE STUDENT-PL OF SCHOOL HAVENEG WANT-NEG"
    names = names_in(raw, english)
    assert "CHICAGO" not in names and "SEATTLE" not in names    # the translator marked them as name signs
    tidy = tidy_gloss(raw, lib, names)
    assert tidy == "fs-MARY GO ns-CHICAGO fs-SEATTLE STUDENT SCHOOL HAVE NOT WANT NOT"
    names = names_in(tidy, english)
    assert lib.resolve("fs-MARY", names=names).keys == [lib._lookup("FS:" + c)[0] for c in "MARY"]   # no N-S-F-S
    assert lib.resolve("ns-CHICAGO", names=names).kind == "clip"
    assert lib.resolve("fs-SEATTLE", names=names).kind == "fingerspell"
    # a real word that merely ends like a mark, a name, and a word with its own sign are left alone
    assert tidy_gloss("OF-COURSE SCHOOL-PL fs-OF", lib, frozenset()) == "OF-COURSE SCHOOL-PL fs-OF"


def test_all_capitals_words_are_not_names(tmp_path):
    from voice.motion import names_in
    lib = make_library(tmp_path, ("TV", "SHOW", "FS:T", "FS:V", "FS:N", "FS:A", "FS:S"))
    names = names_in("TV SHOW NASA", "We saw a quiz TV show about NASA .".split())
    assert "TV" not in names and "NASA" not in names
    assert lib.resolve("TV", names=names).kind == "clip"            # has a sign: signed
    assert lib.resolve("NASA", names=names).kind == "fingerspell"   # no sign: still spelled


def test_the_country_is_spelled_and_the_word_us_is_signed(tmp_path):
    from voice.motion import names_in
    lib = make_library(tmp_path, ("WE", "FS:U", "FS:S"))
    for raw in ("U.S.", "U.S", "fs-U.S.", "ns-#US", "#US", "ns-US"):
        assert lib.resolve(raw).kind == "fingerspell", raw
    assert lib.resolve("US").gloss == "WE"
    names = names_in("US ECONOMY", "The U.S. economy grew .".split())        # a gloss that lost the dots
    assert lib.resolve("US", names=names).kind == "fingerspell"
    assert lib.resolve("US", names=names_in("HELP US", "Help us .".split())).gloss == "WE"


def test_a_form_of_a_word_uses_the_clean_take_too(tmp_path):
    lib = make_library(tmp_path, ("BUILD", "CONSTRUCT", "PUBLISH", "PRINT"))
    for g in ("BUILD", "PUBLISH"):
        lib.index["clips"][lib._lookup(g)[0]]["sourceKind"] = "video"
    assert lib.resolve("BUILT").gloss == "CONSTRUCT" and lib.resolve("PUBLISHED").gloss == "PRINT"
    lib.index["clips"][lib._lookup("BUILD")[0]]["sourceKind"] = "mocap"      # a clean take of its own is kept
    assert lib.resolve("BUILT").gloss == "BUILD"


def test_type_is_kind_of_typing_is_the_keyboard_and_the_month_is_spelled(tmp_path):
    from voice.motion import names_in
    lib = make_library(tmp_path, ("TYPE", "KIND", "KEYBOARD", "MARCH", "PARADE", "FS:M", "FS:A", "FS:R", "FS:C", "FS:H"))
    for g in ("TYPE", "MARCH"):
        lib.index["clips"][lib._lookup(g)[0]]["sourceKind"] = "video"
    assert [lib.resolve(g).gloss for g in ("TYPE", "TYPES", "TYPING", "TYPED")] == ["KIND", "KIND", "KEYBOARD", "KEYBOARD"]
    assert lib.resolve("MARCH").gloss == "PARADE"                            # to march
    assert lib.resolve("MARCH", names=names_in("MARCH", "It snowed in March .".split())).kind == "fingerspell"
