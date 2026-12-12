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
