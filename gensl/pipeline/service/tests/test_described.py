"""Signs built from written descriptions (signsources/described.py), on made-up clips: the library is not in git."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signsources.bruce import BONES, IX, Bruce, arc, qmul, qrot, unit
from signsources.described import (
    Builder,
    Described,
    DescriptionError,
    about,
    direction,
    fingers_of,
    handshape,
    read_file,
    read_sign,
    step,
)
from signsources.library import build
from tools.check_sign_descriptions import against_asl_lex

B = Bruce()
SHAPES = {"fist": {"clip": "fist", "hand": "right"}, "open": {"clip": "open", "hand": "right"}}


def still(n=30):
    return np.tile([0, 0, 0, 1.0], (n, len(BONES), 1))


def fist(n=30, deg=80.0, side="r"):
    """The four fingers bent toward the palm, the hand itself turned by something arbitrary."""
    E = still(n)
    E[:, IX["hand_" + side]] = about(unit([1, 2, 3]), 50)
    _, _, thumb = B.hand_axes(side)
    for i, f in enumerate(fingers_of(side)):
        for k, b in enumerate(f):
            bend = about(thumb * (1 if side == "r" else -1), 0 if i == 0 else deg * (k + 1) / 2)
            E[:, b] = qmul(E[:, IX["hand_" + side]], np.broadcast_to(bend, (n, 4)))
    return E


CLIPS = {"fist": fist(), "open": still()}


def maker():
    return Builder(SHAPES, lambda c: (CLIPS[c], B.dirs), B)


def hand(**kw):
    return {"handshape": "fist", "fingers point": "in", "palm faces": "down", **{k.replace("_", " "): v for k, v in kw.items()}}


def made(**d):
    return maker().build(read_sign("X", d, SHAPES, B.places))


def test_words():
    assert np.allclose(direction("up"), [0, 1, 0])
    a = direction("in and a little up")
    assert a[0] < -0.9 and 0.3 < a[1] < 0.45
    assert np.allclose(step("5 cm in"), [-.05, 0, 0]) and np.allclose(step("down 12 cm"), [0, -.12, 0])


@pytest.mark.parametrize("d, says", [
    ({"strong": hand(place="chest"), "takes": 1, "colour": "red"}, "colour"),
    ({"strong": hand(place="knee"), "takes": 1}, "knee"),
    ({"strong": hand(place="chest", palm_faces="sideways"), "takes": 1}, "sideways"),
    ({"strong": hand(place="chest", palm_faces="in"), "takes": 1}, "cannot face"),
    ({"strong": hand(place="chest", handshape="claw"), "takes": 1}, "claw"),
    ({"strong": hand(touches="index tip on palm"), "takes": 1}, "other hand"),
    ({"strong": hand(place="chest")}, "seconds"),
    ({"strong": hand(), "takes": 1}, "place"),
    ({"strong": hand(touches="index tip on elbow"), "takes": 1}, "elbow"),
    ({"strong": hand(place="chest", taps=2), "takes": 1}, "taps"),
    ({"strong": hand(place="chest", circles="round and round"), "takes": 1}, "circles"),
    ({"strong": hand(place="chest", circles="1 circle, 5 cm wide, up then down"), "takes": 1}, "right angles"),
    ({"recording": "open", "recording frames": "all", "strong": hand()}, "recording frames"),
])
def test_unknown_words_are_errors_not_ignored(d, says):
    with pytest.raises(DescriptionError, match=says):
        read_sign("X", d, SHAPES, B.places)


def test_a_clip_from_another_rest_pose_gives_the_same_joints():
    """The rest directions differ between recordings: the same motion, stored against another rest, lands the same."""
    q = fist()
    lean = np.tile([0, 0, 0, 1.0], (len(BONES), 1))
    lean[IX["index_01_r"]] = about(unit([0, 1, 1]), 40)
    rest = qrot(lean, B.dirs)
    k = arc(B.dirs, rest)                                     # the turn the page puts between the two rests
    k[np.linalg.norm(B.dirs, axis=1) < .5] = [0, 0, 0, 1]
    other = qmul(q, (k * [-1, -1, -1, 1])[None])
    assert np.allclose(B.joints(B.adopt(other, rest)), B.joints(q), atol=1e-6)


@pytest.mark.parametrize("side", ["r", "l"])
def test_handshape_survives_the_move_to_another_hand(side):
    E = made(takes=1, **{"strong" if side == "r" else "weak": hand(place="chest, 20 cm forward")})
    assert np.allclose(np.abs((handshape(E, side) * handshape(CLIPS["fist"], "r")).sum(-1)), 1, atol=1e-6)


@pytest.mark.parametrize("side, name", [("r", "strong"), ("l", "weak")])
def test_hand_points_faces_and_sits_where_described(side, name):
    E = made(takes=1, **{name: hand(place="chest, 20 cm forward")})
    along, palm, _ = B.hand_axes(side)
    h = E[10, IX["hand_" + side]]
    assert np.allclose(qrot(h, along), [-1 if side == "l" else 1, 0, 0], atol=1e-6)      # "in" is toward the other side
    assert np.allclose(qrot(h, palm), [0, -1, 0], atol=1e-6)
    at = maker().part("palm", side, E, B.joints(E))[10]
    x, y, z = B.places["chest"]
    assert np.allclose(at, [x if side == "l" else -x, y, z + .2], atol=1e-3)


def test_arm_keeps_its_length_and_touch_meets():
    E = made(takes=1, weak=hand(place="middle of the chest, 18 cm forward", palm_faces="up", handshape="open", moves="up 5 cm"),
             strong=hand(touches="index tip on palm, all along", handshape="open"))
    J, m = B.joints(E), maker()
    gap = np.linalg.norm(m.part("index tip", "r", E, J) - m.part("palm", "l", E, J), axis=1)
    assert gap.max() < 0.002
    assert np.allclose(np.linalg.norm(J[:, IX["hand_r"]] - J[:, IX["lowerarm_r"]], axis=1),
                       np.linalg.norm(B.pos[IX["hand_r"]] - B.pos[IX["lowerarm_r"]]))


def test_words_alone_come_to_the_touch():
    E = made(takes=1, weak=hand(place="middle of the chest, 18 cm forward", palm_faces="up", handshape="open"),
             strong=hand(touches="index tip on palm", handshape="open", moves="down 8 cm"))
    J, m = B.joints(E), maker()
    gap = np.linalg.norm(m.part("index tip", "r", E, J) - m.part("palm", "l", E, J), axis=1)
    assert abs(gap[0] - 0.08) < 0.005 and gap[-1] < 0.002


def on_face(E, m, spot="forehead"):
    J = B.joints(E)
    return np.linalg.norm(m.part("thumb tip", "r", E, J) - m.spot(spot, np.zeros(3), "r", E, J), axis=1)


def test_touches_the_face_at_the_end_the_start_or_all_along():
    d = {"handshape": "open", "fingers_point": "up", "palm_faces": "in", "moves": "back 9 cm"}
    gap = on_face(made(takes=1, strong=hand(touches="thumb tip on forehead", **d)), maker())
    assert gap[0] > 0.07 and gap[-1] < 0.012
    gap = on_face(made(takes=1, strong=hand(touches="thumb tip on forehead, first", **{**d, "moves": "forward 9 cm"})), maker())
    assert gap[0] < 0.012 and gap[-1] > 0.07
    gap = on_face(made(takes=1, strong=hand(touches="thumb tip on forehead, all along", **d)), maker())
    assert gap.max() < 0.012


def test_taps_touch_as_often_as_described():
    E = made(takes=2, strong=hand(handshape="open", fingers_point="up", palm_faces="in", touches="thumb tip on forehead",
                                  moves="back 5 cm", taps=3))
    near = on_face(E, maker()) < 0.015
    assert np.count_nonzero(np.diff(near.astype(int)) == 1) == 3 and near[-1]


def test_circle_goes_round_then_touches():
    weak = hand(place="middle of the chest, 6 cm out, 22 cm forward", handshape="open", fingers_point="up", palm_faces="in")
    E = made(takes=1.5, weak=weak, strong=hand(fingers_point="forward", touches="thumb side on palm", moves="in 4 cm",
                                               circles="1 circle, 10 cm wide, up then forward"))
    w, m = B.joints(E)[:, IX["hand_r"]], maker()
    assert abs(np.ptp(w[:, 1]) - 0.10) < 0.01 and abs(np.ptp(w[:, 2]) - 0.10) < 0.01
    J = B.joints(E)
    assert np.linalg.norm(m.part("thumb side", "r", E, J) - m.part("palm", "l", E, J), axis=1)[-1] < 0.002


def test_a_hand_that_is_not_described_hangs():
    CLIPS["both up"] = still(20)                              # arms stretched out to the sides
    J = B.joints(made(recording="both up", strong=hand(place="chest, 20 cm forward")))
    assert J[:, IX["hand_l"], 1].max() < B.pos[IX["spine_01"]][1] + 0.05
    part = made(**{"recording": "both up", "recording frames": "4 to 14", "strong": hand(place="chest, 20 cm forward")})
    assert len(part) == 10


def test_recording_gives_the_path_and_the_description_the_hand():
    E = still(40)
    turn = np.linspace(-70, -110, 40)
    E[:, IX["lowerarm_r"]] = about(np.array([1.0, 0, 0]), turn)
    CLIPS["rec"] = E
    path = B.joints(E)[:, IX["hand_r"]]
    out = made(recording="rec", strong=hand(place="chest, 20 cm forward"))
    got = B.joints(out)[:, IX["hand_r"]]
    assert np.allclose((got[-1] - got[0])[:2], (path[-1] - path[0])[:2], atol=0.01)       # across and up: recorded
    assert abs(got[-1, 2] - got[0, 2]) < 0.005                                            # depth: not from a video


def test_hand_turns_and_moves_together():
    E = made(takes=1, strong=hand(place="chest, 20 cm forward", fingers_point="in to up", palm_faces="down to in", moves="up 10 cm"))
    y = B.joints(E)[:, IX["hand_r"], 1]
    assert np.all(np.diff(y) > -0.02)
    assert np.allclose(qrot(E[-1, IX["hand_r"]], B.hand_axes("r")[0]), [0, 1, 0], atol=1e-3)


def test_library_source(tmp_path):
    lib = tmp_path / "library"
    lib.mkdir()
    clips = {}
    for i, (name, E) in enumerate(CLIPS.items()):
        q, hands, rel, rest = B.clip(E)
        np.savez(lib / f"v{i:04d}.npz", q=q, hands=hands, rel=rel, rest=rest)
        clips[f"v{i:04d}"] = {"id": name, "gloss": "WORD" if name == "open" else name.upper(), "active": [0, len(q)],
                              "source": "wlasl", "sourceKind": "video"}
    (lib / "index.json").write_text(json.dumps({"clips": clips, "glosses": {}, "problems": [], "sources": []}))
    text = tmp_path / "d.yaml"
    text.write_text("""
handshapes: {fist: {clip: fist, hand: right}}
signs:
  WORD: {recording: open, strong: {handshape: fist, fingers point: up, palm faces: in, place: "chest, 20 cm forward"}}
  CLEAN: {recording: open, studio recording: fist, studio frames: 5 to 20, strong: {handshape: fist}}
  GONE: {recording: nowhere, strong: {handshape: fist}}
""")
    before = (lib / "v0001.npz").read_bytes()
    index = build([Described(lib, text)], lib, ["described", "wlasl"])
    assert index["glosses"]["WORD"][0] == "d0000" and "v0001" in index["glosses"]["WORD"]
    assert index["clips"]["d0000"]["sourceKind"] == "described"                          # not cleaned as video again
    assert index["clips"]["d0000"]["madeFrom"] == {"recording": "open", "description": True}
    assert index["clips"]["d0001"]["frames"] == 15 and index["clips"]["d0001"]["madeFrom"]["description"] is False
    assert index["clips"]["d0001"]["core"] == [0, 15]                                    # all of it is the sign
    assert "nowhere" in index["problems"][0]["error"]
    assert (lib / "v0001.npz").read_bytes() == before


    # a typing mistake stops the build before anything is removed; the signs built earlier stay whole
    good = (lib / "d0000.npz").read_bytes(), (lib / "index.json").read_text()
    text.write_text(text.read_text().replace("fingers point: up", "fingers point: upp"))
    with pytest.raises(DescriptionError, match="upp"):
        build([Described(lib, text)], lib, ["described", "wlasl"])
    assert good == ((lib / "d0000.npz").read_bytes(), (lib / "index.json").read_text())


def test_the_real_descriptions_are_understood_and_match_asl_lex_codes():
    _, signs = read_file()
    assert {"DEPRESSED", "DUE", "CANDLE", "BORROW"} <= set(signs)
    assert all(d.recording or d.sources for d in signs.values()), "a sign from words alone names what it was written from"
    row = {"Handshape.2.0": "1", "NonDominantHandshape.2.0": "B", "MajorLocation.2.0": "Hand", "Contact.2.0": "1"}
    assert against_asl_lex(signs["DUE"], row) == []
    assert against_asl_lex(signs["DUE"], {**row, "Handshape.2.0": "s"})
