"""Sign source layer (signsources/): shared library build, source priority, video clean-up and gates."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signsources import DEFAULT_ORDER, REGISTRY, Finish, SignSource, Take
from signsources import video as V
from signsources.library import build
from signsources.wlasl import gloss_key

TPL = V.Template()


def raise_arm(n=30, side="Right", deg=100.0):
    """A pose JSON on the template skeleton whose arm swings up and back down."""
    quats = {b: list(TPL.rest[b]["q"]) * n for b in TPL.bones}
    arm = f"mixamorig:{side}Arm"
    r = np.array(TPL.rest[arm]["q"])
    track = []
    for t in range(n):
        a = np.radians(deg) * np.sin(np.pi * t / (n - 1))
        track += list(V.qmul(r, V.about([0, 0, 1], a)))
    quats[arm] = track
    return {"id": "t", "skeleton": "mixamo", "yup": True, "fps": 30, "frames": n, "duration": (n - 1) / 30,
            "bones": TPL.bones, "parents": TPL.parents, "rest": TPL.rest,
            "hips_pos": list(TPL.rest[TPL.bones[0]]["t"]) * n, "quats": quats}


class Fake(SignSource):
    kind = "mocap"
    licence = "test"

    def __init__(self, sid, prefix, glosses, bad=()):
        self.id, self.name, self.key_prefix = sid, sid, prefix
        self.glosses, self.bad = glosses, bad
        self.finish = Finish(dominant=None, max_finger_step=None)

    def takes(self):
        for g in self.glosses:
            if g in self.bad:
                yield Take(clip_id=f"{self.id}-{g}", gloss=g, error="no animation in file")
            else:
                yield Take(clip_id=f"{self.id}-{g}", gloss=g, pose=raise_arm())


def test_build_orders_sources_and_keeps_others(tmp_path):
    a = Fake("mocap-a", "a", ["HELLO", "WATER"])
    b = Fake("video-b", "b", ["WATER", "NAME", "BROKEN"], bad=("BROKEN",))
    idx = build([a, b], tmp_path, ["mocap-a", "video-b"])
    assert idx["glosses"]["WATER"] == ["a0001", "b0000"]           # the first source in the order plays first
    assert idx["glosses"]["NAME"] == ["b0001"]
    assert [p["gloss"] for p in idx["problems"]] == ["BROKEN"]
    assert {s["id"]: s["clips"] for s in idx["sources"]} == {"mocap-a": 2, "video-b": 2}
    assert (tmp_path / "b0001.npz").exists() and idx["clips"]["b0001"]["source"] == "video-b"
    # rebuild one source with the order flipped: the other source's clips stay, the order follows the new list
    idx = build([Fake("video-b", "b", ["WATER"])], tmp_path, ["video-b", "mocap-a"])
    assert idx["glosses"]["WATER"] == ["b0000", "a0001"]
    assert "NAME" not in idx["glosses"] and not (tmp_path / "b0001.npz").exists()
    assert idx["problems"] == []
    saved = json.loads((tmp_path / "index.json").read_text())
    assert saved["sourceOrder"] == ["video-b", "mocap-a"]


def test_build_mirrors_to_one_dominant_hand(tmp_path):
    src = Fake("m", "m", ["LEFTY"])
    src.finish = Finish(dominant="right", max_finger_step=None)
    src.takes = lambda: iter([Take(clip_id="l", gloss="LEFTY", pose=raise_arm(side="Left"))])
    clip = build([src], tmp_path, ["m"])["clips"]["m0000"]
    assert clip["mirrored"] and clip["handsUsed"] == ["right"]


def test_registry_lists_every_adapter_with_a_licence():
    assert set(DEFAULT_ORDER) == set(REGISTRY)
    for cls in REGISTRY.values():
        assert cls.id and cls.kind in ("mocap", "video") and cls.licence and cls.key_prefix
    assert REGISTRY["wlasl"].commercial_ok is False


def test_hold_keeps_the_nearest_hand_shape():
    X = np.arange(6, dtype=float)[:, None, None] * np.ones((6, 21, 3))
    m = np.array([False, True, False, False, True, False])
    Y, ok = V.hold(X, m)
    assert ok.all() and list(Y[:, 0, 0]) == [1, 1, 1, 4, 4, 4]


def test_median_removes_a_one_frame_glitch():
    X = np.zeros((7, 21, 3))
    X[3] = 5.0
    assert np.allclose(V.median(X, np.ones(7, bool)), 0)


def test_smooth_rotations_spreads_a_flip():
    q = np.array([[0, 0, 0, 1.0]] * 5 + [list(V.about([1, 0, 0], np.radians(150)))] * 5)
    s = V.smooth_rotations(q)
    step = np.degrees(2 * np.arccos(np.clip(np.abs((s[1:] * s[:-1]).sum(-1)), 0, 1)))
    assert step.max() < 90 and np.allclose(np.abs(s[-1] @ q[-1]), 1, atol=1e-3)


def test_finger_joints_only_bend_within_limits():
    # a fake right hand whose middle finger points straight back: the end joints must not twist or over-bend
    hand = np.zeros((21, 3))
    hand[[5, 9, 13, 17]] = [[0.03, 0.08, 0], [0.01, 0.085, 0], [-0.01, 0.08, 0], [-0.03, 0.07, 0]]
    for base, f in zip((5, 9, 13, 17), (1, 2, 3, 4)):
        for k in (1, 2, 3):
            hand[base + k] = hand[base] + [0, 0.025 * k, 0]
    hand[[10, 11, 12]] = hand[9] + np.array([[0, 0.02, 0.01], [0, 0.0, 0.03], [0, -0.03, 0.03]])
    hand[1:5] = [[0.03, 0.02, 0.01], [0.05, 0.04, 0.02], [0.06, 0.06, 0.02], [0.07, 0.08, 0.02]]
    tr = {}
    V.solve([{"pose": None, "R": hand, "L": None}], TPL, tr)
    for b, angs in tr.items():
        assert -V.MAX_BACK - 1e-6 <= TPL.flex[b] * angs[0] <= V.MAX_BEND + 1e-6


def test_video_gate_drops_untracked_hands():
    n = 20
    lm = {"pose_landmarks": np.zeros((n, 33, 3)), "left_hand_landmarks": np.full((n, 21, 3), np.nan),
          "right_hand_landmarks": np.zeros((n, 21, 3))}
    lm["pose_landmarks"][:, 11, :2] = [0.6, 0.4]
    lm["pose_landmarks"][:, 12, :2] = [0.4, 0.4]
    lm["pose_landmarks"][:, 15, :2] = [0.6, 0.45]          # left wrist raised in every frame ...
    lm["pose_landmarks"][:, 16, :2] = [0.4, 0.95]          # right hand down
    lm["left_hand_landmarks"][:5] = 0.0                    # ... but the left hand is tracked in only 5 of 20
    src = REGISTRY["wlasl"](words=Path("."))
    reason, tr = src.quality(lm)
    assert "tracked in only 25%" in reason and tr["L"]["raised"] == 1.0
    lm["left_hand_landmarks"][:] = 0.0
    assert src.quality(lm)[0] == ""


def test_wlasl_gloss_keys():
    assert gloss_key("A LOT") == "A-LOT" and gloss_key("DON'T WANT") == "DON'T-WANT" and gloss_key("water") == "WATER"


def test_rescue_smooths_jittery_hands_instead_of_dropping(tmp_path):
    pose = raise_arm(n=40)
    b = "mixamorig:RightHandIndex1"
    r = np.array(TPL.rest[b]["q"])
    pose["quats"][b] = [v for t in range(40) for v in V.qmul(r, V.about([0, 0, 1], np.radians(95 if t % 2 else 0)))]
    src = Fake("v", "v", [])
    src.takes = lambda: iter([Take(clip_id="j", gloss="JITTER", pose=pose)])
    src.finish = Finish(dominant=None, despike_fingers=False, max_finger_step=90.0)
    assert "finger glitch" in build([src], tmp_path / "a", ["v"])["problems"][0]["error"]
    src.finish = Finish(dominant=None, despike_fingers=False, max_finger_step=90.0, rescue_sigma=1.5)
    clip = build([src], tmp_path / "b", ["v"])["clips"]["v0000"]
    assert clip["maxFingerStepDeg"] <= 90 and clip["handsSmoothedFromDeg"] > 90
