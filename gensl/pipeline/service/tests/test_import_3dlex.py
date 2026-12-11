"""3D-LEX import helpers (tools/import_3dlex.py): mirroring, end-snap trimming, finger glitch repair."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
_spec = importlib.util.spec_from_file_location("import_3dlex", TOOLS / "import_3dlex.py")
imp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(imp)
BONES = imp.bml.BONES


def turn(axis, deg):
    a = np.radians(deg) / 2
    return np.array([*(np.sin(a) * np.asarray(axis, float)), np.cos(a)], np.float32)


def still(n):
    q = np.zeros((n, len(BONES), 4), np.float32)
    q[..., 3] = 1
    return q


def test_mirror_swaps_sides_and_reflects():
    q = still(3)
    r = BONES.index("hand_r")
    q[:, BONES.index("hand_l")] = turn([0, 1, 0], 40)       # left hand turns about the vertical axis
    hands = np.array([[[0.5, 1.0, 0.3], [-0.4, -0.1, 0.2]]] * 3, np.float32)
    rel = hands[..., 1].copy()
    rest = np.zeros((len(BONES), 3), np.float32)
    rest[BONES.index("upperarm_l")] = [0.5, -0.8, 0]
    q2, h2, rel2, rest2 = imp.mirror(q, hands, rel, rest, BONES)
    assert np.allclose(q2[0, r], turn([0, 1, 0], -40))      # now the right hand, turning the other way
    assert np.allclose(h2[0, 1], [-0.5, 1.0, 0.3])          # raised hand is on the right (-X) side
    assert np.allclose(rel2[0], [rel[0, 1], rel[0, 0]])
    assert np.allclose(rest2[BONES.index("upperarm_r")], [-0.5, -0.8, 0])
    twin = imp._swap_sides(BONES)
    assert all(twin[twin[i]] == i for i in range(len(BONES)))


def test_dominant_side_is_the_hand_that_travels():
    t = np.linspace(0, 1, 20)[:, None]
    hands = np.zeros((20, 2, 3), np.float32)
    hands[:, 0] = np.hstack([0.3 + 0 * t, 0.8 + 0.3 * np.sin(6 * t), 0.4 + 0 * t])   # left moves
    assert imp.dominant_side(hands, (0, 20)) == "left"
    assert imp.dominant_side(hands[:, ::-1], (0, 20)) == "right"


def test_trim_snaps_cuts_a_final_snap_and_its_tail():
    q = still(40)
    j = BONES.index("index_02_r")
    q[37:, j] = turn([1, 0, 0], 175)                        # snap three frames before the end
    q[38, j] = turn([1, 0, 0], 150)
    hands = np.zeros((40, 2, 3), np.float32)
    rel = np.zeros((40, 2), np.float32)
    q2, _, _, (cut_start, cut_end) = imp.trim_snaps(q, hands, rel)
    assert (cut_start, cut_end) == (0, 3) and len(q2) == 37


def test_trim_snaps_keeps_a_clean_take():
    q = still(40)
    _, _, _, cut = imp.trim_snaps(q, np.zeros((40, 2, 3)), np.zeros((40, 2)))
    assert cut == (0, 0)


def test_despike_repairs_a_short_finger_glitch_only():
    q = still(30)
    j = BONES.index("pinky_02_r")
    q[10:13, j] = turn([1, 0, 0], 120)                      # three-frame glitch, then back
    w = BONES.index("hand_r")
    q[10:13, w] = turn([1, 0, 0], 120)                      # same jump on the wrist: not a finger, untouched
    fixed = imp.despike_fingers(q, BONES)
    assert fixed == 3
    assert imp.max_finger_step(q, BONES, (0, 30)) < 60
    assert np.allclose(q[11, w], turn([1, 0, 0], 120))


def test_despike_leaves_a_lasting_change_alone():
    q = still(30)
    j = BONES.index("index_01_r")
    q[10:, j] = turn([1, 0, 0], 100)                        # never comes back: not a glitch we can repair
    assert imp.despike_fingers(q, BONES) == 0
