"""Add the 3D-LEX v1.0 ASL motion-capture signs to an existing motion library.

    python tools/import_3dlex.py --glb motion-assets/3d-lex/ASL_ANIM_GLB.zip [--face motion-assets/3d-lex/ASL_LLF.zip]
                                 [--library motion-assets/library] [--prefer studio-galt|3d-lex]

Source: 3D-LEX v1.0 (Ranum et al., LREC-COLING 2024), https://doi.org/10.17605/OSF.IO/G7U9C, licence CC BY 4.0
(credit required). About 1,000 ASL signs chosen to overlap WLASL / ASL-LEX / Sem-Lex, recorded with Vicon body
capture, StretchSense gloves and iPhone face capture; native signers. Download `ASL_ANIM_GLB.zip` (Animation Data,
~390 MB) and optionally `ASL_LLF.zip` (Face Pose Data, ~15 MB) from the OSF project into motion-assets/3d-lex/.

Each GLB is a Mixamo-named skeleton (no "mixamorig:" prefix). It is turned into the same pose JSON that
build_motion_library.py reads from the Studio Galt pack, then converted with that script's own `convert`, so the
stored clips use exactly the same encoding. About 200 of the 938 files carry no animation and are skipped
(listed under `problems`). Clips are added under keys `x0000`..; Studio Galt clips are kept.

`--prefer` decides which source plays when both have a sign (default studio-galt; its glove capture is
cleaner in our checks). The other source's clip stays listed after it.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("build_motion_library", HERE / "build_motion_library.py")
bml = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bml)

SOURCE = {"name": "3D-LEX v1.0 (ASL)", "licence": "CC-BY-4.0",
          "credit": "Ranum, Otterspeer, Andersen, Belleman, Roelofsen. 3D-LEX v1.0: 3D Lexicons for American Sign "
                    "Language and Sign Language of the Netherlands. LREC-COLING 2024 Sign Language Workshop.",
          "url": "https://doi.org/10.17605/OSF.IO/G7U9C",
          "provenance": "Vicon body capture, StretchSense Pro Fidelity gloves (the authors call hand capture the most "
                        "experimental part), Live Link Face; native signers; isolated signs; not reviewed by us"}

_NC = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _glb(data: bytes):
    jl = struct.unpack_from("<I", data, 12)[0]
    js = json.loads(data[20:20 + jl])
    off = 20 + jl
    bl = struct.unpack_from("<I", data, off)[0]
    return js, data[off + 8:off + 8 + bl]


def _acc(js, buf, i):
    a = js["accessors"][i]
    if a["componentType"] != 5126:
        raise ValueError("accessor type %s" % a["componentType"])
    bv = js["bufferViews"][a["bufferView"]]
    n = _NC[a["type"]]
    o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    if bv.get("byteStride", 4 * n) != 4 * n:
        raise ValueError("strided accessor")
    return np.frombuffer(buf, np.float32, a["count"] * n, o).reshape(a["count"], n).astype(np.float64)


def _q2m(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _m2q(m):
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = [0.0] * 4
        q[i], q[j], q[k], q[3] = s / 4, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s, (m[k, j] - m[j, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def _trs(t, q, s=(1, 1, 1)):
    m = np.eye(4)
    m[:3, :3] = _q2m(q) * np.asarray(s, float)[None]
    m[:3, 3] = t
    return m


def _sample(times, vals, t, quat):
    i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 1)
    j = np.clip(i + 1, 0, len(times) - 1)
    dt = np.where(times[j] > times[i], times[j] - times[i], 1.0)
    a = np.clip((t - times[i]) / dt, 0, 1)[:, None]
    v0, v1 = vals[i], vals[j]
    if quat:
        v1 = v1 * np.where((v0 * v1).sum(1, keepdims=True) < 0, -1.0, 1.0)
        v = v0 * (1 - a) + v1 * a
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    return v0 * (1 - a) + v1 * a


def glb_to_pose(data: bytes, clip_id: str, fps: int = 30) -> dict:
    """One 3D-LEX GLB -> pose JSON in the Studio Galt pack's layout (see fbx_to_pose_json.mjs)."""
    js, buf = _glb(data)
    nodes = js["nodes"]
    names = [n.get("name", "") for n in nodes]
    if not js.get("animations"):
        raise ValueError("no animation in file")
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    hips = names.index("Hips")
    order = []

    def visit(i):
        order.append(i)
        for c in nodes[i].get("children", []):
            visit(c)
    visit(hips)
    pos = {n: k for k, n in enumerate(order)}
    rest_t = {i: np.array(nodes[i].get("translation", [0, 0, 0]), float) for i in order}
    rest_q = {i: np.array(nodes[i].get("rotation", [0, 0, 0, 1]), float) for i in order}
    chain, k = [], parent.get(hips)                 # the nodes above the hips: folded into the hips
    while k is not None:
        chain.append(k)
        k = parent.get(k)
    anim = js["animations"][0]
    dur = max(js["accessors"][s["input"]]["max"][0] for s in anim["samplers"])
    frames = int(round(dur * fps)) + 1
    t = np.minimum(np.arange(frames) / fps, dur)
    rot, tra = {}, {}
    for c in anim["channels"]:
        node, path = c["target"]["node"], c["target"]["path"]
        s = anim["samplers"][c["sampler"]]
        if s.get("interpolation", "LINEAR") != "LINEAR":
            raise ValueError("interpolation " + s["interpolation"])
        tt, vv = _acc(js, buf, s["input"])[:, 0], _acc(js, buf, s["output"])
        if path == "rotation":
            rot[node] = _sample(tt, vv, t, True)
        elif path == "translation":
            tra[node] = _sample(tt, vv, t, False)

    def above_at(f):
        m = np.eye(4)
        for k in reversed(chain):
            n = nodes[k]
            tv = tra[k][f] if k in tra else n.get("translation", [0, 0, 0])
            qv = rot[k][f] if k in rot else n.get("rotation", [0, 0, 0, 1])
            m = m @ _trs(tv, qv, n.get("scale", [1, 1, 1]))
        return m
    # Some exports key the armature node too: it holds one value for the whole take, except a final key that
    # jumps to the file's static value. Frames where it differs from the take's own value are export
    # artefacts and are dropped.
    aboves = [above_at(f) for f in range(frames)]
    above = aboves[0]
    keep = [f for f in range(frames) if np.abs(aboves[f] - above).max() < 1e-3]
    if len(keep) < frames * 0.8:
        raise ValueError("nodes above the hips move during the take")

    def nm(i):
        return "mixamorig:" + names[i]
    rnd = lambda x, k=5: [round(float(v), k) for v in x]  # noqa: E731
    def fold(tv, qv, f):
        m = aboves[f] @ _trs(tv, qv)
        r = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0, keepdims=True)
        return m[:3, 3], _m2q(r)

    # Rest pose: the file's own local values below the hips (an A-pose; the builder keeps each clip's rest
    # directions, so it need not be a T-pose). The hips are different: in these exports the hips' animated
    # rotation carries the axis change (Z-up to Y-up) that the static nodes carry elsewhere, so the static hips
    # value is 90 degrees off from every animated frame. The hips' first animated pose is used as their rest.
    f0 = keep[0]
    rest = {nm(i): {"t": rnd(rest_t[i]), "q": rnd(rest_q[i])} for i in order}
    ht, hq = fold(tra[hips][f0] if hips in tra else rest_t[hips], rot[hips][f0] if hips in rot else rest_q[hips], f0)
    rest[nm(hips)] = {"t": rnd(ht), "q": rnd(hq)}

    quats = {nm(i): [] for i in order}
    hips_pos = []
    for f in keep:
        for i in order:
            if i != hips:
                quats[nm(i)] += rnd(rot[i][f] if i in rot else rest_q[i], 4)
        ht, hq = fold(tra[hips][f] if hips in tra else rest_t[hips], rot[hips][f] if hips in rot else rest_q[hips], f)
        hips_pos += rnd(ht, 4)
        quats[nm(hips)] += rnd(hq, 4)
    return {"id": clip_id, "skeleton": "mixamo", "yup": True, "fps": fps, "frames": len(keep),
            "duration": round((len(keep) - 1) / fps, 4), "bones": [nm(i) for i in order],
            "parents": [-1 if i == hips else pos.get(parent.get(i), -1) for i in order],
            "rest": rest, "hips_pos": hips_pos, "quats": quats}


def _swap_sides(bones: list[str]) -> list[int]:
    """For each stored bone, the index of its other-side twin (itself for spine, neck and head)."""
    other = {"_l": "_r", "_r": "_l"}
    return [bones.index(b[:-2] + other[b[-2:]]) if b[-2:] in other else i for i, b in enumerate(bones)]


def dominant_side(hands: np.ndarray, span: tuple[int, int]) -> str:
    """'left' or 'right': the hand that travels further during the sign (ties go to right)."""
    a, b = span
    path = np.linalg.norm(np.diff(hands[a:b], axis=0), axis=-1).sum(0)        # [left, right]
    return "left" if path[0] > 1.25 * path[1] else "right"


def mirror(q: np.ndarray, hands: np.ndarray, rel: np.ndarray, rest: np.ndarray, bones: list[str]):
    """Mirror a stored clip left-right (canonical frame: +X is the signer's left), so a left-handed take
    plays right-handed. Rotations reflect across the body's midline: (x, y, z, w) -> (x, -y, -z, w)."""
    twin = _swap_sides(bones)
    q = q[:, twin] * np.array([1, -1, -1, 1], np.float32)
    rest = rest[twin] * np.array([-1, 1, 1], np.float32)
    hands = hands[:, ::-1] * np.array([-1, 1, 1], np.float32)
    return q, hands, rel[:, ::-1], rest


def trim_snaps(q: np.ndarray, hands: np.ndarray, rel: np.ndarray, max_deg: float = 90.0):
    """Drop frames at either end of a take that jump more than `max_deg` from their neighbour in one frame.

    These exports often end on a key that snaps every joint back to the file's static pose (up to 180 degrees
    in 1/30 s), which no hand can do; resampling smears it over two or three frames. Only the last and first
    few frames are looked at; the take itself is left as recorded."""
    step = np.degrees(2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(-1)), 0, 1))).max(1)
    n, edge = len(q), min(8, len(q) // 4)          # a snap and its resampling tail sit in the last few frames
    a, b = 0, n
    late = np.flatnonzero(step[n - 1 - edge:] > max_deg)
    if late.size:
        b = n - 1 - edge + int(late[0]) + 1          # keep frames up to the one before the snap
    early = np.flatnonzero(step[:edge] > max_deg)
    if early.size:
        a = int(early[-1]) + 1
    return q[a:b], hands[a:b], rel[a:b], (a, len(q) - b)


FINGER = re.compile(r"^(thumb|index|middle|ring|pinky)_0\d_[lr]$")


def _ang(a, b):
    return np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


def despike_fingers(q: np.ndarray, bones: list[str], jump: float = 60.0, back: int = 8) -> int:
    """Repair glove glitches in place: a finger joint that jumps more than `jump` degrees in one frame (over
    1,800 degrees a second at 30 fps) and comes back within `back` frames (about a quarter second) is replaced
    by a smooth turn between the frames on either side. A jump that does not come back is left alone.
    Returns the number of frames repaired."""
    fixed = 0
    for j, name in enumerate(bones):
        if not FINGER.match(name):
            continue
        x = q[:, j]
        f = 1
        while f < len(x) - 1:
            if _ang(x[f], x[f - 1]) > jump:
                end = next((e for e in range(f + 1, min(len(x), f + back + 1))      # first frame back near
                            if _ang(x[e], x[f - 1]) < jump / 2                        # the pre-jump pose and
                            and (e + 1 == len(x) or _ang(x[e + 1], x[e]) < jump)), None)  # settled there
                if end is not None:
                    a, b = x[f - 1].copy(), x[end] * (1.0 if (x[end] * x[f - 1]).sum() >= 0 else -1.0)
                    for k in range(f, end):
                        u = (k - f + 1) / (end - f + 1)
                        v = a * (1 - u) + b * u
                        x[k] = v / np.linalg.norm(v)
                    fixed += end - f
                    f = end
            f += 1
    return fixed


def max_finger_step(q: np.ndarray, bones: list[str], span: tuple[int, int]) -> float:
    a, b = span
    idx = [j for j, n in enumerate(bones) if FINGER.match(n)]
    seg = q[a:b][:, idx]
    return float(_ang(seg[1:], seg[:-1]).max()) if len(seg) > 1 else 0.0


def gloss_of(stem: str) -> str:
    return re.sub(r"[^A-Z0-9']+", "-", stem.upper()).strip("-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", type=Path, default=ROOT / "motion-assets/3d-lex/ASL_ANIM_GLB.zip",
                    help="ASL_ANIM_GLB.zip, or a folder of .glb files")
    ap.add_argument("--library", type=Path, default=bml.OUT)
    ap.add_argument("--prefer", choices=("studio-galt", "3d-lex"), default="studio-galt")
    ap.add_argument("--dominant", choices=("right", "left", "as-recorded"), default="right",
                    help="mirror takes signed with the other dominant hand, so the avatar signs with one hand "
                         "throughout (the recordings mix left- and right-dominant takes)")
    ap.add_argument("--max-finger-step", type=float, default=90.0,
                    help="leave out takes where a finger joint still jumps more than this many degrees in one frame "
                         "(1/30 s) after repair; hands come first")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    index_path = args.library / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    # re-running replaces earlier 3D-LEX clips
    for k in [k for k, c in index["clips"].items() if c.get("source") == "3d-lex"]:
        del index["clips"][k]
        (args.library / f"{k}.npz").unlink(missing_ok=True)
    for g in list(index["glosses"]):
        index["glosses"][g] = [k for k in index["glosses"][g] if k in index["clips"]]
        if not index["glosses"][g]:
            del index["glosses"][g]
    index["problems"] = [p for p in index.get("problems", []) if p.get("source") != "3d-lex"]

    if args.glb.is_dir():
        items = [(p.stem, (lambda p=p: p.read_bytes())) for p in sorted(args.glb.glob("*.glb"))]
    else:
        z = zipfile.ZipFile(args.glb)
        items = [(Path(n).stem, (lambda n=n: z.read(n))) for n in sorted(z.namelist()) if n.lower().endswith(".glb")]
    if args.limit:
        items = items[:args.limit]
    added, skipped = 0, []
    for i, (stem, read) in enumerate(items):
        clip_id = f"3D-LEX ASL {stem}"
        try:
            d = glb_to_pose(read(), clip_id)
            q, hands, rel, dropped = bml.convert(d)
            q, hands, rel, snapped = trim_snaps(q, hands, rel)
            despiked = despike_fingers(q, bml.BONES)
        except Exception as exc:
            skipped.append({"clip": clip_id, "error": type(exc).__name__ + ": " + str(exc)[:120], "source": "3d-lex"})
            continue
        a, b = bml.active_span(rel)
        if b - a < 4:
            skipped.append({"clip": clip_id, "error": "no raised-hand span", "source": "3d-lex"})
            continue
        rest = bml.rest_array(d)
        mirrored = args.dominant != "as-recorded" and dominant_side(hands, (a, b)) != args.dominant
        if mirrored:
            q, hands, rel, rest = mirror(q, hands, rel, rest, bml.BONES)
        core = bml.core_span(rel, (a, b))
        raised = [(rel[a:b, k] > 0.2).mean() for k in (0, 1)]
        worst = max_finger_step(q, bml.BONES, core)
        if worst > args.max_finger_step:
            skipped.append({"clip": clip_id, "error": f"finger glitch: a joint jumps {worst:.0f} degrees in one frame",
                            "source": "3d-lex"})
            continue
        key = f"x{i:04d}"
        np.savez_compressed(args.library / f"{key}.npz", q=q, hands=hands, rel=rel, rest=rest)
        g = gloss_of(stem)
        index["clips"][key] = {"id": clip_id, "display": stem.replace("_", " ").title(), "gloss": g, "aliases": [],
                               "variant": "", "section": "3D-LEX ASL", "frames": int(q.shape[0]), "fps": bml.FPS,
                               "active": [a, b], "core": [int(core[0]), int(core[1])],
                               "handsUsed": [h for h, r in zip(("left", "right"), raised) if r > 0.25],
                               "bindFramesDropped": dropped, "snapFramesTrimmed": list(snapped),
                               "fingerFramesRepaired": despiked,
                               "maxFingerStepDeg": round(worst, 1), "sourceSkeleton": "mixamo", "audited": "no",
                               "folder": "", "source": "3d-lex", "mirrored": bool(mirrored)}
        keys = index["glosses"].setdefault(g, [])
        if args.prefer == "3d-lex":
            keys.insert(0, key)
        else:
            keys.append(key)
        added += 1
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(items)}", flush=True)
    index["problems"] = index.get("problems", []) + skipped
    srcs = [s for s in index.get("sources", []) if s.get("name") != SOURCE["name"]]
    index["sources"] = srcs + [dict(SOURCE, clips=added)]
    index_path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    flips = sum(bool(c.get("mirrored")) for c in index["clips"].values() if c.get("source") == "3d-lex")
    print(f"3D-LEX: added {added} clips ({flips} mirrored to {args.dominant}-dominant), skipped {len(skipped)} "
          f"({sum('no animation' in p['error'] for p in skipped)} have no animation in the file, "
          f"{sum('finger glitch' in p['error'] for p in skipped)} have finger glitches)")


if __name__ == "__main__":
    sys.exit(main())
