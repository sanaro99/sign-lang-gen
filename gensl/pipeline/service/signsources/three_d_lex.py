"""Adapter: 3D-LEX v1.0 ASL (mocap, CC BY 4.0, credit required). About 1,000 everyday signs.

Ranum et al., LREC-COLING 2024, https://doi.org/10.17605/OSF.IO/G7U9C. Recorded with Vicon body capture,
StretchSense gloves and iPhone face capture; native signers. Download `ASL_ANIM_GLB.zip` (Animation Data,
~390 MB) from the OSF project into motion-assets/3d-lex/. Each GLB is a Mixamo-named skeleton (no "mixamorig:"
prefix); glb_to_pose() turns it into the same pose JSON the Studio Galt pack ships. About 200 of the 938 files
carry no animation (also in the FBX export) and are listed under problems. The takes mix left- and
right-dominant signing and have glove glitches, so the shared clean-up mirrors, trims and repairs them.
"""
from __future__ import annotations

import json
import re
import struct
import zipfile
from pathlib import Path

import numpy as np

from .base import ASSETS, Finish, SignSource, Take

GLB_ZIP = ASSETS / "3d-lex/ASL_ANIM_GLB.zip"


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
    rnd = lambda x, k=5: [round(float(v), k) for v in x]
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


def gloss_of(stem: str) -> str:
    return re.sub(r"[^A-Z0-9']+", "-", stem.upper()).strip("-")


class ThreeDLex(SignSource):
    id = "3d-lex"
    name = "3D-LEX v1.0 (ASL)"
    kind = "mocap"
    licence = "CC-BY-4.0"
    credit = ("Ranum, Otterspeer, Andersen, Belleman, Roelofsen. 3D-LEX v1.0: 3D Lexicons for American Sign "
              "Language and Sign Language of the Netherlands. LREC-COLING 2024 Sign Language Workshop.")
    url = "https://doi.org/10.17605/OSF.IO/G7U9C"
    provenance = ("Vicon body capture, StretchSense Pro Fidelity gloves (the authors call hand capture the most "
                  "experimental part), Live Link Face; native signers; isolated signs; not reviewed by us")
    key_prefix = "x"
    finish = Finish(dominant="right", trim_snaps=True, despike_fingers=True, max_finger_step=90.0)

    def __init__(self, glb: Path = GLB_ZIP, limit: int = 0, dominant: str | None = "right"):
        self.glb, self.limit = Path(glb), limit
        self.finish = Finish(dominant=dominant)

    def available(self) -> bool:
        return self.glb.exists()

    def takes(self):
        if self.glb.is_dir():
            items = [(p.stem, (lambda p=p: p.read_bytes())) for p in sorted(self.glb.glob("*.glb"))]
        else:
            z = zipfile.ZipFile(self.glb)
            items = [(Path(n).stem, (lambda n=n: z.read(n))) for n in sorted(z.namelist()) if n.lower().endswith(".glb")]
        if self.limit:
            items = items[:self.limit]
        for stem, read in items:
            clip_id = f"3D-LEX ASL {stem}"
            take = Take(clip_id=clip_id, gloss=gloss_of(stem), display=stem.replace("_", " ").title(),
                        section="3D-LEX ASL", meta={"sourceSkeleton": "mixamo", "audited": "no", "folder": ""})
            try:
                take.pose = glb_to_pose(read(), clip_id)
            except Exception as exc:                     # e.g. "no animation in file"
                take.error = type(exc).__name__ + ": " + str(exc)[:120]
            yield take
