"""Build the local motion library from the Studio Galt Sign Language Mocap Archive (task 4.1).

    python tools/build_motion_library.py [--pack motion-assets/studio-galt/SLMA-2026-12-01-json.zip]

Source: the archive's "json" release pack (CC0). It holds compact per-frame bone quaternions on
the Mixamo skeleton at 60 fps: body, both arms and every finger joint. There is no face data.
All motions are isolated dictionary signs by one hearing signer, unaudited by Deaf signers
(catalog `audited` = no for every motion). They are development assets for the motion system,
not validated ASL.

Each clip is converted to a skeleton-neutral form that any humanoid in a T-pose can retarget:
world-space rotation deltas from the source rest (T-)pose, `delta(t) = W(t) * W_rest^-1`, in a
canonical frame (+Y up, character facing +Z), resampled to 30 fps, for the bones Bruce has
(MetaHuman names). The avatar applies `W_target(t) = delta(t) * W_target_rest` (design §8).

Output (gitignored, local only): motion-assets/library/index.json and one .npz per clip.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "motion-assets/studio-galt/SLMA-2026-12-01-json.zip"
CATALOG = ROOT / "motion-assets/studio-galt/catalog_catalog.csv"
OUT = ROOT / "motion-assets/library"
FPS = 30

# Mixamo -> MetaHuman (Bruce). Bones not listed (metacarpals, spine_02/04, neck_02) stay at rest.
MAP = {"Spine": "spine_01", "Spine1": "spine_03", "Spine2": "spine_05", "Neck": "neck_01", "Head": "head"}
for side, s in (("Left", "l"), ("Right", "r")):
    MAP.update({f"{side}Shoulder": f"clavicle_{s}", f"{side}Arm": f"upperarm_{s}",
                f"{side}ForeArm": f"lowerarm_{s}", f"{side}Hand": f"hand_{s}"})
    for mx, mh in (("Thumb", "thumb"), ("Index", "index"), ("Middle", "middle"), ("Ring", "ring"), ("Pinky", "pinky")):
        for k in (1, 2, 3):
            MAP[f"{side}Hand{mx}{k}"] = f"{mh}_0{k}_{s}"
BONES = list(MAP.values())                    # canonical order of the stored tracks
QUALIFIERS = re.compile(r"\b(alt|alternate|var|variant|ext|extended|other|additional|one handed|two handed|1h|2h|eng)\b", re.I)


def qmul(a, b):
    x1, y1, z1, w1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    x2, y2, z2, w2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2, w1*w2 - x1*x2 - y1*y2 - z1*z2], -1)


def qinv(q):
    return q * np.array([-1, -1, -1, 1.0])


def qrot(q, v):
    u, w = q[..., :3], q[..., 3:4]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def basis_quat(up, fwd):
    """Rotation taking the source (up, forward) onto (+Y, +Z)."""
    up = up / np.linalg.norm(up)
    fwd = fwd - up * fwd.dot(up)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(up, fwd)                  # source x axis expressed in source space
    m = np.stack([right, up, fwd])             # rows: where source axes go -> canonical x, y, z
    # quaternion from rotation matrix m (maps source vectors v to m @ v)
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = [0.0, 0.0, 0.0, 0.0]
        q[i] = s / 4
        q[j] = (m[j, i] + m[i, j]) / s
        q[k] = (m[k, i] + m[i, k]) / s
        q[3] = (m[k, j] - m[j, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def forward_kinematics(d):
    """World rotations (frames x bones x 4), world positions, and rest world rotations/positions."""
    B, P, n = d["bones"], d["parents"], d["frames"]
    order, seen = [], set()

    def visit(i):
        if i in seen:
            return
        if P[i] >= 0:
            visit(P[i])
        seen.add(i)
        order.append(i)
    for i in range(len(B)):
        visit(i)
    local = {b: np.array(d["quats"][b], dtype=np.float64).reshape(n, 4) for b in B}
    hips = np.array(d["hips_pos"], dtype=np.float64).reshape(n, 3)
    wq, wp, rq, rp = {}, {}, {}, {}
    for i in order:
        b = B[i]
        t = np.array(d["rest"][b]["t"], dtype=np.float64)
        q0 = np.array(d["rest"][b]["q"], dtype=np.float64)
        if P[i] < 0:
            wq[b], wp[b], rq[b], rp[b] = local[b], hips, q0, t
            continue
        pb = B[P[i]]
        wq[b] = qmul(wq[pb], local[b])
        wp[b] = wp[pb] + qrot(wq[pb], np.broadcast_to(t, (n, 3)))
        rq[b] = qmul(rq[pb], q0)
        rp[b] = rp[pb] + qrot(rq[pb], t)
    return wq, wp, rq, rp


def resample(x, fps_in, fps_out):
    n = x.shape[0]
    t_out = np.arange(0, (n - 1) / fps_in + 1e-9, 1 / fps_out)
    idx = t_out * fps_in
    i0 = np.clip(np.floor(idx).astype(int), 0, n - 1)
    i1 = np.clip(i0 + 1, 0, n - 1)
    a = (idx - i0)[:, None]
    if x.ndim == 3 and x.shape[-1] == 4:       # quaternions: nlerp with sign fix
        q0, q1 = x[i0], x[i1]
        sign = np.where((q0 * q1).sum(-1, keepdims=True) < 0, -1.0, 1.0)
        q = q0 * (1 - a[..., None]) + q1 * sign * a[..., None]
        return q / np.linalg.norm(q, axis=-1, keepdims=True)
    return x[i0] * (1 - a.reshape((-1,) + (1,) * (x.ndim - 1))) + x[i1] * a.reshape((-1,) + (1,) * (x.ndim - 1))


def convert(d):
    wq, wp, rq, rp = forward_kinematics(d)
    up = rp["mixamorig:Neck"] - rp["mixamorig:Hips"]
    fwd = (rp["mixamorig:RightHandThumb1"] - rp["mixamorig:RightHand"]) + (rp["mixamorig:LeftHandThumb1"] - rp["mixamorig:LeftHand"])
    C = basis_quat(up, fwd)
    n = d["frames"]
    deltas = []
    for mx in MAP:
        src = "mixamorig:" + mx
        if src not in wq and mx == "Head":
            # Some exports have no head bone (26 clips, e.g. ASSIST, ASSOCIATE). The head then rides with the
            # neck (same world turn); the planner's face track still moves it on playback.
            deltas.append(deltas[-1].copy())
            continue
        delta = qmul(wq[src], qinv(rq[src])[None])            # world delta, source frame
        delta = qmul(qmul(C[None], delta), qinv(C)[None])      # into the canonical frame
        delta *= np.where(delta[:, 3:4] < 0, -1.0, 1.0)
        deltas.append(delta)
    q = np.stack(deltas, 1)                                    # frames x bones x 4
    hips, neck = wp["mixamorig:Hips"], wp["mixamorig:Neck"]
    scale = np.linalg.norm(rp["mixamorig:Neck"] - rp["mixamorig:Hips"])
    hands = np.stack([qrot(np.broadcast_to(C, (n, 4)), wp[f"mixamorig:{s}Hand"] - hips) / scale for s in ("Left", "Right")], 1)
    rel = np.stack([(wp[f"mixamorig:{s}Hand"] - hips) @ (up / np.linalg.norm(up)) / scale for s in ("Left", "Right")], 1)
    # Bind-pose frames (arms still in the T-pose) are export artefacts; drop them.
    arm = [BONES.index("upperarm_l"), BONES.index("upperarm_r")]
    bind = (np.abs(q[:, arm, 3]) > np.cos(np.radians(4) / 2)).all(1)
    keep = ~bind
    q, hands, rel = q[keep], hands[keep], rel[keep]
    fps = d["fps"]
    return resample(q, fps, FPS).astype(np.float32), resample(hands, fps, FPS).astype(np.float32), \
        resample(rel, fps, FPS).astype(np.float32), int(bind.sum())


# Each stored bone's direction is toward this child (MetaHuman names); bones without one use parent -> bone.
CHILD = {"spine_01": "spine_03", "spine_03": "spine_05", "spine_05": "neck_01", "neck_01": "head"}
for _s in ("l", "r"):
    CHILD.update({f"clavicle_{_s}": f"upperarm_{_s}", f"upperarm_{_s}": f"lowerarm_{_s}",
                  f"lowerarm_{_s}": f"hand_{_s}", f"hand_{_s}": f"middle_01_{_s}"})
    for _f in ("thumb", "index", "middle", "ring", "pinky"):
        CHILD.update({f"{_f}_01_{_s}": f"{_f}_02_{_s}", f"{_f}_02_{_s}": f"{_f}_03_{_s}"})
PARENT = {c: p for p, c in CHILD.items()}


def rest_dirs(d) -> dict[str, list[float]]:
    """Unit bone directions of the source rest (T-)pose, in the canonical frame.

    Retargeting needs them because the target's rest pose may differ (Bruce's file rest is an
    A-pose): the avatar first turns each of its rest bones onto these directions, then applies the
    clip's world deltas.
    """
    _, _, rq, rp = forward_kinematics(d)
    up = rp["mixamorig:Neck"] - rp["mixamorig:Hips"]
    fwd = (rp["mixamorig:RightHandThumb1"] - rp["mixamorig:RightHand"]) + (rp["mixamorig:LeftHandThumb1"] - rp["mixamorig:LeftHand"])
    C = basis_quat(up, fwd)
    mx = {mh: "mixamorig:" + m for m, mh in MAP.items()}
    out = {}
    for b in BONES:
        a, c = (b, CHILD[b]) if b in CHILD else (PARENT.get(b), b)
        if a is not None and mx[c] not in rp and b in PARENT:   # no child bone in this export: parent -> bone
            a, c = PARENT[b], b
        if a is None or mx[a] not in rp or mx[c] not in rp:
            continue
        v = qrot(C, rp[mx[c]] - rp[mx[a]])
        out[b] = [round(float(x), 5) for x in v / np.linalg.norm(v)]
    if "head" not in out and "neck_01" in out:   # export without a head bone: the head follows the neck
        out["head"] = out["neck_01"]
    return out


def rest_array(d) -> np.ndarray:
    dirs = rest_dirs(d)
    return np.array([dirs.get(b, [0.0, 0.0, 0.0]) for b in BONES], np.float32)


def add_rest_dirs(pack: Path, out: Path) -> int:
    """Add each clip's source rest directions (`rest`, bones x 3) to its .npz in an existing library.

    The exports do not share one rest pose (bones differ by up to ~100 degrees between clips), so the
    directions are kept per clip.
    """
    z = zipfile.ZipFile(pack)
    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    by_id = {c["id"]: k for k, c in index["clips"].items()}
    done = 0
    for name in sorted(n for n in z.namelist() if n.endswith(".json")):
        stem = name.split("/")[-1]
        key = by_id.get(re.sub(r"\s+(No Mesh Mixamo|Mixamo TPose)\.json$", "", stem))
        if not key:
            continue
        f = out / f"{key}.npz"
        data = dict(np.load(f))
        data["rest"] = rest_array(json.loads(z.read(name)))
        np.savez_compressed(f, **data)
        done += 1
    index["restEncoding"] = "per clip: unit bone directions of the source rest pose (bone -> child), canonical frame"
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(f"rest directions added to {done} clips")
    return 0


def active_span(rel, thresh=0.2, pad=2):
    """Frames where either hand is raised above `thresh` of the hips-to-neck height."""
    up = np.flatnonzero((rel > thresh).any(1))
    if up.size == 0:
        return 0, len(rel)
    return max(0, int(up[0]) - pad), min(len(rel), int(up[-1]) + 1 + pad)


def core_span(rel, active, share=0.5, pad=2):
    """The sign without the dictionary recording's raise from and return to rest.

    Within the active span, keep the frames where the higher hand is at least `share` of the
    way from the raise threshold (0.2) to its peak height. The avatar blends from one sign's
    core to the next instead of returning to rest between signs.
    """
    a, b = active
    h = rel[a:b].max(1)
    if h.size == 0:
        return a, b
    level = 0.2 + share * (h.max() - 0.2)
    idx = np.flatnonzero(h >= level)
    if idx.size == 0:
        return a, b
    return max(a, a + int(idx[0]) - pad), min(b, a + int(idx[-1]) + 1 + pad)


def gloss_of(display: str, section: str) -> tuple[str, list[str], str]:
    """Gloss key, alias glosses and the variant label for a catalog display name."""
    name = display.strip()
    if section in ("Letters", "Numbers", "Fingerspelling"):
        base = re.sub(r"\s*\(alt\)", "", name, flags=re.I).strip()
        m = re.fullmatch(r"([A-Za-z])\s*\d*", base)             # "C 1", "P2": letter plus take number
        if m:
            return ("FS:" + m.group(1).upper(), [], name)
        m = re.fullmatch(r"(\d+)(?:\.\d+)?", base)              # "7.2" is a second version of 7
        if m:
            return ("NUM:" + m.group(1), [], name)
        return ("FS:" + base.upper(), [], name)
    aliases = [a.strip() for a in re.findall(r"\(([^)]*)\)", name)]
    base = re.sub(r"\([^)]*\)", " ", name)
    variant = " ".join(QUALIFIERS.findall(base))
    base = QUALIFIERS.sub(" ", base)
    base = re.sub(r"\s+\d+$", "", base.strip())
    gloss = re.sub(r"[^A-Z0-9']+", "-", base.upper()).strip("-")
    alias_glosses = [re.sub(r"[^A-Z0-9']+", "-", a.upper()).strip("-") for a in aliases if a and len(a) < 30]
    return gloss, [a for a in alias_glosses if a], (variant + " " + re.sub(r".*\s(\d+)$", r"take \1", name) if re.search(r"\s\d+$", name) else variant).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rest-only", action="store_true", help="only add the source rest directions to an existing index")
    ap.add_argument("--extra", type=Path, default=None,
                    help="folder of pose JSON made by fbx_to_pose_json.mjs (one subfolder per section, e.g. 'ASL E'), "
                         "for signs newer than the pack or missing from it; takes already in the pack are skipped")
    args = ap.parse_args()
    if args.rest_only:
        return add_rest_dirs(args.pack, args.out)
    sha = hashlib.sha256(args.pack.read_bytes()).hexdigest()
    catalog = {}
    if CATALOG.exists():
        for r in csv.DictReader(open(CATALOG, encoding="utf-8")):
            if r["status"] == "current":
                catalog[f"SG ASL {r['name']} {r['date']}"] = r
    z = zipfile.ZipFile(args.pack)
    files = sorted(n for n in z.namelist() if n.endswith(".json"))
    if args.limit:
        files = files[:args.limit]
    read = {n: (lambda n=n: z.read(n)) for n in files}
    if args.extra:
        in_pack = {re.sub(r"\s+(No Mesh Mixamo|Mixamo TPose)\.json$", "", n.split("/")[-1]) for n in files}
        for f in sorted(args.extra.glob("*/*.json")):
            if f.stem not in in_pack:
                name = f"extra/{f.parent.name}/{f.stem} Mixamo TPose.json"
                read[name] = (lambda f=f: f.read_bytes())
        files = sorted(read)
    args.out.mkdir(parents=True, exist_ok=True)
    clips, glosses, problems = {}, {}, []
    for i, name in enumerate(files):
        d = json.loads(read[name]())
        section = name.split("/")[1]
        stem = name.split("/")[-1]
        clip_id = re.sub(r"\s+(No Mesh Mixamo|Mixamo TPose)\.json$", "", stem)
        display = re.sub(r"^SG ASL ", "", re.sub(r"\s\d{4}-\d{1,2}-\d{1,2}$", "", clip_id))
        try:
            q, hands, rel, dropped = convert(d)
        except Exception as exc:                                # record and continue
            problems.append({"clip": clip_id, "error": type(exc).__name__ + ": " + str(exc)[:120]})
            continue
        a, b = active_span(rel)
        core = core_span(rel, (a, b))
        if b - a < 4:
            problems.append({"clip": clip_id, "error": "no raised-hand span"})
        raised = [(rel[a:b, k] > 0.2).mean() for k in (0, 1)]
        key = f"c{i:04d}"
        np.savez_compressed(args.out / f"{key}.npz", q=q, hands=hands, rel=rel, rest=rest_array(d))
        cat = catalog.get(clip_id, {})
        g, aliases, variant = gloss_of(display, section if section != "Fingerspelling" else "Fingerspelling")
        clips[key] = {"id": clip_id, "display": display, "gloss": g, "aliases": aliases, "variant": variant,
                      "section": section, "frames": int(q.shape[0]), "fps": FPS, "active": [a, b],
                      "core": [int(core[0]), int(core[1])],
                      "handsUsed": [k for k, r in zip(("left", "right"), raised) if r > 0.25],
                      "bindFramesDropped": dropped, "sourceSkeleton": d.get("skeleton"),
                      "audited": cat.get("audited", "no"), "folder": cat.get("folder", "")}
        # Bracketed notes are kept as metadata only: "Beat (Me)" is not the sign ME, and
        # "Assign (Give)" may not be GIVE. Only the main name is a lookup key.
        glosses.setdefault(g, []).append(key)
        if (i + 1) % 250 == 0:
            print(f"{i + 1}/{len(files)}", flush=True)
    # Prefer plain names, then the newest recording.
    for gl, keys in glosses.items():
        keys.sort(key=lambda k: (clips[k]["gloss"] != gl, bool(clips[k]["variant"]), clips[k]["id"][-10:]), reverse=False)
    index = {"version": "slg-motion-library/1", "fps": FPS, "bones": BONES, "frame": "Y up, character faces +Z",
             "encoding": "world-space rotation delta from the source T-pose, [x, y, z, w]",
             "source": {"name": "Studio Galt Sign Language Mocap Archive", "release": "2026-12-01", "pack": args.pack.name,
                        "sha256": sha, "licence": "CC0-1.0",
                        "extraFromFbx": sum(n.startswith("extra/") for n in files),
                        "url": "https://github.com/StudioGalt/Sign-Language-Mocap-Archive",
                        "provenance": "Xsens Link suit and StretchSense gloves; one hearing signer; isolated dictionary signs; "
                                      "no Deaf audit (catalog audited=no for all motions); no facial data in this pack"},
             "clips": clips, "glosses": glosses, "problems": problems}
    index["restEncoding"] = "per clip: unit bone directions of the source rest pose (bone -> child), canonical frame"
    (args.out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    fs = sorted(g[3:] for g in glosses if g.startswith("FS:"))
    nums = sorted((g[4:] for g in glosses if g.startswith("NUM:")), key=int)
    print(f"clips {len(clips)}, glosses {len(glosses)}, problems {len(problems)}, letters {fs}, numbers {nums}")


if __name__ == "__main__":
    sys.exit(main())
