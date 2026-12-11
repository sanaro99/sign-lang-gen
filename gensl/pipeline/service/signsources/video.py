"""Video sources: motion estimated from ordinary sign videos (one signer, one sign per clip).

Steps per video:
  1. landmarks()  MediaPipe Holistic (tasks API, VIDEO mode) per frame: body (2D image + 3D), both hands (2D + 3D).
                  Cached as <cache>/<stem>.npz, so re-tuning steps 2-4 never re-reads the video.
  2. clean        short gaps (<= 8 frames) filled, light Gaussian smoothing.
  3. lift_arms    arms rebuilt from the 2D image positions (reliable across the picture) with depth from segment
                  length; the 3D body estimate only decides whether a joint is in front of or behind its parent.
                  MediaPipe's 3D body alone puts hands in the wrong place (too close to the body, wrong height).
  4. solve        bone rotations on a Mixamo template skeleton: each arm and finger bone turned to point along its
                  observed direction, the hand's roll set from the knuckle line. Body and head stay still.
The result is an ordinary Mixamo pose JSON, so the shared clean-up and library code treat it like mocap.

Quality: a take is kept only when every hand that is raised during the sign is actually tracked in most of
those frames (`min_hand_seen`), plus the shared finger-jump gate. Video hands are estimates: finger detail
is rougher than mocap and depth is guessed. Treat these clips as stand-ins until a mocap source covers the word.

Needs `mediapipe` and `opencv-python` (only for step 1), and the Holistic model file
(https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task)
at motion-assets/models/holistic_landmarker.task.
"""
from __future__ import annotations

import json
from itertools import pairwise
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .base import ASSETS, HERE, Finish, SignSource, Take

MODEL = ASSETS / "models/holistic_landmarker.task"
TEMPLATE = HERE / "data/mixamo_template.json"
KEYS = ("pose_landmarks", "pose_world_landmarks", "left_hand_landmarks", "left_hand_world_landmarks",
        "right_hand_landmarks", "right_hand_world_landmarks")
SIZES = {"pose_landmarks": 33, "pose_world_landmarks": 33}


# ---------------------------------------------------------------- 1. landmarks

def extract(path: Path, model: Path = MODEL, scale: float = 2.0) -> dict:
    """Run MediaPipe Holistic over a video. Returns {key: (frames, k, 3) float32 with NaN where not seen,
    'fps': float, 'size': (w, h)}. Small videos are upscaled first: hands in a 320x240 clip are tiny."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.HolisticLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)),
                                            running_mode=vision.RunningMode.VIDEO,
                                            min_hand_landmarks_confidence=0.3, min_pose_detection_confidence=0.3)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    size = (cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 4.0, cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 3.0)
    rows = {k: [] for k in KEYS}
    with vision.HolisticLandmarker.create_from_options(opts) as lm:
        i = 0
        while True:
            ok, im = cap.read()
            if not ok:
                break
            if scale != 1:
                im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            r = lm.detect_for_video(img, int(i * 1000 / fps))
            i += 1
            for k in KEYS:
                pts = getattr(r, k)
                rows[k].append(np.array([[p.x, p.y, p.z] for p in pts], np.float32) if pts else None)
    return pack(rows, fps, size)


def pack(rows: dict, fps: float, size) -> dict:
    """Per-frame lists (array or None) -> NaN-filled arrays."""
    out = {"fps": float(fps), "size": np.array(size, np.float32)}
    for k, lst in rows.items():
        n = SIZES.get(k, 21)
        a = np.full((len(lst), n, 3), np.nan, np.float32)
        for t, x in enumerate(lst):
            if x is not None:
                a[t] = x
        out[k] = a
    return out


def cached_landmarks(video: Path, cache: Path, model: Path = MODEL) -> dict:
    f = cache / (video.stem + ".npz")
    if f.exists():
        d = np.load(f)
        return {k: d[k] for k in d.files} | {"fps": float(d["fps"])}
    lm = extract(video, model)
    cache.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **lm)
    tmp.replace(f)
    return lm


def _extract_job(args):
    video, cache, model = args
    try:
        cached_landmarks(Path(video), Path(cache), Path(model))
        return None
    except Exception as exc:                                  # reported, the video is skipped
        return f"{video}: {type(exc).__name__}: {exc}"


def extract_all(videos: list[Path], cache: Path, model: Path = MODEL, jobs: int = 4, log=print) -> list[str]:
    """Fill the landmark cache for many videos in parallel. Returns error lines."""
    todo = [(str(v), str(cache), str(model)) for v in videos if not (cache / (v.stem + ".npz")).exists()]
    errors = []
    with Pool(jobs) as pool:
        for i, err in enumerate(pool.imap_unordered(_extract_job, todo, chunksize=2)):
            if err:
                errors.append(err)
            if (i + 1) % 100 == 0:
                log(f"landmarks: {i + 1}/{len(todo)}")
    return errors


# ---------------------------------------------------------------- 2. clean

def fill(X: np.ndarray, max_gap: int = 8):
    """Linear fill of gaps up to max_gap frames. Returns (filled copy, mask of frames with data)."""
    X = X.copy()
    m = ~np.isnan(X).any(axis=(1, 2))
    idx = np.flatnonzero(m)
    filled = m.copy()
    for a, b in pairwise(idx):
        if 1 < b - a <= max_gap + 1:
            for t in range(a + 1, b):
                u = (t - a) / (b - a)
                X[t] = X[a] * (1 - u) + X[b] * u
                filled[t] = True
    return X, filled


def hold(X: np.ndarray, mask: np.ndarray):
    """Fill every frame without data with the nearest frame that has it (before or after). Used for hand shapes:
    a hand that drops out of tracking keeps its last shape instead of snapping to the rest pose and back."""
    idx = np.flatnonzero(mask)
    if not idx.size:
        return X, mask
    near = idx[np.clip(np.searchsorted(idx, np.arange(len(X))), 0, len(idx) - 1)]
    prev = idx[np.clip(np.searchsorted(idx, np.arange(len(X))) - 1, 0, len(idx) - 1)]
    pick = np.where(np.abs(prev - np.arange(len(X))) < np.abs(near - np.arange(len(X))), prev, near)
    return X[pick], np.ones(len(X), bool)


def median(X: np.ndarray, mask: np.ndarray, half: int = 2) -> np.ndarray:
    """Running median over 2*half+1 frames (frames with data only). Removes one- and two-frame tracking glitches,
    such as a hand fit that flips palm and back for a frame, which smoothing would only smear."""
    Y = X.copy()
    for t in np.flatnonzero(mask):
        lo, hi = max(0, t - half), min(len(X), t + half + 1)
        win = X[lo:hi][mask[lo:hi]]
        if len(win) >= 3:
            Y[t] = np.median(win, axis=0)
    return Y


def smooth(X: np.ndarray, mask: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    r = int(3 * sigma)
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    Y = X.copy()
    for t in np.flatnonzero(mask):
        lo, hi = max(0, t - r), min(len(X), t + r + 1)
        ww = w[lo - t + r: hi - t + r] * mask[lo:hi]
        Y[t] = np.tensordot(ww / ww.sum(), np.nan_to_num(X[lo:hi]), 1)
    return Y


# ---------------------------------------------------------------- 3. lift arms

UPPER_ARM, FOREARM = 0.95, 0.75  # shoulder to elbow, elbow to wrist, in shoulder widths (landmark to landmark)


def lift_arms(world: np.ndarray, img: np.ndarray, mask: np.ndarray, hand2: dict) -> np.ndarray:
    """Rebuild shoulder -> elbow -> wrist from the image.

    world: (n, 33, 3) MediaPipe 3D body; img: (n, 33, 3) image landmarks with x already scaled by the aspect
    ratio; hand2: {'L'|'R': ((n, 21, 3) image hand landmarks, mask)}. Lengths are in shoulder widths: each
    segment is at least a typical adult proportion (upper arm 0.95, forearm 0.75; signers often keep the elbow
    pointed at the camera for the whole clip, so the image never shows the full length) or its longest image
    length (90th percentile) if that is longer. Depth is sqrt(L^2 - projected^2), signed like the 3D estimate.
    The wrist comes from the hand tracker when it has the hand."""
    out = world.copy()
    k = np.nanmedian(np.linalg.norm(world[mask][:, 11] - world[mask][:, 12], axis=-1))   # shoulder width, 3D
    sw = np.nanmedian(np.linalg.norm(img[mask][:, 11, :2] - img[mask][:, 12, :2], axis=-1))
    if not sw > 0:
        return out
    I = img[..., :2] / sw
    for (sh, el, wr), s in (((11, 13, 15), "L"), ((12, 14, 16), "R")):
        H, hm = hand2.get(s, (None, None))
        W2 = I[:, wr].copy()
        if H is not None:
            W2[hm] = H[hm, 0, :2] / sw
        up2, fo2 = I[:, el] - I[:, sh], W2 - I[:, el]
        Lu = max(np.nanpercentile(np.linalg.norm(up2[mask], axis=-1), 90), UPPER_ARM)
        Lf = max(np.nanpercentile(np.linalg.norm(fo2[mask], axis=-1), 90), FOREARM)
        for t in np.flatnonzero(mask):
            p = out[t, sh]
            for a, b, d2, L in ((sh, el, up2[t], Lu), (el, wr, fo2[t], Lf)):
                n2 = np.linalg.norm(d2)
                if n2 > L:
                    d2, n2 = d2 * L / n2, L
                dz = np.sqrt(L * L - n2 * n2) * np.sign(world[t, b, 2] - world[t, a, 2] or -1.0)
                p = p + np.array([d2[0], d2[1], dz]) * k
                out[t, b] = p
    return out


# ---------------------------------------------------------------- 4. solve

def qmul(a, b):
    x1, y1, z1, w1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    x2, y2, z2, w2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], -1)


def qinv(q):
    return q * np.array([-1, -1, -1, 1.0])


def qrot(q, v):
    u, w = q[..., :3], q[..., 3:4]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def swing(a, b):
    """Shortest rotation taking direction a onto direction b."""
    a, b = unit(a), unit(b)
    c, d = np.cross(a, b), float(np.dot(a, b))
    if d < -0.999999:
        ax = unit(np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0]))
        return np.array([*ax, 0.0])
    q = np.array([*c, 1 + d])
    return q / np.linalg.norm(q)


def about(axis, ang):
    return np.array([*(unit(axis) * np.sin(ang / 2)), np.cos(ang / 2)])


def twist_to(q_world, d, s_local, s_obs):
    """Extra turn about d so the bone-local secondary vector s_local (carried by q_world) lines up with s_obs."""
    p = lambda v: unit(v - d * np.dot(v, d))
    a, b = p(qrot(q_world, s_local)), p(s_obs)
    return qmul(about(d, np.arctan2(np.dot(np.cross(a, b), d), np.dot(a, b))), q_world)


FINGERS = {"Thumb": (1, 2, 3, 4), "Index": (5, 6, 7, 8), "Middle": (9, 10, 11, 12), "Ring": (13, 14, 15, 16),
           "Pinky": (17, 18, 19, 20)}
# MediaPipe axes (x right in the image, y down, z away from the camera) -> canonical (Y up, signer faces +Z,
# +X is the signer's left, which is the image's right)
MP2C = np.array([1.0, -1.0, -1.0])
MAX_BEND = np.radians(115)     # middle and end finger joints bend towards the palm at most this far
MAX_BACK = np.radians(25)      # and back at most this far


class Template:
    """A Mixamo skeleton (bones, parents, rest locals) the solved rotations are expressed on."""

    def __init__(self, path: Path = TEMPLATE):
        t = json.loads(Path(path).read_text(encoding="utf-8"))
        self.bones, self.parents, self.rest = t["bones"], t["parents"], t["rest"]
        self.idx = {b: i for i, b in enumerate(self.bones)}
        n = len(self.bones)
        self.rq, self.rp = [None] * n, [None] * n
        for i, b in enumerate(self.bones):
            q0, t0, p = np.array(self.rest[b]["q"]), np.array(self.rest[b]["t"]), self.parents[i]
            if p < 0:
                self.rq[i], self.rp[i] = q0, t0
            else:
                self.rq[i], self.rp[i] = qmul(self.rq[p], q0), self.rp[p] + qrot(self.rq[p], t0)
        P = lambda b: self.rp[self.idx["mixamorig:" + b]]
        up = unit(P("Neck") - P("Hips"))
        fwd = (P("RightHandThumb1") - P("RightHand")) + (P("LeftHandThumb1") - P("LeftHand"))
        fwd = unit(fwd - up * np.dot(fwd, up))
        self.M = np.stack([np.cross(up, fwd), up, fwd])     # template -> canonical (rows)

        # knuckle line (index -> pinky, across the hand) at rest, square to each middle/end finger bone: the axis
        # those joints bend about
        # Rest direction of each bone (towards its child). Some finger-tip end points in the template sit at odd
        # angles (up to 150 degrees off the finger); a tip more than 60 degrees off its parent segment is replaced
        # by the parent segment's direction.
        self.dir = {}
        for i, b in enumerate(self.bones):
            kids = [j for j, p in enumerate(self.parents) if p == i]
            if kids:
                self.dir[b] = self.rp[kids[0]] - self.rp[i]
        for i, b in enumerate(self.bones):
            p = self.parents[i]
            if (b in self.dir and p >= 0 and self.bones[p] in self.dir and "Hand" in b and b[-1] == "3"
                    and np.dot(unit(self.dir[b]), unit(self.dir[self.bones[p]])) < np.cos(np.radians(60))):
                self.dir[b] = unit(self.dir[self.bones[p]]) * np.linalg.norm(self.dir[b])
        self.hinge, self.flex = {}, {}
        for side, sign in (("Left", -1.0), ("Right", 1.0)):
            across = P(f"{side}HandIndex1") - P(f"{side}HandPinky1")
            for f in ("Index", "Middle", "Ring", "Pinky"):
                for k in (2, 3):
                    b = f"mixamorig:{side}Hand{f}{k}"
                    along = unit(self.dir[b])
                    self.hinge[b] = unit(across - along * np.dot(across, along))
                    # bend towards the palm is positive about this axis for the right hand on this template
                    # (measured on WLASL: fingers bend that way far more often), negative for the mirrored left
                    self.flex[b] = sign

    def to_template(self, v):
        return self.M.T @ v


def solve(frames: list[dict], tpl: Template, trace: dict | None = None) -> dict:
    """frames: per frame {'pose': (33, 3) or None, 'L'/'R': (21, 3) or None}, canonical axes.
    Returns {bone: [local quaternion per frame]}."""
    B, I = tpl.bones, tpl.idx
    out = {b: [] for b in B}
    last_bend: dict[str, float] = {}
    for fr in frames:
        wq = [None] * len(B)
        for i, b in enumerate(B):
            p = tpl.parents[i]
            wq[i] = tpl.rq[i] if p < 0 else qmul(wq[p], np.array(tpl.rest[b]["q"]))
            name = b.split(":")[1]
            side = "Left" if name.startswith("Left") else "Right" if name.startswith("Right") else None
            if side is None:
                continue
            pose, hand = fr.get("pose"), fr.get(side[0])
            ps = {"Left": (11, 13, 15), "Right": (12, 14, 16)}[side]
            obs = sec = child = None
            if name == side + "Arm" and pose is not None:
                obs, child = pose[ps[1]] - pose[ps[0]], side + "ForeArm"
            elif name == side + "ForeArm" and pose is not None:
                obs, child = pose[ps[2]] - pose[ps[1]], side + "Hand"
            elif name == side + "Hand" and hand is not None:
                obs, child = hand[9] - hand[0], side + "HandMiddle1"
                sec = (hand[5] - hand[17],
                       tpl.rp[I[f"mixamorig:{side}HandIndex1"]] - tpl.rp[I[f"mixamorig:{side}HandPinky1"]])
            elif hand is not None:
                for f, ix in FINGERS.items():
                    for k in (1, 2, 3):
                        if name == f"{side}Hand{f}{k}":
                            obs, child = hand[ix[k]] - hand[ix[k - 1]], f"{side}Hand{f}{k + 1}"
            if obs is None:
                continue
            seg = tpl.dir.get(b) if b in tpl.hinge else None
            if seg is None:
                seg = tpl.rp[I["mixamorig:" + child]] - tpl.rp[i]
            rest_dir = qrot(qmul(wq[i], qinv(tpl.rq[i])), seg)
            d = unit(tpl.to_template(obs))
            hinge = tpl.hinge.get(b)
            if hinge is not None:
                # middle and end finger joints only bend: turn about the knuckle line, never twist
                h = unit(qrot(qmul(wq[tpl.parents[i]], qinv(tpl.rq[tpl.parents[i]])), hinge))
                r, dp = unit(rest_dir - h * np.dot(rest_dir, h)), d - h * np.dot(d, h)
                if np.linalg.norm(dp) < 0.3:                 # pointing along the hinge: no reliable bend
                    ang = last_bend.get(b, 0.0)
                else:
                    dp = unit(dp)
                    ang = float(np.arctan2(np.dot(np.cross(r, dp), h), np.dot(r, dp)))
                    sg = tpl.flex[b]
                    ang = sg * float(np.clip(sg * ang, -MAX_BACK, MAX_BEND))
                last_bend[b] = ang
                if trace is not None:
                    trace.setdefault(b, []).append(ang)
                wq[i] = qmul(about(h, ang), wq[i])
                continue
            q = qmul(swing(rest_dir, d), wq[i])
            if sec is not None:
                q = twist_to(q, d, qrot(qinv(tpl.rq[i]), sec[1]), tpl.to_template(sec[0]))
            wq[i] = q
        for i, b in enumerate(B):
            p = tpl.parents[i]
            loc = wq[i] if p < 0 else qmul(qinv(wq[p]), wq[i])
            out[b].append(loc / np.linalg.norm(loc))
    return out


# ---------------------------------------------------------------- landmarks -> pose JSON + quality

def smooth_rotations(q: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Gaussian smoothing of a quaternion track (n, 4): signs aligned to the previous frame, weighted average,
    renormalised. Fine for neighbouring frames, which are never far apart after alignment."""
    q = q.copy()
    for t in range(1, len(q)):
        if np.dot(q[t], q[t - 1]) < 0:
            q[t] = -q[t]
    r = int(3 * sigma)
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    out = np.empty_like(q)
    for t in range(len(q)):
        lo, hi = max(0, t - r), min(len(q), t + r + 1)
        v = np.tensordot(w[lo - t + r: hi - t + r], q[lo:hi], 1)
        out[t] = v / np.linalg.norm(v)
    return out


def hand_tracking(lm: dict) -> dict:
    """How well each hand was tracked while it was raised. A hand counts as raised in a frame when the body
    tracker puts its wrist above the middle of the chest (shoulder line + 1 shoulder width in the image)."""
    img = lm["pose_landmarks"]
    sw = np.linalg.norm(img[:, 11, :2] - img[:, 12, :2], axis=-1)
    chest = img[:, [11, 12], 1].mean(axis=1) + sw          # NaN (not raised) where the body was not found
    out = {}
    for s, wr, key in (("L", 15, "left_hand_landmarks"), ("R", 16, "right_hand_landmarks")):
        with np.errstate(invalid="ignore"):
            raised = img[:, wr, 1] < chest
        seen = ~np.isnan(lm[key]).any(axis=(1, 2))
        out[s] = {"raised": float(raised.mean()) if len(raised) else 0.0,
                  "seen": float(seen[raised].mean()) if raised.any() else 0.0}
    return out


def to_pose(lm: dict, tpl: Template, clip_id: str) -> dict:
    """Cached landmarks -> Mixamo pose JSON (hips fixed at the template's rest)."""
    aspect = float(lm["size"][0] / lm["size"][1]) if "size" in lm else 4 / 3
    world, pm = fill(lm["pose_world_landmarks"])
    if not pm.any():
        raise ValueError("no body found in the video")
    world = smooth(world, pm)
    img, _ = fill(lm["pose_landmarks"])
    img = smooth(img, pm)
    img[..., 0] *= aspect
    hand2, hand3 = {}, {}
    for s, side in (("L", "left"), ("R", "right")):
        X, m = fill(lm[f"{side}_hand_landmarks"])
        X = smooth(X, m)
        X[..., 0] *= aspect
        hand2[s] = (X, m)
        Y, m3 = fill(lm[f"{side}_hand_world_landmarks"])
        hand3[s] = hold(smooth(median(Y, m3), m3), m3)
    world = lift_arms(world, img, pm, hand2)
    world, pm = hold(world, pm)            # frames without a body keep the nearest pose, not the template's A-pose
    n = len(world)
    frames = [{"pose": world[t] * MP2C if pm[t] else None,
               **{s: hand3[s][0][t] * MP2C if hand3[s][1][t] else None for s in "LR"}} for t in range(n)]
    loc = solve(frames, tpl)
    for b in tpl.bones:                     # hands and fingers: a turn the tracker makes in one frame is spread
        if "Hand" in b:                     # over a few (a real hand cannot flip 150 degrees in 1/25 s)
            loc[b] = smooth_rotations(np.array(loc[b]))
    fps = float(lm["fps"])
    return {"id": clip_id, "skeleton": "mixamo", "yup": True, "fps": fps, "frames": n,
            "duration": (n - 1) / fps, "bones": tpl.bones, "parents": tpl.parents, "rest": tpl.rest,
            "hips_pos": list(tpl.rest[tpl.bones[0]]["t"]) * n,
            "quats": {b: [round(float(v), 5) for q in loc[b] for v in q] for b in tpl.bones}}


class VideoSource(SignSource):
    """Base for any collection of single-sign videos. Subclasses implement videos() -> [(path, gloss, meta)]."""
    kind = "video"
    min_hand_seen = 0.6        # a raised hand must be tracked in at least this share of its raised frames
    min_raised = 0.15          # a hand raised for less than this share of the clip is treated as resting

    def __init__(self, cache: Path, model: Path = MODEL, jobs: int = 4, limit: int = 0):
        self.cache, self.model, self.jobs, self.limit = Path(cache), Path(model), jobs, limit
        self.finish = Finish(dominant="right", trim_snaps=True, despike_fingers=True, max_finger_step=90.0,
                             rescue_sigma=1.5)

    def videos(self) -> list[tuple[Path, str, dict]]:
        raise NotImplementedError

    def quality(self, lm: dict) -> tuple[str, dict]:
        """('' or reason to leave the take out, tracking numbers)."""
        tr = hand_tracking(lm)
        raised = [s for s in "LR" if tr[s]["raised"] >= self.min_raised]
        if not raised:
            return "no hand raised", tr
        bad = [s for s in raised if tr[s]["seen"] < self.min_hand_seen]
        if bad:
            worst = min(tr[s]["seen"] for s in bad)
            return f"hand tracked in only {worst:.0%} of the frames where it is raised", tr
        return "", tr

    def takes(self):
        items = self.videos()
        if self.limit:
            items = items[:self.limit]
        errors = extract_all([p for p, _, _ in items], self.cache, self.model, self.jobs)
        failed = {e.split(": ")[0] for e in errors}
        tpl = Template()
        for path, gloss, meta in items:
            take = Take(clip_id=path.stem, gloss=gloss, display=gloss.replace("-", " ").title(), section=self.name,
                        meta=dict(meta))
            if str(path) in failed:
                take.error = "landmark extraction failed"
                yield take
                continue
            lm = cached_landmarks(path, self.cache, self.model)
            reason, tr = self.quality(lm)
            take.meta["handTracking"] = {s: {k: round(v, 2) for k, v in d.items()} for s, d in tr.items()}
            if reason:
                take.error = reason
            else:
                try:
                    take.pose = to_pose(lm, tpl, path.stem)
                except Exception as exc:
                    take.error = type(exc).__name__ + ": " + str(exc)[:120]
            yield take
