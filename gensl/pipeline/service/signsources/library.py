"""Build Bruce's motion library (motion-assets/library) from any number of sign sources.

Each take goes through the same steps (finish): pose JSON -> library encoding (build_motion_library.convert)
-> trim end snaps -> repair finger glitches -> mirror to one dominant hand -> quality gates. Kept takes are
stored as <key>.npz; index.json lists every clip with its source, and for each gloss the clips that can play
it, best first: sources in priority order, then each source's own order. The player uses the first one.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from .base import Finish, SignSource, Take, bml
from .cleanup import despike_fingers, dominant_side, max_finger_step, mirror, smooth_hands, trim_snaps

LEGACY_SOURCE = "studio-galt"          # clips written before sources were tagged


def finish(take: Take, policy: Finish):
    """Take -> (arrays, clip meta), or a reason string when the take is left out."""
    if take.error or (take.pose is None and take.motion is None):
        return take.error or "no motion"
    q, hands, rel, dropped = (*take.motion[:3], 0) if take.motion else bml.convert(take.pose)
    turned = 0.0
    if policy.face_front:
        q, hands, rel, turned = face_front(q, hands, rel)
    if policy.arm_fix:
        q = fix_arms(q, policy.arm_fix, rel)
    snapped = (0, 0)
    if policy.trim_snaps:
        q, hands, rel, snapped = trim_snaps(q, hands, rel)
    repaired = despike_fingers(q, bml.BONES) if policy.despike_fingers else 0
    if policy.hand_sigma:
        smooth_hands(q, bml.BONES, policy.hand_sigma)
    a, b = bml.active_span(rel)
    if b - a < 4:
        return "no raised-hand span"
    rest = take.motion[3] if take.motion else bml.rest_array(take.pose)
    mirrored = policy.dominant is not None and dominant_side(hands, (a, b), rel) != policy.dominant
    if mirrored:
        q, hands, rel, rest = mirror(q, hands, rel, rest, bml.BONES)
    # motion a source built itself is the sign and nothing else: no raise or return to cut off
    core = (a, b) if take.motion else bml.core_span(rel, (a, b))
    worst = max_finger_step(q, bml.BONES, core)
    rescued = False
    if policy.max_finger_step is not None and worst > policy.max_finger_step and policy.rescue_sigma:
        before = worst
        smooth_hands(q, bml.BONES, policy.rescue_sigma)
        worst = max_finger_step(q, bml.BONES, core)
        rescued = worst <= policy.max_finger_step and before
    if policy.max_finger_step is not None and worst > policy.max_finger_step:
        return f"finger glitch: a joint jumps {worst:.0f} degrees in one frame"
    raised = [(rel[a:b, k] > 0.2).mean() for k in (0, 1)]
    meta = {"frames": int(q.shape[0]), "fps": bml.FPS, "active": [a, b], "core": [int(core[0]), int(core[1])],
            "handsUsed": [h for h, r in zip(("left", "right"), raised) if r > 0.25], "bindFramesDropped": dropped,
            "snapFramesTrimmed": list(snapped), "fingerFramesRepaired": repaired, "maxFingerStepDeg": round(worst, 1),
            "mirrored": bool(mirrored)}
    if rescued:
        meta["handsSmoothedFromDeg"] = round(float(rescued), 1)
    if policy.hand_sigma:
        meta["handsSmoothedSigma"] = policy.hand_sigma
    if policy.arm_fix:
        meta["armFix"] = True
    if policy.face_front:
        meta["turnedToFrontDeg"] = round(turned, 1)
    return (q, hands, rel, rest), meta


def face_front(q: np.ndarray, hands: np.ndarray, rel: np.ndarray, bone: str = "spine_01"):
    """Undo the take's average torso turn and lean (`bone`'s mean world rotation over the raised-hand frames).

    Raw recordings keep the signer's heading and lean in the capture room; cleaned signs face front. Every
    stored rotation is a world-space delta, so turning the whole take is m^-1 * delta for every bone; the
    torso's own movement around its average stays. Returns (q, hands, rel, degrees turned)."""
    a, b = bml.active_span(rel)
    t = q[a:b, bml.BONES.index(bone)].astype(np.float64)
    if not len(t):
        return q, hands, rel, 0.0
    t = t * np.where((t @ t[0])[:, None] < 0, -1.0, 1.0)
    m = t.mean(0)
    m /= np.linalg.norm(m)
    inv = m * np.array([-1.0, -1.0, -1.0, 1.0])
    q = bml.qmul(np.broadcast_to(inv, q.shape), q.astype(np.float64)).astype(q.dtype)
    turned_h = bml.qrot(np.broadcast_to(inv, hands.shape[:-1] + (4,)), hands.astype(np.float64)).astype(hands.dtype)
    rel = (rel + (turned_h[..., 1] - hands[..., 1])).astype(rel.dtype)
    return q, turned_h, rel, float(np.degrees(2 * np.arccos(min(1.0, abs(m[3])))))


def fix_arms(q: np.ndarray, fix: dict, rel: np.ndarray | None = None, full_below: float = 0.5,
             none_above: float = 0.85) -> np.ndarray:
    """Turn the listed bones by a fixed rotation in their rest frame: delta(t) * fix. Child bones keep their own
    world rotation, so a turned forearm moves the hand without changing the hand's orientation.

    With `rel` (frames x [left, right] hand height, hips-to-neck = 1), the turn fades with that side's hand
    height: whole below `full_below`, none above `none_above` (shoulder height). Signs made at the face or head
    keep their recorded contact; only hands that sag below the chest are lifted."""
    q = q.copy()
    for bone, f in fix.items():
        j = bml.BONES.index(bone)
        f = np.asarray(f, np.float64)
        if rel is None:
            w = np.ones(len(q))
        else:
            h = rel[:, 0 if bone.endswith("_l") else 1].astype(np.float64)
            w = np.clip((none_above - h) / (none_above - full_below), 0.0, 1.0)
        # nlerp from no turn to the whole turn
        g = np.zeros((len(q), 4))
        g[:, :3] = w[:, None] * f[None, :3] * np.sign(f[3] or 1.0)
        g[:, 3] = 1 - w + w * abs(f[3])
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        q[:, j] = bml.qmul(q[:, j].astype(np.float64), g).astype(q.dtype)
    return q


def _empty_index() -> dict:
    return {"version": "slg-motion-library/1", "fps": bml.FPS, "bones": bml.BONES, "frame": "Y up, character faces +Z",
            "encoding": "world-space rotation delta from the source T-pose, [x, y, z, w]",
            "restEncoding": "per clip: unit bone directions of the source rest pose (bone -> child), canonical frame",
            "clips": {}, "glosses": {}, "problems": [], "sources": [], "sourceOrder": []}


def source_of(key: str, clip: dict) -> str:
    return clip.get("source") or LEGACY_SOURCE


def _sort(clip: dict) -> tuple:
    if "sort" in clip:
        return tuple(clip["sort"])
    return (bool(clip.get("variant")), clip.get("id", "")[-10:])     # clips written before sources were tagged


def order_glosses(index: dict) -> None:
    """Rebuild index['glosses']: every clip under its gloss, best first.

    A clip can also be listed under the glosses in its `alsoFor` (a sense picked by hand, e.g. the take named
    "Thank You" for THANK). Within a source, clips named for the gloss come before such picks."""
    rank = {s: i for i, s in enumerate(index.get("sourceOrder", []))}
    glosses: dict[str, list] = {}
    for k, c in index["clips"].items():
        glosses.setdefault(c["gloss"], []).append(k)
        for g in c.get("alsoFor", []):
            if g != c["gloss"] and k not in glosses.get(g, []):
                glosses.setdefault(g, []).append(k)
    for g, keys in glosses.items():
        keys.sort(key=lambda k: (rank.get(source_of(k, index["clips"][k]), len(rank)),
                                 index["clips"][k]["gloss"] != g, _sort(index["clips"][k]), k))
    index["glosses"] = dict(sorted(glosses.items()))


def build(sources: Iterable[SignSource], out: Path, order: list[str], keep_others: bool = True,
          log: Callable[[str], None] = print) -> dict:
    """(Re)build the clips of `sources` in the library at `out`.

    keep_others: clips from sources not listed stay as they are (rebuild one source without touching the
    rest). `order` is the full priority list of source ids, best first."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "index.json"
    index = json.loads(path.read_text(encoding="utf-8")) if keep_others and path.exists() else _empty_index()
    for key, val in _empty_index().items():
        index.setdefault(key, val)
    sources = list(sources)
    for s in sources:
        s.check()
    ids = {s.id for s in sources}
    for k in [k for k, c in index["clips"].items() if source_of(k, c) in ids]:
        del index["clips"][k]
        (out / f"{k}.npz").unlink(missing_ok=True)
    index["problems"] = [p for p in index["problems"] if p.get("source", LEGACY_SOURCE) not in ids]
    index["sourceOrder"] = list(order)
    descr = {s["id"]: s for s in index["sources"] if "id" in s}
    for src in sources:
        policy = src.finish
        added, problems, n = 0, [], 0
        for i, take in enumerate(src.takes()):
            n += 1
            try:
                res = finish(take, policy)
            except Exception as exc:                         # record and continue
                res = type(exc).__name__ + ": " + str(exc)[:120]
            if isinstance(res, str):
                problems.append({"clip": take.clip_id, "gloss": take.gloss, "error": res, "source": src.id})
                continue
            (q, hands, rel, rest), meta = res
            key = f"{src.key_prefix}{i:04d}"
            np.savez_compressed(out / f"{key}.npz", q=q, hands=hands, rel=rel, rest=rest)
            index["clips"][key] = {"id": take.clip_id, "display": take.display or take.gloss, "gloss": take.gloss,
                                   "aliases": take.aliases, "variant": take.variant, "section": take.section,
                                   **meta, "sort": list(take.sort), "source": src.id, "sourceKind": src.kind,
                                   **({"alsoFor": list(take.also_for)} if take.also_for else {}), **take.meta}
            added += 1
            if n % 250 == 0:
                log(f"{src.id}: {n} takes read, {added} kept")
        index["problems"] += problems
        descr[src.id] = src.describe(clips=added, leftOut=len(problems))
        log(f"{src.id}: kept {added} of {n} takes ({len(problems)} left out)")
    index["sources"] = [descr[s] for s in order if s in descr] + [d for s, d in descr.items() if s not in order]
    if LEGACY_SOURCE in descr:                               # the player reports index['source']
        index["source"] = descr[LEGACY_SOURCE]
    index.setdefault("source", index["sources"][0] if index["sources"] else {})
    order_glosses(index)
    path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    return index
