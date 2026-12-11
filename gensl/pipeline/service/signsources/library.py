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
    if take.error or take.pose is None:
        return take.error or "no motion"
    q, hands, rel, dropped = bml.convert(take.pose)
    snapped = (0, 0)
    if policy.trim_snaps:
        q, hands, rel, snapped = trim_snaps(q, hands, rel)
    repaired = despike_fingers(q, bml.BONES) if policy.despike_fingers else 0
    a, b = bml.active_span(rel)
    if b - a < 4:
        return "no raised-hand span"
    rest = bml.rest_array(take.pose)
    mirrored = policy.dominant is not None and dominant_side(hands, (a, b), rel) != policy.dominant
    if mirrored:
        q, hands, rel, rest = mirror(q, hands, rel, rest, bml.BONES)
    core = bml.core_span(rel, (a, b))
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
    return (q, hands, rel, rest), meta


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
    """Rebuild index['glosses']: every clip under its gloss, best first."""
    rank = {s: i for i, s in enumerate(index.get("sourceOrder", []))}
    glosses: dict[str, list] = {}
    for k, c in index["clips"].items():
        glosses.setdefault(c["gloss"], []).append(k)
    for keys in glosses.values():
        keys.sort(key=lambda k: (rank.get(source_of(k, index["clips"][k]), len(rank)),
                                 _sort(index["clips"][k]), k))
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
                                   **take.meta}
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
