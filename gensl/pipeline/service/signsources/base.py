"""The layer between raw sign data and Bruce's motion library.

Every place signs come from (a motion-capture archive, a folder of sign videos, ...) gets one adapter: a
`SignSource` subclass. An adapter only knows how to read its own data and turn each sign into a `Take`: a gloss
plus a Mixamo-skeleton pose JSON (the layout `tools/fbx_to_pose_json.mjs` writes and the Studio Galt pack ships).
Everything after that is shared (`library.build`): conversion to the library's skeleton-neutral encoding,
clean-up, mirroring to one dominant hand, quality gates, and the order in which sources win when several have
the same sign. Adding a source means writing one adapter; nothing in the player changes.

Source kinds:
  mocap  recorded motion capture (bones measured directly). Best hands.
  video  motion estimated from ordinary video with MediaPipe (`signsources.video`). Covers far more words, but
         hands and depth are estimates: lower quality, gated harder.
  described  built from a written description plus a recording (`signsources.described`).
"""
from __future__ import annotations

import importlib.util
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVICE = HERE.parent
PIPELINE = SERVICE.parent
ASSETS = PIPELINE / "motion-assets"

_spec = importlib.util.spec_from_file_location("build_motion_library", SERVICE / "tools" / "build_motion_library.py")
bml = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bml)


@dataclass
class Take:
    """One recording of one sign, as a source delivers it."""
    clip_id: str                       # unique within the source, stable across runs (file name, catalog id)
    gloss: str                         # lookup key, upper case, words joined by "-"
    pose: dict | None = None           # Mixamo pose JSON; None when the source could not read the take
    motion: tuple | None = None        # or the finished arrays (q, hands, rel, rest), for sources that build motion themselves
    display: str = ""
    aliases: list[str] = field(default_factory=list)
    variant: str = ""
    section: str = ""
    sort: tuple = ()                   # order among this source's takes of the same gloss (lower plays first)
    meta: dict = field(default_factory=dict)       # extra per-clip fields kept in the index
    also_for: list[str] = field(default_factory=list)  # other glosses this take may play (a sense picked by hand)
    error: str = ""                    # why the take is unusable (then it is listed under problems)


@dataclass
class Finish:
    """How the shared clean-up treats a source's takes (see library.finish)."""
    dominant: str | None = "right"     # mirror takes signed with the other hand; None keeps them as recorded
    trim_snaps: bool = True            # cut end-of-take snaps back to the rest pose
    despike_fingers: bool = True       # repair finger joints that jump and come straight back
    max_finger_step: float | None = 90.0   # leave out takes whose fingers still jump this far in one frame (deg)
    rescue_sigma: float | None = None      # before leaving a take out, smooth its hands this much (frames) and retry
    hand_sigma: float | None = None        # always smooth hands and fingers this much (frames at 30 fps): glove tremor
    face_front: bool = False               # turn the whole take so the torso faces front, upright on average
    arm_fix: dict | None = None            # bone -> [x, y, z, w] turn applied in the bone's rest frame (delta * fix),
                                           # before mirroring: a fixed correction learned for one source's arms


class SignSource:
    """Base adapter. Subclasses set the class fields and implement takes()."""
    id: str = ""                       # short id stored on every clip, e.g. "studio-galt"
    name: str = ""
    kind: str = "mocap"                # "mocap", "video" or "described"
    licence: str = ""                  # SPDX id or plain text; "non-commercial" sources must be swapped before sale
    commercial_ok: bool = True
    credit: str = ""
    url: str = ""
    provenance: str = ""
    key_prefix: str = ""               # clip keys are prefix + 4 digits, e.g. c0001
    finish = Finish()

    def available(self) -> bool:
        """True when this machine has the source's data."""
        return True

    def check(self) -> None:
        """Raise when the source's data cannot be read. Called before its old clips are removed from the library."""

    def takes(self) -> Iterator[Take]:
        raise NotImplementedError

    def describe(self, **extra) -> dict:
        d = {"id": self.id, "name": self.name, "kind": self.kind, "licence": self.licence,
             "commercialUse": self.commercial_ok, "credit": self.credit, "url": self.url, "provenance": self.provenance}
        d.update(extra)
        return d
