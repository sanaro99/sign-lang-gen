"""Adapter: Studio Galt raw motion capture (mocap, CC0). The uncleaned takes behind the archive, A to Z.

The Studio Galt archive (see studio_galt.py) publishes cleaned signs alphabetically and has reached E. Its
"Raw Mocap" folder holds the recordings for the rest of the alphabet as well: about 13,900 names in
numbered batches, the same signer, the same Xsens Link suit and StretchSense gloves, all CC0. They have not
been cleaned by hand: glove noise, an occasional finger glitch, and sometimes a false start. They are still
measured motion, with real finger and wrist rotation, so they replace video-estimated clips (WLASL) word for
word. The cleaned archive stays first in the source order; raw takes play only where it has no sign.

Each raw name usually comes as two cuts: a plain one ("SG ASL Deaf_2328-2911.fbx": full skeleton with every
finger joint) and a "_frames_" re-cut ("SG ASL Deaf_frames_2794-3375.fbx": body only, no fingers). Only plain
cuts are used; a take without finger bones is listed under problems.

Data: tools/fetch_studio_galt_raw.py downloads the wanted plain cuts (git sparse checkout, nothing else of the
45 GB archive) and converts them to Mixamo pose JSON at 60 fps into motion-assets/studio-galt-raw/json/.

Picks (optional, motion-assets/studio-galt-raw/picks.json): {GLOSS: {"takes": [raw names, best first]}}. Where
Studio Galt recorded only a named sense ("Thank You", "Fall Down"), the pick makes that take play for the bare
word too (THANK, FALL), and its position orders the takes. Every take is also kept under its own name's gloss.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .base import ASSETS, Finish, SignSource, Take, bml

ROOT = ASSETS / "studio-galt-raw"
_CUT = re.compile(r"^SG ASL ?(?P<name>.*?)(?P<frames>_frames)?_(?P<a>\d+)-(?P<b>\d+)$")
FINGER_BONES = ("mixamorig:RightHandIndex1", "mixamorig:LeftHandIndex1")


def parse_cut(stem: str) -> dict | None:
    """'SG ASL Deaf World_4712-5472' -> {'name': 'Deaf World', 'frames_cut': False, 'start': 4712, 'end': 5472}."""
    m = _CUT.match(stem)
    if not m or not m["name"].strip():
        return None
    return {"name": re.sub(r"\s+", " ", m["name"]).strip(), "frames_cut": bool(m["frames"]),
            "start": int(m["a"]), "end": int(m["b"])}


def gloss_of(name: str) -> tuple[str, list[str], str]:
    """Raw take name -> (gloss, alias glosses, variant), with the same rules as the cleaned archive."""
    return bml.gloss_of(name, "Raw Mocap")


# After turning each take to face front (see face_front below), raw hands still sit lower than in the cleaned
# versions of the same takes (the forearm is less bent). A fixed swing of the upper arm and forearm (no twist),
# fitted on 279 raw/cleaned pairs from the archive's catalog, cut the hand-position error on 120 other pairs a
# little further. Facing front plus this swing: -20% (right hand) and -27% (left) against the raw takes as
# recorded. Hand and finger rotations are not touched. Applied whole, the lift pushed face-contact signs (THANK)
# into the face, so it fades out as the hand rises to the shoulder. See RAW-MOCAP.md.
ARM_FIX = {"upperarm_r": [0.0, 0.03394, -0.05537, 0.99789], "lowerarm_r": [0.0, 0.02416, 0.00223, 0.99971],
           "upperarm_l": [0.0, -0.05822, 0.08531, 0.99465], "lowerarm_l": [0.0, -0.02372, -0.00596, 0.9997]}


class StudioGaltRaw(SignSource):
    id = "studio-galt-raw"
    name = "Studio Galt Sign Language Mocap Archive, raw takes"
    kind = "mocap"
    licence = "CC0-1.0"
    credit = "Studio Galt Sign Language Mocap Archive (CC0), Raw Mocap folder"
    url = "https://github.com/StudioGalt/Sign-Language-Mocap-Archive/tree/main/Raw%20Mocap"
    provenance = ("Xsens Link suit and StretchSense gloves; one hearing signer; isolated dictionary signs; "
                  "uncleaned takes (glove noise, occasional false starts); no Deaf audit; no face data")
    key_prefix = "g"
    # Raw takes keep the signer's heading and lean in the capture room (torso turned 10 degrees on average;
    # cleaned signs 0.5), so face_front turns each take to face front. Then: lift sagging arms (ARM_FIX), keep
    # the hands as recorded (as for the cleaned archive: ~4% of takes are left-handed, and mirroring them lost
    # face contacts, e.g. DEAF no longer touched the ear), cut the end snaps, repair
    # finger joints that jump and come back, smooth glove tremor lightly, and leave out takes whose fingers still
    # jump after a stronger smoothing pass.
    finish = Finish(dominant=None, trim_snaps=True, despike_fingers=True, max_finger_step=90.0,
                    rescue_sigma=1.5, hand_sigma=1.0, face_front=True, arm_fix=ARM_FIX)

    def __init__(self, folder: Path = ROOT / "json", picks: Path | None = ROOT / "picks.json", limit: int = 0):
        self.folder, self.limit = Path(folder), limit
        self.picks = Path(picks) if picks else None

    def pick_map(self) -> dict[str, list[tuple[str, int]]]:
        """Raw take name -> [(gloss it was picked for, position among that gloss's takes)]."""
        out: dict[str, list[tuple[str, int]]] = {}
        if self.picks and self.picks.exists():
            for g, p in json.loads(self.picks.read_text(encoding="utf-8")).items():
                for i, name in enumerate(p.get("takes", [])):
                    out.setdefault(re.sub(r"\s+", " ", name).strip().lower(), []).append((g, i))
        return out

    def available(self) -> bool:
        return self.folder.is_dir() and any(self.folder.glob("*.json"))

    def takes(self):
        manifest = {}
        m = self.folder.parent / "manifest.json"
        if m.exists():
            manifest = {t["stem"]: t for t in json.loads(m.read_text(encoding="utf-8")).get("takes", [])}
        files = sorted(self.folder.glob("*.json"))
        if self.limit:
            files = files[:self.limit]
        picks = self.pick_map()
        for f in files:
            cut = parse_cut(f.stem)
            if cut is None:
                continue
            g, aliases, variant = gloss_of(cut["name"])
            info = manifest.get(f.stem, {})
            picked = picks.get(cut["name"].lower(), [])
            pos = min((i for _, i in picked), default=99)
            take = Take(clip_id=f.stem, gloss=g, display=cut["name"], aliases=aliases, variant=variant,
                        section="Raw Mocap", sort=(pos, bool(variant), cut["start"]),
                        also_for=sorted({pg for pg, _ in picked if pg != g}),
                        meta={"sourceSkeleton": "mixamo", "audited": "no", "rawFile": info.get("path", ""),
                              "cleaned": False})
            try:
                pose = json.loads(f.read_text(encoding="utf-8"))
            except ValueError as exc:
                take.error = f"unreadable pose JSON: {exc}"[:120]
                yield take
                continue
            if cut["frames_cut"] or not all(b in pose.get("bones", []) for b in FINGER_BONES):
                take.error = "no finger data (a _frames_ re-cut)"
            else:
                take.pose = pose
            yield take
