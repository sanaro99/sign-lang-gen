"""Adapter: Studio Galt Sign Language Mocap Archive (mocap, CC0). About 2,100 signs, mostly A-D so far.

Reads the archive's "json" release pack (Mixamo pose JSON per take) and, optionally, a folder of extra takes
converted from the archive's newer FBX files with tools/fbx_to_pose_json.mjs (one subfolder per section).
"""
from __future__ import annotations

import csv
import json
import re
import zipfile
from pathlib import Path

from .base import ASSETS, Finish, SignSource, Take, bml

PACK = ASSETS / "studio-galt/SLMA-2026-12-01-json.zip"
CATALOG = ASSETS / "studio-galt/catalog_catalog.csv"
_SUFFIX = re.compile(r"\s+(No Mesh Mixamo|Mixamo TPose)\.json$")


class StudioGalt(SignSource):
    id = "studio-galt"
    name = "Studio Galt Sign Language Mocap Archive"
    kind = "mocap"
    licence = "CC0-1.0"
    credit = "Studio Galt Sign Language Mocap Archive (CC0)"
    url = "https://github.com/StudioGalt/Sign-Language-Mocap-Archive"
    provenance = ("Xsens Link suit and StretchSense gloves; one hearing signer; isolated dictionary signs; "
                  "no Deaf audit (catalog audited=no for all motions); no facial data in this pack")
    key_prefix = "c"
    finish = Finish(dominant=None, trim_snaps=False, despike_fingers=False, max_finger_step=None)  # as recorded

    def __init__(self, pack: Path = PACK, extra: Path | None = None, catalog: Path = CATALOG, limit: int = 0):
        self.pack, self.extra, self.catalog, self.limit = Path(pack), extra, Path(catalog), limit

    def available(self) -> bool:
        return self.pack.exists()

    def takes(self):
        catalog = {}
        if self.catalog.exists():
            with open(self.catalog, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    if r["status"] == "current":
                        catalog[f"SG ASL {r['name']} {r['date']}"] = r
        z = zipfile.ZipFile(self.pack)
        files = sorted(n for n in z.namelist() if n.endswith(".json"))
        if self.limit:
            files = files[:self.limit]
        read = {n: (lambda n=n: z.read(n)) for n in files}
        if self.extra:
            in_pack = {_SUFFIX.sub("", n.split("/")[-1]) for n in files}
            for f in sorted(Path(self.extra).glob("*/*.json")):
                if f.stem not in in_pack:
                    read[f"extra/{f.parent.name}/{f.stem} Mixamo TPose.json"] = (lambda f=f: f.read_bytes())
            files = sorted(read)
        for name in files:
            section = name.split("/")[1]
            clip_id = _SUFFIX.sub("", name.split("/")[-1])
            display = re.sub(r"^SG ASL ", "", re.sub(r"\s\d{4}-\d{1,2}-\d{1,2}$", "", clip_id))
            g, aliases, variant = bml.gloss_of(display, section)
            cat = catalog.get(clip_id, {})
            # Bracketed notes stay metadata: "Beat (Me)" is not the sign ME. Prefer plain names, then by date.
            yield Take(clip_id=clip_id, gloss=g, pose=json.loads(read[name]()), display=display, aliases=aliases,
                       variant=variant, section=section, sort=(bool(variant), clip_id[-10:]),
                       meta={"sourceSkeleton": "mixamo", "audited": cat.get("audited", "no"),
                             "folder": cat.get("folder", "")})
