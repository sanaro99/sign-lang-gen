"""Adapter: WLASL sign videos (video, research and non-commercial use only).

Li et al., "Word-level Deep Sign Language Recognition from Video", WACV 2020, https://dxli94.github.io/WLASL/.
The videos come from many ASL websites and signers; the dataset's terms allow academic and non-commercial
use only. Fine for the demo and prototype stage; swap these clips for a commercial-use source before selling.

Expects a folder of one video per word named like W001_ALMOST.mp4 (the asl-gen project's assets/words layout),
optionally with word_manifest.json beside it (the gloss is then taken from the manifest, e.g. "A LOT" -> A-LOT).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .base import ASSETS
from .video import MODEL, VideoSource

WORDS = ASSETS / "wlasl/words"


def gloss_key(word: str) -> str:
    return re.sub(r"[^A-Z0-9']+", "-", word.upper()).strip("-")


class Wlasl(VideoSource):
    id = "wlasl"
    name = "WLASL (word-level ASL videos)"
    licence = "WLASL terms: academic and non-commercial use only"
    commercial_ok = False
    credit = ("Dongxu Li, Cristian Rodriguez Opazo, Xin Yu, Hongdong Li. Word-level Deep Sign Language Recognition "
              "from Video: A New Large-scale Dataset and Methods Comparison. WACV 2020.")
    url = "https://dxli94.github.io/WLASL/"
    provenance = ("Videos collected from ASL teaching websites and YouTube, many signers; one video per word picked "
                  "by the asl-gen project; motion estimated with MediaPipe Holistic, so hands and depth are guesses")
    key_prefix = "v"

    def __init__(self, words: Path = WORDS, cache: Path | None = None, model: Path = MODEL, jobs: int = 4,
                 limit: int = 0):
        super().__init__(cache or Path(words).parent / "landmarks", model, jobs, limit)
        self.words = Path(words)

    def available(self) -> bool:
        return self.words.is_dir()

    def videos(self):
        manifest = {}
        for m in (self.words / "word_manifest.json", self.words.parent / "word_manifest.json"):
            if m.exists():
                for w in json.loads(m.read_text(encoding="utf-8")).get("words", []):
                    manifest[Path(w["file_path"]).stem] = w
                break
        out = []
        for p in sorted(self.words.glob("*.mp4")):
            w = manifest.get(p.stem, {})
            word = w.get("gloss") or p.stem.split("_", 1)[-1].replace("_", " ")
            meta = {k: w[k] for k in ("wlasl_video_id", "signer_id") if k in w}
            out.append((p, gloss_key(word), meta))
        return out
