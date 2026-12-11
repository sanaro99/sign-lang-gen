"""Speaker change detection per Utterance (Requirement 4.10, design 5.2).

Each Utterance gets a WeSpeaker ResNet34 embedding (CC-BY-4.0, run through
onnx-asr). An online tracker assigns it to the closest known speaker by
cosine similarity, or opens a new speaker when nothing is close. On the
Easy English test clip the same speaker scored 0.68 and different speakers
0.09-0.16, so the 0.45 threshold sits between them.

One label per Utterance: two people speaking within 500 ms of each other
share a label. That is a known limit.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .asr import MODELS_DIR, session_options

SAME_SPEAKER = 0.45
MIN_SPEECH_S = 1.0
MAX_SPEAKERS = 6


class Embedder:
    """Shared, lazily loaded embedding model."""

    def __init__(self, folder: Path = MODELS_DIR / "wespeaker") -> None:
        self.folder = folder
        self._se = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.folder.is_dir()

    def embed(self, audio: np.ndarray) -> np.ndarray:
        x = audio.astype(np.float32) / 32768.0 if audio.dtype == np.int16 else audio.astype(np.float32)
        with self._lock:
            if self._se is None:
                import onnx_asr.loader as loader
                self._se = loader.Manager(sess_options=session_options()).create_se(local_dir=str(self.folder))
            e = np.asarray(self._se.embedding(x), dtype=np.float64).reshape(-1)
        return e / (np.linalg.norm(e) or 1.0)


@dataclass
class Assignment:
    speaker: str
    slot: int            # order of first appearance, used for role-shift angles
    confidence: float
    similarity: float


@dataclass
class SpeakerTracker:
    centroids: list[np.ndarray] = field(default_factory=list)
    counts: list[int] = field(default_factory=list)
    last: Assignment | None = None

    def assign(self, embedding: np.ndarray | None, speech_s: float) -> Assignment:
        if embedding is None or speech_s < MIN_SPEECH_S:
            # Too short to judge: keep the previous speaker, with no confidence for role shift.
            prev = self.last or Assignment("s0", 0, 0.0, 0.0)
            return Assignment(prev.speaker, prev.slot, 0.0, 0.0)
        sims = [float(c @ embedding / (np.linalg.norm(c) or 1.0)) for c in self.centroids]
        best = int(np.argmax(sims)) if sims else -1
        if sims and (sims[best] >= SAME_SPEAKER or len(self.centroids) >= MAX_SPEAKERS):
            self.counts[best] += 1
            self.centroids[best] = self.centroids[best] + (embedding - self.centroids[best]) / self.counts[best]
            conf = float(np.clip((sims[best] - 0.3) / 0.4, 0.0, 1.0))
            a = Assignment(f"s{best}", best, conf, sims[best])
        else:
            self.centroids.append(embedding.copy())
            self.counts.append(1)
            nearest = max(sims) if sims else 0.0
            conf = float(np.clip((SAME_SPEAKER - nearest) / 0.35, 0.0, 1.0)) if sims else 1.0
            a = Assignment(f"s{len(self.centroids) - 1}", len(self.centroids) - 1, conf, nearest)
        self.last = a
        return a
