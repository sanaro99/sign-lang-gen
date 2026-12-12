"""Speech recognition port and adapters (design section 4, task 2.2).

`Recogniser.transcribe(pcm16k_float32, offset_ms)` returns Words with
punctuation and video-clock times. Models load lazily and run on the CPU.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from .delivery import Word

# Fetched once by tools/fetch_models.py; the service never downloads at runtime.
def _models_dir() -> Path:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import config
    return config.path("modelsDir") or Path(__file__).resolve().parents[1] / "models"


MODELS_DIR = _models_dir()


class Recogniser(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray, offset_ms: int = 0) -> list[Word]: ...


def session_options():
    """onnxruntime options for this CPU.

    Spin-waiting worker threads made Parakeet 7-15x slower on the Core Ultra 9
    285H (5 s of speech: 2.28 s spinning vs 0.15-0.31 s without), probably
    because spinning threads land on efficiency cores. Spinning is off.
    """
    import onnxruntime as rt
    so = rt.SessionOptions()
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return so


def _float32(audio: np.ndarray) -> np.ndarray:
    a = np.asarray(audio)
    if a.dtype == np.int16:
        return (a.astype(np.float32) / 32768.0)
    return a.astype(np.float32)


class ParakeetRecogniser:
    """NVIDIA Parakeet TDT 0.6B v2 (CC-BY-4.0) through onnx-asr (MIT), int8 on the CPU."""

    def __init__(self, model: str = "nemo-parakeet-tdt-0.6b-v2", quantization: str | None = "int8") -> None:
        self.name = f"{model}{'-' + quantization if quantization else ''}"
        self._model_name, self._quant = model, quantization
        self._model = None
        self._lock = threading.Lock()
        self.load_s = 0.0

    def _load(self):
        if self._model is None:
            import onnx_asr
            local = MODELS_DIR / "parakeet"
            if not local.is_dir():
                raise FileNotFoundError(f"Run tools/fetch_models.py parakeet first ({local} missing)")
            t = time.perf_counter()
            self._model = onnx_asr.load_model(self._model_name, path=local, quantization=self._quant,
                                              sess_options=session_options()).with_timestamps()
            self.load_s = time.perf_counter() - t
        return self._model

    def transcribe(self, audio: np.ndarray, offset_ms: int = 0) -> list[Word]:
        x = _float32(audio)
        if x.size < 1600:          # under 0.1 s
            return []
        with self._lock:
            res = self._load().recognize(x, sample_rate=16_000)
        tokens, stamps = res.tokens or [], res.timestamps or []
        logprobs = res.logprobs or [0.0] * len(tokens)
        dur_ms = x.size / 16.0
        words: list[list] = []        # [text, start_ms, logprobs]
        for tok, ts, lp in zip(tokens, stamps, logprobs):
            start = ts * 1000.0
            if tok.startswith(("\u2581", " ")) or not words:
                text = tok.lstrip("\u2581 ")
                if not text:
                    continue
                words.append([text, start, [lp]])
            else:
                words[-1][0] += tok
                words[-1][2].append(lp)
        out = []
        for i, (text, start, lps) in enumerate(words):
            end = words[i + 1][1] if i + 1 < len(words) else dur_ms
            # Token timestamps mark onsets; cap each word so a following pause is not absorbed.
            end = min(end, start + 120 + 90 * max(1, len(text.strip(".,?!"))))
            prob = float(np.exp(np.mean(lps))) if lps else 1.0
            out.append(Word(text, int(offset_ms + start), int(offset_ms + max(end, start + 40)), prob))
        return out


class WhisperRecogniser:
    """faster-whisper (MIT) with OpenAI Whisper weights (MIT), int8 on the CPU."""

    def __init__(self, model: str = "small.en", compute_type: str = "int8", beam_size: int = 1) -> None:
        self.name = f"faster-whisper-{model}-{compute_type}"
        self._model_name, self._compute, self._beam = model, compute_type, beam_size
        self._model = None
        self._lock = threading.Lock()
        self.load_s = 0.0

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            local = MODELS_DIR / f"whisper-{self._model_name}"
            if not local.is_dir():
                raise FileNotFoundError(f"Run tools/fetch_models.py whisper-{self._model_name} first")
            t = time.perf_counter()
            self._model = WhisperModel(str(local), device="cpu", compute_type=self._compute)
            self.load_s = time.perf_counter() - t
        return self._model

    def transcribe(self, audio: np.ndarray, offset_ms: int = 0) -> list[Word]:
        x = _float32(audio)
        if x.size < 1600:
            return []
        with self._lock:
            segments, _ = self._load().transcribe(
                x, language="en", beam_size=self._beam, word_timestamps=True, vad_filter=False,
                condition_on_previous_text=False, without_timestamps=False)
            out = []
            for seg in segments:
                for w in seg.words or []:
                    text = w.word.strip()
                    if text:
                        out.append(Word(text, int(offset_ms + w.start * 1000), int(offset_ms + w.end * 1000),
                                        float(w.probability)))
        return out


def make(name: str) -> Recogniser:
    """Factory used by the service configuration and the benchmark."""
    if name.startswith("parakeet"):
        variant = name.split(":", 1)[1] if ":" in name else "nemo-parakeet-tdt-0.6b-v2"
        return ParakeetRecogniser(variant)
    if name.startswith("whisper"):
        variant = name.split(":", 1)[1] if ":" in name else "small.en"
        return WhisperRecogniser(variant)
    raise ValueError(f"Unknown recogniser {name!r}")
