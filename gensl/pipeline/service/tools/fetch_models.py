"""Download speech models once into generation-service/models/ (task 2.1).

The service then loads them from disk and needs no network. Hugging Face's
CDN is unreachable over IPv6 on this network (connections are reset), so
this process resolves hosts over IPv4 only. The change is local to this
script's process.

    python tools/fetch_models.py parakeet whisper-small.en whisper-large-v3-turbo
"""
from __future__ import annotations

import socket
import sys
from pathlib import Path

def _models_dir() -> Path:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import config
    return config.path("modelsDir") or Path(__file__).resolve().parents[1] / "models"


MODELS_DIR = _models_dir()

REPOS = {
    # name: (Hugging Face repo, files to fetch, licence)
    "parakeet": ("istupakov/parakeet-tdt-0.6b-v2-onnx", ["*.int8.onnx", "vocab.txt", "config.json"], "CC-BY-4.0"),
    "whisper-small.en": ("Systran/faster-whisper-small.en", ["*"], "MIT"),
    "whisper-large-v3-turbo": ("mobiuslabsgmbh/faster-whisper-large-v3-turbo", ["*"], "MIT"),
    "wespeaker": ("Wespeaker/wespeaker-voxceleb-resnet34-LM", ["*.onnx", "config.yaml"], "CC-BY-4.0"),
}

_orig = socket.getaddrinfo


def _ipv4_only(host, port, family=0, *args, **kwargs):
    return _orig(host, port, socket.AF_INET, *args, **kwargs)


def fetch(name: str) -> Path:
    from huggingface_hub import snapshot_download
    repo, patterns, licence = REPOS[name]
    target = MODELS_DIR / name
    snapshot_download(repo, local_dir=target, allow_patterns=patterns)
    (target / "SOURCE.txt").write_text(f"https://huggingface.co/{repo}\nLicence: {licence}\n", encoding="utf-8")
    return target


if __name__ == "__main__":
    socket.getaddrinfo = _ipv4_only
    for n in sys.argv[1:] or list(REPOS):
        path = fetch(n)
        size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        print(f"{n}: {path} ({size / 1e6:.0f} MB)", flush=True)
