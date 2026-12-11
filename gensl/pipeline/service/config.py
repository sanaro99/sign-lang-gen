"""Settings for the pipeline service, read once from pipeline/config.json.

Copy pipeline/config.example.json to pipeline/config.json and edit it. Every key can also be set with an
environment variable (shown next to each key below), which wins over the file. Relative paths are read from
the pipeline/ folder.

  llm.baseUrl     SLG_LLM_BASE_URL   An OpenAI-style server. Default: Ollama on this computer.
  llm.model       SLG_MODEL          The model name on that server. Any model works; nothing is pinned.
  llm.apiKey      SLG_LLM_API_KEY    Only if the server needs one (Ollama and vLLM do not).
  llm.reasoningEffort                "none" turns off thinking; set "" for a server that rejects the field.
  glossRepo       SLG_GLOSS_REPO     The sign_language_gen checkout (its aslgloss prompt and parser).
  signirRepo      SLG_SIGNIR_REPO    The SignIR checkout. Empty: the gloss check is skipped and says so.
  motionLibrary   SLG_MOTION_LIBRARY The built motion library (tools/build_motion_library.py).
  modelsDir       SLG_MODELS_DIR     Speech and speaker models (tools/fetch_models.py puts them here).
  extensionOrigin SLG_EXTENSION_ORIGIN  The browser extension allowed to call the service.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[1]
CONFIG_FILE = Path(os.getenv("SLG_CONFIG", PIPELINE / "config.json"))

DEFAULTS = {
    "llm": {"baseUrl": "http://127.0.0.1:11434/v1", "model": "gemma4:e4b", "apiKey": "",
            "temperature": 0, "maxTokens": 256, "timeoutS": 115, "reasoningEffort": "none"},
    "glossRepo": "../../sign_language_gen",
    "signirRepo": "../../signir",
    "motionLibrary": "motion-assets/library",
    "modelsDir": "service/models",
    "extensionOrigin": "",
}
ENV = {"glossRepo": "SLG_GLOSS_REPO", "signirRepo": "SLG_SIGNIR_REPO", "motionLibrary": "SLG_MOTION_LIBRARY",
       "modelsDir": "SLG_MODELS_DIR",
       "extensionOrigin": "SLG_EXTENSION_ORIGIN"}
LLM_ENV = {"baseUrl": "SLG_LLM_BASE_URL", "model": "SLG_MODEL", "apiKey": "SLG_LLM_API_KEY"}


@lru_cache(maxsize=1)
def load() -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    if CONFIG_FILE.is_file():
        user = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        cfg.update({k: v for k, v in user.items() if k != "llm"})
        cfg["llm"].update(user.get("llm", {}))
    for key, var in ENV.items():
        if os.getenv(var):
            cfg[key] = os.environ[var]
    for key, var in LLM_ENV.items():
        if os.getenv(var):
            cfg["llm"][key] = os.environ[var]
    return cfg


def path(key: str) -> Path | None:
    """A configured folder as an absolute path, or None when it is empty."""
    value = load().get(key)
    if not value:
        return None
    p = Path(value)
    return (p if p.is_absolute() else PIPELINE / p).resolve()
