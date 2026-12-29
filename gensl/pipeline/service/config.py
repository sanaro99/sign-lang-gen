"""Settings for the pipeline service, read once from pipeline/config.json.

Copy pipeline/config.example.json to pipeline/config.json and edit it. Every key can also be set with an
environment variable (shown next to each key below), which wins over the file. Relative paths are read from
the pipeline/ folder.

  llm.baseUrl     SLG_LLM_BASE_URL   An OpenAI-style server. Default: Ollama on this computer.
  llm.model       SLG_MODEL          The model name on that server. Any model works; nothing is pinned.
  llm.apiKey      SLG_LLM_API_KEY    Only if the server needs one (Ollama and vLLM do not).
  llm.reasoningEffort                "none" turns off thinking; set "" for a server that rejects the field.
  glossRepo       SLG_GLOSS_REPO     The sign_language_gen checkout (its aslgloss prompt and parser). Default: this repository.
  signirRepo      SLG_SIGNIR_REPO    The SignIR checkout. Empty: the gloss check is skipped and says so.
  motionLibrary   SLG_MOTION_LIBRARY The built motion library (tools/build_motion_library.py).
  modelsDir       SLG_MODELS_DIR     Speech and speaker models (tools/fetch_models.py puts them here).
  extensionOrigin SLG_EXTENSION_ORIGIN  The browser extension allowed to call the service. Several, separated by commas
                                     (a hosted server allowing both the unpacked build and the Chrome Web Store listing).
  llm.dailyCalls  SLG_DAILY_CALLS    Most model calls per day (UTC); 0 (default) = no limit. On a hosted server with a
                                     pay-per-use model it caps what a public extension can spend.
  publicUrl       SLG_PUBLIC_URL     Empty (default) for this computer. On a hosted server its https address: the consent
                                     list then says audio goes to that server, not "this device".
  accessToken     SLG_ACCESS_TOKEN   Empty (default) for a service on this computer. On a hosted server, a shared secret
                                     the extension must send (X-SLG-Token header; build it with --access-token).
  pageOrigins                        Local pages also allowed (the live demo), e.g. ["http://127.0.0.1:8000"].
  gloss.signLibrary       Hints of signs Bruce can play in the prompt, and swaps of unplayable words (aslgloss sign_library).
  gloss.discourseMemory   Names, their loci and the ongoing topic carried across a stream (aslgloss DiscourseMemory).
  gloss.retrieval.k       Retrieved ASLLRP examples per sentence; 0 = none. Needs faiss-cpu and sentence-transformers.
  gloss.plainRules        Spell out contractions and informal words before translating ("don't" -> "do not"; voice/plain.py).
  gloss.choose.mode       Best of several glosses (voice/choose.py): "off", "problems" (more candidates only when the first
                          gloss shows a problem) or "always". Replaces the gloss check's one retry when on.
  gloss.choose.candidates How many glosses at most, the first included (each extra one is a model call).
  gloss.choose.order      Kinds of extra candidates, in order: "drop-not" (the first gloss without a NOT the English
                          does not have; no model call), "plain" (gloss of a plain-English rewrite; hard sentences
                          only; one extra short model call), "fix" (asked again with the problems named), "sample".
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
            "temperature": 0, "maxTokens": 256, "timeoutS": 115, "reasoningEffort": "none",
            "dailyCalls": 0},
    "glossRepo": "../..",  # this repository (gensl/pipeline -> repo root)
    "signirRepo": "../../../signir",  # a SignIR checkout next to this repository
    "motionLibrary": "motion-assets/library",
    "modelsDir": "service/models",
    "extensionOrigin": "",
    "accessToken": "",
    "publicUrl": "",
    "pageOrigins": [],
    # sign_language_gen additions for the live translator, all off by default. Paths are relative to glossRepo.
    "gloss": {"promptFile": "asllrp_gloss.md",  # a fine-tuned model needs the prompt it was trained on
              "signLibrary": False, "signSynonyms": "data/sign_library/synonyms.json", "snapToLibrary": True,
              "snapSynonyms": False, "discourseMemory": False,
              "retrieval": {"k": 0, "embeddingModel": "sentence-transformers/all-MiniLM-L6-v2", "anonymize": True,
                            "indexPath": "data/processed/asllrp_strat/example_pool.anon.faiss",
                            "poolPath": "data/processed/asllrp_strat/example_pool.jsonl",
                            "order": "similarity_desc"},
              # On by default since 2026-12-13: measured on gemma4:e4b (eval/README.md), +1.1 sentence chrF on
              # ASLLRP, SignIR-flagged caption sentences 6 -> 2, about 1.5 model calls per sentence instead of 1.
              "plainRules": True,
              "choose": {"mode": "problems", "candidates": 3, "order": ["drop-not", "fix", "sample"], "temperature": 0.7,
                         "plainRewrite": True, "plainMinWords": 14, "unplayableTrigger": 2}},
}
ENV = {"glossRepo": "SLG_GLOSS_REPO", "signirRepo": "SLG_SIGNIR_REPO", "motionLibrary": "SLG_MOTION_LIBRARY",
       "modelsDir": "SLG_MODELS_DIR",
       "extensionOrigin": "SLG_EXTENSION_ORIGIN", "accessToken": "SLG_ACCESS_TOKEN",
       "publicUrl": "SLG_PUBLIC_URL"}
LLM_ENV = {"baseUrl": "SLG_LLM_BASE_URL", "model": "SLG_MODEL", "apiKey": "SLG_LLM_API_KEY"}


@lru_cache(maxsize=1)
def load() -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    if CONFIG_FILE.is_file():
        user = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        cfg.update({k: v for k, v in user.items() if k not in ("llm", "gloss")})
        cfg["llm"].update(user.get("llm", {}))
        gloss = user.get("gloss", {})
        cfg["gloss"].update({k: v for k, v in gloss.items() if k not in ("retrieval", "choose")})
        cfg["gloss"]["retrieval"].update(gloss.get("retrieval", {}))
        cfg["gloss"]["choose"].update(gloss.get("choose", {}))
    for key, var in ENV.items():
        if os.getenv(var):
            cfg[key] = os.environ[var]
    for key, var in LLM_ENV.items():
        if os.getenv(var):
            cfg["llm"][key] = os.environ[var]
    if os.getenv("SLG_DAILY_CALLS"):
        cfg["llm"]["dailyCalls"] = int(os.environ["SLG_DAILY_CALLS"])
    return cfg


def path(key: str) -> Path | None:
    """A configured folder as an absolute path, or None when it is empty."""
    value = load().get(key)
    if not value:
        return None
    p = Path(value)
    return (p if p.is_absolute() else PIPELINE / p).resolve()
