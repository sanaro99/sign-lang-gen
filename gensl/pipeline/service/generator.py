"""English to ASL gloss through the aslgloss GlossGenerator and any OpenAI-style model server.

Adapted from kirosign (generation-service/generator.py, MIT-0). Changes: the model is a setting
(config.py, llm.*) instead of one pinned Gemma digest, and the request uses the OpenAI-style
/chat/completions route, which Ollama, vLLM and llama.cpp all serve, so the same code runs on this
computer, the Spark or Hyak at no cost. The aslgloss library and its prompt files are used unchanged.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx

import config

THINK = re.compile(r"<think>.*?</think>", re.S)


def classify_raw(raw):
    lines = raw.replace("Gloss:", "").strip().splitlines() if raw else []
    return (lines[0].strip() if lines else "", len(lines))


def service_recipient() -> dict:
    """The service itself in the consent list: this computer, or a hosted server when publicUrl is set."""
    public = (config.load().get("publicUrl") or "").rstrip("/")
    if public:
        return {"role": "generation_service", "name": "GenSL hosted service", "origin": public,
                "declaredLocation": "remote", "receives": ["caption_text"]}
    return {"role": "generation_service", "name": "Sign Lang Gen local service",
            "origin": "http://127.0.0.1:" + os.getenv("SLG_PORT", "8788"), "declaredLocation": "this_device",
            "receives": ["caption_text"]}


class DailyLimitReached(RuntimeError):
    """llm.dailyCalls model calls were made today (UTC): no more until midnight UTC."""


class DailyBudget:
    """Counts model calls per UTC day. A limit of 0 means no limit. Thread-safe: the translator calls the model
    from worker threads."""

    def __init__(self, limit: int, today=lambda: time.strftime("%Y-%m-%d", time.gmtime())):
        self.limit = max(0, int(limit or 0))
        self.today = today
        self.day, self.used = today(), 0
        self._lock = threading.Lock()

    def take(self) -> None:
        with self._lock:
            day = self.today()
            if day != self.day:
                self.day, self.used = day, 0
            if self.limit and self.used >= self.limit:
                raise DailyLimitReached(f"{self.limit} model calls today")
            self.used += 1

    def info(self) -> dict:
        with self._lock:
            return {"limit": self.limit, "used": self.used if self.day == self.today() else 0}


class LocalGenerator:
    def __init__(self, repo=None, llm: dict | None = None):
        self.repo = repo or config.path("glossRepo")
        if not self.repo or not (self.repo / "src" / "aslgloss").is_dir():
            raise ValueError(f"sign_language_gen not found at {self.repo}; set glossRepo in pipeline/config.json")
        if str(self.repo / "src") not in sys.path:
            sys.path.insert(0, str(self.repo / "src"))
        from aslgloss.baseline.gloss import resolve_prompt
        self.llm = {**config.load()["llm"], **(llm or {})}
        self.model = self.llm["model"]
        self.limit = asyncio.Semaphore(1)
        self.budget = DailyBudget(self.llm.get("dailyCalls", 0))
        self.gloss_cfg = {**config.DEFAULTS["gloss"], **config.load().get("gloss", {})}
        self.prompt = resolve_prompt(self.gloss_cfg["promptFile"])
        self.sign_library, self.memory, self.retriever = self._extras(self.gloss_cfg)
        # Versioned text appended to the library's system prompt (voice/translate.py).
        self.system_addition = ""
        logging.getLogger("aslgloss").setLevel(logging.ERROR)

    def _extras(self, g: dict):
        """The optional sign_language_gen additions (all off unless pipeline/config.json `gloss` turns them on):
        sign-list hints from the motion library, discourse memory across a stream, and retrieved examples."""
        library = memory = retriever = None
        if g.get("signLibrary"):
            index = config.path("motionLibrary") / "index.json"
            if index.is_file():
                from aslgloss.baseline.sign_library import SignLibrary
                synonyms = self._repo_path(g.get("signSynonyms"))
                library = SignLibrary.from_motion_index(index, synonyms if synonyms and synonyms.is_file() else None)
            else:
                logging.getLogger(__name__).warning("gloss.signLibrary is on but %s is missing", index)
        if g.get("discourseMemory"):
            from aslgloss.context import DiscourseMemory
            memory = DiscourseMemory()
        r = g.get("retrieval") or {}
        if r.get("k"):
            from aslgloss.data.loaders import load_example_pool
            from aslgloss.retrieval.retriever import ExampleRetriever
            retriever = ExampleRetriever(load_example_pool(self._repo_path(r["poolPath"])),
                                         str(self._repo_path(r["indexPath"])), r["embeddingModel"],
                                         k=int(r["k"]), order=r.get("order", "similarity_desc"),
                                         anonymize=bool(r.get("anonymize", True)))
        return library, memory, retriever

    def _repo_path(self, value):
        if not value:
            return None
        p = Path(value)
        return p if p.is_absolute() else self.repo / p

    def remember(self, doc_id: str, english: str, gloss: str) -> None:
        """Called once per sentence with the gloss the avatar will sign (after the check and any retry)."""
        if self.memory is not None and english.strip():
            self.memory.remember(doc_id, english.replace("*", ""), gloss)

    def forget(self, doc_id: str) -> None:
        if self.memory is not None:
            self.memory.history.pop(doc_id, None)
            self.memory.extra.pop(doc_id, None)

    def info(self):
        return {"contractVersion": "1", "mode": "live", "recipients": [service_recipient(), self._model_recipient()],
            "generation": {"shotsSource": "retrieval" if self.retriever else "none",
                           "retrieval": bool(self.retriever),
                           **({"retrievalK": self.retriever.k} if self.retriever else {}),
                           "context": "discourse_memory" if self.memory else None,
                           "signLibrary": ({"glosses": len(self.sign_library.glosses),
                                            "synonyms": bool(self.sign_library.synonyms),
                                            "snap": bool(self.gloss_cfg.get("snapToLibrary", True))}
                                           if self.sign_library else None),
                           "nmm": False,
                           "dailyCalls": self.budget.info()},
            "prompts": [{"name": self.prompt.name, "sha256": hashlib.sha256(self.prompt.read_bytes()).hexdigest(),
                         "resolvedFrom": "tracked_prompts"}]}

    def _model_recipient(self) -> dict:
        """The model server in the consent list. A model on the service's own machine is on the viewer's device only
        when the service is; on a hosted server it is on that server."""
        base = self.llm["baseUrl"].rstrip("/")
        loopback = bool(re.match(r"https?://(127\.0\.0\.1|localhost)", base))
        public = (config.load().get("publicUrl") or "").rstrip("/")
        if loopback and public:
            return {"role": "model_provider", "name": "Model on the GenSL hosted service", "origin": public,
                    "model": self.model, "declaredLocation": "remote", "receives": ["caption_text"]}
        return {"role": "model_provider", "name": "OpenAI-style model server", "origin": base, "model": self.model,
                "declaredLocation": "this_device" if loopback else "remote", "receives": ["caption_text"]}

    async def _complete(self, system, user, overrides: dict | None = None):
        """One chat request. `overrides`: per-request temperature, seed or maxTokens (best-of-several sampling)."""
        self.budget.take()
        started = time.perf_counter()
        o = overrides or {}
        headers = {"Authorization": f"Bearer {self.llm['apiKey']}"} if self.llm.get("apiKey") else {}
        body = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "stream": False, "temperature": o.get("temperature", self.llm.get("temperature", 0)),
                "max_tokens": o.get("maxTokens", self.llm.get("maxTokens", 256))}
        if o.get("seed") is not None:
            body["seed"] = int(o["seed"])
        if self.llm.get("reasoningEffort"):
            # Thinking models (Gemma 4, Qwen 3) otherwise spend the whole token budget reasoning and return no gloss.
            body["reasoning_effort"] = self.llm["reasoningEffort"]
        async with httpx.AsyncClient(timeout=self.llm.get("timeoutS", 115), trust_env=False) as client:
            response = await client.post(self.llm["baseUrl"].rstrip("/") + "/chat/completions", headers=headers, json=body)
            response.raise_for_status()
            data = response.json()
        text = THINK.sub("", ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        usage = data.get("usage") or {}
        return SimpleNamespace(text=text, prompt_tokens=usage.get("prompt_tokens", 0),
                               completion_tokens=usage.get("completion_tokens", 0),
                               latency_s=time.perf_counter() - started, cost_usd=0.0)

    async def rewrite(self, system: str, text: str) -> SimpleNamespace:
        """A plain-English rewrite of one sentence (voice/plain.py): a short request with its own system prompt."""
        async with self.limit:
            return await self._complete(system, text, {"temperature": 0, "maxTokens": 160})

    async def generate(self, doc_id, sentences, index):
        # The synchronous research library calls an async HTTP bridge. Cancelling a request cancels
        # the HTTP call as well as any wait for the single model slot.
        await self.limit.acquire()
        loop = asyncio.get_running_loop()
        cancelled = threading.Event()
        pending = {}

        sentence = sentences[index]
        overrides = {k: sentence[k] for k in ("temperature", "seed") if sentence.get(k) is not None}

        def complete(system, user):
            if cancelled.is_set():
                raise RuntimeError("Session closed")
            future = asyncio.run_coroutine_threadsafe(self._complete(system, user, overrides), loop)
            pending["request"] = future
            if cancelled.is_set():
                future.cancel()
            return future.result()

        task = asyncio.create_task(asyncio.to_thread(self._generate, doc_id, sentences, index, complete))

        def finished(t):
            self.limit.release()
            if not t.cancelled():
                t.exception()  # consume a discarded thread error

        task.add_done_callback(finished)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled.set()
            request = pending.get("request")
            if request:
                request.cancel()
            raise

    def _generate(self, doc_id, sentences, index, complete):
        from aslgloss.baseline.gloss import GlossGenerator
        from aslgloss.data.loaders import Example

        class LLM:
            raw = ""

            def complete(self, system, user):
                result = complete(system, user)
                self.raw = result.text
                return result

        # A per-request note (the gloss check's one retry, voice/gloss_check.py) goes after the standing addition.
        addition = "\n\n".join(x for x in (self.system_addition, sentences[index].get("note", "")) if x)
        if addition:
            inner = complete
            complete = lambda system, user: inner(system + "\n\n" + addition, user)
        llm = LLM()
        result = GlossGenerator(llm=llm, static_shots=[], retriever=self.retriever, context_builder=self.memory,
                                prompt_file=self.gloss_cfg["promptFile"], sign_library=self.sign_library,
                                snap_to_library=bool(self.gloss_cfg.get("snapToLibrary", True)),
                                snap_synonyms=bool(self.gloss_cfg.get("snapSynonyms", False))).generate(
            # sent_idx None: live memory reads this stream's remembered history, not a corpus document.
            Example(text=sentences[index]["text"], gloss="", source="live_caption", doc_id=doc_id, sent_idx=None))
        _, count = classify_raw(llm.raw)
        return {"gloss": result.gloss, "rawLineCount": count,
                "shots": getattr(result, "n_shots", 0), "context": result.context_used,
                "librarySwaps": getattr(result, "library_swaps", []),
                "libraryUnplayable": getattr(result, "library_unplayable", []),
                "usage": {"promptTokens": result.prompt_tokens, "completionTokens": result.completion_tokens,
                          "latencyS": result.latency_s, "costUsd": 0}}
