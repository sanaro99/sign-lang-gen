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
from types import SimpleNamespace

import httpx

import config

THINK = re.compile(r"<think>.*?</think>", re.S)


def classify_raw(raw):
    lines = raw.replace("Gloss:", "").strip().splitlines() if raw else []
    return (lines[0].strip() if lines else "", len(lines))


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
        self.prompt = resolve_prompt("asllrp_gloss.md")
        self.limit = asyncio.Semaphore(1)
        # Versioned text appended to the library's system prompt (voice/translate.py).
        self.system_addition = ""
        logging.getLogger("aslgloss").setLevel(logging.ERROR)

    def info(self):
        base = self.llm["baseUrl"].rstrip("/")
        return {"contractVersion": "1", "mode": "live", "recipients": [
            {"role": "generation_service", "name": "Sign Lang Gen local service", "origin": "http://127.0.0.1:" + os.getenv("SLG_PORT", "8788"),
             "declaredLocation": "this_device", "receives": ["caption_text"]},
            {"role": "model_provider", "name": "OpenAI-style model server", "origin": base, "model": self.model,
             "declaredLocation": "this_device" if re.match(r"https?://(127\.0\.0\.1|localhost)", base) else "remote",
             "receives": ["caption_text"]}],
            "generation": {"shotsSource": "none", "retrieval": False, "context": None, "nmm": False},
            "prompts": [{"name": self.prompt.name, "sha256": hashlib.sha256(self.prompt.read_bytes()).hexdigest(),
                         "resolvedFrom": "tracked_prompts"}]}

    async def _complete(self, system, user):
        started = time.perf_counter()
        headers = {"Authorization": f"Bearer {self.llm['apiKey']}"} if self.llm.get("apiKey") else {}
        body = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "stream": False, "temperature": self.llm.get("temperature", 0), "max_tokens": self.llm.get("maxTokens", 256)}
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

    async def generate(self, doc_id, sentences, index):
        # The synchronous research library calls an async HTTP bridge. Cancelling a request cancels
        # the HTTP call as well as any wait for the single model slot.
        await self.limit.acquire()
        loop = asyncio.get_running_loop()
        cancelled = threading.Event()
        pending = {}

        def complete(system, user):
            if cancelled.is_set():
                raise RuntimeError("Session closed")
            future = asyncio.run_coroutine_threadsafe(self._complete(system, user), loop)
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
        result = GlossGenerator(llm=llm, static_shots=[], retriever=None, context_builder=None,
                                prompt_file="asllrp_gloss.md").generate(
            Example(text=sentences[index]["text"], gloss="", source="live_caption", doc_id=doc_id, sent_idx=index))
        _, count = classify_raw(llm.raw)
        return {"gloss": result.gloss, "rawLineCount": count,
                "usage": {"promptTokens": result.prompt_tokens, "completionTokens": result.completion_tokens,
                          "latencyS": result.latency_s, "costUsd": 0}}
