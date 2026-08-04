"""Provider-agnostic LLM client.

The paper used gpt-4o-2024-05-13. That snapshot may be deprecated, so we keep an
open-model path (vLLM / Ollama / TGI via an OpenAI-compatible endpoint) to protect
reproducibility. Every call reports token counts and latency so week-6 cost/latency
comparisons are free.
"""
from __future__ import annotations

import os
import time
import warnings
from dataclasses import dataclass

from dotenv import load_dotenv
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .ratelimit import RateLimiter, is_transient

load_dotenv()

# `openai` is imported lazily inside LLMClient.__init__ so that the pure-logic modules
# (vocab, context buffer, error analysis) remain importable and testable without API deps.

# USD per 1M tokens, per model. Recorded in every run manifest.
#
# An entry MUST exist for any model on a PAID provider. Until 2026-08-04 a missing entry made
# `LLMResponse.cost_usd` return 0.00, so every call looked free, BudgetGuard never tripped, and
# `--max-cost-usd` silently enforced nothing — every paid run in `results/summary.csv` records
# $0.00 for exactly this reason. An uncapped spend is not a warning-level problem, so
# `LLMClient.__init__` now REFUSES to construct instead of warning. The refusal happens before
# any request is sent, so a mispriced run costs nothing.
#
# `checked` is the date the rate was last confirmed against the provider's own pricing page. A
# stale rate mis-reports cost just as silently as a missing one, so the date travels with the
# number rather than living in a comment.
#
# DELIBERATELY ABSENT — do not guess these; add them from your own billing page:
#   gpt-5-mini, llama-3-3-70b-instruct, gpt-oss-120b, and any other Azure/Foundry deployment.
# Azure rates are region- and commitment-dependent, so there is no correct global value to
# hardcode. A wrong number here is worse than none: it yields a cap that looks enforced and
# isn't. The guard below prints the exact line to add the first time you hit it.
PRICING = {
    # Inherited from this repo's original table and NOT independently re-verified. Confirm
    # against the provider's pricing page and update `checked` before relying on a cap.
    "gpt-4o-2024-05-13": {"in": 5.00, "out": 15.00, "checked": "unverified-inherited"},
    "gpt-4o": {"in": 2.50, "out": 10.00, "checked": "unverified-inherited"},
    "gpt-4o-mini": {"in": 0.15, "out": 0.60, "checked": "unverified-inherited"},
    # Azure AI Foundry serverless. Microsoft's own pricing page renders its rate table in JS and
    # could not be read directly, so this comes from two third-party aggregators that DISAGREE:
    # $0.59 in / $0.79 out (May 2026) and $0.71 in / $0.71 out (June 2026). Taking the HIGHER of
    # each column is deliberate, not laziness — for a spend cap the errors are asymmetric: an
    # over-estimate stops a run early (annoying, recoverable), an under-estimate overspends
    # (not recoverable). Confirm against Azure Cost Management after the first real run and set
    # `checked` to that date.
    "llama-3-3-70b-instruct": {"in": 0.71, "out": 0.79, "checked": "third-party-upper-bound-2026-08-04"},
}


class UnpricedModelError(RuntimeError):
    """A paid model has no PRICING entry, so spend can be neither tracked nor capped."""


@dataclass(frozen=True)
class ProviderSpec:
    """How to reach one provider's OpenAI-compatible endpoint.

    base_url=None means the OpenAI SDK default. `local` providers are free (self-hosted) and
    accept Ollama-specific request extras; everything else is billed per token.
    """

    base_url: str | None
    key_env: str
    local: bool = False
    azure: bool = False   # needs the AzureOpenAI client (endpoint + api_version, deployment != model)
    foundry: bool = False  # Azure AI Foundry's unified /models/chat/completions route (non-OpenAI-format models)


# Mistral, NVIDIA NIM and DeepSeek all expose OpenAI-compatible /chat/completions endpoints,
# so they need no client code of their own — only a base URL and a key. Model *names* and
# pricing are provider-side and change; look them up on the provider's own docs and add a
# PRICING entry before any paid run.
PROVIDERS = {
    "openai": ProviderSpec(None, "OPENAI_API_KEY"),
    "mistral": ProviderSpec("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "nvidia": ProviderSpec("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY"),
    "deepseek": ProviderSpec("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    # Self-hosted / local: vLLM, Ollama, TGI. Base URL overridable for any other endpoint.
    "open": ProviderSpec(None, "OPENAI_API_KEY", local=True),
    # Azure OpenAI. `model` in the config is the DEPLOYMENT name, not the model name -- keep the
    # two identical (deploy `gpt-5-mini` as `gpt-5-mini`) or PRICING lookup silently misses and
    # every call records $0.00. Endpoint/version come from AZURE_OPENAI_ENDPOINT / _API_VERSION.
    "azure": ProviderSpec(None, "AZURE_OPENAI_API_KEY", azure=True),
    # Azure AI Foundry serverless (Models-as-a-Service) deployments for NON-OpenAI-format models
    # (Meta/Mistral/Microsoft/Anthropic/DeepSeek/xAI/Cohere) hosted on the same Cognitive Services
    # "AIServices"-kind resource. These are NOT reachable via the AzureOpenAI SDK (that client is
    # hardwired to /openai/deployments/{name}/...); Azure instead exposes them through a separate,
    # OpenAI-wire-compatible route: POST {endpoint}/models/chat/completions?api-version=...
    # with the deployment name in the JSON body's `model` field. Verified against a
    # Llama-3.3-70B-Instruct deployment on 2026-07-30: plain `openai.OpenAI(base_url=f"{endpoint}
    # /models", api_key=..., default_query={"api-version": ...})` works unmodified, including
    # `seed` and `temperature`. Reuses AZURE_OPENAI_API_KEY/_ENDPOINT — same resource, same key.
    "azure_foundry": ProviderSpec(None, "AZURE_OPENAI_API_KEY", foundry=True),
}

# The gpt-5, o-series, and gpt-oss families are reasoning models and diverge from the classic
# chat-completions surface. Verified against Azure gpt-5-mini (2025-08-07) on 2026-07-25:
#   * `max_tokens` is rejected outright -> must send `max_completion_tokens`
#   * `temperature` accepts ONLY the default 1.0 -- 0.0 is a 400. Runs therefore cannot be
#     made deterministic the way every prior run in this project was; see docs/decision_log.md.
#   * `reasoning_effort="minimal"` is accepted and drives reasoning tokens to 0, which both
#     cuts billed output tokens and reduces run-to-run variance on a translation task.
#
# gpt-oss (verified 2026-07-30 against gpt-oss-120b via azure_foundry, served on SGLang) needs the
# SAME request shape (max_completion_tokens, no temperature) but a DIFFERENT reasoning_effort
# vocabulary: only 'none'|'low'|'medium'|'high'|'max' are accepted -- "minimal" (this class's
# default, correct for gpt-5) is a 400 on gpt-oss. Bug found the hard way: with the default
# max_tokens=512 and no is_reasoning_model match, gpt-oss-120b silently burned its whole budget on
# hidden reasoning tokens and returned EMPTY completions for most non-trivial sentences -- looked
# like a model-capability problem, was actually a request-shape bug. Any gpt-oss config MUST set
# `reasoning_effort: none` explicitly (the class default would 400).
_REASONING_PREFIXES = ("gpt-5", "o1", "o3", "o4", "gpt-oss")


def is_reasoning_model(model: str) -> bool:
    """True if `model` needs the reasoning-family request shape rather than the classic one."""
    return model.startswith(_REASONING_PREFIXES)


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    model: str

    @property
    def cost_usd(self) -> float:
        p = PRICING.get(self.model)
        if not p:
            return 0.0
        return (self.prompt_tokens * p["in"] + self.completion_tokens * p["out"]) / 1_000_000


class LLMClient:
    def __init__(self, provider: str = "openai", model: str = "gpt-4o-2024-05-13",
                 temperature: float = 0.0, max_tokens: int = 512, seed: int | None = 7,
                 max_rpm: float | None = None, reasoning_effort: str | None = "minimal",
                 allow_unpriced: bool = False,
                 num_ctx: int | None = None):
        """Build a client for one model.

        `provider` is a key of PROVIDERS: openai | mistral | nvidia | deepseek | azure |
        azure_foundry | open. All of them speak an OpenAI-compatible chat-completions API, so
        mostly only the base URL and key env var differ. "open" targets a self-hosted endpoint
        (vLLM / Ollama / TGI) via OPEN_MODEL_BASE_URL; "azure" targets an Azure OpenAI deployment
        (OpenAI-format models only); "azure_foundry" targets a non-OpenAI-format Azure AI Foundry
        serverless deployment (Llama/Mistral/Phi/Claude/DeepSeek/Grok/Cohere) on the same
        resource. `openai` is imported lazily so the pure-logic modules stay importable without
        the API dependency.

        `max_rpm` caps outgoing requests (None/0 = uncapped). The run loop is sequential, so
        this is a minimum-interval sleep before each attempt — retries included, since a retry
        is another request against the same quota.

        `reasoning_effort` applies only to reasoning models (see `is_reasoning_model`); it is
        dropped for classic models, which reject it.

        `num_ctx`: a self-hosted backend's RUNTIME context window can default to far less than
        the model architecture supports (verified live: Ollama defaults to ~2048 tokens even
        though gemma3:4b supports 131072 — a large multi-prompting run, gap G4's ~1,432 shots,
        silently truncates to a couple thousand tokens and the model loses everything before the
        cutoff). Sent via `extra_body={"options": {"num_ctx": ...}}`, the OpenAI SDK's escape
        hatch for provider-specific fields, gated on `spec.local` (see `complete_messages`) for
        backends (e.g. vLLM) whose OpenAI-compat layer honors it. **Ollama's `/v1` compat
        endpoint silently DROPS this field** (verified: same payload sent to its native
        `/api/chat` endpoint respects `num_ctx`; sent to `/v1/chat/completions` it does not,
        confirmed via a canary-recall test at both endpoints) — for Ollama, set the server-wide
        default instead: `OLLAMA_CONTEXT_LENGTH=<n> ollama serve`. Still sent (harmless no-op
        against Ollama) so any other compliant local backend benefits without a code change.
        Ignored for hosted providers (context is sized from the model, not a request option).
        """
        from openai import AzureOpenAI, OpenAI

        if provider not in PROVIDERS:
            raise ValueError(
                f"unknown provider {provider!r}; expected one of {sorted(PROVIDERS)}"
            )
        spec = PROVIDERS[provider]
        self.provider, self.spec = provider, spec
        self.model, self.temperature, self.max_tokens, self.seed = model, temperature, max_tokens, seed
        self.num_ctx = num_ctx
        self.reasoning = is_reasoning_model(model)
        self.reasoning_effort = reasoning_effort
        if self.reasoning and temperature not in (None, 1.0):
            # Silently running at temperature 1 when the config asked for 0.0 would make every
            # downstream "seed 7, temperature 0.0" claim in the manifests false.
            warnings.warn(
                f"{model!r} is a reasoning model and accepts only the default temperature (1.0); "
                f"the configured temperature={temperature} is being IGNORED. Runs with this model "
                f"are NOT deterministic — do not compare them to temperature-0 runs as if they were.",
                stacklevel=2,
            )

        if spec.local:
            base_url = os.getenv("OPEN_MODEL_BASE_URL", "http://localhost:11434/v1")
            api_key = os.getenv(spec.key_env, "not-needed")
        else:
            base_url = spec.base_url
            try:
                api_key = os.environ[spec.key_env]
            except KeyError:
                raise RuntimeError(
                    f"provider {provider!r} needs {spec.key_env} in your environment or .env"
                ) from None
            # A paid model with no PRICING entry reports $0/call, which makes BudgetGuard a
            # no-op — exactly when the cap matters most. This used to warn; a warning does not
            # stop a spend. Nothing has been sent at this point, so refusing is free.
            if model not in PRICING and not allow_unpriced:
                raise UnpricedModelError(
                    f"no PRICING entry for {model!r} (provider {provider!r}).\n"
                    f"Cost would be recorded as $0.00 and --max-cost-usd could not enforce any "
                    f"cap, so this run is refused before a request is sent.\n\n"
                    f"Fix — add per-1M-token rates to aslgloss.llm.client.PRICING:\n"
                    f'    "{model}": {{"in": <usd_per_1M_in>, "out": <usd_per_1M_out>, '
                    f'"checked": "<YYYY-MM-DD>"}},\n'
                    f"Take them from your own billing page: Azure rates are region- and "
                    f"commitment-dependent, so there is no safe default to guess.\n"
                    f"To proceed anyway with cost accounting known-broken: --allow-unpriced."
                )
            if PRICING.get(model, {}).get("checked", "").startswith("unverified"):
                warnings.warn(
                    f"PRICING for {model!r} is inherited and has never been checked against the "
                    f"provider's pricing page, so the cap would be enforced against a possibly "
                    f"stale rate. Verify it and update its 'checked' date before a large run.",
                    stacklevel=2,
                )
        if spec.azure:
            endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
            if not endpoint:
                raise RuntimeError(
                    "provider 'azure' needs AZURE_OPENAI_ENDPOINT in your environment or .env "
                    "(e.g. https://<account>.cognitiveservices.azure.com/)"
                )
            self.client = AzureOpenAI(
                azure_endpoint=endpoint,
                api_key=api_key,
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            )
        elif spec.foundry:
            endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
            if not endpoint:
                raise RuntimeError(
                    "provider 'azure_foundry' needs AZURE_OPENAI_ENDPOINT in your environment or "
                    ".env (e.g. https://<account>.cognitiveservices.azure.com/)"
                )
            self.client = OpenAI(
                base_url=f"{endpoint.rstrip('/')}/models",
                api_key=api_key,
                default_query={"api-version": os.getenv("AZURE_AI_FOUNDRY_API_VERSION", "2024-05-01-preview")},
            )
        else:
            self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.limiter = RateLimiter(max_rpm)

    def _request_params(self) -> dict:
        """Per-family request parameters. Reasoning models reject `max_tokens` and any
        non-default `temperature`; classic models reject `reasoning_effort`."""
        if self.reasoning:
            p: dict = {"max_completion_tokens": self.max_tokens}
            if self.reasoning_effort:
                p["reasoning_effort"] = self.reasoning_effort
            return p
        return {"max_tokens": self.max_tokens, "temperature": self.temperature}

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(min=1, max=20),
        # Only back off on errors a retry could fix. Retrying a permanent failure (exhausted
        # quota, bad key) wastes four billable calls and ~30s before surfacing the real cause.
        retry=retry_if_exception(is_transient),
        reraise=True,
    )
    def complete_messages(self, messages: list[dict]) -> LLMResponse:
        """Run one chat completion over an explicit message list, with token/latency/cost accounting.

        This is the entry point for the paper's "multi-prompting" structure (gap G4): Phase A0
        recovered that Zhang et al. inject their ~1,474 in-context examples as a SEQUENCE OF
        REPEATED ASSISTANT MESSAGES, one per batch — not by iterative re-querying. See
        docs/primary_source_findings.md §2.

        Retries transient API errors up to 4 times with exponential backoff; permanent errors
        raise immediately. The returned LLMResponse carries everything a run manifest needs
        for the week-6 cost/latency tables.
        """
        self.limiter.wait()
        # Local "thinking" models (e.g. gemma4 via Ollama) route their output to a reasoning channel
        # by default, leaving OpenAI-compat `content` empty. Disable it for self-hosted endpoints so
        # we get the gloss back. Hosted providers (openai/mistral/nvidia/deepseek) reject or ignore
        # this parameter, so it is gated on spec.local rather than sent everywhere. Gated ALSO on
        # `not self.reasoning`: a local reasoning model (e.g. gpt-oss served via Ollama) already gets
        # reasoning_effort from _request_params(), and duplicating the kwarg here is a TypeError
        # ("got multiple values for keyword argument"), not a silent override.
        extra = {"reasoning_effort": "none"} if (self.spec.local and not self.reasoning) else {}
        extra_body = {"options": {"num_ctx": self.num_ctx}} if (self.spec.local and self.num_ctx) else {}
        t0 = time.perf_counter()
        r = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            seed=self.seed,
            extra_body=extra_body,
            **self._request_params(),
            **extra,
        )
        return LLMResponse(
            text=(r.choices[0].message.content or "").strip(),
            prompt_tokens=r.usage.prompt_tokens,
            completion_tokens=r.usage.completion_tokens,
            latency_s=time.perf_counter() - t0,
            model=self.model,
        )

    def complete(self, system: str, user: str) -> LLMResponse:
        """Convenience wrapper: one system + one user message (retry lives in complete_messages)."""
        return self.complete_messages([{"role": "system", "content": system},
                                       {"role": "user", "content": user}])
