"""Provider registry: base URLs, key handling, and the unpriced-model warning.

No network calls — the OpenAI constructor is stubbed, so these assert only how we configure it.
"""
import pytest

from aslgloss.llm import client as C


@pytest.mark.parametrize("model,expected", [
    ("gpt-5-mini", True),
    ("o3-mini", True),
    # Regression (2026-07-30): gpt-oss-120b/20b are reasoning models too, but weren't in
    # _REASONING_PREFIXES -- they got the classic max_tokens=512 request shape, silently burned
    # the whole budget on hidden reasoning tokens, and returned EMPTY completions on anything
    # non-trivial (looked like a model-capability failure, was a request-shape bug).
    ("gpt-oss-120b", True),
    ("gpt-oss-20b", True),
    ("gpt-4o-2024-05-13", False),
    ("llama-3-3-70b-instruct", False),
])
def test_is_reasoning_model(model, expected):
    assert C.is_reasoning_model(model) is expected


def test_reasoning_model_request_params_omit_temperature(monkeypatch):
    # Reasoning models reject max_tokens/temperature and need max_completion_tokens instead;
    # gpt-oss additionally needs its own reasoning_effort vocabulary (see client.py comment) --
    # here just check the classic-vs-reasoning branch picks the right keys for a gpt-oss model.
    import openai
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: None)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "x")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.cognitiveservices.azure.com/")
    # allow_unpriced: this test is about request SHAPE, not spend. gpt-oss-120b has no PRICING
    # entry by design (Azure rates are account-specific), and construction now refuses without
    # one -- see test_paid_model_without_pricing_is_REFUSED below.
    llm = C.LLMClient(provider="azure_foundry", model="gpt-oss-120b", temperature=0.0,
                       reasoning_effort="none", allow_unpriced=True)
    params = llm._request_params()
    assert "temperature" not in params
    assert "max_tokens" not in params
    assert params["max_completion_tokens"] == llm.max_tokens
    assert params["reasoning_effort"] == "none"


@pytest.fixture()
def captured(monkeypatch):
    """Capture the kwargs LLMClient passes to the OpenAI constructor."""
    seen = {}

    class FakeOpenAI:
        def __init__(self, **kw):
            seen.update(kw)

    import openai
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    return seen


@pytest.mark.parametrize("provider,expected_url,key_env", [
    ("openai", None, "OPENAI_API_KEY"),
    ("mistral", "https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    ("nvidia", "https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY"),
    ("deepseek", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
])
def test_hosted_providers_use_their_own_url_and_key(provider, expected_url, key_env,
                                                    captured, monkeypatch):
    monkeypatch.setenv(key_env, "test-key")
    monkeypatch.setitem(C.PRICING, "some-model", {"in": 1.0, "out": 1.0})
    C.LLMClient(provider=provider, model="some-model")
    assert captured["base_url"] == expected_url
    assert captured["api_key"] == "test-key"


def test_local_provider_uses_base_url_env_and_tolerates_missing_key(captured, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPEN_MODEL_BASE_URL", "http://localhost:9999/v1")
    C.LLMClient(provider="open", model="gemma4:latest")
    assert captured["base_url"] == "http://localhost:9999/v1"
    assert captured["api_key"] == "not-needed"


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="unknown provider"):
        C.LLMClient(provider="anthropic-ish", model="x")


def test_missing_key_names_the_env_var(captured, monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        C.LLMClient(provider="mistral", model="x")


def test_paid_model_without_pricing_is_refused(captured, monkeypatch):
    """Silent $0 makes BudgetGuard a no-op on a billed model, so this must FAIL, not warn.

    A warning does not stop a spend. Refusing at construction costs nothing, because no request
    has been sent yet. This is why every paid run in results/summary.csv records $0.00.
    """
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.delitem(C.PRICING, "unpriced-model", raising=False)
    with pytest.raises(C.UnpricedModelError, match="no PRICING entry"):
        C.LLMClient(provider="deepseek", model="unpriced-model")


def test_unpriced_model_can_be_run_only_by_explicit_opt_in(captured, monkeypatch):
    """The escape hatch exists, but has to be asked for -- it is never the default."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.delitem(C.PRICING, "unpriced-model", raising=False)
    C.LLMClient(provider="deepseek", model="unpriced-model", allow_unpriced=True)


def test_inherited_unverified_rate_warns(captured, monkeypatch, recwarn):
    """A stale rate mis-reports cost as silently as a missing one, so flag unverified entries."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    C.LLMClient(provider="openai", model="gpt-4o-mini")
    assert [w for w in recwarn if "never been checked" in str(w.message)]


def test_local_model_without_pricing_does_not_warn(captured, monkeypatch, recwarn):
    """Self-hosted runs genuinely cost nothing; no warning should fire."""
    C.LLMClient(provider="open", model="gemma4:latest")
    assert not [w for w in recwarn if "PRICING" in str(w.message)]


def test_local_reasoning_model_does_not_double_pass_reasoning_effort(monkeypatch):
    """Regression: a reasoning model (e.g. gpt-oss) served locally via provider='open' hit
    `f() got multiple values for keyword argument 'reasoning_effort'` -- _request_params() already
    sets it for reasoning models, and complete_messages' `extra` (gated only on spec.local) set it
    again, so the two **-unpacks collided. Fixed by also gating `extra` on `not self.reasoning`."""
    import openai

    class FakeCompletions:
        def create(self, **kw):
            captured_kwargs.update(kw)

            class R:
                choices = [type("C", (), {"message": type("M", (), {"content": "ok"})()})]
                usage = type("U", (), {"prompt_tokens": 1, "completion_tokens": 1})

            return R()

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    captured_kwargs: dict = {}
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: FakeClient())
    monkeypatch.setenv("OPEN_MODEL_BASE_URL", "http://localhost:9999/v1")
    llm = C.LLMClient(provider="open", model="gpt-oss:20b", reasoning_effort="none")
    llm.complete("sys", "user")  # must not raise TypeError
    assert captured_kwargs["reasoning_effort"] == "none"
