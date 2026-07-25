"""Provider registry: base URLs, key handling, and the unpriced-model warning.

No network calls — the OpenAI constructor is stubbed, so these assert only how we configure it.
"""
import pytest

from aslgloss.llm import client as C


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


def test_paid_model_without_pricing_warns(captured, monkeypatch):
    """Silent $0 would make BudgetGuard a no-op on a billed model — that must be loud."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.delitem(C.PRICING, "unpriced-model", raising=False)
    with pytest.warns(UserWarning, match="no PRICING entry"):
        C.LLMClient(provider="deepseek", model="unpriced-model")


def test_local_model_without_pricing_does_not_warn(captured, monkeypatch, recwarn):
    """Self-hosted runs genuinely cost nothing; no warning should fire."""
    C.LLMClient(provider="open", model="gemma4:latest")
    assert not [w for w in recwarn if "PRICING" in str(w.message)]
