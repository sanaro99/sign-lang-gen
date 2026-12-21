"""Settings for running the service on a hosted server (deploy/aws)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_service_declares_this_device_by_default(monkeypatch):
    import config
    import generator
    monkeypatch.setattr(config, "load", lambda: {**config.DEFAULTS})
    r = generator.service_recipient()
    assert r["declaredLocation"] == "this_device" and r["origin"].startswith("http://127.0.0.1:")


def test_hosted_service_declares_remote_with_its_address(monkeypatch):
    """The consent list must not say "this device" when audio goes to a hosted server."""
    import config
    import generator
    monkeypatch.setattr(config, "load", lambda: {**config.DEFAULTS, "publicUrl": "https://1-2-3-4.sslip.io/"})
    r = generator.service_recipient()
    assert r == {"role": "generation_service", "name": "GenSL hosted service", "origin": "https://1-2-3-4.sslip.io",
                 "declaredLocation": "remote", "receives": ["caption_text"]}


def test_access_token_and_public_url_come_from_the_environment(monkeypatch):
    import config
    monkeypatch.setenv("SLG_ACCESS_TOKEN", "t")
    monkeypatch.setenv("SLG_PUBLIC_URL", "https://h.example")
    config.load.cache_clear()
    try:
        cfg = config.load()
        assert cfg["accessToken"] == "t" and cfg["publicUrl"] == "https://h.example"
    finally:
        config.load.cache_clear()


def test_daily_budget_stops_at_the_limit_and_resets_the_next_day():
    """A public extension carries its token, so a hosted server caps pay-per-use model calls per day."""
    import pytest
    from generator import DailyBudget, DailyLimitReached
    day = ["2026-12-20"]
    b = DailyBudget(2, today=lambda: day[0])
    b.take(); b.take()
    with pytest.raises(DailyLimitReached):
        b.take()
    assert b.info() == {"limit": 2, "used": 2}
    day[0] = "2026-12-21"
    assert b.info() == {"limit": 2, "used": 0}
    b.take()
    assert b.info() == {"limit": 2, "used": 1}


def test_daily_budget_of_zero_means_no_limit():
    from generator import DailyBudget
    b = DailyBudget(0)
    for _ in range(1000):
        b.take()
    assert b.info()["limit"] == 0


def test_daily_calls_come_from_the_environment(monkeypatch):
    import config
    monkeypatch.setenv("SLG_DAILY_CALLS", "5000")
    config.load.cache_clear()
    try:
        assert config.load()["llm"]["dailyCalls"] == 5000
    finally:
        config.load.cache_clear()


def test_several_extension_origins_are_allowed(monkeypatch):
    """The unpacked build and a Chrome Web Store listing have different IDs; a hosted server can allow both."""
    from fastapi.testclient import TestClient
    from app import create_app

    class Generator:
        def info(self):
            return {"mode": "live", "recipients": []}

    a, b = "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "chrome-extension://bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    app = create_app(generator=Generator(), allowed_origin=f"{a}, {b}", embedder=None, page_origins=[], access_token="")
    with TestClient(app) as client:
        for origin in (a, b):
            r = client.options("/v1/streams", headers={"origin": origin})
            assert r.status_code == 204 and r.headers["access-control-allow-origin"] == origin
        assert client.options("/v1/streams", headers={"origin": "chrome-extension://cccc"}).status_code == 403


def test_a_non_extension_origin_in_the_list_is_refused():
    import pytest
    from app import create_app

    class Generator:
        def info(self):
            return {"mode": "live", "recipients": []}

    with pytest.raises(ValueError):
        create_app(generator=Generator(), allowed_origin="chrome-extension://a,https://evil.example", embedder=None,
                   page_origins=[])


def test_a_model_on_the_hosted_server_is_not_declared_on_this_device(monkeypatch):
    """Gemma runs on the hosted server next to the service: the consent list must not say "this device"."""
    import config
    from generator import LocalGenerator
    g = LocalGenerator.__new__(LocalGenerator)
    g.llm, g.model = {"baseUrl": "http://127.0.0.1:11434/v1"}, "gemma4:e4b"
    monkeypatch.setattr(config, "load", lambda: {**config.DEFAULTS, "publicUrl": "https://1-2-3-4.sslip.io"})
    r = g._model_recipient()
    assert r["declaredLocation"] == "remote" and r["origin"] == "https://1-2-3-4.sslip.io"
    monkeypatch.setattr(config, "load", lambda: {**config.DEFAULTS})
    assert g._model_recipient()["declaredLocation"] == "this_device"
    g.llm = {"baseUrl": "https://bedrock-mantle.us-west-2.api.aws/v1"}
    assert g._model_recipient()["declaredLocation"] == "remote"
