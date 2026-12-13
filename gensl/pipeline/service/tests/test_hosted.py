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
