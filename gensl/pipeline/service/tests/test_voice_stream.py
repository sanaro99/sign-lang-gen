"""Contract v1 streaming API with fake recogniser and translator (task 2.6)."""
import asyncio
import base64
import json
import sys
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice.delivery import Word
from voice.synth import WordSpec, utterance
from voice.translate import Translation

ORIGIN = "chrome-extension://" + "a" * 32
CHUNK = 4000            # 250 ms at 16 kHz


class FakeRecogniser:
    """Returns the scripted words that fall inside the audio it is given."""
    name = "fake-asr"

    def __init__(self):
        self.script: list[Word] = []
        self.calls = 0

    def transcribe(self, audio, offset_ms=0):
        self.calls += 1
        end = offset_ms + len(audio) / 16
        return [w for w in self.script if offset_ms - 50 <= w.start_ms < end]


class FakeTranslator:
    def __init__(self):
        self.seen = []

    def info(self):
        return {"promptAddition": "test"}

    async def translate(self, doc_id, d, note=""):
        self.seen.append(d.text)
        gloss = " ".join(w.text.upper().strip(".,?!") for w in d.words if not w.filler)
        return Translation(d.text, gloss, "ok", {"latencyS": 0})


class FakeSignIR:
    available = True

    def facts(self, english):
        return {"status": "ok", "graph": {"mentions": [], "events": []}}

    def check(self, english, gloss, nmm=None):
        return {"status": "ok", "checks": {"action": {"status": "UNKNOWN", "confidence": None, "reason": "test"}}}


class Generator:
    def info(self):
        return {"contractVersion": "0", "mode": "stub", "recipients": [
            {"role": "generation_service", "name": "test", "declaredLocation": "this_device", "receives": ["caption_text"]}],
            "generation": {}, "prompts": []}


def make_app(tmp_path):
    from app import create_app
    rec, tr = FakeRecogniser(), FakeTranslator()
    from voice.motion import MotionLibrary
    app = create_app(generator=Generator(), allowed_origin=ORIGIN, recogniser=rec,
                     translator=tr, rehearsal_dir=tmp_path / "rehearsal", embedder=None,
                     motion_library=MotionLibrary(tmp_path / "no-library"), signir=FakeSignIR())
    return app, rec, tr


def speech():
    """Two utterances separated by 900 ms, then a silent tail."""
    a = [WordSpec("hello", 350), WordSpec("there.", 380, pause_after_ms=900)]
    b = [WordSpec("how", 260), WordSpec("are", 220), WordSpec("you?", 400)]
    return utterance(a + b, lead_ms=400, tail_ms=900)


def chunks(pcm, video_start_ms=10_000.0, rate=1.0):
    out = []
    for i in range(0, len(pcm), CHUNK):
        part = pcm[i:i + CHUNK]
        v0 = video_start_ms + i / 16 * rate
        out.append({"seq": len(out), "videoStartMs": v0, "videoEndMs": v0 + len(part) / 16 * rate,
                    "sampleRate": 16000, "pcm16": base64.b64encode((part * 32767).astype("<i2").tobytes()).decode()})
    return out


def run(app, action):
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8787",
                                     headers={"Origin": ORIGIN}) as c:
            async with app.router.lifespan_context(app):
                return await action(c)
    return asyncio.run(go())


async def poll(c, sid, want, timeout=20.0):
    plans, t = [], 0.0
    while t < timeout:
        r = (await c.get(f"/v1/streams/{sid}/plans", params={"after": 0})).json()
        plans = r["plans"]
        if len(plans) >= want:
            return plans, r["status"]
        await asyncio.sleep(0.1)
        t += 0.1
    return plans, r["status"]


def test_two_utterances_become_two_timed_plans(tmp_path):
    app, rec, tr = make_app(tmp_path)
    pcm, words = speech()
    rec.script = words

    async def check(c):
        sid = (await c.post("/v1/streams", json={"videoKey": "vid-1"})).json()["streamId"]
        for ch in chunks(pcm):
            assert (await c.post(f"/v1/streams/{sid}/audio", json=ch)).status_code == 204
        plans, status = await poll(c, sid, 2)
        assert [p["outcome"] for p in plans] == ["ok", "ok"]
        posted = (await c.post(f"/v1/streams/{sid}/plans", json={"after": 1})).json()["plans"]
        assert [p["seq"] for p in posted] == [2]
        assert (await c.post(f"/v1/streams/{sid}/plans", json={"after": -1})).status_code == 400
        assert tr.seen == ["hello there.", "how are you?"]
        first, second = plans
        assert abs(first["videoStartMs"] - (10_000 + words[0].start_ms)) < 120
        assert abs(second["videoStartMs"] - (10_000 + words[2].start_ms)) < 120
        assert first["plan"]["signs"][0]["gloss"] == "HELLO"
        assert second["plan"]["grammar"][0]["type"] == "wh_question"     # HOW ... ?
        assert set(first["timings"]) >= {"asrMs", "analysisMs", "translateMs", "planMs", "speechEndToReadyMs"}
        assert "voiceLevel" in first["delivery"] and first["missingSigns"] == ["HELLO", "THERE"]
        assert status["bufferedMs"] <= 30_000
        assert (await c.delete(f"/v1/streams/{sid}")).status_code == 204
        assert (await c.get(f"/v1/streams/{sid}/plans")).status_code == 404
    run(app, check)


def test_double_speed_maps_to_video_clock(tmp_path):
    app, rec, _ = make_app(tmp_path)
    pcm, words = speech()
    rec.script = words

    async def check(c):
        sid = (await c.post("/v1/streams", json={"videoKey": "vid-2"})).json()["streamId"]
        for ch in chunks(pcm, 0.0, rate=2.0):
            await c.post(f"/v1/streams/{sid}/audio", json=ch)
        plans, _ = await poll(c, sid, 2)
        assert abs(plans[1]["videoStartMs"] - 2 * words[2].start_ms) < 200
        assert abs(plans[1]["timeScale"] - 2.0) < 0.05
    run(app, check)


def test_seek_discards_audio_from_before_the_seek(tmp_path):
    app, rec, tr = make_app(tmp_path)
    pcm, words = speech()
    rec.script = words
    first_half = chunks(pcm)[:6]           # 1.5 s: the first utterance has not closed yet

    async def check(c):
        sid = (await c.post("/v1/streams", json={"videoKey": "vid-3"})).json()["streamId"]
        for ch in first_half:
            await c.post(f"/v1/streams/{sid}/audio", json=ch)
        assert (await c.post(f"/v1/streams/{sid}/reset", json={"videoTimeMs": 60_000})).status_code == 204
        silence = np.zeros(16000 * 2)
        for ch in chunks(silence, 60_000.0):
            await c.post(f"/v1/streams/{sid}/audio", json=ch)
        await asyncio.sleep(0.5)
        plans, status = await poll(c, sid, 1, timeout=1.0)
        assert plans == [] and tr.seen == []
        assert status["resets"] == 1
    run(app, check)


def test_unannounced_jump_in_video_time_counts_as_seek(tmp_path):
    app, rec, _ = make_app(tmp_path)
    pcm, words = speech()
    rec.script = words

    async def check(c):
        sid = (await c.post("/v1/streams", json={"videoKey": "vid-4"})).json()["streamId"]
        cs = chunks(pcm)
        await c.post(f"/v1/streams/{sid}/audio", json=cs[0])
        jumped = {**cs[1], "videoStartMs": 90_000.0, "videoEndMs": 90_250.0}
        await c.post(f"/v1/streams/{sid}/audio", json=jumped)
        status = (await c.get(f"/v1/streams/{sid}/plans")).json()["status"]
        assert status["resets"] == 1
    run(app, check)


def test_buffer_never_exceeds_30_seconds_of_audio(tmp_path):
    app, rec, _ = make_app(tmp_path)
    t = np.arange(16000 * 40) / 16000
    tone = 0.2 * np.sin(2 * np.pi * 150 * t) * (1 + 0.5 * np.sin(2 * np.pi * 4 * t))

    async def check(c):
        sid = (await c.post("/v1/streams", json={"videoKey": "vid-5"})).json()["streamId"]
        peak = 0
        for ch in chunks(tone):
            await c.post(f"/v1/streams/{sid}/audio", json=ch)
            peak = max(peak, (await c.get(f"/v1/streams/{sid}/plans")).json()["status"]["bufferedMs"])
        assert peak <= 30_500
    run(app, check)


def test_rehearsal_keeps_plans_never_audio(tmp_path):
    app, rec, _ = make_app(tmp_path)
    pcm, words = speech()
    rec.script = words

    async def check(c):
        sid = (await c.post("/v1/streams", json={"videoKey": "vid-6", "keepRehearsal": True})).json()["streamId"]
        for ch in chunks(pcm):
            await c.post(f"/v1/streams/{sid}/audio", json=ch)
        await poll(c, sid, 2)
        files = list((tmp_path / "rehearsal").glob("*.json"))
        assert len(files) == 1
        text = files[0].read_text(encoding="utf-8")
        assert "pcm16" not in text and "vid-6" not in text
        hits = (await c.post("/v1/rehearsal", json={"videoKey": "vid-6", "fromMs": 0, "toMs": 60_000})).json()
        assert len(hits["plans"]) == 2
        none = (await c.post("/v1/rehearsal", json={"videoKey": "other", "fromMs": 0, "toMs": 60_000})).json()
        assert none["plans"] == []
    run(app, check)


def test_speaker_tracker_separates_and_reidentifies_speakers():
    from voice.speakers import SpeakerTracker
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=256), rng.normal(size=256)
    def near(v):
        e = v + rng.normal(scale=0.6, size=256)
        return e / np.linalg.norm(e)
    t = SpeakerTracker()
    got = [t.assign(near(v), 2.0) for v in (a, a, b, a, b)]
    assert [g.speaker for g in got] == ["s0", "s0", "s1", "s0", "s1"]
    assert all(g.confidence >= 0.8 for g in got[1:])
    short = t.assign(near(a), 0.5)
    assert short.speaker == "s1" and short.confidence == 0.0       # too short: keep previous, no role shift


def test_plans_carry_the_motion_handoff_when_a_library_is_present(tmp_path):
    from app import create_app
    from test_voice_motion import make_library
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    rec, tr = FakeRecogniser(), FakeTranslator()
    app = create_app(generator=Generator(), allowed_origin=ORIGIN, recogniser=rec,
                     translator=tr, rehearsal_dir=tmp_path / "rehearsal", embedder=None,
                     motion_library=make_library(lib_dir), signir=FakeSignIR())
    pcm, words = speech()
    rec.script = words

    async def check(c):
        sid = (await c.post("/v1/streams", json={"videoKey": "vid-m"})).json()["streamId"]
        for ch in chunks(pcm):
            await c.post(f"/v1/streams/{sid}/audio", json=ch)
        plans, _ = await poll(c, sid, 2)
        m = plans[0]["motion"]
        assert m["version"] == "slg-motion/1" and m["transcript"]["text"] == "hello there."
        assert m["signir"]["status"] == "ok"
        assert [s["kind"] for s in m["signs"]] == ["fingerspell", "fingerspell"] or m["unsupported"]
        assert {"signirMs", "motionMs"} <= set(plans[0]["timings"])
        info = (await c.get("/v1/info")).json()
        assert info["motion"]["available"] and info["signir"]["available"]
    run(app, check)


def test_health_work_goes_up_with_audio_but_not_with_polling(tmp_path):
    """The hosted server switches itself off when "work" stands still, also with a paused video open in a tab."""
    app, *_ = make_app(tmp_path)

    async def act(c):
        async def work():
            return (await c.get("/health")).json()["work"]
        sid = (await c.post("/v1/streams", json={"videoKey": "vid-w"})).json()["streamId"]
        seen = [await work()]
        for ch in list(chunks(speech()[0]))[:2]:
            await c.post(f"/v1/streams/{sid}/audio", json=ch)
            seen.append(await work())
        await c.post(f"/v1/streams/{sid}/plans", json={"after": 0})
        return [*seen, await work()]
    assert run(app, act) == [0, 1, 2, 2]


def test_contract_validation(tmp_path):
    app, _, _ = make_app(tmp_path)

    async def check(c):
        assert (await c.post("/v1/streams", json={"videoKey": "x"}, headers={"Origin": "https://evil.example"})).status_code == 403
        assert (await c.post("/v1/streams", json={"videoKey": ""})).status_code == 400
        assert (await c.post("/v1/streams", json={"videoKey": "x", "extra": 1})).status_code == 400
        sid = (await c.post("/v1/streams", json={"videoKey": "x"})).json()["streamId"]
        good = chunks(np.zeros(4000))[0]
        for bad in ({**good, "sampleRate": 44100}, {**good, "pcm16": "abc"}, {**good, "videoEndMs": -1},
                    {**good, "extra": True}, {k: v for k, v in good.items() if k != "seq"}):
            assert (await c.post(f"/v1/streams/{sid}/audio", json=bad)).status_code == 400
        assert (await c.post("/v1/streams/nope/audio", json=good)).status_code == 404
        for _ in range(3):
            assert (await c.post("/v1/streams", json={"videoKey": "y"})).status_code == 201
        assert (await c.post("/v1/streams", json={"videoKey": "z"})).status_code == 503
        info = (await c.get("/v1/info")).json()
        assert info["contractVersion"] == "1" and info["recogniser"] == "fake-asr"
        assert info["recipients"][0]["receives"] == ["video_audio"]
    run(app, check)


def test_page_origins_loopback_only(tmp_path):
    """A configured local page (the live demo) may open streams; other origins stay refused."""
    from app import create_app
    from voice.motion import MotionLibrary
    page = "http://127.0.0.1:8000"
    app = create_app(generator=Generator(), allowed_origin=ORIGIN, recogniser=FakeRecogniser(),
                     translator=FakeTranslator(), rehearsal_dir=tmp_path / "rehearsal", embedder=None,
                     motion_library=MotionLibrary(tmp_path / "no-library"), signir=FakeSignIR(), page_origins=[page])

    async def act(c):
        ok = await c.post("/v1/streams", json={"videoKey": "demo"}, headers={"Origin": page})
        pre = await c.options("/v1/streams", headers={"Origin": page})
        bad = await c.post("/v1/streams", json={"videoKey": "demo"}, headers={"Origin": "http://127.0.0.1:9999"})
        return ok, pre, bad
    ok, pre, bad = run(app, act)
    assert ok.status_code == 201 and ok.headers["access-control-allow-origin"] == page
    assert pre.status_code == 204 and pre.headers["access-control-allow-origin"] == page
    assert bad.status_code == 403
    import pytest
    with pytest.raises(ValueError):
        create_app(generator=Generator(), allowed_origin=ORIGIN, embedder=None, page_origins=["https://example.com"])


def test_access_token_required_when_set(tmp_path):
    """A hosted server (accessToken set) refuses calls without the shared token; preflight and /health stay open."""
    from app import create_app
    from voice.motion import MotionLibrary
    app = create_app(generator=Generator(), allowed_origin=ORIGIN, recogniser=FakeRecogniser(),
                     translator=FakeTranslator(), rehearsal_dir=tmp_path / "rehearsal", embedder=None,
                     motion_library=MotionLibrary(tmp_path / "no-library"), signir=FakeSignIR(), access_token="s3cret")

    async def act(c):
        none = await c.post("/v1/streams", json={"videoKey": "v"})
        wrong = await c.post("/v1/streams", json={"videoKey": "v"}, headers={"X-SLG-Token": "nope"})
        ok = await c.post("/v1/streams", json={"videoKey": "v"}, headers={"X-SLG-Token": "s3cret"})
        pre = await c.options("/v1/streams")
        health = await c.get("/health")
        return none, wrong, ok, pre, health
    none, wrong, ok, pre, health = run(app, act)
    assert none.status_code == 401 and wrong.status_code == 401
    assert none.json()["error"]["category"] == "unauthorized"
    assert ok.status_code == 201
    assert pre.status_code == 204 and "x-slg-token" in pre.headers["access-control-allow-headers"]
    assert health.status_code == 200


def test_best_of_several_replaces_a_first_gloss_with_a_meaning_alarm(tmp_path, monkeypatch):
    """gloss.choose on: the first gloss adds a NOT, a sampled candidate does not, and the sample is signed."""
    import config
    from app import create_app
    from voice.motion import MotionLibrary
    cfg = config.load()
    patched = {**cfg, "gloss": {**cfg["gloss"], "choose": {**cfg["gloss"]["choose"], "mode": "problems",
                                                             "candidates": 2, "order": ["sample"]}}}
    monkeypatch.setattr(config, "load", lambda: patched)

    class Sampling(FakeTranslator):
        async def translate(self, doc_id, d, note="", *, english=None, temperature=None, seed=None):
            self.seen.append((d.text, seed))
            words = [w.text.upper().strip(".,?!") for w in d.words if not w.filler]
            gloss = " ".join(words if seed else [words[0], "NOT", *words[1:]])
            return Translation(d.text, gloss, "ok", {"latencyS": 0})

    class NegationSignIR(FakeSignIR):
        def check(self, english, gloss, nmm=None):
            bad = "NOT" in gloss.split() and "not" not in english.lower()
            return {"status": "ok", "checks": {"negation": {"status": "MISMATCH" if bad else "MATCH",
                                                            "confidence": "high" if bad else None, "reason": "t"}}}

    rec, tr = FakeRecogniser(), Sampling()
    app = create_app(generator=Generator(), allowed_origin=ORIGIN, recogniser=rec, translator=tr,
                     rehearsal_dir=tmp_path / "rehearsal", embedder=None,
                     motion_library=MotionLibrary(tmp_path / "no-library"), signir=NegationSignIR())
    pcm, words = speech()
    rec.script = words

    async def check(c):
        sid = (await c.post("/v1/streams", json={"videoKey": "vid-1"})).json()["streamId"]
        for ch in chunks(pcm):
            await c.post(f"/v1/streams/{sid}/audio", json=ch)
        plans, _ = await poll(c, sid, 2)
        first = plans[0]
        assert first["gloss"] == "HELLO THERE"
        assert first["choice"]["picked"] == "sample-1"
        assert first["choice"]["reason"] == "fewer high-confidence meaning alarms"
        assert [x["gloss"] for x in first["choice"]["candidates"]] == ["HELLO NOT THERE", "HELLO THERE"]
        assert first["check"]["verdict"] == "match" and first["check"]["retry"] is None
        assert tr.seen[:2] == [("hello there.", None), ("hello there.", 1)]
        assert "chooseMs" in first["timings"]
    run(app, check)
