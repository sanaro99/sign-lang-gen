"""Whole-video preparation (voice/prepare.py): the audio is fetched once and every sentence is signed in the
background, nearest the viewer first, with no audio sent by the extension."""
import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice.synth import WordSpec, utterance
from test_voice_stream import ORIGIN, FakeRecogniser, FakeSignIR, FakeTranslator, Generator, run

VID = "dQw4w9WgXcQ"


def video_audio():
    """Three sentences with long pauses between them."""
    a = [WordSpec("hello", 350), WordSpec("there.", 380, pause_after_ms=1200)]
    b = [WordSpec("how", 260), WordSpec("are", 220), WordSpec("you?", 400, pause_after_ms=1200)]
    c = [WordSpec("good", 300), WordSpec("bye.", 380)]
    pcm, words = utterance(a + b + c, lead_ms=400, tail_ms=900)
    return (pcm * 32767).astype(np.int16), words


def make_app(tmp_path, fetch, prepare=True):
    from app import create_app
    from voice.motion import MotionLibrary
    rec, tr = FakeRecogniser(), FakeTranslator()
    app = create_app(generator=Generator(), allowed_origin=ORIGIN, recogniser=rec, translator=tr,
                     rehearsal_dir=tmp_path / "rehearsal", embedder=None,
                     motion_library=MotionLibrary(tmp_path / "no-library"), signir=FakeSignIR(),
                     fetch_audio=fetch, prepare=prepare)
    return app, rec, tr


async def wait_status(c, jid, done, timeout=20.0, **body):
    t = 0.0
    while t < timeout:
        r = (await c.post(f"/v1/prepare/{jid}/status", json={"after": 0, **body})).json()
        if done(r["status"]):
            return r
        await asyncio.sleep(0.05)
        t += 0.05
    return r


def test_whole_video_is_signed_in_the_background_with_video_times(tmp_path):
    pcm, words = video_audio()
    fetched = []
    app, rec, tr = make_app(tmp_path, lambda vid: fetched.append(vid) or pcm)
    rec.script = words

    async def check(c):
        info = (await c.post("/v1/info")).json()
        assert info["prepare"]["available"] is True
        r = await c.post("/v1/prepare", json={"videoKey": "k1", "videoId": VID, "keepRehearsal": False})
        assert r.status_code == 201
        jid = r.json()["jobId"]
        r = await wait_status(c, jid, lambda s: s["phase"] in ("complete", "failed"))
        st = r["status"]
        assert st["phase"] == "complete" and st["error"] is None
        assert st["total"] == 3 and st["finished"] == 3 and st["readyUntilMs"] is None
        plans = sorted(r["plans"], key=lambda p: p["videoStartMs"])
        assert [p["gloss"] for p in plans] == ["HELLO THERE", "HOW ARE YOU", "GOOD BYE"]
        assert all(p["delivery"]["source"] == "prepared" for p in plans)
        # Video times are the speech times in the audio file.
        assert abs(plans[0]["videoStartMs"] - words[0].start_ms) < 300
        assert abs(plans[2]["videoEndMs"] - words[-1].end_ms) < 300
        # Saved for the video, so the extension can also find them later.
        saved = (await c.post("/v1/rehearsal", json={"videoKey": "k1", "fromMs": 0, "toMs": 1e9})).json()["plans"]
        assert len(saved) == 3
        # The same video again shares the job instead of downloading twice.
        again = (await c.post("/v1/prepare", json={"videoKey": "k1", "videoId": VID})).json()["jobId"]
        assert again == jid and fetched == [VID]
    run(app, check)


def test_work_starts_at_the_viewers_position(tmp_path):
    pcm, words = video_audio()
    app, rec, tr = make_app(tmp_path, lambda vid: pcm)
    rec.script = words
    third = [w for w in words if w.text == "good"][0].start_ms

    async def check(c):
        jid = (await c.post("/v1/prepare", json={"videoKey": "k2", "videoId": VID, "fromMs": third - 100})).json()["jobId"]
        r = await wait_status(c, jid, lambda s: s["phase"] == "complete")
        first = min(r["plans"], key=lambda p: p["seq"])
        assert first["gloss"] == "GOOD BYE"         # the sentence at the viewer's position came first
    run(app, check)


def test_failures_are_reported_not_hidden(tmp_path):
    from voice.prepare import PrepareError

    def fail(vid):
        raise PrepareError("download_failed")
    app, _, _ = make_app(tmp_path, fail)

    async def check(c):
        jid = (await c.post("/v1/prepare", json={"videoKey": "k3", "videoId": VID})).json()["jobId"]
        r = await wait_status(c, jid, lambda s: s["phase"] == "failed")
        assert r["status"]["error"] == "download_failed" and r["plans"] == []
        assert (await c.post("/v1/prepare", json={"videoKey": "k3", "videoId": "not an id"})).status_code == 400
        assert (await c.post(f"/v1/prepare/nope/status", json={})).status_code == 404
    run(app, check)


def test_can_be_turned_off(tmp_path):
    app, _, _ = make_app(tmp_path, lambda vid: None, prepare=False)

    async def check(c):
        assert (await c.post("/v1/info")).json()["prepare"]["available"] is False
        r = await c.post("/v1/prepare", json={"videoKey": "k4", "videoId": VID})
        assert r.status_code >= 400
    run(app, check)
