"""Preparation from captions (voice/captions.py, CaptionPrepareJob): glosses are made ahead from the caption text
the viewer's browser sends, and the live audio stream signs each caption sentence with the voice's delivery."""
import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice.captions import CaptionError, parse, sentences, span, text_delivery
from voice.delivery import Word
from test_voice_stream import ORIGIN, FakeRecogniser, FakeSignIR, FakeTranslator, Generator, chunks, poll, run, speech

VID = "dQw4w9WgXcQ"
START = 10_000.0      # chunks() puts the clip at this video time


def asr_cues(words, offset=START):
    """Speech-recognition captions as YouTube rolls them: one cue per word pair, every word timed."""
    cues = []
    for i in range(0, len(words), 2):
        part = words[i:i + 2]
        s = offset + part[0].start_ms
        cues.append({"startMs": s, "endMs": offset + part[-1].end_ms + 50,
                     "words": [[offset + w.start_ms - s, w.text.strip(".?!")] for w in part]})
    return {"kind": "asr", "cues": cues}


def test_rolling_speech_recognition_lines_do_not_stretch_words_over_pauses():
    # As YouTube sends them: each line stays on screen about 5 s while the next rolls in 2 s later, and a stray
    # full stop or zero-width space can sit in a word list.
    c = parse({"kind": "asr", "lang": "en", "cues": [
        {"startMs": 0, "endMs": 5000, "words": [[0, "we"], [300, "made"], [600, "bread\u200b"]]},
        {"startMs": 2000, "endMs": 7000, "words": [[0, "."], [1200, "then"], [1500, "we"], [1800, "ate"]]},
        {"startMs": 6000, "endMs": 11000, "words": [[0, "it"], [400, "all"]]}]})
    assert [w.text for w in c.words] == ["we", "made", "bread.", "then", "we", "ate", "it", "all"]
    bread = c.words[2]
    assert bread.end_ms == 600 + 400 + 70 * len("bread.")    # not 3200, where "then" starts after a pause
    groups = sentences(c.words)
    assert [" ".join(w.text for w in g) for g in groups] == ["we made bread.", "then we ate", "it all"]
    assert span(groups[0]).end_ms < 1500


def test_speech_recognition_captions_become_timed_words_without_repeats_or_labels():
    c = parse({"kind": "asr", "lang": "en", "cues": [
        {"startMs": 1000, "endMs": 3000, "words": [[0, "so"], [400, "today"]]},
        {"startMs": 1000, "endMs": 3000, "words": [[0, "so"], [400, "today"]]},     # rolled again
        {"startMs": 3000, "endMs": 4000, "text": "[Music]"},
        {"startMs": 5000, "endMs": 6000, "words": [[0, "we"], [300, "cook"]]}]})
    assert [(w.text, w.start_ms) for w in c.words] == [("so", 1000), ("today", 1400), ("we", 5000), ("cook", 5300)]
    assert c.words[0].end_ms == 1400                        # the next word's start
    assert c.words[-1].end_ms == 5300 + 400 + 70 * 4        # not the line's end: a guess at the word's length


def test_uploaded_captions_share_each_line_time_evenly():
    c = parse({"kind": "manual", "cues": [{"startMs": 0, "endMs": 1200, "text": "Where are you from?"}]})
    assert [w.start_ms for w in c.words] == [0, 300, 600, 900]
    assert [g[-1].text for g in sentences(c.words)] == ["from?"]


@pytest.mark.parametrize("bad", [
    None, {"kind": "asr"}, {"kind": "other", "cues": [{"startMs": 0, "endMs": 1}]},
    {"kind": "asr", "cues": []}, {"kind": "asr", "cues": [{"startMs": 5, "endMs": 1, "text": "x"}]},
    {"kind": "asr", "cues": [{"startMs": 0, "endMs": 1, "text": "x", "extra": 1}]},
    {"kind": "asr", "cues": [{"startMs": 0, "endMs": 1, "words": [["0", "x"]]}]},
    {"kind": "asr", "cues": [{"startMs": float("nan"), "endMs": 1, "text": "x"}]},
])
def test_bad_caption_payloads_are_refused(bad):
    with pytest.raises(CaptionError):
        parse(bad)


def test_sentences_end_at_punctuation_or_at_a_pause():
    w = lambda t, s: Word(t, s, s + 300)
    words = [w("hi.", 0), w("how", 400), w("are", 700), w("you", 1000), w("we", 2100), w("go", 2400)]
    assert [[x.text for x in g] for g in sentences(words)] == [["hi."], ["how", "are", "you"], ["we", "go"]]


def test_a_caption_question_gets_a_rising_contour_and_neutral_voice():
    d = text_delivery([Word("are", 0, 200), Word("you", 200, 400), Word("ok?", 400, 700)], "c1")
    assert d.contour == "rising" and d.voice_level == "normal" and d.rate_ratio == 1.0
    assert text_delivery([Word("fine.", 0, 300)], "c2").contour == "level"


def make_app(tmp_path, prepare=False):
    from app import create_app
    from voice.motion import MotionLibrary
    rec, tr = FakeRecogniser(), FakeTranslator()
    app = create_app(generator=Generator(), allowed_origin=ORIGIN, recogniser=rec, translator=tr,
                     rehearsal_dir=tmp_path / "rehearsal", embedder=None,
                     motion_library=MotionLibrary(tmp_path / "no-library"), signir=FakeSignIR(), prepare=prepare)
    return app, rec, tr


async def until(c, jid, done, timeout=20.0):
    t = 0.0
    while t < timeout:
        r = (await c.post(f"/v1/prepare/{jid}/status", json={"after": 0})).json()
        if done(r["status"]):
            return r
        await asyncio.sleep(0.05)
        t += 0.05
    return r


def test_captions_are_glossed_ahead_and_live_audio_only_adds_the_voice(tmp_path):
    """Even with audio downloads off (a hosted server), captions prepare every gloss; the live stream then needs
    no speech recognition and no second translation, and its plans carry the voice analysis."""
    app, rec, tr = make_app(tmp_path, prepare=False)
    pcm, words = speech()
    rec.script = words

    async def check(c):
        info = (await c.post("/v1/info")).json()
        assert info["prepare"] == {"available": False, "captions": True}
        assert (await c.post("/v1/prepare", json={"videoKey": "k1", "videoId": VID})).status_code == 503
        r = await c.post("/v1/prepare", json={"videoKey": "k1", "videoId": VID, "captions": asr_cues(words)})
        assert r.status_code == 201
        jid = r.json()["jobId"]
        st = (await until(c, jid, lambda s: s["phase"] in ("complete", "failed")))["status"]
        assert st["phase"] == "complete" and st["total"] == 2 and st["done"] == 2
        assert tr.seen == ["hello there", "how are you"]          # glossed before any audio arrived
        sid = (await c.post("/v1/streams", json={"videoKey": "k1", "prepareJobId": jid})).json()["streamId"]
        for ch in chunks(pcm):
            assert (await c.post(f"/v1/streams/{sid}/audio", json=ch)).status_code == 204
        plans, _ = await poll(c, sid, 2)
        assert [p["gloss"] for p in plans] == ["HELLO THERE", "HOW ARE YOU"]
        assert rec.calls == 0 and len(tr.seen) == 2               # no recognition, no second translation
        assert abs(plans[0]["videoStartMs"] - (START + words[0].start_ms)) < 120
        assert abs(plans[1]["videoStartMs"] - (START + words[2].start_ms)) < 120
        assert "asrMs" not in plans[0]["timings"] and "glossWaitMs" in plans[0]["timings"]
        assert "translateMs" not in plans[0]["timings"]
        assert plans[0]["delivery"]["voiceLevel"] in ("whisper", "soft", "normal", "raised", "shout")
    run(app, check)


def test_a_stream_with_a_job_for_another_video_recognises_speech_as_usual(tmp_path):
    app, rec, tr = make_app(tmp_path)
    pcm, words = speech()
    rec.script = words

    async def check(c):
        jid = (await c.post("/v1/prepare", json={"videoKey": "other", "videoId": VID,
                                                 "captions": asr_cues(words)})).json()["jobId"]
        sid = (await c.post("/v1/streams", json={"videoKey": "k1", "prepareJobId": jid})).json()["streamId"]
        for ch in chunks(pcm):
            await c.post(f"/v1/streams/{sid}/audio", json=ch)
        plans, _ = await poll(c, sid, 2)
        assert len(plans) == 2 and rec.calls >= 2
    run(app, check)


def test_unreached_sentences_are_glossed_on_demand_once(tmp_path):
    """Audio that arrives before the job reached a sentence: the stream glosses it, and the job does not again."""
    from voice.captions import parse as parse_captions
    from voice.prepare import CaptionPrepareJob
    from voice.stream import Dependencies, Rehearsal, SignContext
    pcm, words = speech()
    tr = FakeTranslator()

    async def go():
        deps = Dependencies(recogniser=FakeRecogniser(), translator=tr, signir=FakeSignIR())
        job = CaptionPrepareJob("j", "k", parse_captions(asr_cues(words, 0)), deps, Rehearsal(), False)
        job.closed = True                 # stop the job's own loop: only on-demand glossing happens
        job._task.cancel()
        job.sentences = [__import__("voice.prepare", fromlist=["Sentence"]).Sentence(i, __import__(
            "voice.captions", fromlist=["span"]).span(g)) for i, g in enumerate(job.groups)]
        d = text_delivery(job.groups[1], "c2")
        g1 = await job.gloss_for(1, SignContext("live:x"), d, lambda: True, {})
        g2 = await job.gloss_for(1, SignContext("live:x"), d, lambda: True, {})
        assert g1 is g2 and g1.tr.gloss == "HOW ARE YOU" and tr.seen == ["how are you"]
    asyncio.run(go())
