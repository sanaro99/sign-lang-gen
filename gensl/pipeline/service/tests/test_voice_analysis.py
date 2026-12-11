"""Voice features, segmentation and delivery analysis on synthetic signals (tasks 1.7)."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice.baseline import SpeakerBaseline
from voice.delivery import analyze
from voice.features import compute_frames
from voice.segment import Span, speech_activity, utterances
from voice.synth import WordSpec, utterance

SR = 16000
SENTENCE = ["we", "went", "to", "the", "market", "today."]


PITCH_ST = [2.0, 0.5, -1.0, -1.5, 1.0, -2.5]     # declination with word-level movement
LEVEL_DB = [1.5, 0.0, -2.0, -2.5, 1.0, -1.0]


def specs(f0=140.0, db=-20.0, **over):
    return [WordSpec(w, ms=240 + 40 * (len(w) // 3), f0=f0 * 2 ** (PITCH_ST[i] / 12), db=db + LEVEL_DB[i], **over)
            for i, w in enumerate(SENTENCE)]


def run(word_specs, baseline, start_ms=0, **kw):
    x, words = utterance(word_specs, start_ms=start_ms)
    frames = compute_frames(x, start_ms=start_ms)
    act = speech_activity(frames)
    span = Span(words[0].start_ms - 50, words[-1].end_ms + 50)
    return analyze(frames, act, words, span, baseline, "u", valence_fn=lambda t: 0.0, **kw)


def warmed(n=4, **over):
    b = SpeakerBaseline()
    for i in range(n):
        f0 = over.get("f0", 140.0) * (1 + 0.03 * ((i % 3) - 1))
        run(specs(**{**over, "f0": f0}), b)
    return b


# Features ---------------------------------------------------------------

@pytest.mark.parametrize("f0", [80, 110, 150, 220, 300, 400])
def test_yin_within_one_percent(f0):
    t = np.arange(SR) / SR
    x = 0.3 * np.sin(2 * np.pi * f0 * t) + 0.15 * np.sin(4 * np.pi * f0 * t) + 0.05 * np.sin(6 * np.pi * f0 * t)
    fr = compute_frames(x)
    assert fr.voiced.mean() > 0.95
    assert abs(np.median(fr.f0_hz[fr.voiced]) - f0) / f0 < 0.01


def test_loudness_step_is_measured_in_db():
    t = np.arange(SR) / SR
    tone = np.sin(2 * np.pi * 200 * t)
    fr = compute_frames(np.concatenate([0.05 * tone, 0.05 * 10 ** 0.5 * tone]))
    a, b = np.median(fr.loudness_db[10:90]), np.median(fr.loudness_db[110:190])
    assert b - a == pytest.approx(10.0, abs=0.3)


def test_noise_is_unvoiced():
    fr = compute_frames(np.random.default_rng(0).normal(0, 0.05, SR))
    assert fr.voiced.mean() < 0.02


def test_slower_rolloff_raises_spectral_tilt():
    soft, _ = utterance([WordSpec("a", ms=800, rolloff=2.2)])
    loud, _ = utterance([WordSpec("a", ms=800, rolloff=1.0)])
    t_soft = np.median(compute_frames(soft).tilt_db[40:100])
    t_loud = np.median(compute_frames(loud).tilt_db[40:100])
    assert t_loud - t_soft > 6


# Segmentation -------------------------------------------------------------

def _speech(ms):
    return [WordSpec("la", ms=250, pause_after_ms=50) for _ in range(ms // 300)]


def test_runs_finds_true_and_false_stretches():
    from voice.segment import _runs
    m = np.array([True, True, False, False, False, True, False])
    assert _runs(m, True) == [(0, 2), (5, 6)]
    assert _runs(m, False) == [(2, 5), (6, 7)]


def test_short_gaps_are_bridged_but_kept_in_raw_activity():
    x, words = utterance([WordSpec("la", ms=300, pause_after_ms=120), WordSpec("la", ms=300)])
    act = speech_activity(compute_frames(x))
    gap = slice(words[0].end_ms // 10 + 2, words[1].start_ms // 10 - 2)
    assert not act.raw[gap].any() and act.speech[gap].all()


def test_utterances_split_at_long_pause_only():
    a = _speech(1200)
    x1, _ = utterance(a[:-1] + [replace(a[-1], pause_after_ms=700)] + _speech(1200))
    x2, _ = utterance(a[:-1] + [replace(a[-1], pause_after_ms=300)] + _speech(1200))
    assert len(utterances(compute_frames(x1))) == 2
    assert len(utterances(compute_frames(x2))) == 1


def test_long_speech_is_force_split_at_short_pauses_under_6_seconds():
    words = [WordSpec("la", ms=280, pause_after_ms=40 if i % 7 else 180) for i in range(70)]
    x, w = utterance(words)
    spans = utterances(compute_frames(x))
    assert len(spans) >= 4
    assert all(s.end_ms - s.start_ms <= 6_010 for s in spans)
    gaps = [(a.end_ms + b.start_ms) / 2 for a, b in zip(w, w[1:]) if b.start_ms - a.end_ms >= 150]
    for s in spans[:-1]:            # every cut lands inside one of the longer pauses
        assert min(abs(s.end_ms - g) for g in gaps) <= 120


# Delivery -----------------------------------------------------------------

def test_normal_speech_is_normal():
    d = run(specs(), warmed())
    assert d.voice_level == "normal"
    assert abs(d.arousal) < 0.35


def test_uniformly_loud_high_speaker_is_normalised():
    over = {"db": -8.0, "f0": 230.0}
    d = run(specs(**over), warmed(**over))
    assert d.voice_level == "normal"


# Level changes follow the ranges reported for vocal effort: raised speech
# about +7 dB and +3 semitones, shouting about +14 dB and +8 semitones.

def test_shout_after_normal_speech():
    d = run(specs(db=-6.0, f0=222.0, rolloff=1.0), warmed())
    assert d.voice_level == "shout"
    assert d.arousal > 0.4


def test_raised_voice():
    d = run(specs(db=-13.0, f0=168.0, rolloff=1.35), warmed())
    assert d.voice_level == "raised"


def test_soft_voice():
    d = run(specs(db=-28.0, f0=128.0, rolloff=2.0), warmed())
    assert d.voice_level == "soft"


def test_whisper_has_no_voicing():
    d = run(specs(whisper=True, db=-30.0), warmed())
    assert d.voice_level == "whisper"


def test_one_emphasised_word_is_prominent():
    s = specs()
    s[4] = replace(s[4], db=-13.0, ms=int(s[4].ms * 1.6), f0=s[4].f0 * 2 ** (3 / 12))
    d = run(s, warmed())
    marked = [w.text for w in d.words if w.prominent]
    assert marked == ["market"]
    assert d.contrastive in (True, False)
    assert all("loud_z" in w.measures for w in d.words)


def test_flat_utterance_has_no_prominence():
    d = run(specs(), warmed())
    assert not any(w.prominent for w in d.words)


def test_pause_classes_and_clause_boundaries():
    s = [WordSpec("well,", pause_after_ms=120), WordSpec("I", pause_after_ms=420),
         WordSpec("think", pause_after_ms=1250), WordSpec("so.")]
    d = run(s, warmed())
    got = [(p.after_word, p.cls, p.clause_boundary) for p in d.pauses]
    assert got == [(0, "brief", True), (1, "medium", False), (2, "long", False)]
    assert any(h.kind == "pause" for h in d.hesitations)


@pytest.mark.parametrize("end_f0,expected", [(190.0, "rising"), (100.0, "falling"), (140.0, "level")])
def test_final_contour(end_f0, expected):
    s = specs()
    s[-1] = replace(s[-1], ms=400, f0=140.0, f0_end=end_f0)
    assert run(s, warmed()).contour == expected


def test_fast_speech_raises_rate_ratio():
    b = warmed()
    fast = [WordSpec(w, ms=int((240 + 40 * (len(w) // 3)) * 0.65), pause_after_ms=30) for w in SENTENCE]
    d = run(fast, b)
    assert d.rate_ratio > 1.25


def test_filler_is_hesitation_and_not_text():
    s = specs()
    s.insert(2, WordSpec("um", ms=350))
    d = run(s, warmed())
    assert "um" not in d.text.split()
    assert [h.kind for h in d.hesitations] == ["filler"]


def test_delivery_serialises_with_measurements():
    d = run(specs(), warmed()).to_dict()
    assert d["voiceLevel"] == "normal"
    assert set(d["measures"]) >= {"loud_z", "pitch_z", "tilt_z", "rate_z"}
    assert all(w["measures"] for w in d["words"])
