"""The gloss check before the avatar: sanity, SignIR, at most one retry (voice/gloss_check.py)."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice.gloss_check import review, sanity, verdict


def res(**checks):
    return {"status": "ok", "checks": {k: {"status": s, "confidence": c, "reason": f"{k} {s}"}
                                       for k, (s, c) in checks.items()}}


class FakeSignIR:
    available = True

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def check(self, english, gloss, nmm=None):
        self.calls.append(gloss)
        return self.answers[gloss]


async def direct(fn, *a):
    return fn(*a)


def run(english, gloss, signir, retry=None, outcome="ok"):
    return asyncio.run(review(english, gloss, outcome, signir, retry, to_thread=direct))


def test_sanity_spots_empty_loops_and_runaway_output():
    assert sanity("Hello there.", "HELLO") == []
    assert "empty gloss" in sanity("Hello.", "")
    assert any("repeated" in p for p in sanity("I like it.", "IX-1p LIKE LIKE LIKE LIKE"))
    assert any("signs for" in p for p in sanity("Hi.", "A B C D E F G H"))
    assert sanity("Hi.", "HI", outcome="truncated")


def test_a_high_confidence_alarm_gets_one_retry_which_is_kept_when_it_fixes_it():
    signir = FakeSignIR({"IX-1p HAVE DOG": res(numbers=("MISSING", "high"), action=("MATCH", None)),
                         "IX-1p HAVE DOG THREE": res(numbers=("MATCH", None), action=("MATCH", None))})
    notes = []

    async def retry(note):
        notes.append(note)
        return "IX-1p HAVE DOG THREE", "ok"

    rv = run("I have three dogs.", "IX-1p HAVE DOG", signir, retry)
    assert rv.gloss == "IX-1p HAVE DOG THREE" and rv.verdict == "match" and rv.retry["kept"]
    assert len(notes) == 1 and "numbers" in notes[0]


def test_a_retry_that_makes_another_fact_worse_is_thrown_away():
    signir = FakeSignIR({"IX-1p NOT LIKE": res(action=("MISMATCH", "high"), negation=("MATCH", None)),
                         "IX-1p ENJOY": res(action=("MATCH", None), negation=("MISSING", "high"))})

    async def retry(note):
        return "IX-1p ENJOY", "ok"

    rv = run("I don't like it.", "IX-1p NOT LIKE", signir, retry)
    assert rv.gloss == "IX-1p NOT LIKE" and rv.verdict == "alarm"
    assert not rv.retry["kept"] and rv.retry["worse"] == ["negation"]


def test_low_confidence_alarms_and_unknowns_do_not_trigger_a_retry():
    called = []

    async def retry(note):
        called.append(note)
        return "X", "ok"

    rv = run("Where are you from?", "WHERE IX-2p FROM?", FakeSignIR({"WHERE IX-2p FROM?": res(action=("MISSING", "low"))}), retry)
    assert not called and rv.verdict == "alarm"
    rv = run("Where are you from?", "WHERE IX-2p FROM?", FakeSignIR({"WHERE IX-2p FROM?": res(action=("UNKNOWN", None))}), retry)
    assert not called and rv.verdict == "unknown"


def test_could_not_tell_is_never_reported_as_verified():
    assert verdict(res(action=("UNKNOWN", None), numbers=("UNKNOWN", None))) == "unknown"
    assert verdict({"status": "unavailable", "reason": "not installed"}) == "unchecked"
    assert verdict(res(action=("MATCH", None), numbers=("UNKNOWN", None))) == "match"
    assert run("Hi.", "HI", None).verdict == "unchecked"


def test_a_retry_that_adds_stray_points_is_thrown_away_even_when_signir_likes_it():
    signir = FakeSignIR({"IX-1p HAVE DOG 3": res(numbers=("MISMATCH", "high")),
                         "IX-1p HAVE 3 DOG IX-1p-PL": res(numbers=("MATCH", None))})

    async def retry(note):
        return "IX-1p HAVE 3 DOG IX-1p-PL", "ok"

    rv = run("I have three dogs.", "IX-1p HAVE DOG 3", signir, retry)
    assert rv.gloss == "IX-1p HAVE DOG 3" and not rv.retry["kept"] and rv.retry["added"]
