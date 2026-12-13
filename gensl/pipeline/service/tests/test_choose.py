"""Plain English before translation and the best-of-several gloss pick (voice/plain.py, voice/choose.py)."""
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice.choose import Candidate, choose, overlap, pick, plan_sources, unplayable
from voice.plain import is_hard, preserves, rule_rewrite
from voice.translate import Translator


def run(coro):
    return asyncio.run(coro)


async def direct(fn, *args):
    return fn(*args)


class RuleSignIR:
    """Stands in for SignIR: a NOT in the gloss without a negation in the English is a high alarm."""
    def check(self, english, gloss, nmm=None):
        neg_e = any(w in english.lower().split() for w in ("not", "never", "no"))
        neg_g = "NOT" in gloss.split()
        status = "MATCH" if neg_e == neg_g else "MISMATCH"
        checks = {"negation": {"status": status, "confidence": "high" if status != "MATCH" else None}}
        checks["action"] = {"status": "MATCH" if "LOVE" in gloss else "UNKNOWN", "confidence": None}
        return {"status": "ok", "checks": checks}


# ---------------------------------------------------------------- plain English
def test_rules_spell_out_contractions_and_keep_emphasis_marks():
    text, changes = rule_rewrite("*Don't* tell her I'm here, it's been a secret and I can't wait.")
    assert text == "*Do not* tell her I am here, it has been a secret and I cannot wait."
    assert changes == ["Don't", "I'm", "it's", "can't"] or set(changes) == {"Don't", "I'm", "it's", "can't"}


def test_rules_leave_ambiguous_contractions_alone():
    assert rule_rewrite("He'd gone. She'd go.")[0] == "He'd gone. She'd go."


def test_short_plain_sentences_are_not_sent_for_a_rewrite():
    assert is_hard("Last week Maria bought a small black dog.") == []
    assert "passive voice" in is_hard("The cake was eaten by the dog last night.")
    assert "idiom or figure of speech" in is_hard("I finally figured it out.")


def test_a_rewrite_that_loses_a_number_name_or_negation_is_rejected():
    assert preserves("I have 3 dogs and Maria has two cats.", "I have three dogs. Maria has 2 cats.") == []
    lost = preserves("I have 3 dogs and Maria has two cats.", "I have dogs. She has cats.")
    assert any("numbers" in p for p in lost) and any("Maria" in p for p in lost)
    assert preserves("Pepper is very shy, but he loves children.",
                     "Pepper is shy. He does not love children.") == ["negation added or dropped"]
    assert preserves("Don't go.", "Do not go.") == []
    assert preserves("Where did she go?", "She went somewhere.") == ["question added or dropped"]


def test_translator_keeps_a_model_rewrite_only_when_it_preserves_the_facts():
    class Gen:
        def __init__(self, answer):
            self.answer = answer

        async def rewrite(self, system, text):
            return SimpleNamespace(text=self.answer, latency_s=0.1)

    good = run(Translator(Gen("Rewrite: The dog ate the cake last night."), plain_rules=True)
               .rewrite("The cake was eaten by the dog last night."))
    assert good.kept and good.text == "The dog ate the cake last night."
    bad = run(Translator(Gen("The dog did not eat the cake."), plain_rules=True)
              .rewrite("The cake was eaten by the dog last night."))
    assert not bad.kept and bad.text == "The cake was eaten by the dog last night."
    same = run(Translator(Gen("The dog ate the cake."), plain_rules=True).rewrite("The dog ate the cake."))
    assert not same.kept and same.rejected == ["no change"]


# ---------------------------------------------------------------- picking
def test_plan_sources_uses_plain_only_for_hard_sentences_and_fills_with_samples():
    assert plan_sources(3, ["plain", "fix", "sample"], ["15 words"]) == ["plain", "fix"]
    assert plan_sources(3, ["plain", "fix", "sample"], []) == ["fix", "sample-1"]
    assert plan_sources(4, ["sample"], []) == ["sample-1", "sample-2", "sample-3"]
    assert plan_sources(1, ["plain", "fix"], ["x"]) == []
    assert plan_sources(2, ["drop-not", "fix"], []) == ["drop-not", "fix"]


def test_unplayable_ignores_points_spelling_and_numbers():
    playable = lambda t: t.upper() in {"DOG", "BUY"}
    assert unplayable("IX-1p BUY fs-MARIA 3 DOG POSS-1p PUPPY", playable) == ["PUPPY"]
    assert unplayable("PUPPY", None) == []


def test_a_clean_first_gloss_is_signed_without_more_model_calls():
    calls = []

    async def make(source):
        calls.append(source)

    first = Candidate("PEPPER SHY BUT LOVE CHILDREN", english="Pepper is very shy, but he loves children.")
    c = run(choose("Pepper is very shy, but he loves children.", first, make, ["sample-1"], RuleSignIR(),
                   to_thread=direct))
    assert c.gloss == first.gloss and calls == [] and c.triggered == []


def test_an_added_negation_triggers_candidates_and_the_one_without_the_alarm_wins():
    english = "Pepper is very shy, but he loves children."
    made = {"fix": "PEPPER SHY BUT LOVE CHILDREN", "sample-1": "PEPPER SHY NOT LOVE CHILDREN"}

    async def make(source):
        return Candidate(made[source], source=source, english=english)

    first = Candidate("PEPPER SHY NOT LOVE CHILDREN", english=english)
    c = run(choose(english, first, make, ["fix", "sample-1"], RuleSignIR(), to_thread=direct))
    assert c.picked.source == "fix" and c.gloss == "PEPPER SHY BUT LOVE CHILDREN"
    assert c.reason == "fewer high-confidence meaning alarms"
    assert c.triggered and len(c.candidates) == 3


def test_a_source_with_nothing_to_offer_is_replaced_by_a_sample():
    seen = []

    async def make(source):
        seen.append(source)
        return None if source == "plain" else Candidate("DOG", source=source)

    first = Candidate("CAT CAT CAT CAT")   # sanity: a loop
    c = run(choose("The dog.", first, make, ["plain"], None, to_thread=direct))
    assert seen == ["plain", "sample-1"] and c.picked.source == "sample-1"


def test_mode_off_and_always():
    async def make(source):
        return Candidate("DOG BIG", source=source)

    first = Candidate("DOG")
    assert len(run(choose("The dog.", first, make, ["sample-1"], None, mode="off", to_thread=direct)).candidates) == 1
    c = run(choose("The dog.", Candidate("DOG"), make, ["sample-1"], None, mode="always", to_thread=direct))
    assert len(c.candidates) == 2 and c.picked.source == "first"   # nothing better: the first wins the tie


def test_words_bruce_cannot_sign_break_a_tie_between_equally_correct_glosses():
    playable = lambda t: t in {"CAR", "BUY", "IX-1p"}

    async def make(source):
        return Candidate("IX-1p BUY CAR", source=source)

    first = Candidate("IX-1p PURCHASE AUTOMOBILE")
    c = run(choose("I bought a car.", first, make, ["sample-1"], None, playable, to_thread=direct))
    assert c.triggered == ["2 word(s) Bruce cannot sign"]
    assert c.picked.source == "sample-1" and c.reason == "more words Bruce can sign"


def test_agreement_votes_for_the_gloss_the_samples_agree_on():
    cands = [Candidate("A B C", source="first"), Candidate("A B D", source="sample-1"),
             Candidate("A B D", source="sample-2")]
    for c in cands:
        c.signir = {"status": "unavailable"}
    assert pick(cands).source == "sample-1"
    assert overlap("A B C", "A B C") == 1.0 and overlap("A", "B") == 0.0


def test_future_going_to_becomes_will_but_places_and_past_plans_stay():
    assert rule_rewrite("Today we're gonna make a cake.")[0] == "Today we will make a cake."
    assert rule_rewrite("Who is going to pick up the kids?")[0] == "Who will pick up the kids?"
    assert rule_rewrite("I am going to the store.")[0] == "I am going to the store."
    assert rule_rewrite("I was going to call.")[0] == "I was going to call."


def test_a_negative_contraction_before_its_subject_is_left_alone():
    assert rule_rewrite("Why didn't you tell me?")[0] == "Why didn't you tell me?"
    assert rule_rewrite("Can't you hear me? I don't know.")[0] == "Can't you hear me? I do not know."


def test_drop_not_removes_an_added_negation_without_a_model_call():
    from voice.choose import drop_negation
    english = "Pepper is very shy, but he loves children."
    calls = []

    async def make(source):
        calls.append(source)
        if source == "drop-not":
            return drop_negation(english, first)
        return Candidate("PEPPER SHY NOT LOVE CHILDREN", source=source)

    first = Candidate("PEPPER SHY NOT LOVE CHILDREN", english=english)
    c = run(choose(english, first, make, plan_sources(2, ["drop-not", "sample"], []), RuleSignIR(), to_thread=direct))
    assert c.picked.source == "drop-not" and c.gloss == "PEPPER SHY LOVE CHILDREN"
    assert calls == ["drop-not", "sample-1"]          # it did not take the sample's slot
    # an English word that can carry negation keeps the NOT
    refused = Candidate("IX-3p NOT WANT GO", english="She refused to go.")
    refused.signir = {"status": "ok", "checks": {"negation": {"status": "MISMATCH", "confidence": "high"}}}
    assert drop_negation("She refused to go.", refused) is None
