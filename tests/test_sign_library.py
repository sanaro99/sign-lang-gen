import json

from aslgloss.baseline import GlossGenerator
from aslgloss.baseline.sign_library import SignLibrary, is_notation, word_forms
from aslgloss.data.loaders import Example

GLOSSES = ["CAR", "BUY", "STOP", "STUDY", "BLUE-COLOR", "BLUE-SAD", "DAUGHTER-IN-LAW", "THANK-YOU",
           "DOCTOR", "GO", "STORE", "YESTERDAY", "FS:A", "NUM:3"]


def lib(**kw):
    return SignLibrary(GLOSSES, synonyms={"automobile": ["CAR"], "physician": ["DOCTOR", "NOT-IN-LIB"]}, **kw)


def test_word_forms_cover_common_inflections():
    assert "car" in word_forms("cars")
    assert "stop" in word_forms("stopped")
    assert "study" in word_forms("studies")
    assert "buy" in word_forms("bought")


def test_lookup_kinds():
    L = lib()
    assert L.lookup("car") == (["CAR"], "direct")
    assert L.lookup("cars") == (["CAR"], "form")
    assert L.lookup("blue") == (["BLUE-COLOR", "BLUE-SAD"], "sense")
    assert L.lookup("automobile") == (["CAR"], "synonym")
    assert L.lookup("physician") == (["DOCTOR"], "synonym")   # unplayable synonym dropped
    assert L.lookup("thank you") == (["THANK-YOU"], "direct")
    assert L.lookup("zebra") == ([], "")


def test_snap_default_uses_word_forms_not_synonyms():
    gloss, swaps, left = lib().snap("IX-1p BOUGHT AUTOMOBILE CARS")
    assert gloss == "IX-1p BUY AUTOMOBILE CAR"
    assert [s.how for s in swaps] == ["form", "form"] and left == ["AUTOMOBILE"]


def test_word_forms_do_not_strip_er():
    assert "cat" not in word_forms("cater")


def test_snap_swaps_only_unambiguous_words_and_leaves_notation():
    L = lib()
    gloss, swaps, left = L.snap("YESTERDAY IX-1p BUY AUTOMOBILE CARS fs-JOHN IX-3p:i BLUE 3 ZEBRA", synonyms=True)
    assert gloss == "YESTERDAY IX-1p BUY CAR CAR fs-JOHN IX-3p:i BLUE 3 ZEBRA"
    assert [s.to_dict() for s in swaps] == [
        {"from": "AUTOMOBILE", "to": "CAR", "how": "synonym"},
        {"from": "CARS", "to": "CAR", "how": "form"}]
    assert left == ["BLUE", "ZEBRA"]   # BLUE has two senses: never guessed


def test_snap_takes_single_sense_entry():
    gloss, swaps, _ = lib().snap("DAUGHTER")
    assert gloss == "DAUGHTER-IN-LAW" and swaps[0].how == "sense"


def test_notation_detection():
    for t in ["IX-1p", "POSS-2p", "fs-TONY", "DCL:car", "3", "IX-3p:i", "SELF-1p", 'CL:3"drive"']:
        assert is_notation(t), t
    for t in ["CAR", "(2h)GROW-UP", "i:GIVE:j", "#ALL"]:
        assert not is_notation(t), t


def test_hint_block_lists_signs_and_missing_words():
    block = lib().hint_block("The physician bought a blue automobile for the zebra.")
    assert "physician -> (similar meaning, check it fits) DOCTOR" in block
    assert "bought -> BUY" in block
    assert "blue -> BLUE-COLOR | BLUE-SAD" in block
    assert "automobile -> (similar meaning, check it fits) CAR" in block
    assert block.splitlines()[-1] == "no sign: zebra"
    assert "the ->" not in block and "for ->" not in block


def test_from_motion_index(tmp_path):
    idx = tmp_path / "index.json"
    idx.write_text(json.dumps({"glosses": {"CAR": ["c1"], "GO": ["c2"]}}))
    syn = tmp_path / "syn.json"
    syn.write_text(json.dumps({"synonyms": {"automobile": ["CAR"]}}))
    L = SignLibrary.from_motion_index(idx, syn, extra=["HELLO"])
    assert L.playable("car") and L.playable("HELLO") and L.lookup("automobile")[0] == ["CAR"]


class StubLLM:
    def __init__(self, text):
        self.text, self.user = text, None

    def complete(self, system, user):
        self.user = user
        from types import SimpleNamespace
        return SimpleNamespace(text=self.text, prompt_tokens=1, completion_tokens=1, latency_s=0.0, cost_usd=0.0)


def test_generator_injects_hints_and_snaps():
    llm = StubLLM("Gloss: IX-1p BUY AUTOMOBILE ZEBRA")
    g = GlossGenerator(llm, prompt_file="asllrp_gloss.md", sign_library=lib(), snap_synonyms=True)
    r = g.generate(Example(text="I bought an automobile and a zebra.", gloss=""))
    assert "Signs the avatar can play" in llm.user and "automobile -> (similar meaning" in llm.user
    assert r.gloss == "IX-1p BUY CAR ZEBRA"
    assert r.library_swaps == [{"from": "AUTOMOBILE", "to": "CAR", "how": "synonym"}]
    assert r.library_unplayable == ["ZEBRA"]


def test_generator_without_snap_only_reports():
    llm = StubLLM("IX-1p BUY AUTOMOBILE")
    g = GlossGenerator(llm, prompt_file="asllrp_gloss.md", sign_library=lib(), snap_to_library=False)
    r = g.generate(Example(text="I bought an automobile.", gloss=""))
    assert r.gloss == "IX-1p BUY AUTOMOBILE" and r.library_unplayable == ["AUTOMOBILE"]


def test_generator_unchanged_without_library():
    llm = StubLLM("IX-1p BUY AUTOMOBILE")
    r = GlossGenerator(llm, prompt_file="asllrp_gloss.md").generate(Example(text="I bought an automobile.", gloss=""))
    assert r.gloss == "IX-1p BUY AUTOMOBILE" and r.library_swaps == [] and "avatar" not in llm.user


def test_snap_strips_corpus_decoration():
    L = SignLibrary(["WHY", "WANT", "FIND", "PAST", "NIGHT", "GO"])
    gloss, swaps, left = L.snap("(25)WHY WANT+ FIND/FIND-OUT PAST^NIGHT (1h)GOES")
    # WANT+ is already playable: the avatar's own token normaliser drops the "+".
    assert gloss == "WHY WANT+ FIND PAST NIGHT GO"
    assert [s.how for s in swaps] == ["notation"] * 3 + ["form"]
    assert left == []
