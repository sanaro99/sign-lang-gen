"""The March-prototype bridge must reproduce the MARCH prototype, not a later one.

This file replaces `test_poc_baseline.py`, which pinned the wrong artifact entirely: it tested
JSON parsing, an uppercase-English fallback, and non-manual-marker thresholds, none of which exist
in the March 2026 version (`asl-gen/src/gloss/translator.py` at commit 10d58ba). All three came
from `src/interpreter/`, committed 2026-05-23 — two months after the version under comparison.

What is pinned here:
  * the plain-line output handling ported from `GlossTranslator.translate` (no JSON anywhere)
  * the prompt files being byte-faithful in the parts the model actually sees
  * vocabulary injection, which is the March method's most distinctive feature
  * that the illustrative sentence picker covers the grammar rules the comparison turns on
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


march = _load("run_poc_march", "run_poc_march.py")


# --------------------------------------------------------------------------------------
# Output handling — a plain line, never JSON
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw,want", [
    ("LIBRARY WHERE", "LIBRARY WHERE"),
    ("  library where  ", "LIBRARY WHERE"),                 # uppercased
    ("LIBRARY WHERE.", "LIBRARY WHERE"),                    # punctuation stripped
    ("ASL Gloss: LIBRARY WHERE", "LIBRARY WHERE"),          # echoed label from its own examples
    ("gloss: LIBRARY WHERE", "LIBRARY WHERE"),
    ("LIBRARY WHERE\nSTORE GO", "LIBRARY WHERE"),           # "one line per input sentence"
    ("\n\nLIBRARY WHERE\n", "LIBRARY WHERE"),
    ("TOMORROW  STORE   GO", "TOMORROW STORE GO"),          # whitespace collapsed
])
def test_clean_gloss_line(raw, want):
    assert march.clean_gloss_line(raw) == want


@pytest.mark.parametrize("raw", ["", None, "   ", "!!!", "\n\n"])
def test_clean_gloss_line_degrades_to_empty_not_an_exception(raw):
    """An empty result is counted in the manifest; it must never raise or invent content."""
    assert march.clean_gloss_line(raw) == ""


def test_no_may_interpreter_machinery_leaks_back_in():
    """Guards against the previous mistake returning.

    March parsed no JSON, had no parse-failure fallback, and predicted no non-manual markers.
    Reintroducing any of these means the May interpreter is being reproduced again. `json` itself
    is legitimate here — the vocabulary file is JSON — so this checks for the May-specific
    constructs, and separately that the MODEL REPLY is never parsed as JSON.
    """
    src = (ROOT / "scripts" / "run_poc_march.py").read_text(encoding="utf-8")
    body = src.split('"""', 2)[-1]  # skip the docstring, which legitimately discusses both
    for banned in ("extract_json", "fallback_signs", "nmm_intent", "derive_nmm", "used_fallback"):
        assert banned not in body, f"{banned!r} belongs to the May interpreter, not March"

    # The reply handler must be plain-text only.
    import inspect
    handler = inspect.getsource(march.clean_gloss_line)
    assert "json" not in handler, "the model's reply must never be parsed as JSON"


def test_run_emits_no_marker_predictions():
    """March has no non-manual markers, so no row may carry one — a marker comparison is void."""
    src = (ROOT / "scripts" / "run_poc_march.py").read_text(encoding="utf-8")
    body = src.split('"""', 2)[-1]
    assert '"nmm"' not in body and "'nmm'" not in body


# --------------------------------------------------------------------------------------
# Prompt fidelity
# --------------------------------------------------------------------------------------

def test_provenance_comment_is_stripped_from_what_the_model_sees():
    import re
    raw = march.MARCH_PROMPT.read_text(encoding="utf-8")
    assert "PROVENANCE" in raw, "the provenance header must stay in the file for auditability"
    stripped = re.sub(r"<!--.*?-->\s*", "", raw, flags=re.DOTALL).strip()
    assert "PROVENANCE" not in stripped
    assert stripped.startswith("You are an expert ASL (American Sign Language) linguist.")


def test_prompt_carries_the_grammar_rules_the_comparison_turns_on():
    """These specific rules are what the technique comparison discusses; they must be present."""
    text = march.MARCH_PROMPT.read_text(encoding="utf-8")
    for rule in [
        "topic-comment structure",
        "put the question word (WHO, WHAT, WHERE, WHEN, WHY, HOW) at the END",
        "put NOT after the verb",
        "Adjectives come AFTER the noun",
        "Omit articles",
    ]:
        assert rule in text, f"missing grammar rule: {rule!r}"


def test_prompt_has_exactly_the_three_worked_examples():
    text = march.MARCH_PROMPT.read_text(encoding="utf-8")
    assert text.count("ASL Gloss:") == 3, "the March prompt shipped three examples, not six"


def test_vocabulary_is_the_march_manifest():
    v = json.loads(march.MARCH_VOCAB.read_text(encoding="utf-8"))
    assert v["count"] == len(v["glosses"]) == 1998
    assert v["source_commit"].startswith("10d58ba")
    assert v["glosses"] == sorted(set(v["glosses"])), "must stay sorted and deduplicated"
    assert all(g == g.upper() for g in v["glosses"])


# --------------------------------------------------------------------------------------
# Prompt assembly — vocabulary injection is the March method's defining feature
# --------------------------------------------------------------------------------------

def test_vocabulary_is_injected_into_the_system_prompt():
    system, user = march.build_march_messages(
        "Where is the library?", "RULES\nAVAILABLE SIGNS:\n{available_glosses}\nEND",
        ["LIBRARY", "WHERE", "BOOK"],
    )
    assert "LIBRARY, WHERE, BOOK" in system
    assert "{available_glosses}" not in system, "placeholder must be substituted, not left literal"
    assert user == 'English: "Where is the library?"\nASL Gloss:'


def test_real_prompt_and_vocab_compose_without_leftovers():
    import re
    template = re.sub(r"<!--.*?-->\s*", "",
                      march.MARCH_PROMPT.read_text(encoding="utf-8"), flags=re.DOTALL).strip()
    glosses = json.loads(march.MARCH_VOCAB.read_text(encoding="utf-8"))["glosses"]
    system, _ = march.build_march_messages("hello .", template, glosses)
    assert "{available_glosses}" not in system
    assert "ABDOMEN" in system and "LIBRARY" in system


# --------------------------------------------------------------------------------------
# Illustrative selection — must expose the rules, and must not be mistaken for a sample
# --------------------------------------------------------------------------------------

class _Ex:
    def __init__(self, text):
        self.text = text
        self.gloss = "REF"


def test_picker_covers_the_marker_categories_and_lengths():
    from aslgloss.config import NMM_LABELS
    test = [_Ex(f"who did the thing number {i} in the place") for i in range(3)]
    test += [_Ex(f"we should not do the thing number {i} here") for i in range(3)]
    test += [_Ex(" ".join(["word"] * 30)) for _ in range(2)]
    test += [_Ex(f"the committee met again in week {i}") for i in range(4)]
    gold = {}
    for ex in test[:3]:
        gold[" ".join(ex.text.split())] = dict.fromkeys(NMM_LABELS, False) | {"wh_question": True}
    for ex in test[3:6]:
        gold[" ".join(ex.text.split())] = dict.fromkeys(NMM_LABELS, False) | {"negation": True}

    picked = march.pick_illustrative(test, gold, 12)
    buckets = {b for b, _ in picked}
    assert "wh_question" in buckets, "the 'question word last' rule must be visible"
    assert "negation" in buckets, "the 'NOT after the verb' rule must be visible"
    assert {"long", "plain"} & buckets


def test_picker_returns_no_duplicates_and_respects_n():
    test = [_Ex(f"the committee met again in week {i}") for i in range(30)]
    picked = march.pick_illustrative(test, {}, 5)
    assert len(picked) <= 5
    assert len({ex.text for _, ex in picked}) == len(picked)
