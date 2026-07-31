"""The prototype-replication bridge must reproduce the prototype, not an improved version of it.

Everything here pins behaviour that, if it silently drifted, would make
docs/poc_vs_research_comparison.md a comparison against something the professor never saw:

  * the parser's tolerances and failure modes, ported from asl-gen/src/interpreter/planner.py
  * the uppercase-English fallback (the single most score-flattering behaviour on an
    ASLG-PC12-style reference, hence the one that must stay honest and countable)
  * the NMM thresholds, which are the PROTOTYPE's own, quoted from its prompt — if we ever
    "tune" these the comparison stops being fair
  * the prompt files being byte-identical in the parts the model actually sees
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    """Import scripts/run_poc_baseline.py by path (scripts/ is not an importable package)."""
    spec = importlib.util.spec_from_file_location(
        "run_poc_baseline", ROOT / "scripts" / "run_poc_baseline.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


poc = _load_script()


# --------------------------------------------------------------------------------------
# Parsing — ported tolerances
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw", [
    '{"sign_sequence": ["A"]}',
    '```json\n{"sign_sequence": ["A"]}\n```',          # fenced, the prototype stripped these
    '```\n{"sign_sequence": ["A"]}\n```',
    'Sure! Here you go: {"sign_sequence": ["A"]} hope that helps',   # prose either side
])
def test_extract_json_object_tolerances(raw):
    assert poc.extract_json_object(raw) == {"sign_sequence": ["A"]}


@pytest.mark.parametrize("raw", ["", None, "no json here", "{not: valid}", '["a", "list"]'])
def test_extract_json_object_returns_none_on_failure(raw):
    """None is what triggers the retry-then-fallback path; it must not raise or coerce."""
    assert poc.extract_json_object(raw) is None


def test_gloss_normalization_matches_prototype():
    # Uppercased, punctuation stripped, non-conforming tokens dropped entirely.
    assert poc.clean_sign_list(["library", "Where?", "  book  "]) == ["LIBRARY", "WHERE", "BOOK"]
    assert poc.clean_sign_list(["!!!", "", "---"]) == []
    assert poc.clean_sign_list("not a list") == []
    assert poc.clean_sign_list([None, 3, {"a": 1}]) == []


def test_nmm_intent_clamped_and_fully_keyed():
    got = poc.clean_nmm_intent({"brow_raise": 5.0, "head_shake": -2, "eye_squint": "oops"})
    assert got["brow_raise"] == 1.0      # clamped to [0, 1]
    assert got["head_shake"] == 0.0
    assert got["eye_squint"] == 0.0      # unparseable -> 0.0, never an exception
    assert set(got) == set(poc._NMM_KEYS)
    assert poc.clean_nmm_intent(None)["brow_raise"] == 0.0


# --------------------------------------------------------------------------------------
# The fallback — the behaviour most likely to flatter the prototype if it went unnoticed
# --------------------------------------------------------------------------------------

def test_fallback_is_the_english_input_uppercased():
    assert poc.fallback_signs("I do not agree with that.") == [
        "I", "DO", "NOT", "AGREE", "WITH", "THAT",
    ]


def test_fallback_respects_the_twelve_token_cap():
    assert len(poc.fallback_signs(" ".join(f"word{i}" for i in range(30)))) == 12


# --------------------------------------------------------------------------------------
# NMM thresholds — the prototype's own, from its prompt's "Hard rules"
# --------------------------------------------------------------------------------------

def _intent(**kw):
    return poc.clean_nmm_intent(kw)


def test_yes_no_threshold_is_strictly_above_point_six():
    assert poc.derive_nmm(_intent(brow_raise=0.61))["yes_no_question"] is True
    assert poc.derive_nmm(_intent(brow_raise=0.6))["yes_no_question"] is False


def test_wh_question_requires_both_conditions():
    """Prompt says: eye_squint > 0.4 AND brow_raise > 0.3. Either alone must not fire."""
    assert poc.derive_nmm(_intent(eye_squint=0.5, brow_raise=0.4))["wh_question"] is True
    assert poc.derive_nmm(_intent(eye_squint=0.5, brow_raise=0.2))["wh_question"] is False
    assert poc.derive_nmm(_intent(eye_squint=0.3, brow_raise=0.9))["wh_question"] is False


def test_negation_threshold():
    assert poc.derive_nmm(_intent(head_shake=0.51))["negation"] is True
    assert poc.derive_nmm(_intent(head_shake=0.5))["negation"] is False


def test_conditional_is_never_predicted():
    """The prototype has no conditional marker at all, so it must score recall 0 on that label.

    Inventing a proxy (e.g. mapping head_tilt to 'if') would hand the prototype credit for a
    capability it does not have, and would be OUR choice, not its documented behaviour.
    """
    hot = _intent(brow_raise=1.0, eye_squint=1.0, head_shake=1.0,
                  head_nod=1.0, head_tilt_left=1.0, head_tilt_right=1.0, mouth_open=1.0)
    assert poc.derive_nmm(hot)["conditional"] is False


def test_derived_nmm_covers_exactly_the_scored_labels():
    from aslgloss.config import NMM_LABELS
    assert set(poc.derive_nmm(_intent())) == set(NMM_LABELS)


# --------------------------------------------------------------------------------------
# Prompt fidelity
# --------------------------------------------------------------------------------------

def test_provenance_comment_is_stripped_from_what_the_model_sees():
    """The HTML provenance header is ours; the prototype's model never saw it."""
    import re
    raw = poc.POC_SYSTEM_PROMPT.read_text(encoding="utf-8")
    assert "PROVENANCE" in raw, "provenance header must stay in the file for auditability"
    stripped = re.sub(r"<!--.*?-->\s*", "", raw, flags=re.DOTALL).strip()
    assert "PROVENANCE" not in stripped
    assert stripped.startswith("You are a fluent American Sign Language (ASL) interpreter.")


def test_shots_are_the_prototypes_six_and_parse_as_json():
    shots = json.loads(poc.POC_SHOTS.read_text(encoding="utf-8"))["examples"]
    assert len(shots) == 6, "the prototype shipped exactly six few-shot examples"
    for ex in shots:
        assert set(ex) == {"user", "assistant"}
        parsed = json.loads(ex["assistant"])
        # Every shot must demonstrate the output shape the parser expects.
        assert "sign_sequence" in parsed and "nmm_intent" in parsed


def test_user_message_reproduces_the_prototypes_layout():
    system, user = poc.build_poc_messages(
        "Where is the library?", "SYS", [{"user": "U1", "assistant": "A1"}]
    )
    assert system == "SYS"
    assert user.startswith("Few-shot examples (do not echo back):")
    assert "--- Example 1 input ---\nU1" in user
    assert "--- Example 1 output ---\nA1" in user
    assert "--- Now you ---" in user
    # The audio-derived fields the prototype required, pinned to neutral placeholders.
    assert "Emotion: neutral (0.00)" in user
    assert "Speaking rate (wps): 2.50" in user
    assert "Flags: role_shifts:allowed, classifiers:allowed" in user
    assert user.rstrip().endswith("Respond with one JSON object only.")


# --------------------------------------------------------------------------------------
# Example selection — this function produces the OUTPUT THE PROFESSOR READS, so a
# mislabelled example is a correctness bug, not a cosmetic one.
# --------------------------------------------------------------------------------------

def _load_comparison_builder():
    spec = importlib.util.spec_from_file_location(
        "build_poc_comparison", ROOT / "scripts" / "build_poc_comparison.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cmp_mod = _load_comparison_builder()


def _rows(sentences):
    """Build the {normalized source: row} maps _pick_examples expects."""
    poc = {s: {"source": s, "hypothesis": "X", "used_fallback": False} for s in sentences}
    study = {s: {"source": s, "hypothesis": "Y", "reference": "Z"} for s in sentences}
    return poc, study


def test_marker_sentence_is_never_relabelled_as_plain_when_its_bucket_is_full():
    """A negation sentence must not render under 'Plain declarative sentence'.

    With limit_per_bucket=1 the second negation sentence cannot be placed. It must be DROPPED,
    not demoted into a length bucket whose heading would misdescribe it to the reader.
    """
    sents = [f"this is negation sentence number {i} about something" for i in range(2)]
    poc, study = _rows(sents)
    gold = {s: {"negation": True, "yes_no_question": False,
                "wh_question": False, "conditional": False} for s in sents}

    picked = cmp_mod._pick_examples(poc, study, {}, gold, limit_per_bucket=1)

    assert len(picked) == 1
    assert picked[0]["bucket"] == "Negation"
    assert all(p["bucket"] != "Plain declarative sentence" for p in picked)


def test_unmarked_sentences_still_reach_the_length_buckets():
    """The guard must not starve the plain/long buckets of genuinely unmarked sentences."""
    plain = "the committee met again last week in brussels"
    long_s = " ".join(["clause"] * 30)
    poc, study = _rows([plain, long_s])
    gold = {s: dict.fromkeys(
        ["yes_no_question", "wh_question", "conditional", "negation"], False)
        for s in (plain, long_s)}

    buckets = {p["bucket"] for p in cmp_mod._pick_examples(poc, study, {}, gold, 2)}
    assert buckets == {"Plain declarative sentence", "Long multi-clause sentence"}


def test_sentences_missing_from_the_study_run_are_skipped():
    """Pairing is by sentence; an unpaired row would render with a blank comparison column."""
    poc = {"a sentence only the prototype ran": {
        "source": "a sentence only the prototype ran", "hypothesis": "X", "used_fallback": False}}
    assert cmp_mod._pick_examples(poc, {}, {}, {}, 2) == []
