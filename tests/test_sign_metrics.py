"""Sign-selection and ordering metrics — SECONDARY / EXPLORATORY.

Not in the frozen pre-registration (§3 names BLEU-4 primary). Reported because they measure
something BLEU structurally cannot: whether the right SIGN was chosen, separately from whether
it was spelled in ASLLRP's citation form, and separately again from ordering.
"""
import sacrebleu

from aslgloss.evaluation.metrics import order_score, sign_f1


def test_citation_form_variants_score_as_correct_signs():
    """The motivating case. Every sign is right and correctly ordered; only the ASLLRP
    decoration differs. BLEU-4 calls this a total miss."""
    h = ["WHY BORN WANT", "FIND IX"]
    r = ["(25)WHY (S)BORN WANT+", "FIND/FIND-OUT^#OUT IX-3p:i"]
    s = sign_f1(h, r)
    assert s["sign_f1"] == 1.0
    assert order_score(h, r) == 1.0
    assert sacrebleu.corpus_bleu(h, [r], tokenize="none").score == 0.0


def test_wrong_signs_are_penalised():
    s = sign_f1(["CAT DOG"], ["CAT BIRD"])
    assert s["sign_precision"] == 0.5 and s["sign_recall"] == 0.5


def test_multiset_semantics_a_sign_needed_twice_must_appear_twice():
    once = sign_f1(["WANT GO"], ["WANT WANT GO"])
    assert once["sign_recall"] < 1.0, "producing one WANT must not satisfy two"


def test_order_is_measured_separately_from_selection():
    """Same signs, reversed. Selection is perfect; ordering is not."""
    h, r = ["ALPHA BETA GAMMA DELTA"], ["DELTA GAMMA BETA ALPHA"]
    assert sign_f1(h, r)["sign_f1"] == 1.0
    assert order_score(h, r) < 1.0


def test_prosody_tokens_contribute_no_lexical_core():
    """5"pause" has no citation form any dictionary could supply, so it must not count as a
    missed SIGN -- that is a notation gap, not a selection error."""
    assert sign_f1(['WANT'], ['WANT 5"pause"'])["sign_recall"] == 1.0


def test_empty_input_is_zero_not_a_crash():
    assert sign_f1([], [])["sign_f1"] == 0.0
    assert order_score([], []) == 0.0
