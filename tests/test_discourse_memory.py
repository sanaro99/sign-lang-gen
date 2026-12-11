from aslgloss.context import DiscourseMemory
from aslgloss.data import build_paragraphs
from aslgloss.data.loaders import Example


def _story():
    ex = [
        Example(text="Yesterday I met Maria at the store.", gloss="", doc_id="d", sent_idx=0),
        Example(text="Maria told me about her new car.", gloss="", doc_id="d", sent_idx=1),
        Example(text="The car was expensive, and Tom paid for half of the car.", gloss="", doc_id="d", sent_idx=2),
        Example(text="She thanked him.", gloss="", doc_id="d", sent_idx=3),
        Example(text="Later they drove to Seattle.", gloss="", doc_id="d", sent_idx=4),
    ]
    return ex, build_paragraphs(ex)


def test_referents_get_loci_in_order_of_first_mention():
    ex, paras = _story()
    refs, topic = DiscourseMemory(paras).state(ex[3])
    assert [(r.label, r.locus) for r in refs] == [("Maria", "i"), ("Tom", "j")]
    assert refs[0].last == 1 and refs[1].last == 2
    assert "car" in topic


def test_block_never_contains_later_sentences_or_earlier_wording():
    ex, paras = _story()
    block = DiscourseMemory(paras).build(ex[3])
    assert "Seattle" not in block                 # no look-ahead
    assert "paid for half" not in block           # no raw neighbour text
    assert "Maria: glossed fs-MARIA, placed at locus i" in block
    assert "next free locus (k)" in block


def test_first_sentence_has_no_memory():
    ex, paras = _story()
    assert DiscourseMemory(paras).build(ex[0]) is None


def test_prior_gloss_supplies_the_used_name_form_and_sentence_initial_names():
    ex = [Example(text="John bought a car.", gloss="", doc_id="d", sent_idx=0),
          Example(text="He likes it.", gloss="", doc_id="d", sent_idx=1)]
    paras = build_paragraphs(ex)
    refs, _ = DiscourseMemory(paras).state(ex[1], prior_glosses={("d", 0): "ns-JOHN BUY CAR"})
    assert [(r.label, r.gloss) for r in refs] == [("John", "ns-JOHN")]
    # Without the gloss, a sentence-initial word alone is not taken as a name.
    assert DiscourseMemory(paras).state(ex[1])[0] == []


def test_live_mode_remember_and_add_referent():
    m = DiscourseMemory()
    m.add_referent("v1", "Priya")
    m.remember("v1", "My sister lives with Alex.", "POSS-1p SISTER LIVE WITH fs-ALEX")
    refs, _ = m.state(Example(text="They cook.", gloss="", doc_id="v1"))
    assert [(r.label, r.locus) for r in refs] == [("Priya", "i"), ("Alex", "j")]
