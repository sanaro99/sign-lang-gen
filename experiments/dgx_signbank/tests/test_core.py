import csv
import json
import pytest


def test_full_dictionary_preserves_all_candidates_and_phrases(tmp_path):
    from dgx_signbank.dictionary import build_dictionary, render_dictionary
    path = tmp_path / 'signs.csv'
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['main entry gloss label', 'entry/variant gloss label'])
        w.writeheader()
        for label in ['ASK', '(S)ASK', 'ASK_2', 'ASK_3', 'ASK_4', 'fs-JOHN', 'DCL:thing']:
            w.writerow({'main entry gloss label': label, 'entry/variant gloss label': label})
    translations = tmp_path / 'translations.json'
    translations.write_text(json.dumps({'inquire': ['ASK', '(S)ASK', 'ASK_2', 'ASK_3', 'ASK_4'], 'look up': ['SEARCH']}))
    d = build_dictionary([path], translations)
    assert len(d['entries']['inquire']) == 5
    assert d['entries']['look up'] == ['SEARCH']
    assert 'look' not in d['entries']
    assert 'fs-J-O-H-N' in d['vocab']
    assert not any(t.startswith('DCL:') for t in d['vocab'])
    block = render_dictionary(d)
    assert all(label in block for label in d['entries']['inquire'])
    assert 'look up' in block


def test_full_dictionary_does_not_accept_capped_legacy_artifact(tmp_path):
    from dgx_signbank.dictionary import build_dictionary
    f = tmp_path/'old.json'
    f.write_text(json.dumps({'entries': {'word': ['WORD']}, 'vocab': ['WORD']}))
    with pytest.raises(ValueError, match='original.*translation'):
        build_dictionary([], f)


def test_metric_versions_distinguish_spelled_names_and_reconcile_forms():
    from dgx_signbank.metrics import score
    wrong = score(['fs-M-A-R-Y'], ['fs-M-A-T-H'])
    assert wrong['sign_f1'] == 1.0
    assert wrong['sign_f1_fs_v2'] == 0.0
    same = score(['fs-MARY BOOK'], ['fs-M-A-R-Y BOOK'])
    assert same['sign_f1_fs_v2'] == 1.0
    assert score(['BOOK'], ['BOOK BOOK'])['sign_f1_fs_v2'] == pytest.approx(2/3)


def test_global_dictionary_is_in_system_even_when_word_absent():
    from dgx_signbank.prompts import build_messages
    dictionary={'entries': {'ask': ['ASK'], 'unrelated': ['UNRELATED_SIGN']}, 'vocab':['ASK','UNRELATED_SIGN']}
    messages=build_messages('ask', [], dictionary, 'CURRENT', False)
    assert 'UNRELATED_SIGN' in messages[0]['content']
    assert 'Dictionary (known signs for words in this sentence' not in str(messages)
    assert messages[-1]['role']=='user'
    assert 'restrict' in messages[-1]['content'].lower()


def test_no_dictionary_arm_has_no_false_vocabulary_instruction():
    from dgx_signbank.prompts import build_messages
    messages=build_messages('ask', [], None, 'MINIMAL', False)
    assert 'provided vocabulary' not in str(messages).lower()


def test_selection_matches_cosine_and_static_controls_cover_documents():
    import numpy as np
    from dgx_signbank.selection import nearest, diverse_static
    assert nearest(np.array([[1.,0.],[0.,1.],[-1.,0.]]), np.array([[0.,1.]]),2).tolist()==[[1,0]]
    pool=[{'doc_id':str(i//3),'text':str(i)} for i in range(12)]
    indices=diverse_static(pool,4,7)
    assert len({pool[i]['doc_id'] for i in indices})==4
    assert indices==diverse_static(pool,4,7)


def test_strict_output_rejects_silent_truncation_and_multiline():
    from dgx_signbank.inference import parse_gloss
    assert parse_gloss('Gloss: APPLE BOOK','stop')=='APPLE BOOK'
    for text,reason in [('', 'stop'),('APPLE\nBOOK','stop'),('APPLE','length')]:
        with pytest.raises(ValueError):parse_gloss(text,reason)
