import json

from aslgloss.baseline.vocab import build_gloss_vocab, load_dictionary_vocab, oov_tokens
from aslgloss.data.loaders import Example


def test_oov_detection_ignores_fingerspelling():
    pool = [Example(text="a", gloss="CAT SLEEP"), Example(text="b", gloss="DOG RUN")]
    vocab = build_gloss_vocab(pool)
    assert oov_tokens("CAT fs-SMITH RUN", vocab) == []
    assert oov_tokens("CAT ELEPHANT", vocab) == ["ELEPHANT"]


def test_load_dictionary_vocab_reads_vocab_list(tmp_path):
    path = tmp_path / "gloss_dictionary_signbank.json"
    path.write_text(json.dumps({"entries": {"cat": ["CAT"]}, "vocab": ["CAT", "DOG"],
                                "meta": {"source": "test"}}))
    assert load_dictionary_vocab(path) == {"CAT", "DOG"}
