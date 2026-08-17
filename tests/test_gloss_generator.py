"""GlossGenerator prompt assembly and output parsing, with a stubbed LLM (no API calls)."""
import json
from types import SimpleNamespace

from aslgloss.baseline import GlossGenerator, load_gloss_dictionary
from aslgloss.data.loaders import Example


class StubLLM:
    """Records the prompts it receives and returns a canned completion."""

    def __init__(self, text="Gloss: HELLO WORLD"):
        self.text = text
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        return SimpleNamespace(text=self.text, prompt_tokens=10, completion_tokens=2,
                               latency_s=0.0, cost_usd=0.0, model="stub")


SHOTS = [Example(text="I sleep.", gloss="X-I SLEEP .")]


def test_generate_parses_gloss_and_flags_oov():
    llm = StubLLM()
    gen = GlossGenerator(llm, static_shots=SHOTS, vocab={"HELLO"})
    result = gen.generate(Example(text="Hello world.", gloss=""))
    assert result.gloss == "HELLO WORLD"
    assert result.oov == ["WORLD"]
    assert result.n_shots == 1
    system, user = llm.calls[0]
    assert "### Examples" in user and "X-I SLEEP ." in user
    assert "English: Hello world." in user


def test_glossary_hints_injected_only_for_sentence_words():
    llm = StubLLM()
    glossary = {"hello": ["HELLO"], "world": ["WORLD", "EARTH"], "cat": ["CAT"]}
    gen = GlossGenerator(llm, static_shots=SHOTS, glossary=glossary)
    gen.generate(Example(text="Hello world.", gloss=""))
    _system, user = llm.calls[0]
    assert "### Dictionary" in user
    assert "hello -> HELLO" in user
    assert "world -> WORLD | EARTH" in user
    assert "cat" not in user  # not in the sentence -> no hint


def test_no_glossary_block_when_disabled_or_no_matches():
    llm = StubLLM()
    gen = GlossGenerator(llm, static_shots=SHOTS)
    gen.generate(Example(text="Hello world.", gloss=""))
    assert "### Dictionary" not in llm.calls[0][1]

    llm2 = StubLLM()
    gen2 = GlossGenerator(llm2, static_shots=SHOTS, glossary={"cat": ["CAT"]})
    gen2.generate(Example(text="Hello world.", gloss=""))
    assert "### Dictionary" not in llm2.calls[0][1]


def test_citation_index_snaps_generated_output():
    llm = StubLLM(text="Gloss: WHY WERE YOU BORN")
    gen = GlossGenerator(llm, static_shots=SHOTS,
                         citation_index={"why": "(25)WHY", "born": "(S)BORN"})
    result = gen.generate(Example(text="Why were you born?", gloss=""))
    assert result.gloss == "(25)WHY WERE YOU (S)BORN"
    assert result.snapped_tokens == 2


def test_no_citation_index_leaves_output_unchanged():
    llm = StubLLM(text="Gloss: WHY WERE YOU BORN")
    gen = GlossGenerator(llm, static_shots=SHOTS)
    result = gen.generate(Example(text="Why were you born?", gloss=""))
    assert result.gloss == "WHY WERE YOU BORN"
    assert result.snapped_tokens == 0


def test_load_gloss_dictionary(tmp_path):
    path = tmp_path / "gloss_dictionary.json"
    path.write_text(json.dumps({"entries": {"cat": ["CAT"]}, "vocab": ["CAT"], "meta": {}}))
    assert load_gloss_dictionary(path) == {"cat": ["CAT"]}


class StubMessagesLLM(StubLLM):
    """Stub that also records the multi-prompting message list."""

    def __init__(self, text="Gloss: HELLO WORLD"):
        super().__init__(text)
        self.messages = None

    def complete_messages(self, messages):
        self.messages = messages
        return SimpleNamespace(text=self.text, prompt_tokens=10, completion_tokens=2,
                               latency_s=0.0, cost_usd=0.0, model="stub")


def test_glossary_hints_survive_multi_prompting():
    """The dictionary condition and the paper's multi-prompting arrived on separate branches and
    were never exercised together. The glossary belongs to the *target* message, so it must still
    reach the model when the examples are split off into assistant messages."""
    llm = StubMessagesLLM()
    shots = [Example(text=f"s{i}", gloss=f"G{i}") for i in range(5)]
    gen = GlossGenerator(llm, static_shots=shots, glossary={"world": ["WORLD", "EARTH"]},
                         shots_as_messages=True, shot_batch_size=2)
    gen.generate(Example(text="Hello world.", gloss=""))

    roles = [m["role"] for m in llm.messages]
    assert roles == ["system", "assistant", "assistant", "assistant", "user"]  # 5 shots @ batch 2
    user = llm.messages[-1]["content"]
    assert "world -> WORLD | EARTH" in user
    assert "English: Hello world." in user
