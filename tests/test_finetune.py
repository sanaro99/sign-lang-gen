"""The fine-tuning kit (experiments/finetune): what may be trained on, and how runs are compared.
All sentences here are written for the tests."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from aslgloss.baseline import GlossGenerator
from aslgloss.baseline.sign_library import SignLibrary
from aslgloss.data.loaders import Example, save_example_pool

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "experiments" / "finetune"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"finetune_{name}", KIT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_data, compare = _load("make_data"), _load("compare")


def ex(text, doc="d1", source="asllrp", gloss="GLOSS"):
    return Example(text=text, gloss=gloss, source=source, doc_id=doc)


def test_group_key_matches_signir_reserved_names():
    assert make_data.group_key("asllrp", "RIT-P02-s02_1") == "asllrp:RIT-P02-s02_1"
    assert make_data.group_key("ncslgr", "DSP Dead Dog Story_DSP DeadDog_123_small_0") == (
        "ncslgr:DSP Dead Dog Story_DSP DeadDog")


def test_test_sentences_and_near_copies_are_not_trained_on():
    test = [ex("The red car stopped near my old house.")]
    rows = [ex("the red car stopped near my old house"), ex("The red car stopped near my old house today."),
            ex("She likes tea.")]
    kept, _, dropped = make_data.select(rows, test, set(), 0.8)
    assert [e.text for e in kept] == ["She likes tea."]
    assert dropped["same_as_test"] == 2


def test_reserved_documents_and_their_sentences_elsewhere_are_not_trained_on():
    rows = [ex("My dog ran away.", doc="Story_1", source="ncslgr"), ex("My dog ran away!", doc="other"),
            ex("I bought bread.", doc="other")]
    kept, final, dropped = make_data.select(rows, [], {"ncslgr:Story"}, 0.8)
    assert [e.text for e in kept] == ["I bought bread."]
    assert [e.text for e in final] == ["My dog ran away."]
    assert dropped["reserved_document"] == dropped["same_as_reserved"] == 1


def test_validation_holds_out_whole_documents_and_shares_no_sentence_with_training():
    rows = [ex(f"Sentence {i} of story {d}.", doc=f"doc{d}") for d in range(10) for i in range(10)]
    rows += [ex("Hello there.", doc=f"doc{d}") for d in range(10)]
    train, val = make_data.split_by_document(rows, 0.1, seed=7)
    assert val and not {e.doc_id for e in train} & {e.doc_id for e in val}
    assert not {e.text for e in train} & {e.text for e in val}


def test_training_prompt_is_the_one_the_generator_sends():
    capture = make_data.PromptCapture()
    row = make_data.to_messages(ex("Hi.", gloss="HELLO"), GlossGenerator(llm=capture, prompt_file="asllrp_gloss.md"))
    sent = make_data.PromptCapture()
    GlossGenerator(llm=sent, static_shots=[], prompt_file="asllrp_gloss.md").generate(ex("Hi."))
    assert row["messages"][:2] == sent.messages
    assert row["messages"][2] == {"role": "assistant", "content": "HELLO"}


def test_examples_in_a_training_prompt_come_from_other_documents(monkeypatch):
    # Every sentence gets the same vector, so only the exclusions decide which pairs are shown.
    monkeypatch.setattr(make_data, "embed", lambda texts, model: np.ones((len(texts), 2), dtype="float32"))
    row = ex("Hi there.", doc="d1", gloss="OWN")
    pool = [row, ex("Same document.", doc="d1", gloss="LEAK-DOC"), ex("Hi there!", doc="d2", gloss="LEAK-TEXT"),
            ex("Good morning.", doc="d2", gloss="MORNING"), ex("Good night.", doc="d3", gloss="NIGHT")]
    generator = GlossGenerator(llm=make_data.PromptCapture(), prompt_file="finetuned_gloss.md",
                               retriever=make_data.OtherDocuments(pool, [row], 8, "any"),
                               sign_library=SignLibrary(["HELLO"]))
    prompt = make_data.to_messages(row, generator)["messages"][1]["content"]
    assert "MORNING" in prompt and "NIGHT" in prompt and "no sign: hi" in prompt
    assert "LEAK" not in prompt and "OWN" not in prompt


def test_output_inside_the_repository_must_be_under_data():
    make_data.check_private(make_data.ROOT / "data" / "finetune" / "x")
    with pytest.raises(SystemExit):
        make_data.check_private(make_data.ROOT / "experiments" / "x")


def test_command_writes_the_sets_and_a_summary_without_sentences(tmp_path, monkeypatch):
    pool = [ex(f"Person {d} said thing number {i}.", doc=f"doc{d}", gloss=f"SAY {i}") for d in range(8) for i in range(6)]
    save_example_pool(pool + [ex("A sealed line.", doc="sealed")], tmp_path / "pool.jsonl")
    save_example_pool([ex("Person 1 said thing number 1.")], tmp_path / "test.jsonl")
    (tmp_path / "manifest.json").write_text(json.dumps({"reserved_groups": ["asllrp:sealed"]}))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["make_data", "--pool", str(tmp_path / "pool.jsonl"), "--test",
                                      str(tmp_path / "test.jsonl"), "--reserved", str(tmp_path / "manifest.json"),
                                      "--out", str(out), "--val-frac", "0.15", "--write-final-test"])
    make_data.main()
    stats = json.loads((out / "stats.json").read_text())
    lines = {n: (out / f"{n}.jsonl").read_text().splitlines() for n in ("train", "val")}
    assert (stats["train"], stats["val"]) == (len(lines["train"]), len(lines["val"]))
    assert stats["reservedPairs"] == 1 and "sealed line" in (out / "final" / "test.jsonl").read_text()
    assert "said thing" not in (out / "stats.json").read_text()
    assert not any("A sealed line" in x for x in lines["train"] + lines["val"])


def _run(folder, hypotheses):
    folder.mkdir()
    rows = [{"source": f"s{i}", "reference": "CAR STOP HERE NOW", "hypothesis": h, "latency_s": 1.0}
            for i, h in enumerate(hypotheses)]
    (folder / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return folder


def test_compare_reports_the_difference_and_refuses_partial_runs(tmp_path):
    a = _run(tmp_path / "a", ["CAR"] * 6)
    b = _run(tmp_path / "b", ["CAR STOP HERE NOW"] * 6)
    assert "| b | 1.000 | +0.600 (+0.600 to +0.600)" in compare.compare(a, [b])
    with pytest.raises(SystemExit):
        compare.compare(a, [_run(tmp_path / "c", ["CAR"] * 5)])


def _answers(path, writer, glosses):
    path.write_text("\n".join(json.dumps({"id": str(i), "text": f"Line {i}.", "doc_id": "v1", "writer": writer,
                                          "gloss": g, "skipped": not g, "note": "", "nmm": []})
                              for i, g in enumerate(glosses)))
    return path


def test_merge_keeps_every_writer_and_reports_agreement(tmp_path):
    merge_pairs = _load("collect/merge_pairs")
    a = _answers(tmp_path / "a.jsonl", "A", ["CAR STOP", "TEA LIKE", ""])
    b = _answers(tmp_path / "b.jsonl", "B", ["CAR STOP", "COFFEE"])
    examples, summary = merge_pairs.merge([a, b])
    assert len(examples) == 4 and {e.source for e in examples} == {"gensl"}
    assert summary["skipped"] == 1 and summary["sharedSentences"] == 2
    assert summary["signAgreementF1"] == 0.5 and summary["lowestAgreementIds"][0] == "1"
    with pytest.raises(SystemExit):
        merge_pairs.merge([a, a])


def test_merge_restores_the_corpus_spelling_of_marks():
    tidy = _load("collect/merge_pairs").tidy
    assert tidy("FS-ANNA IX-1P-PL POSS-2P CAR IX-LOC") == "fs-ANNA IX-1p-pl POSS-2p CAR IX-loc"


def test_the_trained_model_is_scored_with_the_prompt_it_was_trained_on():
    config = yaml.safe_load((ROOT / "configs" / "asllrp_strat_local_finetuned.yaml").read_text(encoding="utf-8"))
    default = make_data.build_parser().get_default("prompt")
    assert config["gloss_prompt"] == default
    assert config["static_shots"] == 0 and not config["retrieval"]["enabled"] and not config["context"]["enabled"]


@pytest.mark.parametrize("name", ["smoke", "run-01", "run-02"])
def test_studio_settings_avoid_the_presets_that_would_hurt(name):
    settings = yaml.safe_load((KIT / "studio" / f"{name}.yaml").read_text(encoding="utf-8"))
    assert set(settings) == {"training", "lora", "logging"}  # Studio ignores any other section
    assert "all-linear" not in settings["lora"]["target_modules"] and not settings["lora"]["finetune_vision_layers"]
    assert settings["training"]["learning_rate"] <= 2e-4 and settings["training"]["train_on_completions"]
    assert not settings["logging"]["enable_wandb"]  # corpus text and run details stay on this machine
