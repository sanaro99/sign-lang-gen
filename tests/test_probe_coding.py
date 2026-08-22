"""Tests for the discourse-probe coding protocol.

The properties under test are the ones whose failure would silently corrupt a result rather
than raise: a model grading its own output, an LLM sheet overwriting a human one, and a
"blind" sheet that leaks the condition or the expected answer.
"""
import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    """Import a script from scripts/ (not a package) by path."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


annotate = _load("probe_llm_annotate")


class TestSelfGradingRefusal:
    """A model may not judge the outputs it produced."""

    def test_refuses_exact_match(self):
        with pytest.raises(SystemExit, match="model under test"):
            annotate._refuse_if_same_model("gpt-5.4-mini", "gpt-5.4-mini")

    def test_refuses_ignoring_ollama_tag(self):
        # gemma4:latest and gemma4 are the same model; the tag must not defeat the guard.
        with pytest.raises(SystemExit):
            annotate._refuse_if_same_model("gemma4:latest", "gemma4")

    def test_allows_different_family(self):
        annotate._refuse_if_same_model("llama-3-3-70b-instruct", "gpt-5.4-mini")
        annotate._refuse_if_same_model("qwen3.8:27b", "gpt-5.4-mini")

    def test_no_under_test_is_permitted_but_explicit(self):
        annotate._refuse_if_same_model("anything", None)


class TestLLMSheetCannotOverwriteHuman:
    def test_refuses_coder_filename(self, tmp_path):
        with pytest.raises(SystemExit, match="coder"):
            annotate._refuse_bad_out(tmp_path / "coder1_sheet.csv")

    def test_refuses_case_insensitively(self, tmp_path):
        with pytest.raises(SystemExit):
            annotate._refuse_bad_out(tmp_path / "Coder2_SHEET.csv")

    def test_allows_llm_sheet(self, tmp_path):
        annotate._refuse_bad_out(tmp_path / "llm_sheet_llama-3-3-70b.csv")


class TestJudgementParsing:
    def test_accepts_the_three_valid_codes(self):
        for code in ("1", "0", "?"):
            assert annotate._parse('{"judgement": "%s", "reason": "x"}' % code)["judgement"] == code

    def test_rejects_out_of_scale_judgement(self):
        # A model answering "yes" instead of "1" must be unusable, not coerced.
        assert annotate._parse('{"judgement": "yes", "reason": "x"}') is None

    def test_rejects_prose(self):
        assert annotate._parse("I think the gloss binds the referent correctly.") is None

    def test_tolerates_surrounding_prose(self):
        got = annotate._parse('Sure! {"judgement": "0", "reason": "bare IX-3p"} hope that helps')
        assert got["judgement"] == "0"


class TestBlindSheets:
    """The sheet a coder receives must not reveal condition or expected answer."""

    @pytest.fixture
    def built(self, tmp_path):
        sheet = tmp_path / "coding_sheet.csv"
        cols = ["probe_id", "category", "target_sentence", "coder_question", "correct_answer"]
        for c in ["baseline", "rag", "context_only", "context_rag"]:
            cols += [f"gloss_{c}", f"coder1_{c}", f"coder2_{c}"]
        with sheet.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            w.writerow(["pron-001", "pronoun_referent", "She left the appointment feeling frustrated.",
                        "Does the gloss bind the subject to the sister?", "the sister",
                        "IX-3p LEAVE", "", "", "SISTER LEAVE", "", "",
                        "IX-3p LEAVE APPOINTMENT", "", "", "SISTER LEAVE APPOINTMENT", "", ""])
        probes = tmp_path / "probes.jsonl"
        probes.write_text(
            '{"probe_id": "pron-001", "category": "pronoun_referent", "sentences": '
            '["My sister met a new doctor yesterday.", "She left the appointment feeling frustrated."], '
            '"target_idx": 1, "phenomenon": "p", '
            '"coder_question": "Does the gloss bind the subject to the sister?", '
            '"correct_answer": "the sister"}\n', encoding="utf-8")
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "make_probe_sheets.py"),
             "--sheet", str(sheet), "--probes", str(probes),
             "--out-dir", str(tmp_path), "--results-dir", str(tmp_path / "noresults"),
             "--coders", "2"],
            check=True, capture_output=True, cwd=ROOT)
        return tmp_path

    def test_condition_is_not_in_the_coder_sheet(self, built):
        text = (built / "coder1_sheet.csv").read_text(encoding="utf-8")
        for cond in ("baseline", "context_only", "context_rag", "gloss_rag"):
            assert cond not in text, f"coder sheet leaks the condition: {cond}"

    def test_expected_answer_column_is_withheld(self, built):
        """The `correct_answer` FIELD must not reach the coder.

        Not asserted: that the answer string never appears anywhere. It legitimately does --
        `coder_question` has to name what to check ("bind the subject to the sister rather than
        the doctor"), and a question that withheld that would be unanswerable. What must not
        appear is a separate authoritative answer column sitting next to the judgement cell.
        """
        with (built / "coder1_sheet.csv").open(encoding="utf-8") as fh:
            fields = csv.DictReader(fh).fieldnames
        assert "correct_answer" not in fields
        assert "condition" not in fields
        assert "probe_id" not in fields, "probe_id would let a coder group the four conditions"

    def test_key_retains_the_mapping(self, built):
        rows = list(csv.DictReader((built / "unblind_key.csv").open(encoding="utf-8")))
        assert {r["condition"] for r in rows} == {"baseline", "rag", "context_only", "context_rag"}
        assert all(r["correct_answer"] == "the sister" for r in rows)

    def test_item_ids_join_sheet_to_key(self, built):
        sheet_ids = {r["item_id"] for r in csv.DictReader((built / "coder1_sheet.csv").open(encoding="utf-8"))}
        key_ids = {r["item_id"] for r in csv.DictReader((built / "unblind_key.csv").open(encoding="utf-8"))}
        assert sheet_ids == key_ids

    def test_coders_get_different_row_orders(self, built):
        a = [r["item_id"] for r in csv.DictReader((built / "coder1_sheet.csv").open(encoding="utf-8"))]
        b = [r["item_id"] for r in csv.DictReader((built / "coder2_sheet.csv").open(encoding="utf-8"))]
        assert sorted(a) == sorted(b)
        assert a != b, "both coders got the same row order; shuffle is not per-coder"

    def test_judgement_cells_start_empty(self, built):
        rows = list(csv.DictReader((built / "coder1_sheet.csv").open(encoding="utf-8")))
        assert rows and all(r["judgement"] == "" for r in rows)
