"""Prompt hashes must identify the prompt TEXT, not the checkout's line endings.

`prompts/*.md` has no `.gitattributes` pinning `eol`, so git hands out CRLF on Windows and LF
elsewhere. Hashing raw bytes therefore made the same prompt hash differently per machine: on
2026-08-02 `asllrp_gloss.md` hashed to f6bc4b6880ce on a Windows checkout while every run already
in `results/summary.csv` recorded fac7465a598c — byte-identical text, 38 CRLFs apart.

That silently breaks the repo's own rule that "a result without a prompt hash is not a result":
two runs sharing a prompt would look like they used different ones, and an ablation meant to
isolate a single variable would appear to vary the prompt as well. Both hashers now normalise
newlines to LF first, which also reproduces the historical hashes so old and new runs stay
comparable.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


run_experiment = _load("_rx_run_experiment", "run_experiment.py")
run_poc_march = _load("_rx_run_poc_march", "run_poc_march.py")

TEXT = "You are a translator.\nKeep the SOURCE ENGLISH WORD ORDER.\nEnd.\n"


@pytest.mark.parametrize("newline,label", [(b"\n", "LF"), (b"\r\n", "CRLF"), (b"\r", "CR")])
def test_file_hash_is_identical_across_line_endings(tmp_path, newline, label):
    p = tmp_path / f"prompt_{label}.md"
    p.write_bytes(TEXT.replace("\n", newline.decode("latin-1")).encode())
    expected = hashlib.sha256(TEXT.encode()).hexdigest()[:12]
    assert run_poc_march._file_hash(p) == expected, f"{label} checkout must hash like LF"


def test_prompt_hash_is_identical_across_line_endings(tmp_path, monkeypatch):
    crlf = tmp_path / "crlf.md"
    crlf.write_bytes(TEXT.replace("\n", "\r\n").encode())
    lf = tmp_path / "lf.md"
    lf.write_bytes(TEXT.encode())

    import aslgloss.baseline.gloss as gloss
    monkeypatch.setattr(gloss, "resolve_prompt", lambda name: crlf if name == "crlf" else lf)
    assert run_experiment._prompt_hash("crlf") == run_experiment._prompt_hash("lf")


def test_hash_still_distinguishes_real_content_changes(tmp_path):
    """Normalising newlines must not make genuinely different prompts collide."""
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    a.write_bytes(b"Keep the SOURCE ENGLISH WORD ORDER.\n")
    b.write_bytes(b"Reorder into ASL topic-comment order.\n")
    assert run_poc_march._file_hash(a) != run_poc_march._file_hash(b)


def test_whitespace_other_than_newlines_is_still_significant(tmp_path):
    """Only line endings are normalised — indentation and spacing still change the hash."""
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    a.write_bytes(b"rule one\n")
    b.write_bytes(b"rule  one\n")
    assert run_poc_march._file_hash(a) != run_poc_march._file_hash(b)


def test_the_asllrp_control_run_hash_is_reproducible_on_this_checkout():
    """Pins the exact regression: `asllrp_dict` in results/summary.csv recorded fac7465a598c, and
    configs/asllrp_dict_translations.yaml is only a one-variable ablation if a run today still
    produces that hash for the same prompt file."""
    assert run_experiment._prompt_hash("asllrp_gloss.md") == "fac7465a598c"
