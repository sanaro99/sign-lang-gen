"""An incomplete run must never supersede a complete one in results/summary.csv.

`evaluate.py` keeps the LATEST run directory per `config.name` (directories sort by their ISO8601
suffix). A run that stops early WITHOUT setting `budget_stopped` — an interrupt, a provider dying
mid-loop — still writes a manifest that looks finished (`budget_stopped: None`,
`crash_error: None`). On 2026-08-03 exactly that happened: a `baseline` run configured for
n_examples=200 emitted 2 predictions and replaced the real n=20 row, moving BLEU-4 from 0.2485 to
0.3602. Because `results/summary.csv` is the only durable record once the gitignored raw run
directories are gone (see docs/decision_log.md 2026-07-30), that is silent data loss.

Order matters and is the subtle part: the completeness check has to run BEFORE the latest-wins
selection. Filtering afterwards is useless — the incomplete run still wins, then gets dropped,
and the good older run has already been discarded.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run_dir(tmp_path: Path, name: str, stamp: str, n: int, planned: int, bleu_ish: str,
             **manifest_extra) -> Path:
    d = tmp_path / f"{name}_{stamp}"
    d.mkdir()
    # Mirrors the real manifest shape written by scripts/run_experiment.py.
    (d / "manifest.json").write_text(json.dumps({
        "run_id": d.name,
        "git_sha": "0" * 40,
        "timestamp_utc": "2026-01-01T00:00:00+00:00",
        "config": {"name": name, "n_examples": planned, "dataset": "aslg_pc12",
                   "llm": {"model": "test-model"}},
        "gloss_prompt_hash": "deadbeef1234",
        "nmm_prompt_hash": "cafebabe5678",
        "nmm_skipped": True,
        "budget_stopped": None,
        "crash_error": None,
        "max_cost_usd": 5.0,
        "content_filter_skipped": 0,
        "n": n,
        "total_cost_usd": 0.0,
        "total_prompt_tokens": 100 * max(n, 1),
        **manifest_extra,
    }), encoding="utf-8")
    (d / "predictions.jsonl").write_text("\n".join(
        json.dumps({"source": f"sentence {i}", "reference": "A B C D",
                    "hypothesis": bleu_ish, "nmm": {}, "oov": [], "error_tags": [],
                    "latency_s": 1.0, "prompt_tokens": 100, "completion_tokens": 10,
                    "cost_usd": 0.0, "n_shots": 8})
        for i in range(n)), encoding="utf-8")
    return d


def _evaluate(results_dir: Path, out: Path):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate.py"),
         "--results-dir", str(results_dir), "--out", str(out), "--no-merge"],
        capture_output=True, text=True, cwd=ROOT)


def _rows(out: Path) -> dict:
    import csv
    with out.open(encoding="utf-8") as fh:
        return {r["condition"]: r for r in csv.DictReader(fh)}


def test_incomplete_later_run_does_not_supersede_a_complete_earlier_one(tmp_path):
    """The exact 2026-08-03 regression."""
    _run_dir(tmp_path, "baseline", "20260712T161126Z", n=20, planned=20, bleu_ish="A B C D")
    _run_dir(tmp_path, "baseline", "20260803T001509Z", n=2, planned=200, bleu_ish="A B C D")

    out = tmp_path / "summary.csv"
    proc = _evaluate(tmp_path, out)
    assert proc.returncode == 0, proc.stderr

    rows = _rows(out)
    assert "baseline" in rows, "the complete run must still produce a row"
    assert int(rows["baseline"]["n"]) == 20, (
        "the n=2 run superseded the n=20 run — the completeness check is running AFTER the "
        "latest-wins selection instead of before it")
    assert "INCOMPLETE" in proc.stdout


def test_the_skip_is_announced_loudly(tmp_path):
    """A silent drop is nearly as bad as a silent overwrite — the operator has to be told."""
    _run_dir(tmp_path, "baseline", "20260803T001509Z", n=2, planned=200, bleu_ish="A B C D")
    proc = _evaluate(tmp_path, tmp_path / "s.csv")
    assert "INCOMPLETE" in proc.stdout and "n=2 of 200" in proc.stdout


@pytest.mark.parametrize("n,planned,kept", [
    (220, 220, True),      # complete
    (218, 220, True),      # provider content-filter skips — llama really did lose 2 of 220
    (200, 220, True),      # 90.9%, just inside tolerance
    (197, 220, False),     # 89.5%, just outside
    (2, 200, False),       # the regression
])
def test_completeness_tolerance(tmp_path, n, planned, kept):
    """Tolerance exists because runs legitimately lose a few sentences to content filters."""
    d = tmp_path / "case"
    d.mkdir()
    _run_dir(d, "cond", "20260101T000000Z", n=n, planned=planned, bleu_ish="A B C D")
    rows = _rows(tmp_path / "s.csv") if _evaluate(d, tmp_path / "s.csv").returncode == 0 else {}
    assert ("cond" in rows) is kept


def test_budget_stopped_is_still_honoured(tmp_path):
    """The pre-existing guard must not regress while adding the new one."""
    _run_dir(tmp_path, "cond", "20260101T000000Z", n=20, planned=20, bleu_ish="A B C D")
    _run_dir(tmp_path, "cond", "20260202T000000Z", n=20, planned=20, bleu_ish="A B C D",
             budget_stopped="max-cost-usd")
    out = tmp_path / "s.csv"
    proc = _evaluate(tmp_path, out)
    assert proc.returncode == 0, proc.stderr
    assert _rows(out)["cond"]["n"] == "20"
    assert "20260101T000000Z" in proc.stdout or "INCOMPLETE" in proc.stdout


def test_a_non_experiment_manifest_does_not_abort_the_whole_pass(tmp_path):
    """The prototype bridges write a different manifest shape; one used to kill every row."""
    _run_dir(tmp_path, "cond", "20260101T000000Z", n=20, planned=20, bleu_ish="A B C D")
    odd = tmp_path / "poc_march_gpt-5-mini_20260101T000000Z"
    odd.mkdir()
    (odd / "manifest.json").write_text(json.dumps({"kind": "poc_march", "scored": False}),
                                       encoding="utf-8")
    (odd / "predictions.jsonl").write_text("", encoding="utf-8")

    out = tmp_path / "s.csv"
    proc = _evaluate(tmp_path, out)
    assert proc.returncode == 0, proc.stderr
    assert "cond" in _rows(out), "a legitimate run's row was lost to an unrelated directory"
