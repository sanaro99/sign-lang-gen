"""A `delta_vs_baseline` must never span two splits, or two candidate baselines.

`dataset` is a free-text config label, not a split identifier: every ASLLRP config carries
`dataset: asllrp` whichever `data_dir` it points at. So `asllrp_paper_baseline` (368 paper-split
sentences) and `asllrp_baseline` (220 document-split sentences) sat in one comparison family, and
whichever one `_significance_cols` picked as "the" baseline gave the other a delta computed across
two different test sets. Splits drawn from one corpus share sentences, so the pairing intersection
was non-empty and the number looked real.

The label can't just be renamed per split -- `REAL_ASL_DATASETS` keys off `dataset` to enable the
reachable-token metric, so a split-specific value would silently disable it instead. The family
key includes `data_dir` for that reason.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Above evaluate.py's own min-pairs threshold, so a comparison is actually attempted rather than
# skipped for thin overlap -- otherwise these tests would pass for the wrong reason.
N_SENTS = 12


def _write_fake_run(results_dir: Path, condition: str, data_dir: str, hyp_word: str) -> None:
    run_dir = results_dir / f"{condition}_20260101T000000Z"
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(json.dumps({
        "config": {"name": condition, "dataset": "asllrp", "data_dir": data_dir,
                   "llm": {"model": "test-model"}},
        "gloss_prompt_hash": "deadbeef0000",
        "total_cost_usd": 0.0,
    }))
    # Shared sources across runs: two ASLLRP splits really do overlap, since both are drawn from
    # the same corpus. That overlap is what made the cross-split pairing possible.
    preds = [
        {"source": f"sentence number {i}", "reference": f"REF{i} A B C",
         "hypothesis": f"{hyp_word}{i} A B C", "prompt_tokens": 10, "latency_s": 0.1,
         "oov": [], "error_tags": []}
        for i in range(N_SENTS)
    ]
    (run_dir / "predictions.jsonl").write_text("\n".join(json.dumps(p) for p in preds))


def _run_evaluate(results_dir: Path, out_csv: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "scripts/evaluate.py",
         "--results-dir", str(results_dir), "--out", str(out_csv), "--no-merge"],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    )


def test_runs_on_different_splits_are_never_paired(tmp_path):
    results_dir, out_csv = tmp_path / "results", tmp_path / "summary.csv"
    results_dir.mkdir()
    _write_fake_run(results_dir, "asllrp_baseline", "data/processed/asllrp", "DOC")
    _write_fake_run(results_dir, "asllrp_paper_baseline", "data/processed/asllrp_paper", "PAPER")

    _run_evaluate(results_dir, out_csv)

    rows = {r["condition"]: r for r in csv.DictReader(out_csv.open())}
    assert set(rows) == {"asllrp_baseline", "asllrp_paper_baseline"}
    for name, row in rows.items():
        assert not row.get("delta_vs_baseline"), (
            f"{name} was scored against a baseline from a different split "
            f"(data_dir={row['data_dir']})"
        )


def test_data_dir_is_recorded_so_a_reader_can_see_which_split_a_row_used(tmp_path):
    results_dir, out_csv = tmp_path / "results", tmp_path / "summary.csv"
    results_dir.mkdir()
    _write_fake_run(results_dir, "asllrp_baseline", "data/processed/asllrp_strat", "X")

    _run_evaluate(results_dir, out_csv)

    row = next(iter(csv.DictReader(out_csv.open())))
    assert row["data_dir"] == "data/processed/asllrp_strat"


def test_two_baseline_shaped_conditions_on_one_split_leave_the_delta_blank(tmp_path):
    """Within a split the loose "contains baseline" fallback is still ambiguous: the paper split
    holds both a plain 8-shot `asllrp_paper_baseline` and the full-pool
    `asllrp_baseline_multiprompt`, which answer different questions. Picking one by
    directory-listing order produces a real-looking number chosen at random."""
    results_dir, out_csv = tmp_path / "results", tmp_path / "summary.csv"
    results_dir.mkdir()
    split = "data/processed/asllrp_paper"
    _write_fake_run(results_dir, "asllrp_paper_baseline", split, "A")
    _write_fake_run(results_dir, "asllrp_baseline_multiprompt", split, "B")
    _write_fake_run(results_dir, "asllrp_rag", split, "C")

    result = _run_evaluate(results_dir, out_csv)

    rows = {r["condition"]: r for r in csv.DictReader(out_csv.open())}
    assert not rows["asllrp_rag"].get("delta_vs_baseline")
    assert "leaving delta_vs_baseline blank" in result.stdout


def test_the_ordinary_single_baseline_case_still_reports_a_delta(tmp_path):
    """The guard must not cost the normal path its comparison."""
    results_dir, out_csv = tmp_path / "results", tmp_path / "summary.csv"
    results_dir.mkdir()
    split = "data/processed/asllrp_strat"
    _write_fake_run(results_dir, "asllrp_baseline", split, "A")
    _write_fake_run(results_dir, "asllrp_rag", split, "B")

    _run_evaluate(results_dir, out_csv)

    rows = {r["condition"]: r for r in csv.DictReader(out_csv.open())}
    assert rows["asllrp_rag"]["delta_vs_baseline"] != ""
    assert rows["asllrp_baseline"]["delta_vs_baseline"] == ""  # the baseline itself stays blank
