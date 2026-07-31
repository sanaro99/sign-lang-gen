"""Test evaluate.py's merge-with-existing-summary safety net (2026-07-30 near-miss).

`results/*/` (raw run dirs) are gitignored; `results/summary.csv` is the only durable record of
a run whose raw directory no longer exists locally. A naive re-scan-and-overwrite silently drops
every such historical row — caught live when it would have replaced the real 220-sample ASLLRP
results with a single 5-sample smoke row. This test locks in the fix: default behavior carries
forward any condition absent from the fresh scan, and only replaces conditions actually rescanned.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_fake_run(results_dir: Path, condition: str, bleu_hint: str, dir_name: str | None = None) -> None:
    run_dir = results_dir / (dir_name or condition)
    run_dir.mkdir(parents=True)
    manifest = {
        "config": {"name": condition, "dataset": "aslg_pc12", "llm": {"model": "test-model"}},
        "gloss_prompt_hash": "deadbeef0000",
        "total_cost_usd": 0.0,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    preds = [
        {"source": "a b c", "reference": f"{bleu_hint} A B C", "hypothesis": f"{bleu_hint} A B C",
         "prompt_tokens": 10, "latency_s": 0.1, "oov": [], "error_tags": []}
        for _ in range(3)
    ]
    (run_dir / "predictions.jsonl").write_text("\n".join(json.dumps(p) for p in preds))


def test_merge_carries_forward_conditions_missing_from_fresh_scan(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    out_csv = tmp_path / "summary.csv"

    # Pre-existing summary with two rows: "cond_old" (raw dir long gone) and "cond_fresh"
    # (about to be rescanned with different data below).
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "dataset", "n", "bleu4"])
        w.writerow(["cond_old", "aslg_pc12", 220, "0.043"])
        w.writerow(["cond_fresh", "aslg_pc12", 999, "0.999"])  # stale value, must be replaced

    _write_fake_run(results_dir, "cond_fresh", bleu_hint="X")

    subprocess.run(
        [sys.executable, "scripts/evaluate.py",
         "--results-dir", str(results_dir), "--out", str(out_csv)],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    )

    rows = {r["condition"]: r for r in csv.DictReader(out_csv.open())}
    assert set(rows) == {"cond_old", "cond_fresh"}
    assert rows["cond_old"]["n"] == "220"                  # carried forward untouched
    assert rows["cond_old"]["bleu4"] == "0.043"
    assert rows["cond_fresh"]["n"] == "3"                   # replaced with the freshly-scanned run
    assert rows["cond_fresh"]["bleu4"] != "0.999"


def test_no_merge_flag_drops_untouched_conditions(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    out_csv = tmp_path / "summary.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "dataset", "n", "bleu4"])
        w.writerow(["cond_old", "aslg_pc12", 220, "0.043"])

    _write_fake_run(results_dir, "cond_fresh", bleu_hint="X")

    subprocess.run(
        [sys.executable, "scripts/evaluate.py",
         "--results-dir", str(results_dir), "--out", str(out_csv), "--no-merge"],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    )

    rows = {r["condition"]: r for r in csv.DictReader(out_csv.open())}
    assert set(rows) == {"cond_fresh"}   # cond_old intentionally NOT carried forward


def test_reruns_of_the_same_condition_collapse_to_the_latest_row(tmp_path):
    """Regression (PR #4 review): two raw run directories with different timestamps but the SAME
    config.name (a condition rerun after a fix) both landed as separate rows in one fresh scan.
    _significance_cols then grouped them into the same (dataset, model) family, picked one as
    "the" baseline, and scored the OTHER rerun of the identical condition against it -- a
    self-vs-self entry (delta=0.0, p=1.0) that reads like a real ablation result. Only the
    chronologically later run (by directory-name timestamp) should survive into the summary."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    out_csv = tmp_path / "summary.csv"

    _write_fake_run(results_dir, "cond_x", bleu_hint="OLD", dir_name="cond_x_20260101T000000Z")
    _write_fake_run(results_dir, "cond_x", bleu_hint="NEW", dir_name="cond_x_20260201T000000Z")

    result = subprocess.run(
        [sys.executable, "scripts/evaluate.py",
         "--results-dir", str(results_dir), "--out", str(out_csv), "--no-merge"],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    )

    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 1
    assert rows[0]["condition"] == "cond_x"
    assert "superseded: cond_x_20260101T000000Z -> cond_x_20260201T000000Z" in result.stdout
