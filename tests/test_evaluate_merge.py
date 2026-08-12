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


def _write_fake_run(results_dir: Path, condition: str, bleu_hint: str, dir_name: str | None = None,
                    model: str = "test-model", data_dir: str = "", n: int = 3) -> None:
    run_dir = results_dir / (dir_name or condition)
    run_dir.mkdir(parents=True)
    manifest = {
        "config": {"name": condition, "dataset": "aslg_pc12", "llm": {"model": model},
                   "data_dir": data_dir},
        "gloss_prompt_hash": "deadbeef0000",
        "total_cost_usd": 0.0,
        "n": n,
        "run_id": dir_name or condition,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    # Distinct source strings: _significance_cols pairs runs by source sentence, and identical
    # sources across every row would make the pairing meaningless.
    preds = [
        {"source": f"a b c {i}", "reference": f"{bleu_hint} A B C",
         "hypothesis": f"{bleu_hint} A B C",
         "prompt_tokens": 10, "latency_s": 0.1, "oov": [], "error_tags": []}
        for i in range(n)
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


# --- 2026-08-12: a condition NAME is not a unique experiment ---------------------------------

def test_same_condition_name_on_a_different_model_does_not_evict_the_other(tmp_path):
    """The live failure: a 2-sentence smoke run of `baseline` on one model replaced a complete
    80-sentence `baseline` on another, because both dedup and merge keyed on the name alone. The
    two are different experiments sharing a label, so both must survive as separate rows."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    out_csv = tmp_path / "summary.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "dataset", "n", "bleu4", "model", "data_dir"])
        w.writerow(["baseline", "aslg_pc12", 80, "0.228", "old-model", "data/processed"])

    _write_fake_run(results_dir, "baseline", bleu_hint="X", model="new-model",
                    data_dir="data/processed", n=2)

    subprocess.run(
        [sys.executable, "scripts/evaluate.py",
         "--results-dir", str(results_dir), "--out", str(out_csv), "--no-floor"],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    )

    rows = list(csv.DictReader(out_csv.open()))
    by_model = {r["model"]: r for r in rows}
    assert set(by_model) == {"old-model", "new-model"}, "the 80-sample row was evicted"
    assert by_model["old-model"]["n"] == "80"
    assert by_model["new-model"]["n"] == "2"


def test_rerun_on_the_same_model_and_split_still_collapses_to_latest(tmp_path):
    """The PR #4 guarantee must survive the key change: a genuine rerun (same name, same model,
    same split) still collapses, so _significance_cols cannot score a rerun against itself."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    out_csv = tmp_path / "summary.csv"

    _write_fake_run(results_dir, "cond_x", bleu_hint="OLD", dir_name="cond_x_20260101T000000Z")
    _write_fake_run(results_dir, "cond_x", bleu_hint="NEW", dir_name="cond_x_20260201T000000Z")

    subprocess.run(
        [sys.executable, "scripts/evaluate.py", "--results-dir", str(results_dir),
         "--out", str(out_csv), "--no-merge", "--no-floor"],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    )
    assert len(list(csv.DictReader(out_csv.open()))) == 1


def test_shrinking_rerun_warns_loudly(tmp_path):
    """Superseding a large run with a much smaller one is legal but nearly always a stray smoke
    test. It must not happen quietly."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    out_csv = tmp_path / "summary.csv"

    _write_fake_run(results_dir, "cond_y", bleu_hint="BIG", dir_name="cond_y_20260101T000000Z", n=40)
    _write_fake_run(results_dir, "cond_y", bleu_hint="TINY", dir_name="cond_y_20260201T000000Z", n=2)

    r = subprocess.run(
        [sys.executable, "scripts/evaluate.py", "--results-dir", str(results_dir),
         "--out", str(out_csv), "--no-merge", "--no-floor"],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    )
    assert "WARNING" in r.stdout and "n=2" in r.stdout and "n=40" in r.stdout


def test_nmm_summary_carries_forward_conditions_absent_from_the_scan(tmp_path):
    """nmm_summary.csv is tracked; the run dirs behind it are not. Writing it wholesale destroyed
    20 of 33 rows on 2026-08-12. It needs the same merge-forward as summary.csv."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    out_csv = tmp_path / "summary.csv"
    nmm_out = tmp_path / "nmm_summary.csv"
    gold = tmp_path / "gold.jsonl"

    with nmm_out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "run_id", "label", "n", "precision", "recall", "f1"])
        w.writerow(["gone_condition", "gone_run", "negation", 20, "0.9", "0.9", "0.9"])

    _write_fake_run(results_dir, "cond_fresh", bleu_hint="X")
    gold.write_text(json.dumps({
        "source": "a b c 0", "yes_no_question": False, "wh_question": False,
        "conditional": False, "negation": True,
    }) + "\n")
    # give the fresh run NMM predictions so it produces rows at all
    pred_path = results_dir / "cond_fresh" / "predictions.jsonl"
    preds = [json.loads(x) for x in pred_path.read_text().splitlines() if x.strip()]
    for p in preds:
        p["nmm"] = {"yes_no_question": False, "wh_question": False,
                    "conditional": False, "negation": True}
    pred_path.write_text("\n".join(json.dumps(p) for p in preds))

    subprocess.run(
        [sys.executable, "scripts/evaluate.py", "--results-dir", str(results_dir),
         "--out", str(out_csv), "--nmm-gold", str(gold), "--no-floor"],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    )

    conds = {r["condition"] for r in csv.DictReader(nmm_out.open())}
    assert "gone_condition" in conds, "historical NMM rows were destroyed"
