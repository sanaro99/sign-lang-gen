"""Repetitions must survive scoring.

Regression test for a bug that would have silently destroyed the point of the pre-registered
R=5 design: `evaluate.py` de-duplicated runs by `config.name` alone, but all five repetitions of
a condition share one name and differ only by seed. Four of every five were being discarded --
collapsing R=5 back to R=1 at scoring time, AFTER the run had been paid for.
"""
import json
import subprocess
import sys

import pandas as pd

REF = "ALPHA BETA GAMMA DELTA EPSILON ZETA ETA THETA"


def _make_run(root, cond, seed, n_correct):
    d = root / f"{cond}_s{seed}"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({
        "run_id": d.name, "n": 5, "total_cost_usd": 0.0, "gloss_prompt_hash": "x",
        "config": {"name": cond, "dataset": "asllrp",
                   "llm": {"model": "m", "seed": seed}}}))
    toks = REF.split()
    hyp = " ".join(toks[:n_correct] + ["WRONG"] * (len(toks) - n_correct))
    rows = [{"source": f"s{i}", "hypothesis": hyp, "reference": REF, "latency_s": 1.0,
             "prompt_tokens": 10, "error_tags": [], "oov": [], "nmm": {}} for i in range(5)]
    (d / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows))


def _evaluate(tmp_path):
    out = tmp_path / "summary.csv"
    subprocess.run([sys.executable, "scripts/evaluate.py", "--results-dir", str(tmp_path),
                    "--out", str(out), "--no-merge", "--nmm-gold", "/nonexistent"],
                   capture_output=True, text=True, check=True)
    return out


def test_all_repetitions_are_kept_not_collapsed(tmp_path):
    for seed in (1, 2, 3, 4, 5):
        _make_run(tmp_path, "asllrp_baseline", seed, 5 + (seed % 2))
    df = pd.read_csv(_evaluate(tmp_path))
    assert len(df) == 5, f"expected 5 repetitions, kept {len(df)}"
    assert sorted(df["seed"]) == [1, 2, 3, 4, 5]


def test_same_condition_and_seed_still_supersedes(tmp_path):
    """The original protection is preserved: a genuine RERUN of one condition+seed must not
    appear twice and be scored against itself."""
    _make_run(tmp_path, "asllrp_baseline", 1, 5)
    _make_run(tmp_path / "", "asllrp_baseline_dup", 1, 5)
    (tmp_path / "asllrp_baseline_dup_s1" / "manifest.json").write_text(json.dumps({
        "run_id": "dup", "n": 5, "total_cost_usd": 0.0, "gloss_prompt_hash": "x",
        "config": {"name": "asllrp_baseline", "dataset": "asllrp",
                   "llm": {"model": "m", "seed": 1}}}))
    df = pd.read_csv(_evaluate(tmp_path))
    assert len(df) == 1, "same condition+seed must supersede, not duplicate"


def test_run_level_summary_reports_sd_and_paired_test(tmp_path):
    for seed in (1, 2, 3, 4, 5):
        _make_run(tmp_path, "asllrp_baseline", seed, 4 + (seed % 2))
        _make_run(tmp_path, "asllrp_rag", seed, 6 + (seed % 2))
    out = _evaluate(tmp_path)
    cond = pd.read_csv(out.parent / "conditions.csv").set_index("condition")
    assert cond.loc["asllrp_baseline", "R"] == 5
    assert cond.loc["asllrp_baseline", "bleu4_sd"] > 0        # variance is real, not assumed zero
    rag = cond.loc["asllrp_rag"]
    assert rag["delta_mean"] > 0 and rag["n_pairs"] == 5
    assert 0.0 <= rag["p_run_level"] <= 1.0
