"""scripts/compare_conditions.py: single A/B paired-bootstrap comparison (not vs. the dataset
baseline evaluate.py's _significance_cols always compares against)."""
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_fake_run(results_dir: Path, condition: str, hyps: list[str], refs: list[str],
                    sources: list[str] | None = None) -> Path:
    run_dir = results_dir / condition
    run_dir.mkdir(parents=True)
    sources = sources or [f"sentence {i}" for i in range(len(hyps))]
    manifest = {"config": {"name": condition, "dataset": "asllrp", "llm": {"model": "test-model"}}}
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    preds = [
        {"source": s, "reference": r, "hypothesis": h, "oov": [], "error_tags": []}
        for s, r, h in zip(sources, refs, hyps)
    ]
    (run_dir / "predictions.jsonl").write_text("\n".join(json.dumps(p) for p in preds))
    return run_dir


def _run(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "scripts/compare_conditions.py", *args],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )


def test_identical_predictions_show_zero_delta(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    sources = [f"s{i}" for i in range(12)]
    refs = [f"REF{i} A B" for i in range(12)]
    _write_fake_run(results_dir, "cond_a", refs, refs, sources)  # hyps == refs -> perfect BLEU
    _write_fake_run(results_dir, "cond_b", refs, refs, sources)

    r = _run("--a", "cond_a", "--b", "cond_b", "--results-dir", str(results_dir))
    assert r.returncode == 0, r.stderr
    assert "delta=+0.0000" in r.stdout
    assert "not statistically distinguishable" in r.stdout


def test_refuses_below_min_shared_sentences(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    _write_fake_run(results_dir, "cond_a", ["X A B"] * 3, ["X A B"] * 3, ["s1", "s2", "s3"])
    _write_fake_run(results_dir, "cond_b", ["X A B"] * 3, ["X A B"] * 3, ["s1", "s2", "s3"])

    r = _run("--a", "cond_a", "--b", "cond_b", "--results-dir", str(results_dir))
    assert r.returncode != 0
    assert "need >=" in r.stderr


def test_pairs_only_on_shared_source_sentences(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    common = [f"s{i}" for i in range(11)]
    refs = [f"REF{i} A B" for i in range(11)]
    _write_fake_run(results_dir, "cond_a", refs, refs, common)
    # cond_b has the same 11 shared sentences plus 5 extra unique ones -- the extras must not
    # affect pairing or be silently counted as matches.
    extra_sources = common + [f"only_in_b_{i}" for i in range(5)]
    extra_refs = refs + [f"REFX{i}" for i in range(5)]
    _write_fake_run(results_dir, "cond_b", extra_refs, extra_refs, extra_sources)

    r = _run("--a", "cond_a", "--b", "cond_b", "--results-dir", str(results_dir))
    assert r.returncode == 0, r.stderr
    assert "n shared sentences: 11 (of 11 / 16 total)" in r.stdout


def test_resolves_condition_name_to_latest_complete_run(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    sources = [f"s{i}" for i in range(11)]
    refs = [f"REF{i} A B" for i in range(11)]
    _write_fake_run(results_dir, "cond_a_20260101T000000Z", refs, refs, sources)
    _write_fake_run(results_dir, "cond_b_20260101T000000Z", refs, refs, sources)
    # Both manifests share config.name "cond_a" / "cond_b" for resolution-by-name to work.
    for d, name in [("cond_a_20260101T000000Z", "cond_a"), ("cond_b_20260101T000000Z", "cond_b")]:
        p = results_dir / d / "manifest.json"
        m = json.loads(p.read_text())
        m["config"]["name"] = name
        p.write_text(json.dumps(m))

    r = _run("--a", "cond_a", "--b", "cond_b", "--results-dir", str(results_dir))
    assert r.returncode == 0, r.stderr
    assert "cond_a_20260101T000000Z" in r.stdout


def test_resolution_survives_a_manifest_without_a_config_name(tmp_path):
    """Regression (2026-08-18): resolving BY NAME crashed with KeyError on an unrelated run whose
    manifest was written by a different script and has no `config.name` (results/poc_genasl_*).
    One such directory made every name-based comparison in the repo impossible, including the one
    docs/setcover_retrieval_plan.md §4 tells you to run. A foreign manifest must be skipped, not
    fatal."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    sources = [f"s{i}" for i in range(11)]
    refs = [f"REF{i} A B" for i in range(11)]
    _write_fake_run(results_dir, "cond_a", refs, refs, sources)
    _write_fake_run(results_dir, "cond_b", refs, refs, sources)
    foreign = results_dir / "poc_from_another_script"
    foreign.mkdir()
    # A manifest whose `config` is the LLM block, not the experiment config -- no "name" key.
    (foreign / "manifest.json").write_text(json.dumps({"config": {"model": "gpt-5-mini"}}))

    r = _run("--a", "cond_a", "--b", "cond_b", "--results-dir", str(results_dir))
    assert r.returncode == 0, r.stderr + r.stdout
