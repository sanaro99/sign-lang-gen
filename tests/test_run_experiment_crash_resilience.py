"""A run must not lose already-billed work to an unrelated crash (PR #4 review, 2026-07-30).

predictions.jsonl/manifest.json were only ever written after a clean loop exit, so any exception
other than a content-filter BadRequestError -- a network timeout, a malformed LLM response --
propagated out of main() and silently dropped every already-generated (and already-billed)
sentence. This undercut BudgetGuard's own "the run stops and keeps partial results" promise for
every failure mode except the one it was explicitly written for.
"""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import BadRequestError

REPO_ROOT = Path(__file__).resolve().parents[1]


def _content_filter_error() -> BadRequestError:
    resp = httpx.Response(400, request=httpx.Request("POST", "https://example.test"))
    return BadRequestError("content_filter triggered", response=resp, body=None)

_SPEC = importlib.util.spec_from_file_location("run_experiment", REPO_ROOT / "scripts" / "run_experiment.py")
run_experiment = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_experiment)


class _CrashingGenerator:
    """Stands in for GlossGenerator: succeeds twice, then raises on the 3rd item -- a stand-in
    for any non-BadRequestError failure (network timeout, malformed response, etc.)."""

    def __init__(self, **kwargs):
        self.n = 0

    def generate(self, ex, prior_glosses=None):
        self.n += 1
        if self.n == 3:
            raise RuntimeError("simulated network timeout")
        return SimpleNamespace(gloss=f"GLOSS{self.n}", prompt_tokens=5, completion_tokens=2,
                               latency_s=0.01, cost_usd=0.001, n_shots=1, oov=[], context_used=False, snapped_tokens=0)


def test_uncaught_exception_still_persists_predictions_and_manifest(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pool = [{"text": "I sleep.", "gloss": "X-I SLEEP ."}]
    test = [{"text": f"Sentence {i}.", "gloss": f"SENTENCE {i}"} for i in range(5)]
    (data_dir / "example_pool.jsonl").write_text("\n".join(json.dumps(r) for r in pool))
    (data_dir / "test.jsonl").write_text("\n".join(json.dumps(r) for r in test))

    config_path = tmp_path / "crash_test.yaml"
    config_path.write_text(f"""
name: crash_test
dataset: aslg_pc12
data_dir: {data_dir.as_posix()}
n_examples: 5
static_shots: 1
llm: {{provider: open, model: fake-model}}
""")

    results_dir = tmp_path / "results"
    monkeypatch.setattr(run_experiment, "RESULTS", results_dir)
    monkeypatch.setattr(run_experiment, "GlossGenerator", _CrashingGenerator)
    monkeypatch.setenv("OPEN_MODEL_BASE_URL", "http://127.0.0.1:1/v1")  # never actually dialed
    monkeypatch.setattr(
        "sys.argv",
        ["run_experiment.py", "--config", str(config_path), "--no-nmm", "--max-cost-usd", "0"],
    )

    with pytest.raises(RuntimeError, match="simulated network timeout"):
        run_experiment.main()

    run_dirs = list(results_dir.glob("crash_test_*"))
    assert len(run_dirs) == 1, "the crashing run should still have created its output directory"
    run_dir = run_dirs[0]

    preds = [json.loads(ln) for ln in (run_dir / "predictions.jsonl").read_text().splitlines() if ln]
    assert len(preds) == 2, "the 2 sentences generated before the crash must survive"
    assert preds[0]["hypothesis"] == "GLOSS1"
    assert preds[1]["hypothesis"] == "GLOSS2"

    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["n"] == 2
    assert manifest["budget_stopped"] is not None and "simulated network timeout" in manifest["budget_stopped"]
    assert "simulated network timeout" in manifest["crash_error"]


class _WorkingGenerator:
    """Always succeeds -- isolates the NMM classifier's content-filter handling below."""

    def __init__(self, **kwargs):
        self.n = 0

    def generate(self, ex, prior_glosses=None):
        self.n += 1
        return SimpleNamespace(gloss=f"GLOSS{self.n}", prompt_tokens=5, completion_tokens=2,
                               latency_s=0.01, cost_usd=0.5, n_shots=1, oov=[], context_used=False, snapped_tokens=0)


class _NMMContentFilterOnce:
    """Raises a content-filter BadRequestError on the classification call for item 2 only."""

    def __init__(self, llm=None, prompt_file=None):
        self.n = 0

    def classify(self, text):
        self.n += 1
        if self.n == 2:
            raise _content_filter_error()
        return {"yes_no_question": False, "wh_question": False, "conditional": False,
                "negation": False, "_latency_s": 0.01, "_cost_usd": 0.1}


def test_nmm_content_filter_keeps_the_already_billed_gloss_row(tmp_path, monkeypatch):
    """Regression (PR #4 review): generate() and nmm.classify() shared one except block, so a
    content-filter false positive on the NMM call discarded the gloss result that had already
    succeeded and already been billed -- losing a good row and silently under-reporting spend by
    its cost. Generation and classification must fail independently."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pool = [{"text": "I sleep.", "gloss": "X-I SLEEP ."}]
    test = [{"text": f"Sentence {i}.", "gloss": f"SENTENCE {i}"} for i in range(3)]
    (data_dir / "example_pool.jsonl").write_text("\n".join(json.dumps(r) for r in pool))
    (data_dir / "test.jsonl").write_text("\n".join(json.dumps(r) for r in test))

    config_path = tmp_path / "nmm_cf_test.yaml"
    config_path.write_text(f"""
name: nmm_cf_test
dataset: aslg_pc12
data_dir: {data_dir.as_posix()}
n_examples: 3
static_shots: 1
llm: {{provider: open, model: fake-model}}
""")

    results_dir = tmp_path / "results"
    monkeypatch.setattr(run_experiment, "RESULTS", results_dir)
    monkeypatch.setattr(run_experiment, "GlossGenerator", _WorkingGenerator)
    monkeypatch.setattr(run_experiment, "NMMClassifier", _NMMContentFilterOnce)
    monkeypatch.setenv("OPEN_MODEL_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setattr(
        "sys.argv",
        ["run_experiment.py", "--config", str(config_path), "--max-cost-usd", "0"],
    )

    run_experiment.main()  # must NOT raise -- a content-filter hit is recoverable

    run_dir = next(results_dir.glob("nmm_cf_test_*"))
    preds = [json.loads(ln) for ln in (run_dir / "predictions.jsonl").read_text().splitlines() if ln]

    assert len(preds) == 3, "all 3 gloss results must survive, including item 2's NMM-skipped one"
    assert preds[1]["hypothesis"] == "GLOSS2"     # the gloss itself is intact
    assert preds[1]["nmm"] == {}                  # only its NMM classification was skipped
    assert preds[1]["cost_usd"] == pytest.approx(0.5)   # the billed gloss cost is NOT lost

    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["content_filter_skipped"] == 1
    assert manifest["total_cost_usd"] == pytest.approx(0.5 * 3 + 0.1 * 2)   # item 2's NMM cost (0.1) excluded
