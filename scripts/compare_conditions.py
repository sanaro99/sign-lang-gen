"""Single pre-registered A/B comparison between two run conditions (not vs. the dataset baseline).

`evaluate.py`'s `_significance_cols` only ever compares each condition against the ONE row named
exactly "<dataset>_baseline" for the same (dataset, model) -- by design, so every row's delta
means the same thing. That's the wrong tool when the actual question is "does condition B beat
condition A", e.g. asllrp_dict_snap vs. asllrp_dict, not vs. asllrp_baseline. This script runs the
identical paired-bootstrap machinery (Koehn 2004, aslgloss.evaluation.paired_bootstrap_bleu) on
exactly that one comparison, on the intersection of source sentences the two runs share.

Usage:
    python scripts/compare_conditions.py --a asllrp_dict --b asllrp_dict_snap

`--a`/`--b` accept either a condition name (resolved to its latest results/*/manifest.json by
config.name, same rule evaluate.py uses) or a direct path to a results/<run_id>/ directory.

This is a SINGLE comparison by design -- per docs/decision_log.md's own Bonferroni lesson
(2026-07-30), running this repeatedly against different candidate conditions and reporting only
the significant one is exactly the mistake that entry warns about. Decide the comparison before
running it, run it once, report what it says.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aslgloss.evaluation import corpus_bleu, corpus_chrf, paired_bootstrap_bleu, paired_ttest_chrf


def _resolve(spec: str, results_dir: Path) -> Path:
    """A condition name -> its latest run dir; a path -> itself, unchanged."""
    direct = Path(spec)
    if direct.exists() and (direct / "predictions.jsonl").exists():
        return direct
    candidates = []
    for manifest_path in results_dir.glob("*/manifest.json"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # results/ also holds manifests written by other scripts, whose `config` is not an
        # ExperimentConfig and has no `name`. Skip those rather than dying on them -- one such
        # directory used to make every name-based comparison in the repo impossible.
        if manifest.get("config", {}).get("name") == spec:
            if manifest.get("budget_stopped"):
                continue  # partial run -- never a valid comparison side
            candidates.append(manifest_path.parent)
    if not candidates:
        raise SystemExit(f"No complete run found for condition/path {spec!r} under {results_dir}")
    return sorted(candidates)[-1]  # run dirs are timestamp-suffixed -> sorts chronologically


def _load(run_dir: Path) -> list[dict]:
    return [json.loads(ln) for ln in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if ln]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="condition name or results/<run_id>/ path (baseline side)")
    ap.add_argument("--b", required=True, help="condition name or results/<run_id>/ path (candidate side)")
    ap.add_argument("--results-dir", default="results/")
    ap.add_argument("--min-n", type=int, default=10,
                    help="refuse to compare below this many shared sentences (default 10, "
                         "matching evaluate.py's own threshold)")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    dir_a, dir_b = _resolve(args.a, results_dir), _resolve(args.b, results_dir)
    preds_a, preds_b = _load(dir_a), _load(dir_b)

    by_source_a = {" ".join(p["source"].split()): p for p in preds_a}
    paired = [
        (by_source_a[k], p)
        for p in preds_b
        if (k := " ".join(p["source"].split())) in by_source_a
    ]
    if len(paired) < args.min_n:
        raise SystemExit(f"Only {len(paired)} shared sentences between {dir_a.name!r} and "
                         f"{dir_b.name!r} (need >= {args.min_n}). Are these really the same "
                         f"test set?")

    hyps_a = [pa["hypothesis"] for pa, _ in paired]
    hyps_b = [pb["hypothesis"] for _, pb in paired]
    refs = [pa["reference"] for pa, _ in paired]  # references identical on both sides by construction

    r = paired_bootstrap_bleu(hyps_a, hyps_b, refs)
    t = paired_ttest_chrf(hyps_a, hyps_b, refs)
    bleu_a, bleu_b = corpus_bleu(hyps_a, refs), corpus_bleu(hyps_b, refs)
    chrf_a, chrf_b = corpus_chrf(hyps_a, refs), corpus_chrf(hyps_b, refs)

    print(f"A = {args.a!r} ({dir_a.name})")
    print(f"B = {args.b!r} ({dir_b.name})")
    print(f"n shared sentences: {r['n']} (of {len(preds_a)} / {len(preds_b)} total)")
    print()
    print("-- Primary: paired bootstrap on corpus BLEU-4 (Koehn 2004) --")
    print(f"BLEU-4   A={bleu_a:.4f}  B={bleu_b:.4f}  delta={r['delta']:+.4f}  "
          f"95% CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]  p={r['p_value']:.3f}")
    print(f"chrF     A={chrf_a:.4f}  B={chrf_b:.4f}  delta={chrf_b - chrf_a:+.4f}  "
          f"(corpus-level, not bootstrapped here -- reported alongside per project convention)")
    print()
    print("-- Supplementary: paired t-test on PER-SENTENCE chrF (not BLEU -- see")
    print("   paired_ttest_chrf's docstring for why per-sentence BLEU is degenerate here) --")
    print(f"chrF(sent)  meanA={t['mean_chrf_a']:.4f}  meanB={t['mean_chrf_b']:.4f}  "
          f"delta={t['mean_delta']:+.4f}  95% CI [{t['ci_low']:+.4f}, {t['ci_high']:+.4f}]  "
          f"t({t['n'] - 1})={t['t_stat']:+.3f}  p={t['p_value']:.3f}  d={t['cohens_d']:+.3f}")
    print()
    if r["p_value"] < 0.05 and r["ci_low"] > 0:
        print("VERDICT (BLEU, primary): B significantly BETTER than A (CI excludes zero, p<0.05).")
    elif r["p_value"] < 0.05 and r["ci_high"] < 0:
        print("VERDICT (BLEU, primary): B significantly WORSE than A (CI excludes zero, p<0.05).")
    else:
        print("VERDICT (BLEU, primary): not statistically distinguishable (CI spans zero or "
              "p>=0.05). Do not report this as a win either direction.")
    if t["p_value"] < 0.05 and t["ci_low"] > 0:
        print("VERDICT (chrF t-test, supplementary): B significantly BETTER than A.")
    elif t["p_value"] < 0.05 and t["ci_high"] < 0:
        print("VERDICT (chrF t-test, supplementary): B significantly WORSE than A.")
    else:
        print("VERDICT (chrF t-test, supplementary): not statistically distinguishable.")


if __name__ == "__main__":
    main()
