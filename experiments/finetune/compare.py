"""Compare run_experiment.py runs of the same test set, sentence by sentence, against one of them.

    python experiments/finetune/compare.py --against results/<run> results/<run> [results/<run> ...]

Prints sign-selection F1 (did it pick the right signs, the project's main score), order, chrF and BLEU-4, and
for each run the F1 difference from --against with a 95% interval (paired bootstrap). Refuses runs that do not
cover the same sentences, because a run that skipped hard ones would look better than it is.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from aslgloss.evaluation import corpus_bleu, corpus_chrf
from aslgloss.evaluation.sign_selection import order_score, sign_selection_f1


def load(run: Path) -> list[dict]:
    lines = (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    return sorted((json.loads(x) for x in lines if x), key=lambda r: (r["source"], r["reference"]))


def paired_interval(a: list[float], b: list[float], n: int = 5000, seed: int = 7) -> tuple[float, float, float]:
    """Mean of b - a and its 95% bootstrap interval, resampling sentences."""
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n))
    return sum(d) / len(d), means[int(0.025 * n)], means[int(0.975 * n) - 1]


def score(rows: list[dict]) -> dict:
    h, r = [x["hypothesis"] for x in rows], [x["reference"] for x in rows]
    f1 = sign_selection_f1(h, r)
    return {"f1": f1["f1"], "each": f1["per_sentence_f1"], "order": order_score(h, r)["order"],
            "chrf": corpus_chrf(h, r), "bleu4": corpus_bleu(h, r),
            "seconds": sorted(x["latency_s"] for x in rows)[len(rows) // 2]}


def compare(against: Path, others: list[Path]) -> str:
    base_rows = load(against)
    keys = [(r["source"], r["reference"]) for r in base_rows]
    base = score(base_rows)
    lines = ["| run | sign F1 | difference (95% interval) | order | chrF | BLEU-4 | median s |", "|---|---|---|---|---|---|---|"]
    for run in [against, *others]:
        rows = load(run)
        if [(r["source"], r["reference"]) for r in rows] != keys:
            raise SystemExit(f"{run} and {against} do not cover the same sentences ({len(rows)} and {len(keys)})")
        s = score(rows)
        diff = "" if run == against else "{:+.3f} ({:+.3f} to {:+.3f})".format(*paired_interval(base["each"], s["each"]))
        lines.append(f"| {run.name} | {s['f1']:.3f} | {diff} | {s['order']:.3f} | {s['chrf']:.3f} | "
                     f"{s['bleu4']:.3f} | {s['seconds']:.2f} |")
    return "\n".join(lines) + f"\n\n{len(keys)} sentences."


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--against", required=True, type=Path)
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args()
    print(compare(args.against, args.runs))


if __name__ == "__main__":
    main()
