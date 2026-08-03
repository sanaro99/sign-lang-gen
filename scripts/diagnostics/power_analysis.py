"""How big an improvement can we actually detect at a given test-set size?

Run this BEFORE spending API budget. If the smallest effect a test set can detect is larger
than the effect we expect, the experiment is not worth running as designed -- and that is far
cheaper to learn now than after the run.

METHOD
Minimum detectable effect (MDE) for a two-sided test at alpha=0.05 with 80% power:

    MDE = (z_0.975 + z_0.80) * SE(delta) = 2.80 * SE(delta)

SE(delta) is estimated by paired bootstrap: resample n test sentences with replacement, rescore
both systems on the SAME resampled sentences, and take the standard deviation of the resulting
corpus-BLEU deltas. Pairing matters -- the two systems share sentence-level difficulty, so the
paired SE is much smaller than either system's own SE, and using an unpaired estimate here would
badly overstate how many sentences we need.

Because corpus BLEU is not a mean, SE does not analytically have to fall as 1/sqrt(n). This
script MEASURES the scaling at several n rather than assuming it, then extrapolates to sizes
larger than the data we hold (our test sets are 50 and 220; the paper-protocol split is 368).
The fitted exponent is printed so the extrapolation can be sanity-checked rather than trusted.

The comparison used is raw output vs. the hard citation-form constraint (see
hard_vocab_constraint.py) -- a real, paired, already-measured intervention rather than a
synthetic one.
"""
import json
import sys
from pathlib import Path

import numpy as np
import sacrebleu

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/diagnostics"))

from hard_vocab_constraint import build_vocab, constrain  # noqa: E402

# z_{1-alpha/2} + z_{power} for alpha=0.05 two-sided, 80% power
Z_FACTOR = 1.959963985 + 0.841621234


def bleu(hyps, refs):
    return sacrebleu.corpus_bleu(hyps, [refs], tokenize="none").score / 100.0


def paired_se(hyps_a, hyps_b, refs, n, n_boot=400, seed=7):
    """Std-dev of the corpus-BLEU delta over bootstrap resamples of size `n`."""
    rng = np.random.default_rng(seed)
    pool = len(refs)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, pool, size=n)
        ra = [hyps_a[i] for i in idx]
        rb = [hyps_b[i] for i in idx]
        rr = [refs[i] for i in idx]
        deltas[b] = bleu(rb, rr) - bleu(ra, rr)
    return float(deltas.std(ddof=1))


def main():
    vocab, by_core, vlist = build_vocab(ROOT / "data/processed/ncslgr/example_pool.jsonl")
    runs = sorted((ROOT / "results").glob("ncslgr_*/predictions.jsonl"))
    if not runs:
        raise SystemExit("no ncslgr runs found under results/ -- nothing to estimate from")

    # Pool every run's sentences: SE scaling is a property of the data, and pooling gives a
    # wider n range to fit over than any single 50-sentence run can support.
    hyps, cons, refs = [], [], []
    for run in runs:
        preds = [json.loads(ln) for ln in run.read_text().splitlines() if ln.strip()]
        for p in preds:
            hyps.append(p["hypothesis"])
            cons.append(constrain(p["hypothesis"], vocab, by_core, vlist,
                                  use_core=True, use_fuzzy=False))
            refs.append(p["reference"])
    print(f"estimating from {len(refs)} paired sentences "
          f"({len(runs)} runs x ~{len(refs) // len(runs)})")
    print(f"observed effect of the citation-form constraint: "
          f"{bleu(cons, refs) - bleu(hyps, refs):+.4f} BLEU-4\n")

    sizes = [25, 50, 100, 200, 400]
    se = {n: paired_se(hyps, cons, refs, n) for n in sizes}

    # Fit log(SE) = a + b*log(n); b should land near -0.5 if the usual scaling holds.
    b, a = np.polyfit(np.log(sizes), np.log([se[n] for n in sizes]), 1)
    print(f"{'n':>6} {'SE(delta)':>11} {'MDE (80% power)':>17}   source")
    print("-" * 56)
    for n in sizes:
        print(f"{n:>6} {se[n]:>11.4f} {Z_FACTOR * se[n]:>17.4f}   measured")
    for n in (368, 1000):
        pred = float(np.exp(a) * n ** b)
        print(f"{n:>6} {pred:>11.4f} {Z_FACTOR * pred:>17.4f}   extrapolated")

    print(f"\nfitted scaling exponent: {b:+.3f}  (-0.5 = textbook 1/sqrt(n); "
          f"the extrapolation is only as good as this fit)")
    mde_368 = Z_FACTOR * float(np.exp(a) * 368 ** b)
    print(f"\nAt the paper-protocol split (n=368) the smallest reliably detectable effect is "
          f"about {mde_368:+.4f} BLEU-4.")
    print("Read: a condition whose true effect is smaller than this will USUALLY NOT reach")
    print("significance, however many times it is run. Compare against the effects worth")
    print("claiming (SESOI 0.01) and the paper's own limited-vocabulary lever (+0.033).")


if __name__ == "__main__":
    main()
