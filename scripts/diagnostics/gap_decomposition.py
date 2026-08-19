"""Decompose our BLEU gap on real runs: is the loss ORDERING or LEXICAL CHOICE?

Part of the reproduction-gap analysis: see docs/reproduction_gap_analysis.md.

Oracle transforms applied to our REAL predictions (results/ncslgr_*/predictions.jsonl):
  actual        -- what we actually scored.
  +reorder      -- our exact token multiset, re-emitted in reference order. Token COUNT is
                   unchanged (same brevity penalty as `actual`), so this isolates ordering
                   loss alone: the delta vs `actual` is what word-order costs us.
  +recall_pad   -- reorder, plus every reference token we missed appended. Equals 1.0 by
                   construction; shown only to confirm the oracle is well-formed.

If +reorder ~= actual, ordering is NOT the problem -- a reordering pass (ROADMAP M3.5) would
not help much. If +reorder >> actual, sequencing is the problem instead.
"""
import json
from collections import Counter
from pathlib import Path

import sacrebleu

ROOT = Path(__file__).resolve().parents[2]


def bleu(hyps, refs, tok="none"):
    return sacrebleu.corpus_bleu(hyps, [refs], tokenize=tok).score / 100.0


def oracle_reorder(hyp: str, ref: str) -> str:
    """Our exact token multiset, emitted in the order those tokens appear in the reference.
    Tokens we produced that aren't in the reference keep their relative order at the end.
    Token COUNT is unchanged, so the brevity penalty is identical to `actual` -- this isolates
    ordering alone."""
    hyp_toks = hyp.split()
    remaining = Counter(hyp_toks)

    ordered = []
    for t in ref.split():
        if remaining[t] > 0:
            ordered.append(t)
            remaining[t] -= 1

    # whatever is still in `remaining` was never matched; emit in original hypothesis order
    leftovers = []
    for t in hyp_toks:
        if remaining[t] > 0:
            leftovers.append(t)
            remaining[t] -= 1

    return " ".join(ordered + leftovers)


def oracle_recall_pad(hyp: str, ref: str) -> str:
    """Perfect ordering AND perfect recall: emit the reference tokens we got right in reference
    order, then append the reference tokens we missed (so length matches the reference)."""
    pool = Counter(hyp.split())
    out = []
    for t in ref.split():
        out.append(t)          # we "recover" every reference token
        if pool[t] > 0:
            pool[t] -= 1
    return " ".join(out)


def main():
    runs = sorted((ROOT / "results").glob("ncslgr_*/predictions.jsonl"))
    print(f"{'run':<32} {'n':>4} {'actual':>8} {'+reorder':>9} {'+recall':>8} {'p1':>6} {'BP':>6}")
    print("-" * 78)
    for run in runs:
        preds = [json.loads(ln) for ln in run.read_text(encoding="utf-8").splitlines() if ln.strip()]
        hyps = [p["hypothesis"] for p in preds]
        refs = [p["reference"] for p in preds]

        b = sacrebleu.corpus_bleu(hyps, [refs], tokenize="none")
        actual = b.score / 100.0
        reordered = [oracle_reorder(h, r) for h, r in zip(hyps, refs)]
        padded = [oracle_recall_pad(h, r) for h, r in zip(hyps, refs)]

        name = run.parent.name.rsplit("_", 1)[0]
        print(f"{name:<32} {len(preds):>4} {actual:>8.4f} {bleu(reordered, refs):>9.4f} "
              f"{bleu(padded, refs):>8.4f} {b.precisions[0]:>6.1f} {b.bp:>6.3f}")

    print("\n+reorder = our exact tokens in perfect (reference) order")
    print("+recall  = perfect order AND every missed reference token recovered (== 1.0 by construction)")


if __name__ == "__main__":
    main()
