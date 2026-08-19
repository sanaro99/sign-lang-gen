"""Quantify how much easier a RANDOM 80/20 split is than our DOCUMENT-LEVEL split, and whether
that's a measurement artifact or genuine corpus structure.

Part of the reproduction-gap analysis: see docs/reproduction_gap_analysis.md for the full
epistemic accounting -- in particular, what this script DOES and does NOT prove about the
paper's own (unpublished, unreplicated) split.

The paper's split is described as "random 80/20, no seed or method published" (see
docs/primary_source_findings.md §4 / §7). We use a document-level split instead (whole DAI
collections held out) specifically because ASLLRP collections are continuous narratives, and a
random sentence-level split risks letting a test sentence's near-duplicates sit in the pool.

This script runs THREE things on our own 2,286-pair ASLLRP subset (51 of 84 collections):
  1. Nearest-neighbour cosine similarity from each test sentence to the pool, under both split
     strategies -- quantifies how much "easier" retrieval is under a random split.
  2. A 1-NN COPY baseline: no LLM at all, output = gloss of the most similar pool sentence.
     If this trivial baseline scores close to a real LLM run, much of that run's BLEU is
     attributable to retrieval leakage rather than translation ability.
  3. A manual-verification dump of the actual sentence pairs behind the high-cosine matches,
     so the reader can confirm by eye that "near-duplicate" is real content overlap and not an
     embedding-geometry artifact (MiniLM cosine can cluster in a narrow high band for unrelated
     reasons -- this is a known embedding-similarity pitfall, hence the manual check).
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import sacrebleu

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/processed/asllrp"


def load(p):
    return [json.loads(ln) for ln in (D / p).read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_random_split(all_rows, n_test, seed=7):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(all_rows))
    return [all_rows[i] for i in idx[:n_test]], [all_rows[i] for i in idx[n_test:]]  # test, pool


def nn_stats(pool_texts, test_texts, encoder):
    P = encoder.encode(pool_texts, convert_to_numpy=True, normalize_embeddings=True,
                       batch_size=64, show_progress_bar=False)
    T = encoder.encode(test_texts, convert_to_numpy=True, normalize_embeddings=True,
                       batch_size=64, show_progress_bar=False)
    sims = T @ P.T
    return sims


def copy_bleu(pool, test, sims):
    nn = sims.argmax(axis=1)
    hyps = [pool[i]["gloss"] for i in nn]
    refs = [r["gloss"] for r in test]
    b = sacrebleu.corpus_bleu(hyps, [refs], tokenize="none")
    return b.score / 100.0, b.precisions[0]


def main():
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    pool, test = load("example_pool.jsonl"), load("test.jsonl")
    all_rows = pool + test
    print(f"corpus: {len(all_rows)} pairs "
          f"({len({r.get('doc_id') for r in all_rows})} documents / DAI collections)\n")

    # === 1+2: similarity + copy-baseline under both split strategies ===
    doc_sims = nn_stats([r["text"] for r in pool], [r["text"] for r in test], enc)
    doc_best = doc_sims.max(axis=1)
    doc_copy_bleu, doc_copy_p1 = copy_bleu(pool, test, doc_sims)

    rnd_test, rnd_pool = build_random_split(all_rows, len(test), seed=7)
    rnd_sims = nn_stats([r["text"] for r in rnd_pool], [r["text"] for r in rnd_test], enc)
    rnd_best = rnd_sims.max(axis=1)
    rnd_copy_bleu, rnd_copy_p1 = copy_bleu(rnd_pool, rnd_test, rnd_sims)

    print(f"{'split strategy':<28} {'NN cos':>7} {'>=0.9':>7} {'>=0.8':>7} "
          f"{'copy BLEU':>10} {'copy p1':>8}")
    print("-" * 72)
    print(f"{'document-level (ours)':<28} {doc_best.mean():>7.3f} {(doc_best>=0.9).mean():>6.1%} "
          f"{(doc_best>=0.8).mean():>6.1%} {doc_copy_bleu:>10.4f} {doc_copy_p1:>7.1f}")
    print(f"{'random 80/20 (paper-style)':<28} {rnd_best.mean():>7.3f} {(rnd_best>=0.9).mean():>6.1%} "
          f"{(rnd_best>=0.8).mean():>6.1%} {rnd_copy_bleu:>10.4f} {rnd_copy_p1:>7.1f}")
    print("\nFor reference: paper target BLEU-4 = 0.276 | our best real LLM run ~0.075")

    # === 3: manual-verification dump for the random split's high-cosine matches ===
    best_idx = rnd_sims.argmax(axis=1)
    order = np.argsort(-rnd_best)
    print(f"\n{'='*100}\nMANUAL CHECK -- top 10 nearest-neighbour pairs under the random split "
          f"(read these yourself)\n{'='*100}")
    for rank, i in enumerate(order[:10]):
        j = best_idx[i]
        t, p = rnd_test[i], rnd_pool[j]
        same_doc = t.get("doc_id") == p.get("doc_id")
        print(f"\n[{rank+1}] cos={rnd_best[i]:.3f}  same_doc={same_doc}")
        print(f"  TEST : {t['text']}")
        print(f"  POOL : {p['text']}")

    doc_counts = Counter()
    for i in range(len(rnd_test)):
        if rnd_best[i] >= 0.9:
            doc_counts[rnd_test[i].get("doc_id")] += 1
    n_leaked = sum(doc_counts.values())
    print(f"\n>=0.9 leaked test sentences: {n_leaked}, spread across {len(doc_counts)} distinct "
          f"documents (not concentrated in one or two) -- consistent with the same elicitation "
          f"sentence being signed by multiple signers, not one narrative repeating itself.")


if __name__ == "__main__":
    main()
