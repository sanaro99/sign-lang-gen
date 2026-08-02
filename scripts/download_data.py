"""Download a corpus and build a documented, de-duplicated, leakage-filtered split.

Supported datasets (`--dataset`):
  - **aslg_pc12** — ~87.7k SYNTHETIC pairs (glosses rule-generated from POS-tagged English,
    NOT written by Deaf signers). Bring-up + cheap evaluation corpus. High BLEU here does not
    demonstrate real ASL quality.
  - **ncslgr** — ~1,875 REAL, Deaf-produced ASL pairs (Boston University / Neidle; the ASLLRP
    family). Real ASLLRP gloss conventions. Publicly mirrored, but treat like ASLLRP: local
    research/education only, gitignored, never committed. This is the real-ASL testbed for the
    Phase-B prompt — do NOT evaluate it with the ASLG-PC12-style prompt (notation mismatch scores
    near-zero on notation alone). See docs/datasets.md.

ASLLRP (the paper's real source) still requires Rutgers DAI access and MUST NOT be committed.

Split design (so RAG numbers are trustworthy — see docs/decision_log.md):
  - aslg_pc12: **test** = contiguous tail block (weak sentence adjacency preserved for the context
    conditions); **pool** = head of corpus. Both exact-deduplicated.
  - ncslgr: **document-level** split — whole stories are held out as test, the rest form the pool, so
    a document's sentences never straddle the two (stronger leakage guard) and within-document
    adjacency is preserved for the context conditions.
  - Both: **leakage filter** — any pool sentence whose embedding cosine similarity to *any* test
    sentence is >= --dedup-sim is dropped, so retrieval cannot hand the model a near-identical answer.
Everything removed is printed with counts.
"""
import argparse
import random
import re
from pathlib import Path

from aslgloss.config import DATA_PROCESSED
from aslgloss.data.asllrp_clean import clean_examples, faithful_corpus
from aslgloss.data.loaders import (
    clean_text,
    load_aslg_pc12,
    load_asllrp,
    load_ncslgr,
    save_example_pool,
)


def _norm(text: str) -> str:
    """Normalization key for exact-duplicate detection: strip invisible marks (BOM/zero-width —
    otherwise two visually identical sentences hash differently), lowercase, collapse whitespace."""
    return re.sub(r"\s+", " ", clean_text(text).lower())


def _dedup_exact(examples):
    """Drop exact-duplicate sentences (by normalized text), preserving first-seen order."""
    seen, out = set(), []
    for e in examples:
        k = _norm(e.text)
        if k and k not in seen:
            seen.add(k)
            out.append(e)
    return out


def _split_aslg_pc12(args):
    """Contiguous-tail test / head pool for the large synthetic corpus."""
    full = load_aslg_pc12(split="train", limit=None)
    print(f"Raw ASLG-PC12 rows: {len(full)}")
    test = _dedup_exact(full[-(args.test_size * 2):])[-args.test_size:]
    test_norms = {_norm(e.text) for e in test}
    head = _dedup_exact(full[: args.pool_size * 2])
    pool_candidates = [e for e in head if _norm(e.text) not in test_norms]
    return pool_candidates, test


def _prepare(load, args, kind: str):
    """Load raw pairs, apply the requested corpus-construction options, and dedup ONCE.

    `_dedup_exact` keys on English text alone, so it also collapses two signers producing
    DIFFERENT glosses for the same elicited English sentence. `faithful_corpus` deliberately
    keeps those (it dedups on text AND gloss) because keeping them is what reproduces the
    paper's 1,843. Running both would silently drop a further 102 pairs and put us back off
    the target, so --faithful-corpus owns dedup and the text-only pass is skipped.
    """
    raw = load()
    print(f"{kind} raw Step-1 pairs: {len(raw)}")
    if args.faithful_corpus:
        raw = faithful_corpus(raw)
        print(f"Faithful corpus reconstruction applied (paper Appendix B Steps 1-2): {len(raw)} pairs")
    if args.faithful_clean:
        raw = clean_examples(raw)
        print("Step-2 gloss token cleaning applied (see data/asllrp_clean.py)")
    return raw if args.faithful_corpus else _dedup_exact(raw)


def _split_random(load, args, kind: str):
    """Paper-protocol split: uniformly random 80/20 over sentences, NO document stratification.

    This deliberately reproduces the split the paper describes ("random 80/20", seed and
    procedure unpublished -- docs/primary_source_findings.md §4/§7). It is the comparable
    protocol, not the clean one: because sentences from one recording session land on both
    sides, near-duplicates leak between pool and test. That is the point -- we measure the
    leak rather than removing it, so pair this with --no-leakage-guard and report the 1-NN
    copy baseline alongside any system score.

    Our own seed IS recorded (--seed, stored in the run manifest); theirs never was, which is
    why a single run of this can only ever be one draw from the distribution they sampled once.
    """
    full = _prepare(load, args, kind)
    n_test = round(args.test_frac * len(full)) if args.test_frac else args.test_size
    idx = list(range(len(full)))
    random.Random(args.seed).shuffle(idx)
    test = [full[i] for i in idx[:n_test]]
    pool = [full[i] for i in idx[n_test:]]
    print(f"{kind} random {1 - n_test / len(full):.0%}/{n_test / len(full):.0%} split "
          f"(seed={args.seed}): pool {len(pool)}, test {len(test)}")
    return pool, test


def _split_by_document(load, args, kind: str):
    """Document-level split: hold out whole documents (stories / DAI collections) as test so
    no document straddles pool/test. Last documents (up to ~test-size sentences) become test.

    `load` is the loader callable (not the loaded list) so the paper's Step-2 cleaning can be
    applied to the raw pairs *before* exact-dedup -- cleaning merges gloss variants, so dedup
    must run after it or the merged duplicates survive.

    This is the CLEAN protocol, not the comparable one: it prevents the cross-session
    near-duplicate leakage that a random split admits, at the cost of not matching what the
    paper did. Run both; report both.
    """
    full = _prepare(load, args, kind)
    print(f"{kind} real-ASL pairs (exact-deduped): {len(full)}")
    docs: dict[str, list] = {}
    for e in full:
        docs.setdefault(e.doc_id, []).append(e)
    doc_ids = list(docs)
    test, test_docs = [], []
    for doc_id in reversed(doc_ids):
        if len(test) >= args.test_size:
            break
        test = docs[doc_id] + test
        test_docs.append(doc_id)
    test_doc_set = set(test_docs)
    pool_candidates = [e for e in full if e.doc_id not in test_doc_set]
    print(f"Held-out test documents: {len(test_docs)} -> {len(test)} sentences; "
          f"pool documents: {len(doc_ids) - len(test_docs)} -> {len(pool_candidates)} sentences")
    return pool_candidates, test


_LOADERS = {"ncslgr": (load_ncslgr, "NCSLGR"), "asllrp": (load_asllrp, "ASLLRP")}
_DATASETS = ["aslg_pc12", *_LOADERS]


def _dispatch(args):
    if args.dataset == "aslg_pc12":
        return _split_aslg_pc12(args)
    load, kind = _LOADERS[args.dataset]
    splitter = _split_random if args.split == "random" else _split_by_document
    return splitter(load, args, kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="aslg_pc12", choices=sorted(_DATASETS))
    ap.add_argument("--split", default="document", choices=["document", "random"],
                    help="ncslgr/asllrp only. 'document' (default) = the CLEAN protocol, whole "
                         "collections held out. 'random' = the paper's COMPARABLE protocol, a "
                         "uniformly random 80/20 that admits near-duplicate leakage by design. "
                         "Use --test-frac 0.2 --no-leakage-guard with it.")
    ap.add_argument("--seed", type=int, default=7, help="seed for --split random (recorded)")
    ap.add_argument("--pool-size", type=int, default=20000, help="max example pool for RAG retrieval")
    ap.add_argument("--test-size", type=int, default=1000, help="held-out evaluation sentences")
    ap.add_argument("--test-frac", type=float, default=None,
                    help="test fraction (overrides --test-size); use 0.2 for the paper's 80/20")
    ap.add_argument("--dedup-sim", type=float, default=0.9,
                    help="drop pool items with cosine >= this to ANY test item (leakage guard)")
    ap.add_argument("--no-leakage-guard", action="store_true",
                    help="skip the cosine leakage filter entirely. REQUIRED for a faithful "
                         "paper-protocol run: the paper describes no such guard, so applying "
                         "ours would silently make our split cleaner than the one we claim to "
                         "be reproducing. Measure the leakage instead (scripts/diagnostics/).")
    ap.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--faithful-corpus", action="store_true",
                    help="reconstruct the paper's cleaned corpus (Appendix B Steps 1-2): exclude "
                         "the RIT sub-corpus, drop pairs containing classifiers, exact-dedup. "
                         "Calibrated to within 0.2%% of its published 2,119 / 1,843 counts.")
    ap.add_argument("--faithful-clean", action="store_true",
                    help="apply the paper's Step-2 gloss TOKEN cleaning (ncslgr/asllrp only): drop "
                         "classifiers + hand markers + repetition '+', expand fingerspelling, "
                         "unify spatial loci. See src/aslgloss/data/asllrp_clean.py (PROVISIONAL).")
    ap.add_argument("--out-dir", default=None,
                    help="where to write example_pool.jsonl/test.jsonl "
                         "(default: data/processed/ for aslg_pc12, data/processed/<dataset>/ otherwise, "
                         "so a second dataset never clobbers the primary split)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (
        DATA_PROCESSED if args.dataset == "aslg_pc12" else DATA_PROCESSED / args.dataset)

    if args.dataset in {"ncslgr", "asllrp"} and args.test_size == 1000:
        args.test_size = 200  # these corpora are small; a 1000-sentence test would swallow them

    pool_candidates, test = _dispatch(args)
    if args.no_leakage_guard:
        # Cross-split text dedup is itself a leakage guard: it removes pool items that share an
        # English sentence with a test item (same elicited prompt, different signer -> different
        # gloss). Applying it under --no-leakage-guard would enforce the very filter the flag
        # switches off, and it costs 39 pool pairs -- enough to break the match with the paper's
        # 1,474. So it is skipped too, and the overlap is reported instead of removed.
        test_norms = {_norm(e.text) for e in test}
        shared = sum(_norm(e.text) in test_norms for e in pool_candidates)
        print(f"Cross-split exact-text overlap RETAINED: {shared} pool sentence(s) share their "
              f"English text with a test sentence (different gloss). Not removed — see "
              f"--no-leakage-guard.")
    else:
        test_norms = {_norm(e.text) for e in test}
        pool_candidates = [e for e in pool_candidates if _norm(e.text) not in test_norms]
    print(f"Pool candidates: {len(pool_candidates)}, test sentences: {len(test)}")

    if args.no_leakage_guard:
        # Faithful paper-protocol path. Leaving near-duplicates in is the WHOLE POINT here:
        # the paper describes no leakage guard, so filtering would make our split cleaner than
        # the one we claim to reproduce, and would quietly erase the effect we want to measure.
        pool = pool_candidates[: args.pool_size]
        print("Leakage guard SKIPPED (--no-leakage-guard): near-duplicates between pool and "
              "test are retained on purpose. Quantify them with "
              "scripts/diagnostics/split_leakage_analysis.py and report the 1-NN copy baseline "
              "next to any system score from this split.")
    else:
        # Leakage guard: embed both sides and drop pool items too similar to ANY test item.
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(args.embedding_model)
        enc = lambda xs: model.encode(  # noqa: E731
            xs, convert_to_numpy=True, normalize_embeddings=True, batch_size=64,
            show_progress_bar=True,
        ).astype("float32")
        pv = enc([e.text for e in pool_candidates])
        tv = enc([e.text for e in test])
        max_sim = (pv @ tv.T).max(axis=1)  # cosine to nearest test item (vectors are normalized)
        kept = [e for e, s in zip(pool_candidates, max_sim) if s < args.dedup_sim]
        dropped = len(pool_candidates) - len(kept)
        pool = kept[: args.pool_size]
        print(f"Leakage guard (cosine >= {args.dedup_sim}): dropped {dropped} near-duplicate candidates")

    out_dir.mkdir(parents=True, exist_ok=True)
    save_example_pool(pool, out_dir / "example_pool.jsonl")
    save_example_pool(test, out_dir / "test.jsonl")
    root = DATA_PROCESSED.parent.parent
    # --out-dir may be relative (to cwd) or absolute and outside the repo; either way a
    # bare relative_to() raises and kills the run AFTER the files are already written.
    abs_out = out_dir.resolve()
    rel = abs_out.relative_to(root) if abs_out.is_relative_to(root) else abs_out
    print(f"Example pool: {len(pool)} pairs -> {rel}/example_pool.jsonl")
    print(f"Held-out test: {len(test)} pairs -> {rel}/test.jsonl")
    if args.dataset == "aslg_pc12":
        shape = "Test is a contiguous block (weak discourse adjacency kept)."
    elif args.split == "random":
        shape = (f"Test = uniformly random {len(test) / (len(pool) + len(test)):.0%} of sentences, "
                 f"seed={args.seed}. Sentences from one session appear on BOTH sides by design "
                 f"(paper-comparable protocol).")
    else:
        shape = "Test = whole held-out documents (no cross-doc leakage)."
    guard = ("NO leakage guard applied — near-duplicates retained deliberately"
             if args.no_leakage_guard
             else f"no pool sentence is >= {args.dedup_sim} cosine-similar to any test sentence")
    print(f"\nDataset: {args.dataset}. Guarantees: exact duplicates removed; {guard}. "
          f"{shape} Rebuild the FAISS index after this (make index).")


if __name__ == "__main__":
    main()
