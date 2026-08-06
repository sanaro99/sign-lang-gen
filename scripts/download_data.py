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
import re
from pathlib import Path

from aslgloss.config import DATA_PROCESSED
from aslgloss.data.asllrp_clean import clean_examples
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


_BEN_RE = re.compile(r"^\d+-([A-Za-z]+)-")


def _signer(doc_id: str) -> str:
    """Participant identifier behind a DAI collection name.

    ASLLRP collections are named <participant>_<date>_sc<session>_<n>, except the Ben narratives
    (<n>-Ben-<topic>_<n>) and the RIT sub-corpus (RIT-P0<n>...). Anything unrecognized falls back
    to the whole doc_id, which degrades stratification to per-document -- never to a silent
    mis-grouping.
    """
    d = doc_id or ""
    if d.upper().startswith("RIT"):
        return "RIT"
    m = _BEN_RE.match(d)
    if m:
        return m.group(1)
    return re.split(r"[_-]", d)[0] or d


def _choose_test_documents(docs: dict, args) -> list[str]:
    """Pick whole documents for the test set.

    Default (stratified): hold out documents from EVERY signer in proportion to that signer's
    share of the corpus, so the test set is not one participant's idiolect. The previous
    behaviour -- walk documents in reverse load order until test-size is reached -- is an
    unstratified tail slice: whichever signer happened to sort last became the entire test set
    (measured: 220/220 RIT, and 248/248 Rachel on the faithful-cleaned variant). Pass
    --no-stratify to restore it.

    Documents are never split across pool/test either way, so within-document adjacency survives
    for the context conditions.
    """
    if not args.stratify:
        test_docs, n = [], 0
        for doc_id in reversed(list(docs)):
            if n >= args.test_size:
                break
            test_docs.append(doc_id)
            n += len(docs[doc_id])
        return test_docs

    import random

    by_signer: dict[str, list[str]] = {}
    for doc_id in docs:
        s = _signer(doc_id)
        if s in args.exclude_signer:
            continue
        by_signer.setdefault(s, []).append(doc_id)

    rng = random.Random(args.seed)
    test_docs: list[str] = []
    for signer in sorted(by_signer):
        doc_ids = sorted(by_signer[signer])
        rng.shuffle(doc_ids)
        total = sum(len(docs[d]) for d in doc_ids)
        target = args.test_frac * total
        acc = 0
        for i, d in enumerate(doc_ids):
            # Always leave the signer at least one document in the pool: a signer present only
            # in test is the same generalization failure this function exists to prevent.
            if i == len(doc_ids) - 1:
                break
            n = len(docs[d])
            # Stop when adding this document would land further from the target than stopping
            # here does. Accumulating until acc >= target instead overshoots by up to a whole
            # document, which on Cory's ~72-sentence collections is a 12-point error.
            if acc and abs(acc + n - target) >= abs(acc - target):
                break
            test_docs.append(d)
            acc += n
        print(f"  {signer:<10} {len(doc_ids):>3} docs, {total:>4} sents -> "
              f"test {acc:>4} ({100 * acc / total:.0f}%), pool keeps {total - acc}")
    return test_docs


def _split_by_document(load, args, kind: str):
    """Document-level split: hold out whole documents (stories / DAI collections) as test so
    no document straddles pool/test. Which documents is decided by _choose_test_documents.

    `load` is the loader callable (not the loaded list) so the paper's Step-2 cleaning can be
    applied to the raw pairs *before* exact-dedup -- cleaning merges gloss variants, so dedup
    must run after it or the merged duplicates survive.

    Without --faithful-clean this produces the Step-1 pairs only; the faithful reproduction
    still needs the Sign Bank dictionary and the paper's own 80/20 split.
    See docs/faithful_reproduction_plan.md Phase A.
    """
    raw = load()
    if args.faithful_clean:
        raw = clean_examples(raw)
        print("Step-2 faithful cleaning applied (paper Appendix B; see data/asllrp_clean.py)")
    full = _dedup_exact(raw)
    print(f"{kind} real-ASL pairs (exact-deduped): {len(full)}")
    if args.stratify and args.exclude_signer:
        excluded = {s.upper() for s in args.exclude_signer}
        before = len(full)
        full = [e for e in full if _signer(e.doc_id).upper() not in excluded]
        if before != len(full):
            print(f"Excluded signer(s) {sorted(excluded)} from pool AND test: "
                  f"{before - len(full)} pairs dropped, {len(full)} remain")
    docs: dict[str, list] = {}
    for e in full:
        docs.setdefault(e.doc_id, []).append(e)
    doc_ids = list(docs)
    if args.stratify:
        print(f"Stratified document holdout (test_frac={args.test_frac}, seed={args.seed}"
              + (f", excluding {sorted(args.exclude_signer)}" if args.exclude_signer else "") + "):")
    test_docs = _choose_test_documents(docs, args)
    test_doc_set = set(test_docs)
    # Keep corpus order in the test set so within-document adjacency survives for the context
    # conditions; _choose_test_documents returns documents grouped by signer, not in corpus order.
    test = [e for e in full if e.doc_id in test_doc_set]
    pool_candidates = [e for e in full if e.doc_id not in test_doc_set]
    signers = sorted({_signer(d) for d in test_docs})
    print(f"Held-out test documents: {len(test_docs)} -> {len(test)} sentences "
          f"across {len(signers)} signer(s) {signers}; "
          f"pool documents: {len(doc_ids) - len(test_docs)} -> {len(pool_candidates)} sentences")
    if args.stratify and len(signers) < 2:
        raise SystemExit(
            f"Stratified split produced a single-signer test set ({signers}). That is the exact "
            "defect this mode exists to prevent -- check --exclude-signer and the corpus contents."
        )
    return pool_candidates, test


_SPLITTERS = {
    "aslg_pc12": _split_aslg_pc12,
    "ncslgr": lambda args: _split_by_document(load_ncslgr, args, "NCSLGR"),
    "asllrp": lambda args: _split_by_document(load_asllrp, args, "ASLLRP"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="aslg_pc12", choices=sorted(_SPLITTERS))
    ap.add_argument("--pool-size", type=int, default=20000, help="max example pool for RAG retrieval")
    ap.add_argument("--test-size", type=int, default=1000, help="held-out evaluation sentences")
    ap.add_argument("--dedup-sim", type=float, default=0.9,
                    help="drop pool items with cosine >= this to ANY test item (leakage guard)")
    ap.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--faithful-clean", action="store_true",
                    help="apply the paper's Step-2 gloss cleaning (ncslgr/asllrp only): drop "
                         "classifiers + hand markers + repetition '+', expand fingerspelling, "
                         "unify spatial loci. See src/aslgloss/data/asllrp_clean.py (PROVISIONAL).")
    ap.add_argument("--no-stratify", dest="stratify", action="store_false",
                    help="restore the pre-2026-08 behaviour: fill the test set by walking documents "
                         "in reverse load order. That is an unstratified tail slice -- it produced "
                         "a 220/220 RIT test set and a 248/248 Rachel one, i.e. single-signer tests "
                         "nobody chose. Kept only for reproducing older runs.")
    ap.add_argument("--test-frac", type=float, default=0.3,
                    help="stratified mode: share of EACH signer's sentences held out as test")
    ap.add_argument("--seed", type=int, default=7,
                    help="stratified mode: seed for which documents each signer contributes")
    ap.add_argument("--exclude-signer", nargs="*", default=["RIT"],
                    help="signers dropped from BOTH pool and test. Default RIT: it is a separate "
                         "elicitation study (different participants and register), and the paper's "
                         "corpus counts reconcile only with it excluded. Pass empty to keep it.")
    ap.add_argument("--out-dir", default=None,
                    help="where to write example_pool.jsonl/test.jsonl "
                         "(default: data/processed/ for aslg_pc12, data/processed/<dataset>/ otherwise, "
                         "so a second dataset never clobbers the primary split)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (
        DATA_PROCESSED if args.dataset == "aslg_pc12" else DATA_PROCESSED / args.dataset)

    if args.dataset in {"ncslgr", "asllrp"} and args.test_size == 1000:
        args.test_size = 200  # these corpora are small; a 1000-sentence test would swallow them

    pool_candidates, test = _SPLITTERS[args.dataset](args)
    test_norms = {_norm(e.text) for e in test}
    pool_candidates = [e for e in pool_candidates if _norm(e.text) not in test_norms]
    print(f"After exact-dedup: {len(pool_candidates)} pool candidates, {len(test)} test sentences")

    # Leakage guard: embed both sides and drop pool items too similar to ANY test item.
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.embedding_model)
    enc = lambda xs: model.encode(  # noqa: E731
        xs, convert_to_numpy=True, normalize_embeddings=True, batch_size=64, show_progress_bar=True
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
    # out_dir may be relative (a plain --out-dir argument) or outside the repo; neither should
    # crash the script after the split has already been written to disk.
    try:
        rel = out_dir.resolve().relative_to(DATA_PROCESSED.parent.parent)
    except ValueError:
        rel = out_dir
    print(f"Example pool: {len(pool)} pairs -> {rel}/example_pool.jsonl")
    print(f"Held-out test: {len(test)} pairs -> {rel}/test.jsonl")
    print(f"\nDataset: {args.dataset}. Guarantees: exact duplicates removed; no pool sentence is "
          f">= {args.dedup_sim} cosine-similar to any test sentence. "
          f"{'Test = whole held-out documents (no cross-doc leakage).' if args.dataset in {'ncslgr', 'asllrp'} else 'Test is a contiguous block (weak discourse adjacency kept).'} "
          f"Rebuild the FAISS index after this (make index).")


if __name__ == "__main__":
    main()
