"""Retrieval ceiling: how much of the answer can example retrieval even SUPPLY?

Companion to `oracle_ceiling.py`. That script asks what a perfect text-only system could
score given notation it cannot generate; this one asks the narrower question behind
Contribution 1: of the gold gloss tokens, how many appear ANYWHERE in the retrieved
examples? A sign that is in no shot is a sign the generator has no way to produce, so
that fraction -- call it COVERAGE -- is the ceiling on what retrieval can hand the model.

Why it matters: coverage, not example quality, is what the k-sweep was actually buying.
Fitting the four measured k-sweep runs (gpt-5.4-mini, prompt f6bc4b6880ce, asllrp_strat)
gives BLEU-4 = 0.132 * coverage + 0.024 with R^2 = 0.99, and that line predicts the
static-8-shot baseline -- a run it was NOT fitted on, at coverage 0.12, far outside the
fitted range -- to within 0.003 BLEU-4. So coverage is a usable proxy for what a retrieval
change is worth, and it can be measured offline for the price of an embedding pass instead
of a paid run.

WHAT COVERAGE DOES NOT SEE, and no conclusion here may ignore:
  - word ORDER. A shot set can contain every right sign in the wrong order.
  - PRECISION. Coverage counts hits, never the wrong signs offered alongside them. That
    matters here for a measured reason: asllrp_dict_placebo (a deranged word->gloss map)
    scored -0.0239 BLEU-4, so plausible-but-wrong vocabulary actively hurts. The report
    below prints precision next to coverage for exactly this reason.
  - whether the model USES what it was shown. Coverage is an upper bound, not an outcome.

The report also scores the per-sentence word->gloss DICTIONARY block (`GlossGenerator.
_glossary_block`) as a supplier in its own right, alone and added to the retrieved shots. That
is the artifact the `dict` conditions actually ship, so a `dict + rag` arm should be gated on
these rows rather than on any pool-derived word-association graph.

No LLM calls, no API key. Needs data/processed/asllrp_strat/ and its anonymized FAISS index.
Runtime ~4 min (dominated by the token-level MaxSim pass).

    python scripts/diagnostics/retrieval_ceiling.py
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from aslgloss.retrieval.anonymize import anonymize_text  # noqa: E402

DATA = ROOT / "data/processed/asllrp_strat"
INDEX = DATA / "example_pool.anon.faiss"
# The word->gloss dictionary that run_experiment.py actually loads for the `dict` conditions
# (cfg.gloss_dictionary -> load_gloss_dictionary -> GlossGenerator._glossary_block,
# src/aslgloss/baseline/gloss.py:99). Sign Bank-authoritative, pool-filled. Measured here so the
# `dict + rag` arm is gated on THIS artifact rather than on a pool co-occurrence graph.
GLOSSARY = ROOT / "data/processed/asllrp/gloss_dictionary_merged.json"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEPTH = 200          # first-stage candidate depth every reranker sees
SEED = 7

# The four k-sweep runs this calibration is fitted on. Same model, same prompt hash, same
# split; retrieval k is the only thing that differs. From results/summary.csv.
KSWEEP_BLEU = {8: 0.1010, 25: 0.1165, 50: 0.1278, 100: 0.1334}
# Held out -- same model and prompt, but static pool[:8] shots and no retrieval at all.
STATIC8_BLEU = 0.0426

STOP = set(
    "the a an of to in and or is are was were be been being it its this that these those "
    "for on at as with by from he she they we you i him her them us his their our your me "
    "my but not no so then than there here what which who whom will would can could shall "
    "should may might do does did have has had s t".split()
)


def content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP}


_WORD = re.compile(r"[A-Za-z]+")   # identical to gloss.py:25 -- keep in step


def glossary_offer(texts: list[str]) -> tuple[list[set], np.ndarray]:
    """Reproduce `GlossGenerator._glossary_block` per test sentence and return (a) the gloss
    tokens it puts in front of the model and (b) the token cost of the rendered block.

    Deliberately fed the RAW sentence, not the anonymized one: the block is built from
    `example.text` in gloss.py, while anonymization touches only the embedding path.
    """
    if not GLOSSARY.exists():
        sys.exit(f"missing {GLOSSARY} -- python scripts/build_gloss_dictionary.py")
    entries = json.loads(GLOSSARY.read_text(encoding="utf-8"))["entries"]
    offers, cost = [], np.zeros(len(texts))
    for i, t in enumerate(texts):
        words = [w for w in dict.fromkeys(x.lower() for x in _WORD.findall(t)) if w in entries]
        offers.append({g for w in words for g in entries[w]})
        # whitespace token count of the rendered block; the line separator is whitespace
        # either way, so joining on " " counts the same as gloss.py's newline join.
        cost[i] = len(" ".join(f"{w} -> {' | '.join(entries[w])}" for w in words).split())
    return offers, cost


def load(name: str) -> list[dict]:
    path = DATA / name
    if not path.exists():
        sys.exit(f"missing {path} -- run `make data` and `python scripts/build_index.py` first")
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    rng = np.random.default_rng(SEED)
    pool, test = load("example_pool.jsonl"), load("test.jsonl")
    N, M = len(pool), len(test)
    print(f"pool={N} test={M}\n")

    pool_txt = [anonymize_text(p["text"]) for p in pool]
    test_txt = [anonymize_text(t["text"]) for t in test]
    pool_eng = [content_words(s) for s in pool_txt]
    test_eng = [content_words(s) for s in test_txt]
    pool_gl = [set(p["gloss"].split()) for p in pool]
    gold = [set(t["gloss"].split()) for t in test]

    # ---------------------------------------------------------------- scorers
    from sentence_transformers import SentenceTransformer
    import faiss

    enc = SentenceTransformer(EMBED_MODEL)
    if not INDEX.exists():
        sys.exit(f"missing {INDEX} -- python scripts/build_index.py --config configs/asllrp_strat_rag.yaml")
    pool_vec = faiss.read_index(str(INDEX)).reconstruct_n(0, N).astype("float32")
    # The index on disk records nothing about the text that built it. Verify rather than trust.
    fresh = enc.encode(pool_txt[:32], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    drift = float(np.abs(fresh - pool_vec[:32]).max())
    if drift > 1e-3:
        sys.exit(f"{INDEX} disagrees with a fresh encode (max abs diff {drift:.2e}). Rebuild it.")
    print(f"index provenance ok (max abs diff {drift:.1e})")

    qv = enc.encode(test_txt, batch_size=64, convert_to_numpy=True,
                    normalize_embeddings=True).astype("float32")
    dense = (qv @ pool_vec.T).astype("float32")

    bm25 = _bm25(pool_txt, test_txt, N, M)
    maxsim = _maxsim(enc, pool_txt, test_txt, N, M)
    print("scorers: dense, bm25, maxsim (late interaction)\n")

    rank = {
        "dense": _rank(dense),
        "bm25": _rank(bm25),
        "maxsim": _rank(maxsim),
        "rrf": _rank(_rrf([dense, bm25, maxsim])),
    }

    # ---------------------------------------------------------------- report
    shot_tok = np.array([len(p["text"].split()) + len(p["gloss"].split()) for p in pool])

    gloss_offer, gloss_cost = glossary_offer([t["text"] for t in test])
    print(f"glossary artifact: {GLOSSARY.relative_to(ROOT)} "
          f"({len(json.loads(GLOSSARY.read_text(encoding='utf-8'))['entries'])} word entries); "
          f"mean {np.mean([len(o) for o in gloss_offer]):.0f} gloss labels and "
          f"{gloss_cost.mean():.0f} prompt tokens per sentence")
    print()

    def offered_sets(picks, extra=None) -> list[set]:
        """Every gloss token the prompt puts in front of the model: the shots' glosses, plus
        the per-sentence dictionary block when the condition includes one."""
        out = []
        for i, p_ in enumerate(picks):
            seen: set = set()
            for j in p_:
                seen |= pool_gl[j]
            if extra is not None:
                seen |= extra[i]
            out.append(seen)
        return out

    def cov(picks, extra=None) -> np.ndarray:
        offered = offered_sets(picks, extra)
        out = np.full(M, np.nan)
        for i in range(M):
            if not gold[i]:
                continue
            out[i] = len(gold[i] & offered[i]) / len(gold[i])
        return out

    ceiling = float(np.nanmean(cov([np.arange(N)] * M)))
    print(f"WHOLE-POOL CEILING: {ceiling:.4f}")
    print(f"  {1 - ceiling:.1%} of gold gloss types appear in NO pool example, so no retriever,")
    print("  however good, can supply them. Breakdown by notation category:")
    _absent_breakdown(pool_gl, gold)

    print(f"\n{'strategy':<32}{'cov':>8}{'prec':>8}{'cands':>8}{'shot tok':>10}"
          f"{'delta vs dense':>16}{'p':>8}")
    for k in (8, 25, 50, 100):
        base = cov([rank["dense"][i][:k] for i in range(M)])
        print(f"-- k={k} " + "-" * 66)
        dense_k = [rank["dense"][i][:k] for i in range(M)]
        sc_dense = _setcover(rank["dense"], k, dense, test_eng, pool_eng, M) if k <= 50 else None
        rows = [("dense (shipped)", dense_k, None)]
        if k <= 50:
            rows += [
                ("bm25", [rank["bm25"][i][:k] for i in range(M)], None),
                ("maxsim (ColBERT-style)", [rank["maxsim"][i][:k] for i in range(M)], None),
                ("rrf dense+bm25+maxsim", [rank["rrf"][i][:k] for i in range(M)], None),
                ("setcover on dense", sc_dense, None),
                ("setcover on rrf", _setcover(rank["rrf"], k, dense, test_eng, pool_eng, M), None),
                # The REAL glossary artifact run_experiment.py loads, not a pool co-occurrence
                # graph. `dict` conditions add it to whatever shots retrieval picked, so measure
                # it as an addition to those rows -- and alone, to see its own contribution.
                ("glossary ONLY (no shots)", [np.empty(0, int)] * M, gloss_offer),
                ("dense + glossary", dense_k, gloss_offer),
                ("setcover on dense + glossary", sc_dense, gloss_offer),
            ]
        rows.append(("ORACLE (unreachable)", _oracle(rank["dense"], k, gold, pool_gl, M), None))
        for name, picks, extra in rows:
            c = cov(picks, extra)
            offered = offered_sets(picks, extra)
            prec = np.mean([len(gold[i] & offered[i]) / len(offered[i]) if offered[i] else 0.0
                            for i in range(M)])
            d, p = _paired(c, base, rng)
            tok = np.mean([shot_tok[p_].sum() for p_ in picks])
            if extra is not None:
                tok += gloss_cost.mean()
            print(f"{name:<32}{np.nanmean(c):>8.4f}{prec:>8.4f}"
                  f"{np.mean([len(o) for o in offered]):>8.0f}{tok:>10.0f}"
                  f"{d:>+16.4f}{p:>8.4f}")

    _calibrate(rank["dense"], cov, M)


def _rank(score: np.ndarray) -> np.ndarray:
    return np.argsort(-score, axis=1, kind="stable")


def _rrf(scores: list[np.ndarray], kc: float = 60.0) -> np.ndarray:
    fused = np.zeros_like(scores[0])
    for sc in scores:
        pos = np.argsort(np.argsort(-sc, axis=1, kind="stable"), axis=1)
        fused += 1.0 / (kc + pos + 1)
    return fused


def _bm25(pool_txt, test_txt, N, M, k1=1.5, b=0.75) -> np.ndarray:
    docs = [content_words(s) for s in pool_txt]
    toks = [[w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP] for s in pool_txt]
    df = Counter()
    for d in docs:
        df.update(d)
    dl = np.array([len(t) for t in toks], dtype=np.float32)
    avgdl = float(dl.mean())
    idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
    vocab = {w: i for i, w in enumerate(idf)}
    norm = k1 * (1 - b + b * dl / avgdl)
    W = np.zeros((len(vocab), N), dtype=np.float32)
    for j, t in enumerate(toks):
        for w, f in Counter(t).items():
            W[vocab[w], j] = idf[w] * f * (k1 + 1) / (f + norm[j])
    Q = np.zeros((M, len(vocab)), dtype=np.float32)
    for i, s in enumerate(test_txt):
        for w in re.findall(r"[a-z0-9]+", s.lower()):
            if w in vocab:
                Q[i, vocab[w]] += 1.0
    return (Q @ W).astype("float32")


def _maxsim(enc, pool_txt, test_txt, N, M) -> np.ndarray:
    """ColBERT-style late interaction on UNTRAINED MiniLM token embeddings: score = mean
    over query tokens of the max cosine to any document token. Untrained on purpose -- it
    tests whether the late-interaction mechanism helps before anyone pays to train one."""
    import torch

    def embed(texts):
        mod, tok = enc[0].auto_model, enc.tokenizer
        out = []
        with torch.no_grad():
            for s in range(0, len(texts), 64):
                batch = tok(texts[s:s + 64], padding=True, truncation=True,
                            max_length=256, return_tensors="pt")
                h = torch.nn.functional.normalize(mod(**batch).last_hidden_state, dim=-1)
                keep = batch["attention_mask"].bool()
                for sid in tok.all_special_ids:
                    keep &= (batch["input_ids"] != sid)
                out += [h[r][keep[r]].cpu().numpy().astype("float32") for r in range(h.shape[0])]
        return out

    ptok, qtok = embed(pool_txt), embed(test_txt)
    offs = np.concatenate([[0], np.cumsum([len(v) for v in ptok])])
    flat = np.vstack(ptok)
    out = np.zeros((M, N), dtype="float32")
    for i, q in enumerate(qtok):
        if len(q):
            out[i] = np.maximum.reduceat(q @ flat.T, offs[:-1], axis=1).mean(axis=0)
    return out


def _setcover(rank, k, sim, test_eng, pool_eng, M, depth=DEPTH):
    """Greedy: repeatedly take the candidate covering the most as-yet-uncovered CONTENT
    WORDS OF THE QUERY. Uses no gold information, so it is implementable at inference."""
    out = []
    for i in range(M):
        cand = rank[i][:depth]
        q = sorted(test_eng[i])
        if not q:
            out.append(cand[:k])
            continue
        qi = {w: c for c, w in enumerate(q)}
        C = np.zeros((len(cand), len(q)), bool)
        for r, j in enumerate(cand):
            for w in pool_eng[j] & test_eng[i]:
                C[r, qi[w]] = True
        covered = np.zeros(len(q), bool)
        picked, alive, rel = [], np.ones(len(cand), bool), sim[i][cand]
        while len(picked) < k:
            gain = (C & ~covered).sum(axis=1).astype("float64")
            gain[~alive] = -1
            if gain.max() <= 0:                       # query exhausted -> keep rank order
                picked += [c for c, a in zip(cand, alive) if a][:k - len(picked)]
                break
            j = int(np.lexsort((rel, gain))[-1])      # tie-break on relevance
            picked.append(cand[j])
            alive[j] = False
            covered |= C[j]
        out.append(np.array(picked[:k]))
    return out


def _oracle(rank, k, gold, pool_gl, M, depth=DEPTH):
    """Greedy pick using the gold gloss. NOT implementable -- the headroom for any reranker."""
    out = []
    for i in range(M):
        cand = rank[i][:depth]
        g = sorted(gold[i])
        if not g:
            out.append(cand[:k])
            continue
        gi = {w: c for c, w in enumerate(g)}
        C = np.zeros((len(cand), len(g)), bool)
        for r, j in enumerate(cand):
            for w in pool_gl[j] & gold[i]:
                C[r, gi[w]] = True
        covered = np.zeros(len(g), bool)
        picked, alive = [], np.ones(len(cand), bool)
        while len(picked) < k:
            gain = (C & ~covered).sum(axis=1)
            gain[~alive] = -1
            if gain.max() <= 0:
                picked += [c for c, a in zip(cand, alive) if a][:k - len(picked)]
                break
            j = int(np.argmax(gain))
            picked.append(cand[j])
            alive[j] = False
            covered |= C[j]
        out.append(np.array(picked[:k]))
    return out


def _paired(a, b, rng, nboot=10000):
    """Paired over items: mean delta plus a two-sided sign-flip permutation p-value."""
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    if not np.any(d):
        return 0.0, 1.0
    flips = rng.choice([-1.0, 1.0], size=(nboot, len(d)))
    return float(d.mean()), float((np.abs((d * flips).mean(axis=1)) >= abs(d.mean())).mean())


def _absent_breakdown(pool_gl, gold) -> None:
    poolv: set = set().union(*pool_gl)
    tot, miss = Counter(), Counter()

    def cat(g: str) -> str:
        if g.startswith("fs-"):
            return "fingerspelling fs-"
        if g.startswith("ns-"):
            return "name sign ns-"
        if '"' in g or g.startswith("of "):
            return "classifier/depicting"
        if g.startswith("IX-"):
            return "index IX-"
        return "lexical"

    for gs in gold:
        for g in gs:
            tot[cat(g)] += 1
            if g not in poolv:
                miss[cat(g)] += 1
    print(f"    {'category':<24}{'gold types':>11}{'absent':>9}{'% absent':>10}")
    for c, n in tot.most_common():
        print(f"    {c:<24}{n:>11}{miss[c]:>9}{100 * miss[c] / n:>9.1f}%")


def _calibrate(rank_dense, cov, M) -> None:
    print("\n== calibration: does coverage predict BLEU-4? ==")
    x = np.array([float(np.nanmean(cov([rank_dense[i][:k] for i in range(M)])))
                  for k in KSWEEP_BLEU])
    y = np.array(list(KSWEEP_BLEU.values()))
    slope, icpt = np.polyfit(x, y, 1)
    r2 = 1 - ((y - (slope * x + icpt)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"  fitted on the 4 k-sweep runs: BLEU-4 = {slope:.4f} * cov + {icpt:.4f}  R^2={r2:.4f}")
    for k, cv, bl in zip(KSWEEP_BLEU, x, y):
        print(f"    k={k:<4} cov={cv:.4f}  measured={bl:.4f}  fitted={slope * cv + icpt:.4f}")
    s8 = float(np.nanmean(cov([np.arange(8)] * M)))
    print("  HELD OUT static pool[:8], no retrieval (asllrp_strat_gpt54mini_baseline):")
    print(f"    cov={s8:.4f}  predicted={slope * s8 + icpt:.4f}  measured={STATIC8_BLEU:.4f}"
          f"  error={slope * s8 + icpt - STATIC8_BLEU:+.4f}")
    print("  Treat the slope as ORDERING, not forecast: 5 points, one model, one split, and")
    print("  coverage is blind to word order and to the wrong signs offered alongside.")


if __name__ == "__main__":
    main()
