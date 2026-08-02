"""Does FORCING the exact citation form recover the 'right concept, wrong spelling' loss?

Part of the reproduction-gap analysis: see docs/reproduction_gap_analysis.md §2.4, which measured
that 62-66% of the reference tokens our runs miss are ordinary lexical signs whose CONCEPT we
already produce and whose ASLLRP citation FORM we get wrong -- we emit WHY / BORN / WANT, the
reference wants (25)WHY / (S)BORN / WANT+.

`constrain_vocab` only FLAGS such tokens after generation; `gloss_dictionary` only SOFT-HINTS
candidates in the prompt. Neither forces the form. This script tests the forcing version.

IMPORTANT -- this is NOT an oracle. Every transform here reads only the model's own output and
the TRAINING pool; none of them look at the reference. So unlike the oracles in
oracle_ceiling.py / gap_decomposition.py, a gain measured here is a gain a deployed system could
actually realise. That is the whole point of running it before spending API budget.

Three mappings, each strictly stronger than the last:
  core   -- map an emitted token to the pool's most frequent citation form sharing its lexical
            core (WHY -> (25)WHY). Targets the measured failure directly.
  fuzzy  -- for tokens with no core match, take the closest pool token by character similarity
            above a cutoff; otherwise leave the token untouched.
  both   -- core first, fuzzy as fallback.
"""
import difflib
import json
import re
from collections import Counter
from pathlib import Path

import sacrebleu

ROOT = Path(__file__).resolve().parents[2]

# Same decoration-stripping rules as form_vs_concept.py. Kept local for now: five copies of
# these regexes exist across the repo and consolidating them into one notation module is a
# separate, tracked cleanup -- doing it here would mix a refactor into a measurement.
DECORATION = re.compile(r'^\([^)]*\)')
NAMING = re.compile(r'^(?:ns-|fs-|#)+')
LOCUS = re.compile(r':[a-z](?:/[a-z])*$')
VARIANT = re.compile(r'_\d+$')


def lexical_core(tok: str) -> str | None:
    """Bare concept word for a gloss token, or None if it carries no lexical core."""
    if '"' in tok:
        return None
    t = tok
    while DECORATION.match(t):
        t = DECORATION.sub("", t)
    t = NAMING.sub("", t)
    t = LOCUS.sub("", t)
    t = VARIANT.sub("", t)
    t = re.split(r'[+/^]', t)[0]
    t = re.sub(r'[^A-Za-z-]', "", t)
    if "-" in t:
        t = t.split("-")[0]
    return t.upper() or None


def build_vocab(pool_path: Path):
    """Citation forms and their lexical cores, taken from the TRAINING pool only.

    Ranking by pool frequency is what picks WHICH form wins when a core has several
    (`(25)WHY` vs `WHY`): the one the corpus actually uses most. No reference is consulted.
    """
    rows = [json.loads(ln) for ln in pool_path.read_text().splitlines() if ln.strip()]
    freq = Counter(t for r in rows for t in r["gloss"].split())
    by_core: dict[str, str] = {}
    for tok, _ in freq.most_common():          # most frequent first => first write wins
        core = lexical_core(tok)
        if core and core not in by_core:
            by_core[core] = tok
    return set(freq), by_core, sorted(freq)


def constrain(gloss: str, vocab: set, by_core: dict, vocab_list: list,
              use_core=True, use_fuzzy=False, cutoff=0.82) -> str:
    out = []
    for tok in gloss.split():
        if tok in vocab:                        # already a valid citation form
            out.append(tok)
            continue
        mapped = None
        if use_core:
            mapped = by_core.get(lexical_core(tok) or "")
        if mapped is None and use_fuzzy:
            m = difflib.get_close_matches(tok, vocab_list, n=1, cutoff=cutoff)
            mapped = m[0] if m else None
        out.append(mapped or tok)               # untouched when nothing matches
    return " ".join(out)


def bleu(hyps, refs):
    return sacrebleu.corpus_bleu(hyps, [refs], tokenize="none").score / 100.0


def recall(hyps, refs):
    tot = matched = 0
    for h, r in zip(hyps, refs):
        hc, rc = Counter(h.split()), Counter(r.split())
        tot += sum(rc.values())
        matched += sum((hc & rc).values())
    return matched / tot if tot else 0.0


def main():
    vocab, by_core, vocab_list = build_vocab(ROOT / "data/processed/ncslgr/example_pool.jsonl")
    print(f"citation forms in pool: {len(vocab)}  |  distinct lexical cores: {len(by_core)}\n")
    print(f"{'run':<30} {'BLEU raw':>9} {'+core':>8} {'+fuzzy':>8} {'+both':>8} "
          f"{'recall raw':>11} {'recall both':>12}")
    print("-" * 92)
    for run in sorted((ROOT / "results").glob("ncslgr_*/predictions.jsonl")):
        preds = [json.loads(ln) for ln in run.read_text().splitlines() if ln.strip()]
        hyps = [p["hypothesis"] for p in preds]
        refs = [p["reference"] for p in preds]
        variants = {
            "core": dict(use_core=True, use_fuzzy=False),
            "fuzzy": dict(use_core=False, use_fuzzy=True),
            "both": dict(use_core=True, use_fuzzy=True),
        }
        scored = {k: [constrain(h, vocab, by_core, vocab_list, **kw) for h in hyps]
                  for k, kw in variants.items()}
        name = run.parent.name.rsplit("_", 1)[0]
        print(f"{name:<30} {bleu(hyps, refs):>9.4f} {bleu(scored['core'], refs):>8.4f} "
              f"{bleu(scored['fuzzy'], refs):>8.4f} {bleu(scored['both'], refs):>8.4f} "
              f"{recall(hyps, refs):>10.1%} {recall(scored['both'], refs):>11.1%}")

    print("\nNo transform above reads the reference -- these are deployable gains, not oracles.")
    print("A gain here justifies building the constraint into the pipeline before the paid run;")
    print("no gain means the soft-hint approach was not the bottleneck and the budget should go")
    print("elsewhere. Either answer is worth having for free.")


if __name__ == "__main__":
    main()
