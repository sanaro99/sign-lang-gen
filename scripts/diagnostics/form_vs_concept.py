"""Are we getting the CONCEPT right but the ASLLRP citation FORM wrong?

Part of the reproduction-gap analysis: see docs/reproduction_gap_analysis.md.

The missed-token audit (missed_token_audit.py) showed we fail on ordinary signs like
MOTHER+FATHER, (S)BORN, (25)WHY, AGE-THREE. Those are semantically obvious from English
("parents", "born", "why", "three years old") -- but ASLLRP writes them in specific citation
forms with handshape prefixes, compound joins, and variant numbering a model has no way to guess
without a dictionary telling it the exact form.

Test: reduce BOTH hypothesis and reference to a bare LEXICAL CORE (strip every ASLLRP
decoration, take the first element of a compound/alternate), then re-score. The jump from raw
BLEU/recall to core BLEU/recall is the share of our loss that is FORM mismatch on concepts we
already got right -- i.e. the part a hard vocabulary constraint could recover, as opposed to
genuine mistranslation that needs better data or a better model.

NOTE: `lexical_core()` here is a fast heuristic for this diagnostic, not a validated linguistic
parse (similar in spirit to gloss_core()/signbank_core() elsewhere in this codebase, but
independent of them). The DIRECTION and rough magnitude of the finding are what matter; treat
exact percentages as approximate, and see the worked examples printed at the end for a fully
manual, code-independent check.
"""
import json
import re
from pathlib import Path

import sacrebleu

ROOT = Path(__file__).resolve().parents[2]

DECORATION = re.compile(r'^\([^)]*\)')        # (S)BORN, (25)WHY, (1h)TEND
NAMING = re.compile(r'^(?:ns-|fs-|#)+')       # ns-, fs-, # naming/loan prefixes
LOCUS = re.compile(r':[a-z](?:/[a-z])*$')     # :i, :j, :i/j
VARIANT = re.compile(r'_\d+$')                # TOTAL_2


def lexical_core(tok: str) -> str | None:
    """Strip every ASLLRP decoration down to the bare concept word. None if non-lexical."""
    if '"' in tok:                              # prosody/gesture: no lexical core
        return None
    t = tok
    while DECORATION.match(t):
        t = DECORATION.sub("", t)
    t = NAMING.sub("", t)
    t = LOCUS.sub("", t)
    t = VARIANT.sub("", t)
    # compounds/alternates/loans: take the first element (MOTHER+FATHER -> MOTHER)
    t = re.split(r'[+/^]', t)[0]
    t = re.sub(r'[^A-Za-z-]', "", t)
    # multiword lexicalized sign: keep first segment (AGE-THREE -> AGE, UP-TO-NOW -> UP)
    if "-" in t:
        t = t.split("-")[0]
    return t.upper() or None


def to_core(gloss: str) -> str:
    return " ".join(c for c in (lexical_core(t) for t in gloss.split()) if c)


def bleu(hyps, refs):
    return sacrebleu.corpus_bleu(hyps, [refs], tokenize="none").score / 100.0


def unigram_overlap(hyps, refs):
    """Fraction of reference tokens recovered (recall), ignoring order entirely."""
    from collections import Counter
    tot = matched = 0
    for h, r in zip(hyps, refs):
        hc, rc = Counter(h.split()), Counter(r.split())
        tot += sum(rc.values())
        matched += sum((hc & rc).values())
    return matched / tot if tot else 0.0


def main():
    runs = sorted((ROOT / "results").glob("ncslgr_*/predictions.jsonl"))
    print(f"{'run':<32} {'BLEU raw':>9} {'BLEU core':>10} {'recall raw':>11} {'recall core':>12}")
    print("-" * 80)
    for run in runs:
        preds = [json.loads(ln) for ln in run.read_text(encoding="utf-8").splitlines() if ln.strip()]
        hyps = [p["hypothesis"] for p in preds]
        refs = [p["reference"] for p in preds]
        ch = [to_core(h) for h in hyps]
        cr = [to_core(r) for r in refs]
        name = run.parent.name.rsplit("_", 1)[0]
        print(f"{name:<32} {bleu(hyps, refs):>9.4f} {bleu(ch, cr):>10.4f} "
              f"{unigram_overlap(hyps, refs):>10.1%} {unigram_overlap(ch, cr):>11.1%}")

    # show concrete near-misses: right concept, wrong ASLLRP form (manually verifiable, no
    # reliance on lexical_core()'s exact stripping logic being perfect)
    print("\nConcrete near-misses (concept matched only after stripping ASLLRP form) -- "
          "verify these by eye:")
    first_run = sorted(p.parent.name for p in runs)[0]
    preds = [json.loads(ln) for ln in
             (ROOT / "results" / first_run / "predictions.jsonl")
             .read_text(encoding="utf-8").splitlines() if ln.strip()]
    from collections import Counter
    shown = 0
    for p in preds:
        rt, ht = p["reference"].split(), p["hypothesis"].split()
        rc, hc = Counter(rt), Counter(ht)
        raw_missed = set((rc - hc).keys())
        core_h = {lexical_core(t) for t in ht}
        for tok in sorted(raw_missed):
            core = lexical_core(tok)
            if core and core in core_h and core != tok:
                print(f"   reference {tok:<26} <- we emitted the same concept as {core!r}")
                shown += 1
                if shown >= 12:
                    return


if __name__ == "__main__":
    main()
