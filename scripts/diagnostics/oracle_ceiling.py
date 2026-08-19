"""Oracle ceiling: the maximum BLEU-4 a PERFECT text-only system could score on ASLLRP refs.

Part of the reproduction-gap analysis: see docs/reproduction_gap_analysis.md for the full
writeup, methodology, and epistemic status of every number this script produces.

Method: construct a hypothesis that IS the reference, minus one category of tokens at a time
(the categories no text-only model can produce from English input alone: spatial loci,
handedness, prosody/gesture, classifiers, pointing signs, discourse/naming machinery). Score
that against the untouched reference. The result is a hard UPPER BOUND -- a real system, however
good, can only do worse than a system that is correct everywhere except the dropped category.

Run under both sacrebleu tokenizations (`none` = our exact-token convention, `13a` = sacrebleu
default) to separate "the system is bad" from "the tokenizer disagrees with the paper's".
"""
import json
import re
import sys
from pathlib import Path

import sacrebleu

ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT / "data/processed/asllrp/test.jsonl"

# --- token categories a text-only model cannot recover from English input ---------------
LOCUS = re.compile(r':[a-z](?:/[a-z])*$')          # IX-3p:i, SELF-3p:j, IX-loc:i/j
HANDED = re.compile(r'^\((?:1h|2h|alt\.?)\)')      # (1h)WANT, (2h)ALL
QUOTED = re.compile(r'"')                          # 5"pause", 5"looking for words"
CLASSIFIER = re.compile(r'^(?:\([^)]*\))?(?:D|L|S|B|I|BP|P)CL[:\b]')
STRUCTURAL = re.compile(r'^(?:part:|BUOY|QUOTE/TOPIC|ns-|#)')  # discourse/naming machinery
POINTING = re.compile(r'^(?:IX|POSS|SELF)\b')      # pointing signs: exist only in signing space


def strip(gloss: str, drop_locus=False, drop_handed=False, drop_quoted=False,
          drop_classifier=False, drop_pointing=False, drop_structural=False) -> str:
    out = []
    for tok in gloss.split():
        if drop_quoted and QUOTED.search(tok):
            continue
        if drop_classifier and CLASSIFIER.match(tok):
            continue
        if drop_pointing and POINTING.match(tok):
            continue
        if drop_structural and STRUCTURAL.match(tok):
            continue
        t = tok
        if drop_handed:
            t = HANDED.sub("", t)
        if drop_locus:
            t = LOCUS.sub("", t)
        if t:
            out.append(t)
    return " ".join(out)


def bleu(hyps, refs, tok):
    return sacrebleu.corpus_bleu(hyps, [refs], tokenize=tok).score / 100.0


def main():
    rows = [json.loads(ln) for ln in TEST.read_text(encoding="utf-8").splitlines() if ln.strip()]
    refs = [r["gloss"] for r in rows]
    total_tokens = sum(len(r.split()) for r in refs)

    levels = [
        ("L0  perfect copy (sanity check)", {}),
        ("L1  - spatial loci (:i/:j)", dict(drop_locus=True)),
        ("L2  + handedness ((1h)/(2h))", dict(drop_locus=True, drop_handed=True)),
        ("L3  + prosody/gesture (5\"...\")", dict(drop_locus=True, drop_handed=True, drop_quoted=True)),
        ("L4  + classifiers (DCL:/BCL:)", dict(drop_locus=True, drop_handed=True, drop_quoted=True,
                                                drop_classifier=True)),
        ("L5  + pointing (IX/POSS/SELF)", dict(drop_locus=True, drop_handed=True, drop_quoted=True,
                                                drop_classifier=True, drop_pointing=True)),
        ("L6  + naming/discourse machinery", dict(drop_locus=True, drop_handed=True, drop_quoted=True,
                                                   drop_classifier=True, drop_pointing=True,
                                                   drop_structural=True)),
    ]

    print(f"ASLLRP test set: {len(rows)} sentences, {total_tokens} reference tokens\n")
    print(f"{'ORACLE LEVEL':<36} {'tok kept':>9} {'BLEU(none)':>11} {'BLEU(13a)':>10}")
    print("-" * 70)
    for label, kw in levels:
        hyps = [strip(r, **kw) for r in refs]
        kept = sum(len(h.split()) for h in hyps)
        b_none = bleu(hyps, refs, "none")
        b_13a = bleu(hyps, refs, "13a")
        print(f"{label:<36} {kept/total_tokens:>8.1%} {b_none:>11.4f} {b_13a:>10.4f}")

    print("\nRead: each row = a system that is PERFECT except it cannot produce that category.")
    print("Paper's target BLEU-4 = 0.276. See docs/reproduction_gap_analysis.md for interpretation.")


if __name__ == "__main__":
    sys.exit(main())
