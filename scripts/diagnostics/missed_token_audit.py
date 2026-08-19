"""Of the reference tokens we FAIL to produce, how many are un-producible notation vs ordinary
lexical signs we simply got wrong?

Part of the reproduction-gap analysis: see docs/reproduction_gap_analysis.md.

This is the decisive question for the project's strategy:
  * missed mostly NOTATION  -> a structural ceiling; more prompting/model quality won't help
  * missed mostly LEXICAL   -> ordinary translation quality; there is real headroom
"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

LOCUS = re.compile(r':[a-z](?:/[a-z])*$')
HANDED = re.compile(r'^\((?:1h|2h|alt\.?)\)')
QUOTED = re.compile(r'"')
CLASSIFIER = re.compile(r'^(?:\([^)]*\))?(?:D|L|S|B|I|BP|P)CL[:\b]')
POINTING = re.compile(r'^(?:IX|POSS|SELF)\b')
NAMING = re.compile(r'^(?:ns-|#)')
STRUCTURAL = re.compile(r'^(?:part:|BUOY|QUOTE/TOPIC)')


def categorize(tok: str) -> str:
    """Bucket a reference token by whether English text could plausibly yield it."""
    if QUOTED.search(tok):
        return "prosody/gesture (NOT derivable)"
    if CLASSIFIER.match(tok):
        return "classifier (NOT derivable)"
    if POINTING.match(tok):
        return "pointing IX/POSS/SELF (NOT derivable)"
    if STRUCTURAL.match(tok):
        return "discourse machinery (NOT derivable)"
    if LOCUS.search(tok) or HANDED.match(tok):
        return "locus/handedness marked (NOT derivable)"
    if NAMING.match(tok):
        return "name/loan sign (derivable-ish)"
    return "ORDINARY LEXICAL SIGN (derivable)"


def main():
    runs = sorted((ROOT / "results").glob("ncslgr_*/predictions.jsonl"))
    for run in runs:
        preds = [json.loads(ln) for ln in run.read_text(encoding="utf-8").splitlines() if ln.strip()]
        missed = Counter()
        missed_examples = {}
        total_ref = 0
        matched_total = 0

        for p in preds:
            ref = Counter(p["reference"].split())
            hyp = Counter(p["hypothesis"].split())
            total_ref += sum(ref.values())
            matched_total += sum((ref & hyp).values())
            for tok, n in (ref - hyp).items():
                cat = categorize(tok)
                missed[cat] += n
                missed_examples.setdefault(cat, []).append(tok)

        name = run.parent.name.rsplit("_", 1)[0]
        total_missed = sum(missed.values())
        print(f"\n{'='*78}\n{name}   (ref tokens={total_ref}, matched={matched_total} "
              f"= {matched_total/total_ref:.1%}, missed={total_missed})")
        print(f"{'category of MISSED reference token':<42} {'count':>6} {'share':>7}")
        print("-" * 60)
        for cat, n in missed.most_common():
            print(f"{cat:<42} {n:>6} {n/total_missed:>6.1%}")
        derivable = sum(n for c, n in missed.items() if "NOT derivable" not in c)
        print("-" * 60)
        print(f"{'DERIVABLE (we should have gotten these)':<42} {derivable:>6} "
              f"{derivable/total_missed:>6.1%}")
        if name.endswith("baseline"):
            for cat in ("ORDINARY LEXICAL SIGN (derivable)",):
                ex = missed_examples.get(cat, [])[:18]
                print(f"\n  sample missed ordinary signs: {' '.join(ex)}")


if __name__ == "__main__":
    main()
