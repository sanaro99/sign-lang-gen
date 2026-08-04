"""Of the reference tokens we FAIL to produce, how many are un-producible notation vs ordinary
lexical signs we simply got wrong?

Part of the reproduction-gap analysis: see docs/reproduction_gap_analysis.md.

This is the decisive question for the project's strategy:
  * missed mostly NOTATION  -> a structural ceiling; more prompting/model quality won't help
  * missed mostly LEXICAL   -> ordinary translation quality; there is real headroom
"""
import json
from collections import Counter
from pathlib import Path

from aslgloss.notation import (
    has_locus,
    is_classifier,
    is_discourse,
    is_name_or_loan,
    is_pointing,
    is_prosody,
    starts_with_hand_marker,
)

ROOT = Path(__file__).resolve().parents[2]

# Categories come from aslgloss.notation, the single canonical definition. Note this audit uses
# `is_name_or_loan` (ns-, #) and NOT fingerspelling: a fingerspelled word IS derivable from
# English text — you can spell a name you were given — whereas a name sign is a lexical item you
# would have to already know. That is exactly why the shared module keeps the two apart instead
# of folding fs- into the naming pattern.


def categorize(tok: str) -> str:
    """Bucket a reference token by whether English text could plausibly yield it."""
    if is_prosody(tok):
        return "prosody/gesture (NOT derivable)"
    if is_classifier(tok):
        return "classifier (NOT derivable)"
    if is_pointing(tok):
        return "pointing IX/POSS/SELF (NOT derivable)"
    if is_discourse(tok):
        return "discourse machinery (NOT derivable)"
    if has_locus(tok) or starts_with_hand_marker(tok):
        return "locus/handedness marked (NOT derivable)"
    if is_name_or_loan(tok):
        return "name/loan sign (derivable-ish)"
    return "ORDINARY LEXICAL SIGN (derivable)"


def main():
    runs = sorted((ROOT / "results").glob("ncslgr_*/predictions.jsonl"))
    for run in runs:
        preds = [json.loads(ln) for ln in run.read_text().splitlines() if ln.strip()]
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
