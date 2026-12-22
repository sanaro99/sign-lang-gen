"""How many of the most common English words Bruce can sign with the library on this computer.

    python tools/word_coverage.py [--library motion-assets/library] [--words 1000] [--list]

The words come from the `wordfreq` package (install it to run this; the service does not need it). Words ASL has no
sign for are counted apart, not as missing: articles, "to be", contractions, titles, abbreviations and names, which
signers leave out, show another way or spell.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signsources.base import ASSETS
from voice.motion import MotionLibrary

NO_SIGN = {
    "grammar English has and ASL shows another way": "the of is was be are an am were being would by at non re",
    "contractions": "i've i'll i'd you'll you've we've he'd she'd they've they'll we'll let's",
    "titles, abbreviations (U.S. is spelled, as signers do) and foreign words": "mr mrs dr st uk de la al el sir oh ii u.s",
    "names": "john york david james michael george paul mark william robert richard thomas peter",
}


def coverage(lib: MotionLibrary, words: list[str]):
    """(signed, no sign in ASL, missing): lists of words, the first with where the motion comes from."""
    none = {w: why for why, ws in NO_SIGN.items() for w in ws.split()}
    signed, without, missing = [], [], []
    for w in words:
        s = lib.resolve(w.upper())
        if s.kind in ("clip", "procedural"):
            meta = lib.index["clips"][s.keys[0]] if s.keys else {}
            signed.append((w, s.gloss, meta.get("source", "studio-galt") if s.keys else "hand-made"))
        else:
            (without if w in none else missing).append(w)
    return signed, without, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", type=Path, default=ASSETS / "library")
    ap.add_argument("--words", type=int, default=1000)
    ap.add_argument("--list", action="store_true", help="also list the words without a sign")
    args = ap.parse_args()
    from wordfreq import top_n_list
    top = [w for w in top_n_list("en", args.words * 2) if w.isascii() and any(c.isalpha() for c in w)][:args.words]
    signed, without, missing = coverage(MotionLibrary(args.library), top)
    print(f"{len(top)} most common English words: {len(signed)} signed, {len(without)} with no sign in ASL, {len(missing)} missing")
    print(f"of the {len(top) - len(without)} that ASL has a sign for: {len(signed) / (len(top) - len(without)):.1%}")
    print("from:", ", ".join(f"{k} {n}" for k, n in Counter(x[2] for x in signed).most_common()))
    if args.list:
        print("missing:", " ".join(missing), "\nno sign in ASL:", " ".join(without))


if __name__ == "__main__":
    main()
