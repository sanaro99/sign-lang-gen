"""Check the written sign descriptions (signsources/descriptions.yaml).

    python tools/check_sign_descriptions.py [--library motion-assets/library] [--asl-lex signdata.csv]

Always: every word is understood. With the library: the clips each description needs are there. With ASL-LEX 2.0
(`Data Files/signdata.csv` from osf.io/zpha4, CC BY-NC 4.0, not in this repository): the described handshapes, number
of hands and hand contact agree with its entry for the sign. ASL-LEX has no palm direction, so that is not checked.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signsources.base import ASSETS
from signsources.described import DESCRIPTIONS, Description, read_file

# our handshape name -> ASL-LEX 2.0's codes for it
CODES = {"1": {"1"}, "5": {"5"}, "flat": {"open_b", "closed_b", "b"}, "flat thumb out": {"open_b", "b"},
         "k": {"p", "k"}, "open 8": {"open_8"}, "8": {"8"}, "bent": {"flat_b", "bent_b"}, "claw": {"curved_5", "claw_5"},
         "thumb up": {"a", "open_a"}, "x": {"bent_1", "x"}, "o": {"o", "flat_o", "baby_o"}, "u": {"h", "u"}}


def against_asl_lex(d: Description, row: dict) -> list[str]:
    """Where a description and its ASL-LEX row disagree."""
    out = []
    for side, column in (("r", "Handshape.2.0"), ("l", "NonDominantHandshape.2.0")):
        code, hand = row[column].lower(), d.hands.get(side)
        if code in ("na", "") or hand is None:
            if (code in ("na", "")) != (hand is None):
                out.append("one of them uses one hand, the other two")
        elif hand.shape and not any(code in CODES.get(s, {s}) for s in hand.shape):
            out.append(f"{'strong' if side == 'r' else 'weak'} hand is {hand.shape[0]!r}, ASL-LEX has {code!r}")
    if row["MajorLocation.2.0"] == "Hand" and row["Contact.2.0"] == "1" and not any(h.touches for h in d.hands.values()):
        out.append("in ASL-LEX the hands touch")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", type=Path, default=DESCRIPTIONS)
    ap.add_argument("--library", type=Path, default=ASSETS / "library")
    ap.add_argument("--asl-lex", type=Path)
    args = ap.parse_args()
    shapes, signs = read_file(args.file)
    problems = []
    if (args.library / "index.json").is_file():
        have = {c["id"] for c in json.loads((args.library / "index.json").read_text(encoding="utf-8"))["clips"].values()}
        need = {f"handshape {n}": s["clip"] for n, s in shapes.items()} | {g: d.recording for g, d in signs.items() if d.recording}
        problems += [f"{who}: no clip {c!r} in the library" for who, c in need.items() if c not in have]
    problems += [f"{g}: made from words alone, but names no source" for g, d in signs.items() if not d.recording and not d.sources]
    if args.asl_lex:
        with open(args.asl_lex, encoding="latin-1", newline="") as f:
            rows = {r["EntryID"].lower(): r for r in csv.DictReader(f)}
        for g, d in signs.items():
            if d.asl_lex == "none":
                continue
            if not d.asl_lex or d.asl_lex not in rows:
                problems.append(f"{g}: no ASL-LEX entry named")
                continue
            problems += [f"{g}: {p}" for p in against_asl_lex(d, rows[d.asl_lex])]
    print("\n".join(problems) or f"{len(signs)} descriptions, {len(shapes)} handshapes: all fine")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
