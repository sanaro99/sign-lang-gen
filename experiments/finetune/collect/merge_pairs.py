"""Merge the files writers saved from form.html into training pairs.

    python experiments/finetune/collect/merge_pairs.py --in gloss-A1.jsonl gloss-B2.jsonl --out data/processed/gensl_pairs

Writes example_pool.jsonl (one row per writer per sentence, the format make_data.py reads) and summary.json:
how many were skipped, and how far writers chose the same signs for sentences more than one of them did.
Every writer's version is kept, because a sentence has more than one right gloss. Low agreement is a reason to
look at the sentences, not proof that a writer is wrong.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from aslgloss.data.loaders import Example, save_example_pool
from aslgloss.evaluation.sign_selection import sentence_sign_prf


def tidy(gloss: str) -> str:
    """The form upper-cases everything; the corpora write these marks in lower case (fs-ANNA, IX-1p, IX-1p-pl, IX-loc)."""
    gloss = re.sub(r"(?<!\S)FS-(?=\S)", "fs-", gloss)
    return re.sub(r"(?<!\S)(IX|POSS|SELF)-(1P|2P|3P|LOC)(-PL)?(?!\S)",
                  lambda m: f"{m[1]}-{m[2].lower()}{(m[3] or '').lower()}", gloss)


def merge(files: list[Path]) -> tuple[list[Example], dict]:
    rows = [json.loads(line) for f in files for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen, by_sentence, examples, skipped = set(), defaultdict(list), [], 0
    for r in rows:
        if (r["writer"], r["id"]) in seen:
            raise SystemExit(f"Writer {r['writer']} answered sentence {r['id']} twice: pass only their latest file")
        seen.add((r["writer"], r["id"]))
        if r["skipped"]:
            skipped += 1
            continue
        r["gloss"] = tidy(r["gloss"])
        by_sentence[r["id"]].append(r)
        examples.append(Example(text=r["text"], gloss=r["gloss"], source="gensl", doc_id=r["doc_id"]))
    for i, answers in by_sentence.items():
        if len({a["text"] for a in answers}) > 1:
            raise SystemExit(f"Sentence {i} has different English in different files: were two sentence lists used?")
    shared = {i: [sentence_sign_prf(a["gloss"], b["gloss"])[2] for a, b in combinations(v, 2)]
              for i, v in by_sentence.items() if len(v) > 1}
    scores = [s for v in shared.values() for s in v]
    return examples, {"pairs": len(examples), "sentences": len(by_sentence), "skipped": skipped,
                      "writers": len({r["writer"] for r in rows}), "sharedSentences": len(shared),
                      "signAgreementF1": round(sum(scores) / len(scores), 3) if scores else None,
                      "lowestAgreementIds": sorted(shared, key=lambda i: min(shared[i]))[:20]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="files", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; give a new folder")
    examples, summary = merge(args.files)
    save_example_pool(examples, args.out / "example_pool.jsonl")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
