"""Run an LLM as an INDEPENDENT third annotator for the NMM gold set.

This produces an annotation SHEET, in the same format a human fills, so it flows through the
existing agreement/adjudication machinery unchanged. It does NOT produce gold. Gold comes from
`nmm_annotation.py merge`, from human sheets, adjudicated by people.

Why the distinction is load-bearing: if the model that labels the evaluation set is the model
being evaluated, the evaluation measures nothing -- the system is graded against its own output
and scores near-perfectly by construction. That collapse is easy to reach by accident here,
because `prompts/baseline_nmm.md` (the classifier under test) was recently fitted to
`docs/nmm_annotation_rubric.md` verbatim, which is also what `prompts/nmm_annotator.md` derives
from. So this script REFUSES to run a model that matches the condition under test (--under-test),
and refuses to write anywhere near nmm_gold.jsonl.

What the LLM sheet is actually for:
  1. A third opinion routed into adjudication, so human disagreements have a tiebreaker to discuss
     (not to auto-resolve -- Cohen's kappa is still computed on the two human sheets alone, per
     docs/nmm_annotation_rubric.md step 3).
  2. A measurement in its own right: LLM-vs-human agreement per label answers "can an LLM stand in
     for human annotation on this task", which is a finding, not a shortcut.
  3. An interim, EXPLICITLY-LABELLED-PROVISIONAL label set so NMM work is not fully blocked while
     human annotation is scheduled. Any number computed against it must be reported as
     LLM-labelled, never as gold.

Annotators must not see these labels before filling their own sheets -- anchoring destroys the
independence kappa is supposed to measure. Write the LLM sheet to a separate filename and hand it
out only at the adjudication step.

Usage:
    python scripts/nmm_llm_annotate.py --sheet data/annotations/nmm_sheet_a1.csv \
        --model gemma3:12b --under-test gemma4:latest \
        --out data/annotations/nmm_sheet_llm_gemma3-12b.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

from openai import BadRequestError

from aslgloss.config import NMM_LABELS, PROMPTS
from aslgloss.llm import LLMClient

SHEET_FIELDS = ["id", "source", *NMM_LABELS]


def _refuse_if_same_model(model: str, under_test: str | None) -> None:
    """A model may not annotate the set it will be graded on. See the module docstring."""
    if not under_test:
        return
    norm = lambda m: m.split(":")[0].strip().lower()  # noqa: E731 -- gemma4 vs gemma4:latest
    if norm(model) == norm(under_test):
        raise SystemExit(
            f"Refusing to annotate with {model!r}: it is the model under test ({under_test!r}). "
            f"Labels it produces would grade that model against its own output -- the resulting "
            f"precision/recall would be an artefact, not a measurement. Pick a different "
            f"annotator model (`ollama list` for local options)."
        )


def _write(out: Path, rows: list[dict]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
        w.writeheader()
        w.writerows(rows)


def _parse(raw: str) -> dict | None:
    """Extract the JSON object; None if the model returned something unusable."""
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not all(label in obj for label in NMM_LABELS):
        return None
    return obj


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", required=True, help="blank/filled sheet to take sentences from")
    ap.add_argument("--out", required=True, help="where to write the LLM's sheet (NOT gold)")
    ap.add_argument("--model", required=True, help="annotator model — must differ from --under-test")
    ap.add_argument("--under-test", default=None,
                    help="the model being evaluated; annotating with it is refused")
    ap.add_argument("--provider", default="open")
    ap.add_argument("--prompt", default="nmm_annotator.md")
    ap.add_argument("--max-rpm", type=float, default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N sentences (smoke test)")
    args = ap.parse_args()

    _refuse_if_same_model(args.model, args.under_test)
    out = Path(args.out)
    if "gold" in out.name.lower():
        raise SystemExit(
            f"Refusing to write {out}: this script produces an annotator SHEET, not gold. "
            f"Gold is human-adjudicated via `nmm_annotation.py merge`."
        )

    system = (PROMPTS / args.prompt).read_text(encoding="utf-8")
    rows = list(csv.DictReader(Path(args.sheet).open(encoding="utf-8")))
    if args.limit:
        rows = rows[: args.limit]

    llm = LLMClient(provider=args.provider, model=args.model, temperature=0.0, seed=7,
                    max_tokens=200, max_rpm=args.max_rpm)

    filled, unparsed, blocked, uncertain = [], [], [], 0
    for i, row in enumerate(rows, 1):
        try:
            resp = llm.complete(system, row["source"])
        except BadRequestError as e:
            # Azure's filter false-positives on ordinary ASLLRP narrative text (retrying the same
            # input just reproduces the block). Losing the whole pass over one sentence throws
            # away every completed annotation before it -- which is what happened the first time
            # this ran, at ~150/400. Skip the item, leave the row blank, keep going; the count is
            # reported, never silently folded into the negatives.
            if "content_filter" in str(e):
                blocked.append(row["id"])
                print(f"  [{i}/{len(rows)}] SKIPPED (content-filter false positive): "
                      f"{row['source'][:70]!r}", flush=True)
                filled.append({"id": row["id"], "source": row["source"],
                               **{label: "" for label in NMM_LABELS}})
                continue
            raise
        obj = _parse(resp.text)
        if obj is None:
            # Left BLANK, not guessed: a sheet cell that silently became 0 would enter the gold
            # merge as a real annotation. read_sheet(require_complete=True) will flag it.
            unparsed.append(row["id"])
            filled.append({"id": row["id"], "source": row["source"],
                           **{label: "" for label in NMM_LABELS}})
        else:
            uncertain += bool(obj.get("uncertain"))
            filled.append({"id": row["id"], "source": row["source"],
                           **{label: int(bool(obj[label])) for label in NMM_LABELS}})
        if i % 25 == 0:
            # Flush to disk as we go. The first run of this script died on a content-filter
            # exception at ~150/400 and lost every completed annotation; billed calls should
            # survive a crash.
            _write(out, filled)
            print(f"  {i}/{len(rows)}", flush=True)

    _write(out, filled)

    pos = {label: sum(1 for r in filled if r[label] == 1) for label in NMM_LABELS}
    print(f"\n{out}  ({len(filled)} sentences, model={args.model})")
    print("  positives:", "  ".join(f"{k}={v}" for k, v in pos.items()))
    print(f"  model flagged uncertain: {uncertain}")
    if blocked:
        print(f"  CONTENT-FILTER BLOCKED (left blank): {len(blocked)} -> "
              f"{', '.join(blocked[:10])}{' ...' if len(blocked) > 10 else ''}")
        print("    These are provider false positives on corpus text, not model refusals. They "
              "are blank, NOT negative — a filtered sentence folded in as all-zeros would be a "
              "fabricated annotation.")
    if unparsed:
        print(f"  UNPARSEABLE (left blank, must be filled by hand): {len(unparsed)} -> "
              f"{', '.join(unparsed[:10])}{' ...' if len(unparsed) > 10 else ''}")
    print("\nThis is an ANNOTATOR sheet, not gold. Do not show it to human annotators before they "
          "fill theirs — anchoring destroys the independence kappa measures.")
    return 1 if (unparsed or blocked) else 0


if __name__ == "__main__":
    sys.exit(main())
