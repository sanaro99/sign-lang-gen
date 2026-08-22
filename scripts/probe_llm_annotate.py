"""Run an LLM as an INDEPENDENT third annotator on the discourse probe set.

This produces a judgement SHEET in the same format a human fills, so it flows through
`scripts/score_probes.py` unchanged. It does NOT produce the result. The result comes from two
humans coding blind and adjudicating (docs/probe_coding_rubric.md).

Why the distinction is load-bearing: if the model judging the probe outputs is the model that
produced them, the evaluation measures nothing -- the system is graded against its own notion of
success. Every probe condition runs `gpt-5.4-mini`, so that family is disqualified here; so is
`gemma4`, which is the full-pool baseline row in paper/main.tex Table 1.

Two structural guards, mirroring scripts/nmm_llm_annotate.py:
  * refuses a model matching `--under-test`;
  * refuses to write to any path containing "coder", so an LLM sheet can never land on top of a
    human one.

What the LLM sheet is for:
  1. A third opinion routed into ADJUDICATION, so human disagreements have a tiebreaker to
     discuss -- never to auto-resolve. Cohen's kappa stays on the two human sheets alone.
  2. A measurement in its own right: LLM-vs-human agreement answers "can an LLM stand in for
     human coding on this task", which is a finding, not a shortcut.

Coders must not see these sheets before finishing their own -- anchoring destroys the
independence kappa is supposed to measure.

Usage:
    python scripts/probe_llm_annotate.py \
        --sheet data/processed/probes_asllrp/coder1_sheet.csv \
        --provider azure_foundry --model llama-3-3-70b-instruct \
        --under-test gpt-5.4-mini \
        --out data/processed/probes_asllrp/llm_sheet_llama-3-3-70b.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from aslgloss.config import PROMPTS
from aslgloss.llm import LLMClient

SHEET_FIELDS = [
    "item_id", "category", "passage", "target_sentence", "coder_question",
    "gloss", "nmm_flag", "judgement", "judgement_nmm", "note",
]
VALID = {"1", "0", "?"}


def _refuse_if_same_model(model: str, under_test: str | None) -> None:
    """A model may not judge the outputs it produced. See the module docstring."""
    if not under_test:
        return
    norm = lambda m: m.split(":")[0].strip().lower()  # noqa: E731 -- gemma4 vs gemma4:latest
    if norm(model) == norm(under_test):
        raise SystemExit(
            f"Refusing to annotate with {model!r}: it is the model under test ({under_test!r}). "
            f"Judgements it produces would grade that model against its own output -- the "
            f"resulting accuracy would be an artefact, not a measurement. Pick a different "
            f"annotator model (`ollama list` for local options)."
        )


def _refuse_bad_out(out: Path) -> None:
    if "coder" in out.name.lower():
        raise SystemExit(
            f"Refusing to write {out}: the filename contains 'coder'. LLM judgements must never "
            f"land in a human coder sheet. Use llm_sheet_<model>.csv."
        )


def _parse(raw: str) -> dict | None:
    """Extract the JSON object; None if the model returned something unusable."""
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return None
    j = str(obj.get("judgement", "")).strip()
    if j not in VALID:
        return None
    return {"judgement": j, "reason": str(obj.get("reason", ""))[:200]}


def build_user_message(row: dict) -> str:
    parts = [
        f"PASSAGE (>> marks the target sentence):\n{row['passage']}",
        f"\nTARGET SENTENCE: {row['target_sentence']}",
        f"\nCATEGORY: {row['category']}",
        f"\nGLOSS TO JUDGE: {row['gloss']}",
        f"\nQUESTION: {row['coder_question']}",
    ]
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", required=True, help="a blind coder sheet to take items from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--provider", default="azure_foundry")
    ap.add_argument("--model", required=True)
    ap.add_argument("--under-test", default="gpt-5.4-mini",
                    help="the model that PRODUCED the glosses; refused as annotator")
    ap.add_argument("--prompt", default="probe_annotator.md")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=None, help="smoke-test on the first N rows")
    ap.add_argument("--max-rpm", type=int, default=None)
    args = ap.parse_args()

    _refuse_if_same_model(args.model, args.under_test)
    out = Path(args.out)
    _refuse_bad_out(out)

    system = (PROMPTS / args.prompt).read_text(encoding="utf-8")
    rows = list(csv.DictReader(Path(args.sheet).open(encoding="utf-8")))
    if args.limit:
        rows = rows[: args.limit]

    llm = LLMClient(provider=args.provider, model=args.model,
                    temperature=args.temperature, max_rpm=args.max_rpm)

    filled, unusable, cost = 0, [], 0.0
    for i, row in enumerate(rows, 1):
        resp = llm.complete(system=system, user=build_user_message(row))
        cost += resp.cost_usd
        parsed = _parse(resp.text)
        if parsed is None:
            unusable.append(row["item_id"])
            row["judgement"] = ""
            row["note"] = "unparseable annotator output"
        else:
            row["judgement"] = parsed["judgement"]
            row["note"] = parsed["reason"]
            filled += 1
        row["judgement_nmm"] = ""
        if i % 25 == 0:
            print(f"  {i}/{len(rows)}  running cost ${cost:.3f}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SHEET_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"\n{filled}/{len(rows)} judged (${cost:.3f}) -> {out}")
    if unusable:
        print(f"{len(unusable)} unparseable: {', '.join(unusable[:5])}")
    print("\nThis sheet is an ANNOTATOR opinion, never the result. Do not show it to a human "
          "coder before their own sheet is finished (docs/probe_coding_rubric.md, ground rule 4).")
    if filled == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
