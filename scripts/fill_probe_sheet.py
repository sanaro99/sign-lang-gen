"""Join probe-run predictions into a probe split's coding_sheet.csv.

The probe set has no gold gloss -- its items carry an empty ``reference`` -- so BLEU and
sign-F1 say nothing about it. It is scored by two human coders answering the per-probe
``coder_question``. This script does the mechanical half: it copies each condition's gloss
for the probe's target sentence into the ``gloss_<condition>`` column, leaving the
``coder1_*`` / ``coder2_*`` columns blank for the coders.

Existing coder judgements are never overwritten. Re-running after a re-run of a condition
refreshes that condition's gloss column only.

    python scripts/fill_probe_sheet.py
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re

# condition column in the sheet -> run-directory SUFFIX. The prefix is a CLI argument
# (--run-prefix), because the probe set exists in two notations: the original ASLG-PC12 runs
# (`probes_*`) and the ASLLRP-notation runs the paper actually uses (`probes_asllrp_*`). Filling
# an ASLLRP sheet from ASLG-PC12 runs would silently mix notations, so the prefix is explicit.
CONDITION_SUFFIX = {
    "baseline": "baseline",
    "rag": "rag",
    "context_only": "context",
    "context_rag": "context_rag",
}


_STAMP = re.compile(r"^\d{8}T\d{6}Z$")


def _loose(s: str) -> str:
    """Key that ignores non-ASCII, so mangled punctuation still matches."""
    return "".join(c for c in s if c.isalnum()).lower()


def latest_run(results: pathlib.Path, prefix: str) -> pathlib.Path | None:
    """Newest run for exactly this condition.

    The suffix must be a run timestamp, otherwise ``probes_context`` also matches
    ``probes_context_rag`` and silently scores one condition with another's glosses.
    """
    runs = [
        p
        for p in results.glob(f"{prefix}_*/predictions.jsonl")
        if _STAMP.match(p.parent.name[len(prefix) + 1 :])
    ]
    return max(runs, key=lambda p: p.parent.name) if runs else None


def load_glosses(path: pathlib.Path) -> dict[str, str]:
    """Map source sentence -> hypothesis gloss."""
    out: dict[str, str] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            out[rec["source"].strip()] = rec["hypothesis"].strip()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--sheet", default="data/processed/probes_asllrp/coding_sheet.csv")
    ap.add_argument("--run-prefix", default="probes_asllrp",
                    help="run-directory prefix to fill from: 'probes_asllrp' for the ASLLRP-notation "
                         "runs the paper uses, 'probes' for the superseded ASLG-PC12 runs")
    args = ap.parse_args()

    results = pathlib.Path(args.results_dir)
    sheet = pathlib.Path(args.sheet)
    rows = list(csv.DictReader(sheet.open(encoding="utf-8")))
    if not rows:
        raise SystemExit(f"{sheet} has no rows -- run build_probe_split.py first")
    fields = list(rows[0].keys())

    filled: dict[str, int] = {}
    missing: dict[str, list[str]] = {}
    for cond, suffix in CONDITION_SUFFIX.items():
        prefix = f"{args.run_prefix}_{suffix}"
        run = latest_run(results, prefix)
        if run is None:
            print(f"  {cond:<13} no run found under {results}/{prefix}_* -- skipped")
            continue
        glosses = load_glosses(run)
        col = f"gloss_{cond}"
        if col not in fields:
            print(f"  {cond:<13} column {col} not in sheet -- skipped")
            continue
        # A sheet written before the encoding fix can carry U+FFFD where punctuation
        # was mangled; match those on a punctuation-insensitive key and repair the cell.
        loose = {_loose(k): (k, v) for k, v in glosses.items()}
        n = 0
        for row in rows:
            target = row["target_sentence"].strip()
            gloss = glosses.get(target)
            if gloss is None and "�" in target:
                hit = loose.get(_loose(target))
                if hit:
                    row["target_sentence"] = hit[0]
                    gloss = hit[1]
                    print(f"    repaired mangled target_sentence for {row['probe_id']}")
            if gloss:
                row[col] = gloss
                n += 1
            else:
                missing.setdefault(cond, []).append(row["probe_id"])
        filled[cond] = n
        print(f"  {cond:<13} {n}/{len(rows)} glosses  <- {run.parent.name}")

    with sheet.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    for cond, ids in missing.items():
        print(f"  WARNING {cond}: no gloss matched for {len(ids)} probes: {', '.join(ids[:5])}")

    coded = sum(
        1
        for row in rows
        for cond in CONDITION_SUFFIX
        if row.get(f"coder1_{cond}") or row.get(f"coder2_{cond}")
    )
    print(f"\nWrote {sheet}")
    print(f"Human coding still required: {len(rows) * len(CONDITION_SUFFIX) - coded} of "
          f"{len(rows) * len(CONDITION_SUFFIX)} (probe x condition) judgements per coder.")


if __name__ == "__main__":
    main()
