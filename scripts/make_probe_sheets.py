"""Generate BLIND per-coder probe sheets from the filled master coding sheet.

The master sheet (`data/processed/probes_asllrp/coding_sheet.csv`) is organised for machines:
one row per probe, one labelled column per condition. That layout cannot be handed to a coder.
It shows which system produced each gloss, presents the four conditions in the same order on
every row, and prints the expected answer in column 5. A coder reading it is told the hypothesis
before being asked to test it.

This script produces what a coder can actually be given:

  * one row per (probe x condition), so a coder judges one gloss at a time;
  * condition identity removed -- the row carries an opaque `item_id`, not `gloss_rag`;
  * rows shuffled independently per coder, so two coders do not even see the same order;
  * `correct_answer` withheld (it lives in the unblinding key);
  * an `nmm_flag` cell filled only for `nmm_scope` probes, per docs/probe_coding_rubric.md.

Writes, for --coders 2:
    data/processed/probes_asllrp/coder1_sheet.csv
    data/processed/probes_asllrp/coder2_sheet.csv
    data/processed/probes_asllrp/unblind_key.csv     <- NEVER give this to a coder

Usage:
    python scripts/make_probe_sheets.py                       # 2 coders, default paths
    python scripts/make_probe_sheets.py --coders 3 --seed 11
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path

CONDITIONS = ["baseline", "rag", "context_only", "context_rag"]

# Sheet column -> run-directory suffix. `context_only` is spelled `context` in run names, so a
# naive glob on the column name finds nothing at all.
CONDITION_SUFFIX = {
    "baseline": "baseline",
    "rag": "rag",
    "context_only": "context",
    "context_rag": "context_rag",
}

_STAMP = re.compile(r"^\d{8}T\d{6}Z$")


def latest_run(results: Path, prefix: str) -> Path | None:
    """Newest run for exactly this condition.

    The suffix must be a run timestamp. Without that check `..._context` also matches
    `..._context_rag`, and the NMM flags shown to coders would come from the wrong condition --
    the same bug scripts/fill_probe_sheet.py hit and fixed.
    """
    runs = [
        p for p in results.glob(f"{prefix}_*/predictions.jsonl")
        if _STAMP.match(p.parent.name[len(prefix) + 1:])
    ]
    return max(runs, key=lambda p: p.parent.name) if runs else None

SHEET_FIELDS = [
    "item_id",
    "category",
    "passage",
    "target_sentence",
    "coder_question",
    "gloss",
    "nmm_flag",
    "judgement",
    "judgement_nmm",
    "note",
]
KEY_FIELDS = ["item_id", "probe_id", "category", "condition", "correct_answer", "gloss"]


def item_id(probe_id: str, condition: str, gloss: str) -> str:
    """Opaque, stable id. Includes the gloss so a re-run cannot silently reuse an id."""
    raw = f"{probe_id}|{condition}|{' '.join(gloss.split())}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]


def load_probes(path: Path) -> dict:
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            p = json.loads(line)
            out[p["probe_id"]] = p
    return out


def passage_text(probe: dict) -> str:
    """The full passage with the target marked, so the coder can see the discourse."""
    parts = []
    for i, s in enumerate(probe["sentences"]):
        parts.append(f">> {s}" if i == probe["target_idx"] else f"   {s}")
    return "\n".join(parts)


def nmm_flag_for(probe_id: str, condition: str, nmm_by_source: dict, target: str) -> str:
    """The NMM classifier's conditional flag, shown only for nmm_scope probes."""
    rec = nmm_by_source.get((condition, target.strip()))
    if not rec:
        return ""
    nmm = rec.get("nmm") or {}
    on = [k for k, v in nmm.items() if v]
    return ", ".join(on) if on else "(none)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default="data/processed/probes_asllrp/coding_sheet.csv")
    ap.add_argument("--probes", default="probes/discourse_probes_v0.jsonl")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--run-prefix", default="probes_asllrp",
                    help="run-directory prefix the master sheet was filled from; recorded in the key")
    ap.add_argument("--out-dir", default=None, help="defaults to the sheet's directory")
    ap.add_argument("--coders", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    sheet_path = Path(args.sheet)
    out_dir = Path(args.out_dir) if args.out_dir else sheet_path.parent
    rows = list(csv.DictReader(sheet_path.open(encoding="utf-8")))
    if not rows:
        raise SystemExit(f"{sheet_path} has no rows -- run build_probe_split.py first")

    probes = load_probes(Path(args.probes))

    # NMM flags come from the run predictions, which carry the classifier output per sentence.
    nmm_by_source: dict = {}
    for cond in CONDITIONS:
        run = latest_run(Path(args.results_dir), f"{args.run_prefix}_{CONDITION_SUFFIX[cond]}")
        if run is None:
            continue
        with run.open(encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                nmm_by_source[(cond, rec["source"].strip())] = rec

    items, missing = [], 0
    for row in rows:
        probe = probes.get(row["probe_id"])
        if probe is None:
            raise SystemExit(f"probe {row['probe_id']} in sheet but not in {args.probes}")
        for cond in CONDITIONS:
            gloss = (row.get(f"gloss_{cond}") or "").strip()
            if not gloss:
                missing += 1
                continue
            iid = item_id(row["probe_id"], cond, gloss)
            items.append({
                "item_id": iid,
                "probe_id": row["probe_id"],
                "condition": cond,
                "category": row["category"],
                "passage": passage_text(probe),
                "target_sentence": row["target_sentence"],
                "coder_question": row["coder_question"],
                "gloss": gloss,
                "correct_answer": row["correct_answer"],
                "nmm_flag": (
                    nmm_flag_for(row["probe_id"], cond, nmm_by_source, row["target_sentence"])
                    if row["category"] == "nmm_scope" else ""
                ),
            })

    if missing:
        print(f"WARNING: {missing} (probe x condition) cells were empty and are not in the sheets. "
              f"Fill them with scripts/fill_probe_sheet.py before coding.")

    ids = [it["item_id"] for it in items]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate item_id -- two identical (probe, condition, gloss) triples")

    for c in range(1, args.coders + 1):
        shuffled = list(items)
        random.Random(args.seed + c).shuffle(shuffled)
        path = out_dir / f"coder{c}_sheet.csv"
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=SHEET_FIELDS, extrasaction="ignore")
            w.writeheader()
            for it in shuffled:
                w.writerow({**it, "judgement": "", "judgement_nmm": "", "note": ""})
        print(f"coder {c}: {len(shuffled)} rows -> {path}")

    key = out_dir / "unblind_key.csv"
    with key.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=KEY_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(items)
    print(f"unblinding key -> {key}   <-- do NOT give this to a coder")
    print("\nProtocol: docs/probe_coding_rubric.md. Fill only `judgement` "
          "(and `judgement_nmm` on nmm_scope rows) with 1 / 0 / ?.")
    print("Coders work independently and do not read any LLM annotator sheet until adjudication.")


if __name__ == "__main__":
    main()
