"""Score the discourse probe set from filled coder sheets.

Consumes the blind sheets written by `scripts/make_probe_sheets.py` plus the unblinding key,
and reports:

  1. Cohen's kappa between the two human coders  -- THE HEADLINE agreement number, computed on
     the pre-adjudication sheets (docs/probe_coding_rubric.md step 3).
  2. Per-category accuracy by condition, which is the actual result: does the context buffer
     recover discourse information that the sentence-isolated arm does not?
  3. Unjudgeable ('?') rate per condition, reported rather than smoothed away -- it is a finding
     about instruction-following.
  4. If LLM annotator sheets exist, LLM-vs-human agreement, reported SEPARATELY. An LLM sheet is
     never merged into the human numbers and never breaks a tie automatically.

Nothing here produces "gold". Adjudication is a conversation between two people; this script
tells them where they disagree.

Usage:
    python scripts/score_probes.py
    python scripts/score_probes.py --dir data/processed/probes_asllrp
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from aslgloss.evaluation.agreement import cohen_kappa

CONDITIONS = ["baseline", "rag", "context_only", "context_rag"]
VALID = {"1", "0", "?"}


def read_sheet(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows[row["item_id"]] = row
    return rows


def check_complete(name: str, rows: dict[str, dict]) -> list[str]:
    """Cells that are missing or not one of 1/0/?; returned, never silently dropped."""
    bad = []
    for iid, r in rows.items():
        j = (r.get("judgement") or "").strip()
        if j not in VALID:
            bad.append(iid)
        if r.get("category") == "nmm_scope":
            jn = (r.get("judgement_nmm") or "").strip()
            if jn not in VALID:
                bad.append(iid + " (nmm)")
    return bad


def pct(num: int, den: int) -> str:
    return f"{num}/{den} ({100.0 * num / den:5.1f}%)" if den else f"{num}/0 (   -- )"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/processed/probes_asllrp")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="score whatever is filled; by default an unfinished sheet is refused")
    args = ap.parse_args()

    d = Path(args.dir)
    key = {r["item_id"]: r for r in csv.DictReader((d / "unblind_key.csv").open(encoding="utf-8"))}

    human_paths = sorted(d.glob("coder[0-9]_sheet.csv"))
    if len(human_paths) < 2:
        raise SystemExit(
            f"need at least two filled coder sheets in {d}; found {len(human_paths)}. "
            f"Generate them with scripts/make_probe_sheets.py."
        )
    sheets = {p.stem.split("_")[0]: read_sheet(p) for p in human_paths}

    for name, rows in sheets.items():
        bad = check_complete(name, rows)
        if bad:
            msg = (f"{name}: {len(bad)} cell(s) not filled with 1/0/? "
                   f"(first few: {', '.join(bad[:5])})")
            if not args.allow_incomplete:
                raise SystemExit(msg + "\nRefusing to score a partial sheet; pass --allow-incomplete "
                                       "to override, and say so wherever the numbers appear.")
            print("WARNING " + msg)

    names = sorted(sheets)
    a_name, b_name = names[0], names[1]
    a, b = sheets[a_name], sheets[b_name]
    shared = [i for i in a if i in b]

    # ---- 1. agreement, on judgeable items only -------------------------------------------
    pairs = [(a[i]["judgement"].strip(), b[i]["judgement"].strip()) for i in shared]
    both_judged = [(x, y) for x, y in pairs if x in {"1", "0"} and y in {"1", "0"}]
    print("=" * 72)
    print(f"HUMAN AGREEMENT  ({a_name} vs {b_name})")
    print("=" * 72)
    print(f"  shared items          {len(shared)}")
    print(f"  both coded 1/0        {len(both_judged)}")
    if both_judged:
        ka = cohen_kappa([x == "1" for x, _ in both_judged], [y == "1" for _, y in both_judged])
        raw = sum(x == y for x, y in both_judged) / len(both_judged)
        print(f"  raw agreement         {raw:.3f}")
        print(f"  Cohen's kappa         {'undefined (both coders used one category)' if math.isnan(ka) else f'{ka:.3f}'}")
    disagree = [i for i in shared if a[i]["judgement"].strip() != b[i]["judgement"].strip()]
    print(f"  disagreements         {len(disagree)}  <- adjudicate these together")

    # ---- 2. per-category accuracy by condition -------------------------------------------
    print()
    print("=" * 72)
    print("PER-CATEGORY ACCURACY BY CONDITION  (agreed 1 / agreed-judgeable)")
    print("=" * 72)
    print("Only items both coders judged 1/0 AND agreed on. Disagreements are excluded here and")
    print("must be adjudicated before this table is reported.")
    print()
    table: dict = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for i in shared:
        ja, jb = a[i]["judgement"].strip(), b[i]["judgement"].strip()
        if ja != jb or ja not in {"1", "0"}:
            continue
        k = key[i]
        cell = table[k["category"]][k["condition"]]
        cell[1] += 1
        cell[0] += ja == "1"
    cats = sorted(table)
    print(f"{'category':<18}" + "".join(f"{c:>18}" for c in CONDITIONS))
    print("-" * (18 + 18 * len(CONDITIONS)))
    for cat in cats:
        line = f"{cat:<18}"
        for c in CONDITIONS:
            hit, n = table[cat][c]
            line += f"{pct(hit, n):>18}"
        print(line)

    # ---- 3. unjudgeable rate --------------------------------------------------------------
    print()
    unk: dict = defaultdict(lambda: [0, 0])
    for i in shared:
        k = key[i]
        unk[k["condition"]][1] += 1
        if "?" in {a[i]["judgement"].strip(), b[i]["judgement"].strip()}:
            unk[k["condition"]][0] += 1
    print("UNJUDGEABLE ('?') RATE, either coder:")
    for c in CONDITIONS:
        n_unk, n = unk[c]
        print(f"  {c:<14} {pct(n_unk, n)}")

    # ---- 4. LLM annotators, reported separately -------------------------------------------
    llm_paths = sorted(d.glob("llm_sheet_*.csv"))
    if llm_paths:
        print()
        print("=" * 72)
        print("LLM-vs-HUMAN AGREEMENT  (a measurement in its own right, NEVER gold)")
        print("=" * 72)
        for p in llm_paths:
            llm = read_sheet(p)
            for hname in (a_name, b_name):
                h = sheets[hname]
                both = [
                    (llm[i]["judgement"].strip(), h[i]["judgement"].strip())
                    for i in llm if i in h
                    and llm[i]["judgement"].strip() in {"1", "0"}
                    and h[i]["judgement"].strip() in {"1", "0"}
                ]
                if not both:
                    continue
                ka = cohen_kappa([x == "1" for x, _ in both], [y == "1" for _, y in both])
                raw = sum(x == y for x, y in both) / len(both)
                kd = "undefined" if math.isnan(ka) else f"{ka:.3f}"
                print(f"  {p.stem:<28} vs {hname:<8} n={len(both):<4} raw={raw:.3f}  kappa={kd}")

    if disagree:
        print()
        print("DISAGREEMENTS TO ADJUDICATE (item_id, category, question):")
        for i in disagree[:20]:
            k = key[i]
            print(f"  {i}  {k['category']:<18} {a[i]['coder_question'][:64]}")
        if len(disagree) > 20:
            print(f"  ... and {len(disagree) - 20} more")


if __name__ == "__main__":
    main()
