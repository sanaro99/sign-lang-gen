"""Generate the data-driven sections of docs/poc_vs_research_comparison.md.

Reads one prototype run (from scripts/run_poc_baseline.py) and one of this study's runs, and
rewrites everything between the `<!-- BEGIN GENERATED -->` / `<!-- END GENERATED -->` markers in
the comparison document. Prose outside the markers is hand-written and preserved.

Two things are emitted:

1. **Non-manual markers, precision/recall/F1** — the one apples-to-apples quantitative
   comparison available. Both systems predict the same four booleans; both are scored against the
   same human-adjudicated gold labels (data/processed/nmm_gold.jsonl); the prototype is thresholded
   using ITS OWN documented thresholds, not ones we chose after seeing the gold.

2. **Side-by-side gloss examples** — English, prototype output, this study's output, and the
   human/corpus reference. Sampled to cover all four marker types plus a long multi-clause
   sentence, so the professor can read actual output rather than only summary statistics.

No BLEU comparison is produced, by design. See the honesty guard in scripts/run_poc_baseline.py.

Usage
-----
    python scripts/build_poc_comparison.py \
        --poc-run results/poc_genasl_gpt-5-mini_<ts> \
        --study-run results/baseline_az_20260730T032029Z \
        --study-best-run results/rag_only_az_20260730T032031Z
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from aslgloss.config import NMM_LABELS
from aslgloss.evaluation import load_gold, nmm_scores

BEGIN = "<!-- BEGIN GENERATED -->"
END = "<!-- END GENERATED -->"

# Plain-language names, matching the register of docs/progress_report_professor.md.
LABEL_NAMES = {
    "yes_no_question": "Yes/no question",
    "wh_question": "Wh- question (who/what/where...)",
    "conditional": 'Conditional ("if... then")',
    "negation": "Negation",
}


def _norm(text: str) -> str:
    return " ".join(text.split())


def _load(run_dir: Path) -> tuple[list[dict], dict]:
    preds = [
        json.loads(line)
        for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    return preds, manifest


def _scores(preds: list[dict], gold: dict[str, dict]) -> tuple[dict, int]:
    matched = [
        (p["nmm"], gold[k])
        for p in preds
        if p.get("nmm") and (k := _norm(p["source"])) in gold
    ]
    if not matched:
        return {}, 0
    return nmm_scores([m[0] for m in matched], [m[1] for m in matched]), len(matched)


def _nmm_table(poc: dict, study: dict, poc_n: int, study_n: int) -> str:
    lines = [
        "| Grammar signal | Prototype (Feb 2026) P / R / F1 | This study (baseline) P / R / F1 |",
        "|---|---|---|",
    ]
    for label in NMM_LABELS:
        a, b = poc.get(label), study.get(label)
        fmt = lambda s: (  # noqa: E731
            f"{s['precision']:.2f} / {s['recall']:.2f} / {s['f1']:.2f}" if s else "n/a"
        )
        note = " *(not modelled)*" if label == "conditional" else ""
        lines.append(f"| {LABEL_NAMES.get(label, label)}{note} | {fmt(a)} | {fmt(b)} |")
    if poc.get("macro") and study.get("macro"):
        m, s = poc["macro"], study["macro"]
        lines.append(
            f"| **Average across all four** | **{m['precision']:.2f} / {m['recall']:.2f} / "
            f"{m['f1']:.2f}** | **{s['precision']:.2f} / {s['recall']:.2f} / {s['f1']:.2f}** |"
        )
        # The four-label average buries the actual story: the prototype cannot do `conditional`
        # AT ALL, so it scores a structural zero there that drags its mean down. Reporting the
        # three-label figure alongside is not metric-shopping -- the missing capability was known
        # and documented BEFORE this run, and the two numbers together say something the macro
        # alone hides: whether the gap is one absent feature or general weakness.
        three = [lab for lab in NMM_LABELS if lab != "conditional"]
        if all(poc.get(lab) and study.get(lab) for lab in three):
            pf = sum(poc[lab]["f1"] for lab in three) / len(three)
            sf = sum(study[lab]["f1"] for lab in three) / len(three)
            lines.append(
                f"| *Average of the three it can do* | *F1 {pf:.2f}* | *F1 {sf:.2f}* |"
            )
    lines.append("")
    lines.append(
        f"Scored on {poc_n} (prototype) and {study_n} (this study) sentences that appear in the "
        "hand-labelled gold set. P = of the signals it flagged, how many were real. "
        "R = of the real signals, how many it caught. F1 combines the two."
    )
    return "\n".join(lines)


def _pick_examples(poc_by_src: dict, study_by_src: dict, best_by_src: dict,
                   gold: dict, limit_per_bucket: int = 2) -> list[dict]:
    """Sample sentences covering each marker type plus a long multi-clause case."""
    buckets: dict[str, list[dict]] = {k: [] for k in NMM_LABELS}
    buckets["long_multiclause"] = []
    buckets["plain"] = []

    for src, poc_row in poc_by_src.items():
        if src not in study_by_src:
            continue
        g = gold.get(src, {})
        row = {
            "source": poc_row["source"],
            "poc": poc_row["hypothesis"] or "(empty)",
            "poc_fallback": poc_row.get("used_fallback", False),
            "study": study_by_src[src]["hypothesis"],
            "best": best_by_src.get(src, {}).get("hypothesis"),
            "reference": study_by_src[src]["reference"],
        }
        # A sentence carrying ANY gold marker is only ever eligible for a marker bucket. If its
        # bucket is already full it is dropped, NOT demoted to a length bucket — otherwise a
        # negation sentence renders under the heading "Plain declarative sentence" in the
        # document the professor reads. (The `break` means earlier labels in NMM_LABELS win for
        # multi-marker sentences; that only affects which heading it appears under, and every
        # heading it could get is truthful.)
        if any(g.get(label) for label in NMM_LABELS):
            for label in NMM_LABELS:
                if g.get(label) and len(buckets[label]) < limit_per_bucket:
                    buckets[label].append(row)
                    break
            continue

        n_words = len(poc_row["source"].split())
        if n_words >= 25 and len(buckets["long_multiclause"]) < limit_per_bucket:
            buckets["long_multiclause"].append(row)
        elif 6 <= n_words <= 14 and len(buckets["plain"]) < limit_per_bucket:
            buckets["plain"].append(row)

    order = ["plain", *NMM_LABELS, "long_multiclause"]
    titles = {
        **{k: LABEL_NAMES[k] for k in NMM_LABELS},
        "plain": "Plain declarative sentence",
        "long_multiclause": "Long multi-clause sentence",
    }
    out = []
    for key in order:
        for row in buckets[key]:
            out.append({**row, "bucket": titles[key]})
    return out


def _examples_block(examples: list[dict], has_best: bool, best_name: str) -> str:
    parts = []
    for i, ex in enumerate(examples, 1):
        fallback = " ⚠️ *parse failed — this is the prototype's fallback: the English input, " \
                   "uppercased*" if ex["poc_fallback"] else ""
        # One contiguous blockquote per example: a blank line between `>` lines would split
        # them into separate quote blocks when rendered. `>` alone continues the same block.
        quote = [
            f"> **English in:** {ex['source']}",
            ">",
            f"> **Prototype (Feb 2026):** `{ex['poc']}`{fallback}",
            ">",
            f"> **This study (baseline):** `{ex['study']}`",
        ]
        if has_best and ex.get("best"):
            quote += [">", f"> **This study ({best_name}):** `{ex['best']}`"]
        quote += [">", f"> **Corpus reference:** `{ex['reference']}`"]
        parts.append(f"**{i}. {ex['bucket']}**\n")
        parts.append("\n".join(quote))
        parts.append("")
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poc-run", required=True, type=Path)
    ap.add_argument("--study-run", required=True, type=Path,
                    help="this study's comparable condition — must use the SAME model as the "
                         "prototype run, or a model change confounds the method change")
    ap.add_argument("--study-best-run", type=Path, default=None,
                    help="optional third column: our best-scoring condition, for the examples")
    ap.add_argument("--study-best-name", default="+ retrieval")
    ap.add_argument("--nmm-gold", default="data/processed/nmm_gold.jsonl")
    ap.add_argument("--doc", type=Path, default=Path("docs/poc_vs_research_comparison.md"))
    ap.add_argument("--examples", type=int, default=2, help="examples per category")
    args = ap.parse_args()

    gold = load_gold(args.nmm_gold)
    poc_preds, poc_manifest = _load(args.poc_run)
    study_preds, study_manifest = _load(args.study_run)
    best_preds = _load(args.study_best_run)[0] if args.study_best_run else []

    poc_model = poc_manifest["config"]["model"]
    study_model = study_manifest["config"]["llm"]["model"]
    if poc_model != study_model:
        raise SystemExit(
            f"Model mismatch: prototype run used {poc_model!r}, study run used {study_model!r}. "
            "Comparing these would fold a model change into the method change. Re-run "
            "scripts/run_poc_baseline.py with --model "
            f"{study_model!r}, or point --study-run at a matching condition."
        )

    poc_scores, poc_n = _scores(poc_preds, gold)
    study_scores, study_n = _scores(study_preds, gold)

    poc_by_src = {_norm(p["source"]): p for p in poc_preds}
    study_by_src = {_norm(p["source"]): p for p in study_preds}
    best_by_src = {_norm(p["source"]): p for p in best_preds}

    examples = _pick_examples(poc_by_src, study_by_src, best_by_src, gold, args.examples)

    fallback_rate = poc_manifest.get("fallback_rate")
    # Three phrasings, because "failed to parse on 0 sentences, and every one of those falls
    # back to..." is nonsense, and a clean run is a real finding worth stating as one.
    fb_count = poc_manifest.get("fallback_count", 0)
    fb_n = poc_manifest.get("n", 0)
    if fallback_rate is None:
        fallback_line = "The prototype's parse-failure rate is unavailable for this run."
    elif fb_count == 0:
        fallback_line = (
            f"**The prototype's output parsed cleanly on all {fb_n} sentences.** Its fallback — "
            "which emits the English input in capital letters — never fired, so nothing in the "
            "table above is contaminated by it. Everything below is the prototype working as "
            "designed, which is the fairest possible test of it."
        )
    else:
        fallback_line = (
            f"The prototype's output failed to parse on **{fb_count} of {fb_n} sentences** "
            f"({fallback_rate:.1%} of the run), and each of those falls back to the English input "
            "in capital letters. Those rows are counted in the table above exactly as the "
            "prototype would have produced them in production; they are not quietly dropped."
        )

    generated = f"""{BEGIN}
<!-- Generated by scripts/build_poc_comparison.py — do not hand-edit this block.
     Prototype run: {args.poc_run.name}
     Study run:     {args.study_run.name}
     Model (both):  {poc_model}
     Prototype prompt hashes: system {poc_manifest.get('poc_system_prompt_hash')},
                              examples {poc_manifest.get('poc_shots_hash')} -->

### 4.1 The four grammar signals, scored the same way for both

{_nmm_table(poc_scores, study_scores, poc_n, study_n)}

{fallback_line}

### 4.2 Actual output, side by side

{_examples_block(examples, bool(best_preds), args.study_best_name)}
{END}"""

    doc = args.doc.read_text(encoding="utf-8")
    if BEGIN not in doc or END not in doc:
        raise SystemExit(
            f"{args.doc} is missing the {BEGIN} / {END} markers — nothing to replace."
        )
    updated = re.sub(
        re.escape(BEGIN) + r".*?" + re.escape(END), lambda _: generated, doc, flags=re.DOTALL
    )
    args.doc.write_text(updated, encoding="utf-8")
    print(f"Updated {args.doc}: {len(examples)} examples, "
          f"NMM scored on {poc_n}/{study_n} sentences, model {poc_model}")


if __name__ == "__main__":
    main()
