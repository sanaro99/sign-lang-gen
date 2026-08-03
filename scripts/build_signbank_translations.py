"""Turn harvested Sign Bank "Related English Words" pages into an english_word -> gloss_label table.

WHAT THIS CLOSES
----------------
`data/signbank/*.csv` (the Sign Bank CSV export) carries gloss LABELS but no English-translation
column, so a word->gloss dictionary built from it alone can only recover words that happen to
*be* the gloss label ("ask" -> ASK, "question" -> QUESTION) and misses every synonym ("inquire",
"query"). Zhang et al. (CHI 2025) Appendix B.1 Step 3 built their 3,915-pair dictionary from the
Sign Bank "along with their corresponding English-based glosses AND TRANSLATIONS" and give
exactly this example: "ask, inquire, query, question" -> ASK.

That translation field is a separate per-variant page in the DAI, not a CSV column:
    https://dai.cs.rutgers.edu/dai/s/translation?id=<id_SignBankVariant>
rendered as  <textarea id="translation">ask, inquire, query, question</textarea>.
`scripts/harvest_signbank_translations.py` fetches those; this script reduces them to a table.

TERMS / HANDLING
----------------
ASLLRP Sign Bank Terms of Use (http://www.bu.edu/asllrp/signbank-terms.pdf): research use only,
no commercial use, and **no redistribution**. Output therefore lands under `data/`, which this
repo gitignores for exactly this reason. Do not commit, upload, or publish the generated files.
Clause 4 requires attribution in any derived form — the citation is embedded in the .meta.json
and in the CSV's companion header row comment.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from aslgloss.data.signbank import SIGNBANK_FILES, signbank_core

CITATION = ("Carol Neidle and Dimitris Metaxas, American Sign Language Linguistic Research "
            "Project (ASLLRP) Sign Bank (c) 2022, Boston and Rutgers Universities: "
            "https://dai.cs.rutgers.edu/dai/s/signbank")
LICENCE = ("research/education, non-commercial, NO redistribution — "
           "http://www.bu.edu/asllrp/signbank-terms.pdf")

PAREN_RE = re.compile(r"\([^)]*\)")     # "accident (vehicle)" -> sense disambiguator, not a word
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def empty_field_class(label: str) -> str:
    """Why a variant carries no English words. Every category below legitimately has no
    standalone English equivalent, so a large empty count is expected, not a parse failure."""
    if label == "null":
        return "no translation record returned by the server"
    if "*" in label:
        return "compound part (not a standalone lexeme)"
    if re.match(r"^(IX|POSS|SELF|PART)\b", label):
        return "index / pronoun (spatial, not lexical)"
    if re.match(r"^(DCL|BCL|ICL|SCL|LCL)", label):
        return "classifier"
    if label.startswith("fs-"):
        return "fingerspelled"
    if label.startswith("ns-"):
        return "name sign"
    return "other"


def load_harvest(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def csv_label_coverage(records: list[dict]) -> dict:
    """Advisor check: what fraction of the labels in the CSV export we already had got a
    translation row? Near-100% means the harvest enumerated the whole Sign Bank."""
    have = {r["variant_label"] for r in records if r.get("variant_label")}
    with_words = {r["variant_label"] for r in records if r.get("related_english_words")}
    csv_labels: set[str] = set()
    for path in SIGNBANK_FILES:
        if not Path(path).exists():
            continue
        with open(path, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                for col in ("main entry gloss label", "entry/variant gloss label"):
                    lbl = (row.get(col) or "").strip()
                    if lbl:
                        csv_labels.add(lbl)
    if not csv_labels:
        return {"csv_labels": 0, "note": "Sign Bank CSV exports not found; coverage not computed"}
    return {
        "csv_distinct_labels": len(csv_labels),
        "harvested_labels": len(have),
        "csv_labels_harvested": round(len(csv_labels & have) / len(csv_labels), 4),
        "csv_labels_with_english_words": round(len(csv_labels & with_words) / len(csv_labels), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", required=True, help="JSONL from harvest_signbank_translations.py")
    ap.add_argument("--out-dir", default="data/signbank")
    ap.add_argument("--stamp", default="2026_08_02", help="date stamp (Terms clause 5: versioning)")
    args = ap.parse_args()

    records = load_harvest(Path(args.harvest))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, seen = [], set()
    word2gloss: dict[str, set[str]] = defaultdict(set)
    for r in records:
        label = (r.get("variant_label") or "").strip()
        if not label:
            continue
        core = signbank_core(label) or ""
        for word in r.get("related_english_words", []):
            w = word.strip().lower()
            if not w:
                continue
            key = (w, label)
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "english_word": w,
                "gloss_label": label,
                "main_entry": r.get("main_entry", ""),
                "variant_id": r.get("variant_id", ""),
                "sign_tag": r.get("sign_tag", ""),
                "gloss_core": core,
            })
            word2gloss[w].add(label)

    rows.sort(key=lambda d: (d["english_word"], d["gloss_label"]))
    csv_path = out_dir / f"signbank_translations_{args.stamp}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else
                           ["english_word", "gloss_label", "main_entry", "variant_id",
                            "sign_tag", "gloss_core"])
        w.writeheader()
        w.writerows(rows)

    json_path = out_dir / f"signbank_translations_{args.stamp}.json"
    json_path.write_text(json.dumps(
        {w: sorted(g) for w, g in sorted(word2gloss.items())}, indent=1, ensure_ascii=False),
        encoding="utf-8")

    # The field is not always a single word: ASLLRP writes phrases ("a year ago") and
    # sense-disambiguating parentheticals ("accident (vehicle)"). Those keys never join to a
    # sentence token, so emit a DERIVED single-word view alongside the raw one. The CSV stays
    # authoritative — this is a convenience projection, and it is lossy on purpose.
    lexical: dict[str, set[str]] = defaultdict(set)
    for word, glosses in word2gloss.items():
        stripped = PAREN_RE.sub(" ", word)
        for tok in TOKEN_RE.findall(stripped):
            lexical[tok].update(glosses)
    lex_path = out_dir / f"signbank_translations_{args.stamp}.lexical.json"
    lex_path.write_text(json.dumps(
        {w: sorted(g) for w, g in sorted(lexical.items())}, indent=1, ensure_ascii=False),
        encoding="utf-8")

    per_word = Counter(len(g) for g in word2gloss.values())
    meta = {
        "what": "english_word -> Sign Bank gloss label pairs, from the DAI 'Related English "
                "Words' field (translation?id=<id_SignBankVariant>).",
        "why": "The Sign Bank CSV export has no English-translation column; this is the field "
               "Zhang et al. CHI 2025 Appendix B.1 Step 3 used to build their 3,915-pair "
               "text-to-gloss dictionary.",
        "citation": CITATION,
        "licence": LICENCE,
        "REDISTRIBUTION": "PROHIBITED — local use only. Never commit, upload, or publish.",
        "retrieved": args.stamp,
        "n_pairs": len(rows),
        "n_distinct_english_words": len(word2gloss),
        "n_distinct_gloss_labels": len({r["gloss_label"] for r in rows}),
        "n_variants_harvested": len(records),
        "n_variants_with_english_words": sum(1 for r in records if r.get("related_english_words")),
        "glosses_per_word_histogram": dict(sorted(per_word.items())),
        "key_shape": {
            "note": "The field holds ASLLRP's own English wording, which is not always one word.",
            "multiword_keys": sum(1 for w in word2gloss if " " in PAREN_RE.sub("", w).strip()),
            "keys_with_parenthetical": sum(1 for w in word2gloss if "(" in w),
            "lexical_view_distinct_tokens": len(lexical),
            "lexical_view": "DERIVED and lossy — parentheticals dropped, phrases split into "
                            "tokens, each token inheriting the whole phrase's glosses. Use the "
                            "CSV when you need what ASLLRP actually wrote.",
        },
        "empty_field_variants": {
            "count": sum(1 for r in records if not r.get("related_english_words")),
            "note": "Expected, not a parse failure — these categories have no standalone "
                    "English equivalent. Listing labels are used where the server returned "
                    "'null'.",
            "by_reason": dict(Counter(
                empty_field_class(r.get("variant_label") or "")
                for r in records if not r.get("related_english_words")).most_common()),
        },
        "coverage_vs_csv_export": csv_label_coverage(records),
    }
    (out_dir / f"signbank_translations_{args.stamp}.meta.json").write_text(
        json.dumps(meta, indent=1), encoding="utf-8")

    print(json.dumps(meta, indent=2))
    print(f"\n-> {csv_path}\n-> {json_path}")

    for probe in ("inquire", "query", "ask", "question"):
        print(f"  {probe:<9} -> {sorted(word2gloss.get(probe, []))[:6]}")


if __name__ == "__main__":
    main()
