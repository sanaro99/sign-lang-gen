"""Harvest the ASLLRP Sign Bank's "Related English Words" field, one page per sign variant.

BACKGROUND
----------
The Sign Bank CSV export (`data/signbank/*.csv`) has no English-translation column — only gloss
labels. The translation field lives on a separate per-variant page in the DAI:

    https://dai.cs.rutgers.edu/dai/s/translation?id=<id_SignBankVariant>

    <input type=hidden name="label" value="ASK">
    <textarea id="translation">ask, inquire, query, question</textarea>

That is the field Zhang et al. (CHI 2025) Appendix B.1 Step 3 used ("isolated signs along with
their corresponding English-based glosses and translations"), and the ASK example above is
verbatim theirs. No login is required for these pages.

The variant IDs come from the Sign Bank listing page itself, which embeds them in
`SelectMainEntryChanged(...)` calls — `--collect` fetches that listing once per sign type and
unions the IDs, since the default view excludes classifiers, gestures and fingerspelled signs.

TERMS OF USE
------------
http://www.bu.edu/asllrp/signbank-terms.pdf — research/non-commercial use; **no redistribution**.
The Terms are silent on automated access, so this fetches sequentially with a fixed delay rather
than in parallel. Output belongs under gitignored `data/`; never commit or upload it.

USAGE
-----
    python scripts/harvest_signbank_translations.py --collect --variants variants.json
    python scripts/harvest_signbank_translations.py --variants variants.json --out translations.jsonl
    python scripts/build_signbank_translations.py --harvest translations.jsonl

The harvest appends to its JSONL and skips IDs already present, so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

LIST_URL = "https://dai.cs.rutgers.edu/dai/s/signbank"
TRANSLATION_URL = "https://dai.cs.rutgers.edu/dai/s/translation?id={}"
UA = {"User-Agent": "Mozilla/5.0 (academic research; single user; ASLLRP DAI account holder)"}

# Sign-type filter values read off the listing page's <select name="sign_tag"> element.
SIGN_TAGS = {0: "All (excl. Classifier/Gesture/Fingerspelled)", 1: "Lexical", 9: "Number",
             5: "Loan", 3: "Fingerspelled", 7: "Classifiers", 6: "Gestures", 10: "Compound"}

ARG_RE = re.compile(r"'((?:[^'\\]|\\.)*)'")
CALL_RE = re.compile(r"SelectMainEntryChanged\((.*?)\);", re.DOTALL)
COUNT_RE = re.compile(r"\s*\(\d+\)\s*$")
TEXTAREA_RE = re.compile(r'<textarea[^>]*id="translation"[^>]*>(.*?)</textarea>', re.DOTALL)
LABEL_RE = re.compile(r'<input[^>]*name="label"[^>]*value="([^"]*)"')

DELAY = 0.25
TIMEOUT = 120
RETRIES = 3


def _get(url: str, data: bytes | None = None) -> str:
    last: Exception | None = None
    for attempt in range(RETRIES):
        try:
            req = urllib.request.Request(url, data=data, headers=UA)
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return r.read().decode("utf-8", "replace")
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{url} failed after {RETRIES} attempts: {last}")


def parse_listing(page: str, sign_tag: int) -> list[dict]:
    """Pull (main_entry, variant_label, variant_id) out of the listing's onclick handlers.

    Signature: SelectMainEntryChanged(main, variantLabel, 6 image paths, id_Occurrence,
    id_SignBankVariant, asllvdFlag) — the variant id is argument index 9.
    """
    rows = []
    for call in CALL_RE.findall(page):
        args = [html.unescape(a).replace("\\'", "'") for a in ARG_RE.findall(call)]
        if len(args) < 11 or not args[9].isdigit():
            continue
        vid = int(args[9])
        label = COUNT_RE.sub("", args[1])          # "ABORTION (6)" -> "ABORTION"
        if vid == 0 or label in ("", "null"):      # placeholder rows in the dropdown
            continue
        rows.append({"main_entry": args[0], "variant_label": label,
                     "variant_id": vid, "sign_tag": sign_tag})
    return rows


def collect(out: Path) -> None:
    """Fetch the listing once per sign type and union the variant IDs."""
    merged: dict[int, dict] = {}
    for tag, name in SIGN_TAGS.items():
        body = urllib.parse.urlencode({"sign_tag": tag, "submit_action": "lookup"}).encode()
        rows = parse_listing(_get(LIST_URL, body), tag)
        new = sum(1 for r in rows if merged.setdefault(r["variant_id"], r) is r)
        print(f"tag {tag:>2} {name:<45} rows={len(rows):>6} new={new:>5} total={len(merged)}",
              flush=True)
        time.sleep(1.0)
    out.write_text(json.dumps(sorted(merged.values(), key=lambda r: r["variant_id"]), indent=1),
                   encoding="utf-8")
    print(f"\n{len(merged)} distinct variant ids -> {out}", flush=True)


def parse_translation(page: str, vid: int) -> dict:
    ta = TEXTAREA_RE.search(page)
    label = LABEL_RE.search(page)
    raw = html.unescape(ta.group(1)).strip() if ta else ""
    return {
        "variant_id": vid,
        "variant_label": html.unescape(label.group(1)).strip() if label else "",
        "related_english_words": [w.strip() for w in raw.split(",") if w.strip()],
        "raw": raw,
        "found": bool(ta),
    }


def harvest(variants_path: Path, out: Path) -> None:
    variants = json.loads(variants_path.read_text(encoding="utf-8"))
    done: set[int] = set()
    if out.exists():
        done = {json.loads(ln)["variant_id"]
                for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()}
        print(f"resuming: {len(done)} already harvested", flush=True)

    todo = [v for v in variants if v["variant_id"] not in done]
    print(f"{len(todo)} to fetch (of {len(variants)} total)", flush=True)

    with out.open("a", encoding="utf-8") as fh:
        for i, v in enumerate(todo, 1):
            rec = parse_translation(_get(TRANSLATION_URL.format(v["variant_id"])), v["variant_id"])
            rec["main_entry"] = v.get("main_entry", "")
            rec["sign_tag"] = v.get("sign_tag")
            # Variants with no translation record come back with a literal value="null" in the
            # hidden label field; fall back to the label the listing page gave us, so downstream
            # code can still tell WHICH signs these are (compound parts, classifiers, ...).
            if rec["variant_label"] in ("", "null"):
                rec["variant_label"] = v.get("variant_label", "")
                rec["no_translation_record"] = True
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 100 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
            time.sleep(DELAY)
    print(f"done -> {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true",
                    help="(re)build the variant-id list from the Sign Bank listing pages")
    ap.add_argument("--variants", default="variants.json")
    ap.add_argument("--out", default="translations.jsonl")
    args = ap.parse_args()
    if args.collect:
        collect(Path(args.variants))
    else:
        harvest(Path(args.variants), Path(args.out))


if __name__ == "__main__":
    main()
