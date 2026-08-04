"""ASLLRP Sign Bank loader — the paper's AUTHORITATIVE word->gloss dictionary source (gap G5).

Zhang et al. build their 3,915-entry word->gloss dictionary from the Sign Bank, NOT from their
sentence-gloss pairs (Appendix B, Step 3) — see docs/primary_source_findings.md §4. Until now we
only had a CORPUS-DERIVED APPROXIMATION (scripts/build_gloss_dictionary.py, default path): a
vocabulary inferred from the ~2,066 pairs in our example pool, which can only ever know about
signs that happen to appear in that pool. The Sign Bank itself — ASLLVD + RIT exports, ASLLRP's
real sign inventory — has no such ceiling. Loading it here: **3,756 distinct gloss labels**, a
close match to the paper's reported 3,915 (their count reflects their own cleaning pass, which we
do not reproduce) — a strong sanity check that this is the right authoritative source.

Sign Bank labels use a RICHER prefix convention than sentence-level ASLLRP gloss: 62 distinct
leading parenthetical handshape descriptors were observed here ("(elbow)", "(nd-flat-O)",
"(bent-1)", ...), not just the fixed (1h)/(2h) pair `baseline/vocab.py` and
`data/asllrp_clean.py` handle. `signbank_core()` below is a SEPARATE normalization function for
this reason — reusing `build_gloss_dictionary.py`'s `gloss_core()` unchanged would leave
descriptors like "(elbow)" stuck to the front of the core ("elbowcheat" instead of "cheat"),
because that function's final non-alpha strip only removes non-letter characters, and "elbow" is
letters.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..config import ROOT

SIGNBANK_DIR = ROOT / "data" / "signbank"
SIGNBANK_FILES = (
    SIGNBANK_DIR / "asllvd_signs_2024_06_27.csv",
    SIGNBANK_DIR / "rit_signs_2024_06_27.csv",
)

# Both exports carry the sign label under these two columns; "entry/variant" captures alternate
# forms of the same lexeme ("(elbow)CHEAT" alongside "(1)CHEAT") — both are real, distinct signs.
_LABEL_COLUMNS = ("main entry gloss label", "entry/variant gloss label")

_LEADING_PAREN_RE = re.compile(r"^\([^)]*\)")
_PREFIXES = ("ns-", "#")
_NONLEX_RE = re.compile(r'^(IX|POSS|SELF|PART|DCL|BCL|ICL|SCL)\b|[:"]|^\d')
_VARIANT_SUFFIX_RE = re.compile(r"_\d+$")   # TOTAL_2 -> TOTAL (numbered variant of the same word)
_FS_LETTERS_RE = re.compile(r"^fs-([A-Za-z](?:-[A-Za-z])*)$")  # fs-J-O-H-N: hyphens JOIN letters


def signbank_core(label: str) -> str | None:
    """Reduce a Sign Bank gloss label to a lowercase lexical core, or None if non-lexical
    (spatial index, classifier, prosody — same non-lexical categories `gloss_core` excludes).

    Order matters: strip ALL leading parenthetical groups first (a label can carry more than
    one); handle letter-by-letter fingerspelling (`fs-J-O-H-N`) BEFORE the generic hyphen rule,
    since its hyphens JOIN letters rather than separating words — the opposite of every other use
    of "-" in this notation; then known prefixes, the numbered-variant suffix, the first
    alternate/compound part, and the first segment of a hyphenated multiword sign (same
    approximation `gloss_core` in build_gloss_dictionary.py makes for ordinary compounds).
    """
    t = label
    while True:
        stripped = _LEADING_PAREN_RE.sub("", t)
        if stripped == t:
            break
        t = stripped
    m = _FS_LETTERS_RE.match(t)
    if m:
        return m.group(1).replace("-", "").lower() or None
    for p in _PREFIXES:
        if t.startswith(p):
            t = t[len(p):]
    if not t or _NONLEX_RE.search(t):
        return None
    t = _VARIANT_SUFFIX_RE.sub("", t)
    t = re.split(r"[+/]", t)[0]          # NOW+DAY -> NOW, ADVISE/INFLUENCE -> ADVISE
    if "-" in t and not t.startswith("-"):
        t = t.split("-")[0]              # multiword lexicalized signs: BLUSH-BRUSH -> BLUSH
    core = re.sub(r"[^A-Za-z]", "", t).lower()
    return core or None


# --------------------------------------------------------------------------------------
# "Related English Words" — the translation field the CSV exports do not carry (2026-08-03)
# --------------------------------------------------------------------------------------

# The harvested master file: one row per Sign Bank variant, from the DAI web interface's
# `translation?id=<id_SignBankVariant>` field. This is the field Zhang et al. Appendix B.1
# Step 3 built their dictionary from ("isolated signs along with their corresponding
# English-based glosses AND TRANSLATIONS"), and it is why they could map "ask, inquire,
# query, question" all onto ASK while a label-only reading gets just "ask".
TRANSLATIONS_RAW = SIGNBANK_DIR / "signbank_translations_raw_2026_08_02.jsonl"

_PARENTHETICAL_RE = re.compile(r"\([^)]*\)")


def english_keys(phrase: str) -> list[str]:
    """Single-word lookup keys for one 'Related English Words' entry.

    ASLLRP wrote this field in its own words, so ~23% of entries are phrases ("air
    conditioner", "all of them") and a few carry parentheticals. Splitting a phrase and letting
    each token inherit the whole phrase's glosses is DELIBERATELY LOSSY -- "air" alone does not
    mean the AC sign -- but it is what makes the dictionary usable as a per-word lookup, and it
    only ever ADDS candidates to a prompt hint, never removes a correct one. Keep the raw phrase
    (see the .csv artifact) when you need what ASLLRP actually wrote.
    """
    cleaned = _PARENTHETICAL_RE.sub(" ", phrase.lower())
    return [t for t in re.findall(r"[a-z]+(?:'[a-z]+)?", cleaned) if t]


def load_signbank_translations(path=TRANSLATIONS_RAW) -> dict[str, list[str]]:
    """Read the harvested translation field into {english word: [gloss labels]}.

    Labels are ranked by how many distinct English words point at them, so the most general
    sense of a word comes first -- `ask` yields ASK before REQUEST.

    Rows whose `related_english_words` is empty are skipped and are EXPECTED, not failures:
    classifiers, name signs, fingerspelled loans and spatial indices have no standalone English
    equivalent (809 of 6,581 rows in the 2026-08-02 harvest, categorised in its .meta.json).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. This is the harvested Sign Bank translation field; it is "
            "gitignored and non-redistributable, so it must be copied in from your own data "
            "bundle. See docs/decision_log.md 2026-08-03."
        )
    word2labels: dict[str, Counter] = defaultdict(Counter)
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            label = (row.get("variant_label") or "").strip()
            if not label:
                continue
            for phrase in row.get("related_english_words") or []:
                for key in english_keys(phrase):
                    word2labels[key][label] += 1
    return {w: [lbl for lbl, _ in cnt.most_common()] for w, cnt in sorted(word2labels.items())}


def _iter_labels(paths=SIGNBANK_FILES):
    for path in paths:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                for col in _LABEL_COLUMNS:
                    label = (row.get(col) or "").strip()
                    if label:
                        yield label


def load_signbank(paths=SIGNBANK_FILES) -> dict:
    """Load the Sign Bank into the SAME {entries, vocab, meta} shape
    `scripts/build_gloss_dictionary.py`'s corpus-derived path already emits, so downstream code
    (`baseline/vocab.py`, any future prompt glossary) doesn't care which source built the file.

    `entries[word]` is ranked by how often that gloss label appears in the Sign Bank (a rough
    frequency proxy, not corpus frequency — the Sign Bank is a sign inventory, not running text).
    """
    label_freq = Counter(_iter_labels(paths))
    word2labels: dict[str, Counter] = defaultdict(Counter)
    for label, count in label_freq.items():
        core = signbank_core(label)
        if core:
            word2labels[core][label] += count
    entries = {w: [lbl for lbl, _ in cnt.most_common()] for w, cnt in sorted(word2labels.items())}
    vocab = sorted(label_freq)
    meta = {
        "source": "AUTHORITATIVE (ASLLRP Sign Bank: ASLLVD + RIT exports) — see data module docstring",
        "n_gloss_vocab": len(vocab),
        "n_word_entries": len(entries),
        "files": [str(Path(p).name) for p in paths],
        "licence": "research/education, non-commercial, NO redistribution — "
                   "http://www.bu.edu/asllrp/signbank-terms.pdf",
        "citation": "Carol Neidle and Dimitris Metaxas, American Sign Language Linguistic "
                    "Research Project (ASLLRP) Sign Bank (c) 2022, Boston and Rutgers "
                    "Universities: https://dai.cs.rutgers.edu/dai/s/signbank",
    }
    return {"entries": entries, "vocab": vocab, "meta": meta}
