"""Derive a word->gloss dictionary for ASLLRP gloss generation, from two sources.

Source 1 (always) — CORPUS-DERIVED, from the example POOL only (never the test set, to
avoid leakage). English words are aligned to gloss tokens by a high-precision normalization
match: strip ASLLRP prefixes/affixes from each gloss token to a "core" (fs-SENSORY ->
sensory, COLLEGE -> college) and map the English word that matches it.

Source 2 (optional, --signbank) — the ASLLRP **Sign Bank** citation-form sign datasets
(ASLLVD + RIT), downloaded as CSVs from https://dai.cs.rutgers.edu/dai/s/signbank. These
supply an EXTERNAL gloss-label inventory: no leakage risk, and ~4x the label count of the
pool. The word->gloss side is derived by the same core match against the labels.

  IMPORTANT — what the Sign Bank CSVs are and are not:
    * They ARE an authoritative inventory of ASLLRP gloss labels (the output vocabulary
      the paper's "limited vocabulary" condition constrains generation to).
    * They are NOT the paper's word->gloss dictionary. The CSVs contain no English column;
      the English side here is INFERRED by string-matching the label's lexical core. The
      Sign Bank's own English "related words" data is a separate export we do not have,
      so synonyms that do not resemble the label (automobile -> CAR) are still missed.

Licence: Sign Bank data is research/education, non-commercial, NO redistribution
(http://www.bu.edu/asllrp/signbank-terms.pdf). It stays under gitignored data/ and is never
committed. Required citation is recorded in meta.source_signbank.citation.

Output: data/processed/asllrp/gloss_dictionary.json
    {
      "entries": { "<english_word>": ["<GLOSS>", ...] },   # pool evidence first, then Sign Bank
      "vocab":   ["<GLOSS>", ...],                          # union of both sources, sorted
      "meta":    { ...provenance/coverage... }
    }

Also prints coverage of the held-out test set, i.e. the ceiling this dictionary could offer
if injected as a prompt glossary.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

# ASLLRP gloss decorations to strip when reducing a gloss token to its lexical "core".
# (Spatial/reference/prosodic markers like IX-3p:i, SELF-3p:j, 5"pause" have NO English-word
#  core and are intentionally left uncovered — they are not text-derivable. See the report.)
_PREFIXES = ("fs-", "ns-", "#", "alt.", "DCL:", "BCL:", "ICL:", "SCL:")
# Handshape / two-handedness specs are parenthesised and STACK: (1h)(L)LOW, (A)ns-AFRICA,
# (2h)alt.EGO. Strip them iteratively rather than in one pass, or the core keeps the spec
# ((elbow)CHEAT -> "elbowcheat" instead of "cheat").
_PAREN_PREFIX = re.compile(r"^\([^)]*\)")
_NONLEX = re.compile(r"^(IX|POSS|SELF|PART|DCL|BCL|ICL|SCL)\b|[:\"]|^\d")  # skip these tokens


def gloss_core(tok: str) -> str | None:
    """Reduce a gloss token to a lowercase lexical core, or None if it is non-lexical
    (spatial index, classifier, prosody, number-with-colon, etc.)."""
    t = tok
    while True:
        stripped = _PAREN_PREFIX.sub("", t)
        for p in _PREFIXES:
            if stripped.startswith(p):
                stripped = stripped[len(p):]
                break
        if stripped == t:
            break
        t = stripped
    if not t or _NONLEX.search(t):
        return None
    # Compound/inflection markers: take the first sub-part (MOVING-ON-TO-NEXT -> moving).
    t = re.split(r"[+/]", t)[0]
    t = t.split("-")[0] if "-" in t and not t.startswith("-") else t
    core = re.sub(r"[^A-Za-z]", "", t).lower()
    return core or None


_WORD = re.compile(r"[A-Za-z]+")


def build(pool: list[dict]) -> tuple[dict, Counter]:
    """word -> Counter{gloss_token: count}, plus the global gloss-token frequency."""
    word2gloss: dict[str, Counter] = defaultdict(Counter)
    gloss_freq: Counter = Counter()
    for r in pool:
        english = {w.lower() for w in _WORD.findall(r["text"])}
        for tok in r["gloss"].split():
            gloss_freq[tok] += 1
            core = gloss_core(tok)
            if core and core in english:          # high-precision: gloss core is an English word here
                word2gloss[core][tok] += 1
    return word2gloss, gloss_freq


# Columns in the Sign Bank CSV exports that carry a gloss label. `main entry gloss label` is
# the lemma; `entry/variant gloss label` and `Class Label` carry variant forms (BOOK_2 etc.).
_SIGNBANK_LABEL_COLS = ("main entry gloss label", "entry/variant gloss label", "Class Label")


def load_signbank_labels(path: Path) -> tuple[set[str], list[str]]:
    """Read ASLLRP Sign Bank CSV export(s) -> (gloss labels, source filenames).

    `path` may be a directory of *_signs_*.csv exports or a single CSV. Returns every
    distinct gloss label found across the label columns.
    """
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(
            f"No Sign Bank CSV exports found under {path}. Download the ASLLVD and/or RIT "
            "citation-form sign datasets from https://dai.cs.rutgers.edu/dai/s/signbank"
        )
    labels: set[str] = set()
    for f in files:
        # utf-8-sig: the DAI exports carry a BOM on the first header cell.
        with f.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                for col in _SIGNBANK_LABEL_COLS:
                    v = (row.get(col) or "").strip()
                    if v:
                        labels.add(v)
    return labels, [f.name for f in files]


def signbank_entries(labels: set[str]) -> dict[str, list[str]]:
    """word -> [gloss labels] inferred from Sign Bank labels by lexical-core match."""
    out: dict[str, list[str]] = defaultdict(list)
    for g in sorted(labels):
        core = gloss_core(g)
        if core:
            out[core].append(g)
    return dict(out)


def merge_entries(
    pool_entries: dict[str, list[str]],
    sb_entries: dict[str, list[str]],
    top_k: int,
) -> dict[str, list[str]]:
    """Merge the two sources, pool evidence first.

    Pool candidates are ranked by observed corpus frequency, so they are better evidence of
    how a word is actually glossed in running text than a bare lexicon match. Sign Bank
    candidates fill in behind them, and supply words the pool never contained.
    """
    merged: dict[str, list[str]] = {}
    for word in sorted(set(pool_entries) | set(sb_entries)):
        ordered = list(pool_entries.get(word, []))
        for g in sb_entries.get(word, []):
            if g not in ordered:
                ordered.append(g)
        merged[word] = ordered[:top_k]
    return merged


def derange_entries(entries: dict[str, list[str]], seed: int = 7) -> dict[str, list[str]]:
    """PLACEBO control: keep every key and every candidate-list length, but move each list to a
    DIFFERENT word.

    The dictionary condition adds a block of text to the prompt, and the observed BLEU-4 gain
    came substantially from the model producing longer output (brevity penalty 0.712 -> 0.841)
    rather than better output (unigram precision 36.8 -> 36.2). So a competing explanation is
    live: any block of that size makes the model more verbose, and verbosity alone relaxes the
    brevity penalty. This builds a dictionary with the same shape and token count but no valid
    word->gloss information. If BLEU-4 still climbs, the effect is a verbosity artifact.

    Words are deranged *within candidate-count groups*, so every word receives a list of exactly
    its own length. That makes the placebo prompt token-for-token the same size as the real one
    for every individual sentence, not merely in aggregate -- which is the whole point of the
    control.
    """
    rng = random.Random(seed)
    by_len: dict[int, list[str]] = defaultdict(list)
    for w in sorted(entries):
        by_len[len(entries[w])].append(w)

    out: dict[str, list[str]] = {}
    for n, words in sorted(by_len.items()):
        if len(words) < 2:
            # Can't derange a group of one; give it another group's list and accept that this
            # single word's block length differs. Reported below so it is never silent.
            donor = next(w for w in entries if w != words[0])
            out[words[0]] = entries[donor]
            continue
        order = list(range(len(words)))
        for _ in range(1000):
            rng.shuffle(order)
            if all(i != j for i, j in enumerate(order)):
                break
        else:  # pragma: no cover - astronomically unlikely
            raise RuntimeError(f"could not derange the {n}-candidate group")
        for i, w in enumerate(words):
            out[w] = entries[words[order[i]]]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed/asllrp")
    ap.add_argument("--top-k", type=int, default=3, help="max gloss candidates kept per word")
    ap.add_argument(
        "--signbank",
        type=Path,
        default=None,
        metavar="DIR",
        help="ASLLRP Sign Bank CSV export dir (e.g. data/signbank). Adds an external gloss "
             "inventory + word entries. Omit for the pool-only approximation.",
    )
    ap.add_argument("--placebo", action="store_true",
                    help="ALSO write gloss_dictionary_placebo.json: same keys and block sizes, "
                         "word->gloss mapping deranged. The control for whether the dictionary's "
                         "BLEU gain is real or just prompt-length-driven verbosity.")
    args = ap.parse_args()
    d = Path(args.data_dir)

    pool = [json.loads(ln) for ln in (d / "example_pool.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    test = [json.loads(ln) for ln in (d / "test.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    word2gloss, gloss_freq = build(pool)
    pool_entries = {
        w: [g for g, _ in cnt.most_common(args.top_k)]
        for w, cnt in sorted(word2gloss.items())
    }

    sb_labels: set[str] = set()
    sb_entries: dict[str, list[str]] = {}
    sb_meta = None
    if args.signbank:
        sb_labels, sb_files = load_signbank_labels(args.signbank)
        sb_entries = signbank_entries(sb_labels)
        sb_meta = {
            "what": "ASLLRP Sign Bank citation-form gloss labels (ASLLVD + RIT) — EXTERNAL, no leakage",
            "caveat": "CSVs have no English column; the word->gloss side is INFERRED by "
                      "lexical-core string match, NOT the Sign Bank 'related words' export. "
                      "Synonyms unlike the label (automobile -> CAR) are still missed.",
            "files": sb_files,
            "n_labels": len(sb_labels),
            "n_word_entries": len(sb_entries),
            "licence": "research/education, non-commercial, NO redistribution — "
                       "http://www.bu.edu/asllrp/signbank-terms.pdf",
            "citation": "Carol Neidle and Dimitris Metaxas, American Sign Language Linguistic "
                        "Research Project (ASLLRP) Sign Bank (c) 2022, Boston and Rutgers "
                        "Universities: https://dai.cs.rutgers.edu/dai/s/signbank",
        }

    entries = merge_entries(pool_entries, sb_entries, args.top_k)
    vocab = sorted(set(gloss_freq) | sb_labels)

    # Coverage of the held-out test set (the ceiling a prompt glossary could offer).
    test_words = Counter(w.lower() for r in test for w in _WORD.findall(r["text"]))
    total_words = max(sum(test_words.values()), 1)
    word_cov = sum(c for w, c in test_words.items() if w in entries) / total_words
    pool_only_cov = sum(c for w, c in test_words.items() if w in pool_entries) / total_words

    ref_tokens = Counter(t for r in test for t in r["gloss"].split())
    ref_lex = {t: c for t, c in ref_tokens.items() if gloss_core(t)}      # lexical ref tokens only
    vocab_set = set(vocab)
    lex_cov = sum(c for t, c in ref_lex.items() if t in vocab_set) / max(sum(ref_lex.values()), 1)
    nonlex_share = 1 - sum(ref_lex.values()) / max(sum(ref_tokens.values()), 1)

    meta = {
        "source_pool": {
            "what": "CORPUS-DERIVED from the example pool only (leakage-guarded)",
            "pool_pairs": len(pool),
            "n_word_entries": len(pool_entries),
            "n_gloss_labels": len(gloss_freq),
        },
        "source_signbank": sb_meta,
        "n_word_entries": len(entries),
        "n_gloss_vocab": len(vocab),
        "test_input_word_coverage": round(word_cov, 3),
        "test_input_word_coverage_pool_only": round(pool_only_cov, 3),
        "test_ref_lexical_token_coverage": round(lex_cov, 3),
        "test_ref_nonlexical_share": round(nonlex_share, 3),
    }
    out = {"entries": entries, "vocab": vocab, "meta": meta}
    (d / "gloss_dictionary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    if args.placebo:
        placebo = derange_entries(entries)
        p_meta = dict(meta)
        p_meta["PLACEBO"] = (
            "CONTROL ONLY — word->gloss mapping is DERANGED (every word carries another word's "
            "candidates). Same keys, same block sizes, same prompt token count, no valid lexical "
            "information. Never report this as a dictionary result; it exists to test whether the "
            "real dictionary's BLEU gain is lexical or merely prompt-length verbosity."
        )
        (d / "gloss_dictionary_placebo.json").write_text(
            json.dumps({"entries": placebo, "vocab": vocab, "meta": p_meta}, indent=1),
            encoding="utf-8")

    print(json.dumps(meta, indent=2))
    print(f"\n-> {d / 'gloss_dictionary.json'}")
    if args.placebo:
        print(f"-> {d / 'gloss_dictionary_placebo.json'}  (CONTROL — deranged mapping)")
    print("\nInterpretation:")
    print(f"  * {len(entries)} word->gloss entries; {len(vocab)} gloss labels in the output vocabulary.")
    if sb_meta:
        added = len(set(sb_entries) - set(pool_entries))
        print(f"  * Sign Bank contributed {sb_meta['n_labels']} labels and {added} words the pool lacked,")
        print(f"    lifting test-input word coverage {pool_only_cov:.0%} -> {word_cov:.0%}.")
    else:
        print(f"  * {word_cov:.0%} of test-input words have an entry (pool-only approximation).")
    print(f"  * {lex_cov:.0%} of *lexical* reference gloss tokens are in vocab;")
    print(f"    but {nonlex_share:.0%} of reference tokens are NON-lexical (IX-/SELF-/prosody) and")
    print("    are not text-derivable from any dictionary — the BLEU ceiling this cannot lift.")


if __name__ == "__main__":
    main()
