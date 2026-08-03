"""Derive a word->gloss dictionary — from the ASLLRP corpus pairs, the real Sign Bank, or both.

Three sources (`--source`), the last two closing gap G5 (2026-07-29, once the Sign Bank CSVs
landed locally):

  - `corpus` (default, unchanged) — a CORPUS-DERIVED APPROXIMATION of the paper's 3,915-entry
    dictionary, built only from the example POOL (never the test set, to avoid leakage). Ceiling:
    only knows signs that happen to appear in our ~2,066-pair pool.
  - `signbank` — the AUTHORITATIVE source the paper itself used (Appendix B, Step 3): the real
    ASLLRP Sign Bank (ASLLVD + RIT exports), no pool ceiling. 3,756 distinct gloss labels — close
    to the paper's reported 3,915. See `src/aslgloss/data/signbank.py`.
  - `merged` — union of both: Sign Bank entries take priority for a word (real curated inventory
    beats a lexical-core coincidence in running text), pool entries fill in words the Sign Bank's
    stricter normalization or coverage misses. Highest coverage of the three.

  NOTE: a `gloss_dictionary.json` already existed in the copied data bundle with merged-source
  meta (source_pool + source_signbank) and higher coverage than `merged` reproduces here. That
  file's generating code is not present anywhere in this repo's tracked history, so it cannot be
  audited or reproduced — per this project's own rule ("a result without a manifest is not a
  result"), `merged` supersedes it as the code-backed, tested, reproducible artifact. See
  docs/decision_log.md 2026-07-29.

`--emit-placebo` (signbank/merged only) additionally writes a PLACEBO control: same keys, same
per-word candidate-list sizes, but each word's candidates are swapped for a different word's, via
a seeded derangement (no word keeps its own list). A prior session had already built exactly this
kind of control (`gloss_dictionary_placebo.json`, found in the bundle, undocumented origin) to
test whether a future BLEU gain from vocabulary injection is real lexical signal or merely
prompt-length verbosity — a sound design, reproduced here from tracked code.

Output: data/processed/asllrp/gloss_dictionary{,_signbank,_merged}.json (+ _placebo variant) —
same shape for every source:
    {
      "entries": { "<english_word>": ["<GLOSS>", ...] },   # ranked by frequency
      "vocab":   ["<GLOSS>", ...],                          # all gloss tokens seen, sorted
      "meta":    { ...provenance/coverage... }
    }

Every run prints coverage of the held-out test set's reference gloss tokens, i.e. the ceiling
that dictionary could offer if injected as a prompt glossary.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from aslgloss.data.signbank import load_signbank, load_signbank_translations

# ASLLRP gloss decorations to strip when reducing a gloss token to its lexical "core".
# (Spatial/reference/prosodic markers like IX-3p:i, SELF-3p:j, 5"pause" have NO English-word
#  core and are intentionally left uncovered — they are not text-derivable. See the report.)
_PREFIXES = ("fs-", "ns-", "#", "(1h)", "(2h)", "(2h)alt.", "DCL:", "BCL:", "ICL:", "SCL:")
_NONLEX = re.compile(r"^(IX|POSS|SELF|PART|DCL|BCL|ICL|SCL)\b|[:\"]|^\d")  # skip these tokens


def gloss_core(tok: str) -> str | None:
    """Reduce a gloss token to a lowercase lexical core, or None if it is non-lexical
    (spatial index, classifier, prosody, number-with-colon, etc.)."""
    t = tok
    for p in _PREFIXES:
        if t.startswith(p):
            t = t[len(p):]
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


def build_merged(pool: list[dict], top_k: int) -> tuple[dict, list[str], dict]:
    """Union pool-derived and Sign Bank word->gloss entries.

    Sign Bank wins ties (it is the paper's actual authority; a pool lexical-core match is a
    weaker, corpus-frequency-based coincidence), pool entries fill in words Sign Bank's
    normalization or coverage misses. Returns (entries, vocab, source_meta) — source_meta keeps
    both sub-sources' own stats visible, mirroring the shape of the pre-existing (unreproducible)
    bundle artifact this supersedes.
    """
    pool_word2gloss, pool_gloss_freq = build(pool)
    signbank = load_signbank()

    entries: dict[str, list[str]] = {
        w: [g for g, _ in cnt.most_common(top_k)] for w, cnt in pool_word2gloss.items()
    }
    entries.update({w: labels[:top_k] for w, labels in signbank["entries"].items()})  # signbank wins
    vocab = sorted(set(pool_gloss_freq) | set(signbank["vocab"]))

    source_meta = {
        "source": "MERGED (Sign Bank authoritative; pool fills words Sign Bank's normalizer misses)",
        "source_pool": {
            "what": "CORPUS-DERIVED from the example pool only (leakage-guarded)",
            "pool_pairs": len(pool),
            "n_word_entries": len(pool_word2gloss),
            "n_gloss_labels": len(pool_gloss_freq),
        },
        "source_signbank": signbank["meta"],
    }
    return entries, vocab, source_meta


def build_merged_plus_translations(pool: list[dict], top_k: int) -> tuple[dict, list[str], dict]:
    """`merged`, plus the Sign Bank's "Related English Words" field.

    Deliberately built as `merged` + ONE addition so that comparing this against `asllrp_dict`
    (which uses `merged`) isolates the translation field as the single variable. Precedence:
    Sign Bank labels and pool entries keep their existing ranking for words they already cover;
    translations only EXTEND a word's candidate list (appended, deduplicated) and supply words
    neither source had. Appending rather than prepending matters — the existing sources rank by
    real frequency, and demoting them would confound "new words" with "reordered candidates".

    Raises if the harvest has not been run: silently falling back to `merged` would produce a
    file that claims to be the translations arm while being byte-identical to the control.
    """
    entries, vocab, source_meta = build_merged(pool, top_k)
    tr = load_signbank_translations()
    if tr is None:
        raise SystemExit(
            "No signbank_translations_*.lexical.json in data/signbank/. Run:\n"
            "  python scripts/harvest_signbank_translations.py --collect --variants variants.json\n"
            "  python scripts/harvest_signbank_translations.py --variants variants.json "
            "--out translations.jsonl\n"
            "  python scripts/build_signbank_translations.py --harvest translations.jsonl")

    added_words = 0
    for word, labels in tr["entries"].items():
        if word in entries:
            existing = entries[word]
            entries[word] = (existing + [x for x in labels if x not in existing])[:top_k]
        else:
            entries[word] = labels[:top_k]
            added_words += 1

    source_meta = {
        **source_meta,
        "source": "MERGED + Sign Bank 'Related English Words' (the translation field absent from "
                  "every CSV export) — one-variable ablation against the `merged` dictionary",
        "source_translations": {**tr["meta"], "new_words_added": added_words},
    }
    return entries, sorted(set(vocab) | set(tr["vocab"])), source_meta


def build_placebo(entries: dict, seed: int = 13) -> dict:
    """A null-model control: same keys as `entries`, and — for any word whose candidate-list
    LENGTH is shared by at least one other word — the same list length too, but every word's
    candidate list is swapped for a DIFFERENT word's, via a seeded derangement (no word ever
    keeps its own real mapping). Deranging WITHIN same-length buckets (rather than across the
    whole vocabulary) is what preserves per-word prompt-token weight; at real dictionary scale
    (thousands of words, list length capped at `top_k` — so only a handful of buckets, each with
    hundreds+ of members) every bucket has a same-length partner. A bucket with no partner (only
    possible on tiny/synthetic input) falls back to a whole-vocabulary derangement for just that
    bucket, so the function always terminates — but then loses the length guarantee for those
    words. Deterministic for reproducibility. Use to test whether a prompt-glossary BLEU gain is
    real lexical signal or just prompt-length verbosity — mirrors a control a prior (undocumented)
    session had already anticipated; see the module docstring.
    """
    rng = random.Random(seed)

    def _derange(words: list[str]) -> dict[str, str]:
        if len(words) < 2:
            return {w: w for w in words}
        perm = words[:]
        while True:
            rng.shuffle(perm)
            if all(w != p for w, p in zip(words, perm)):
                return dict(zip(words, perm))

    by_length: dict[int, list[str]] = defaultdict(list)
    for w, labels in entries.items():
        by_length[len(labels)].append(w)

    mapping: dict[str, str] = {}
    for words in by_length.values():
        words = sorted(words)
        if len(words) >= 2:
            mapping.update(_derange(words))

    # Words left unmapped (singleton-length buckets) borrow from ANY other word in the whole
    # dictionary — not just other leftovers, which could itself be a singleton of one and leave
    # a word mapped to itself. Loses the length guarantee for these words only.
    all_words = sorted(entries)
    for w in all_words:
        if w in mapping:
            continue
        donors = [x for x in all_words if x != w]
        mapping[w] = rng.choice(donors) if donors else w   # only equals w if it's the sole entry

    return {w: entries[mapping[w]] for w in sorted(entries)}


def _test_coverage(test: list[dict], entries: dict, vocab_freq: Counter) -> dict:
    """Coverage of the held-out test references against a built {entries, vocab_freq} pair —
    the ceiling a prompt glossary could offer, and how much of the reference is out of reach
    of ANY text-derived dictionary (non-lexical spatial/prosodic notation)."""
    covered_words = set(entries)
    test_words = Counter(w.lower() for r in test for w in _WORD.findall(r["text"]))
    word_cov = sum(c for w, c in test_words.items() if w in covered_words) / max(sum(test_words.values()), 1)

    ref_tokens = Counter(t for r in test for t in r["gloss"].split())
    ref_lex = {t: c for t, c in ref_tokens.items() if gloss_core(t)}      # lexical ref tokens only
    ref_lex_in_vocab = sum(c for t, c in ref_lex.items() if t in vocab_freq)
    lex_cov = ref_lex_in_vocab / max(sum(ref_lex.values()), 1)
    nonlex_share = 1 - sum(ref_lex.values()) / max(sum(ref_tokens.values()), 1)
    return {
        "test_input_word_coverage": round(word_cov, 3),
        "test_ref_lexical_token_coverage": round(lex_cov, 3),
        "test_ref_nonlexical_share": round(nonlex_share, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source",
                    choices=["corpus", "signbank", "merged", "merged_translations"],
                    default="corpus",
                    help="corpus = pool-derived approximation (default, unchanged); "
                         "signbank = the real ASLLRP Sign Bank (gap G5); "
                         "merged = union, Sign Bank wins ties; "
                         "merged_translations = merged + the harvested 'Related English Words' "
                         "field (one-variable ablation against merged)")
    ap.add_argument("--data-dir", default="data/processed/asllrp")
    ap.add_argument("--top-k", type=int, default=3, help="max gloss candidates kept per word")
    ap.add_argument("--emit-placebo", action="store_true",
                    help="also write a deranged null-model control (signbank/merged only)")
    args = ap.parse_args()
    d = Path(args.data_dir)
    test = [json.loads(ln) for ln in (d / "test.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    pool = [json.loads(ln) for ln in (d / "example_pool.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    if args.source == "signbank":
        signbank = load_signbank()
        entries = {w: g[: args.top_k] for w, g in signbank["entries"].items()}
        vocab = signbank["vocab"]                             # full label set, incl. words with no core match
        meta = {**signbank["meta"], **_test_coverage(test, entries, Counter(vocab))}
        out_path = d / "gloss_dictionary_signbank.json"
    elif args.source in ("merged", "merged_translations"):
        builder = build_merged if args.source == "merged" else build_merged_plus_translations
        entries, vocab, source_meta = builder(pool, args.top_k)
        meta = {
            **source_meta,
            "n_word_entries": len(entries),
            "n_gloss_vocab": len(vocab),
            **_test_coverage(test, entries, Counter(vocab)),
        }
        out_path = d / f"gloss_dictionary_{args.source}.json"
    else:
        word2gloss, gloss_freq = build(pool)
        entries = {
            w: [g for g, _ in cnt.most_common(args.top_k)]
            for w, cnt in sorted(word2gloss.items())
        }
        vocab = sorted(gloss_freq)
        meta = {
            "source": "CORPUS-DERIVED APPROXIMATION (pool only) — NOT the ASLLRP Sign Bank",
            "pool_pairs": len(pool),
            "n_word_entries": len(entries),
            "n_gloss_vocab": len(vocab),
            **_test_coverage(test, entries, gloss_freq),
        }
        out_path = d / "gloss_dictionary.json"

    out = {"entries": entries, "vocab": vocab, "meta": meta}
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(json.dumps(meta, indent=2))
    print(f"\n-> {out_path}")
    print("\nInterpretation:")
    print(f"  * {meta['n_word_entries']} word->gloss entries, {meta['n_gloss_vocab']} total gloss labels.")
    print(f"  * {meta['test_input_word_coverage']:.0%} of test-input words have a dictionary entry "
          f"(prompt-glossary reach).")
    print(f"  * {meta['test_ref_lexical_token_coverage']:.0%} of *lexical* reference gloss tokens are "
          f"in this vocab;")
    print(f"    but {meta['test_ref_nonlexical_share']:.0%} of reference tokens are NON-lexical "
          f"(IX-/SELF-/prosody) and")
    print("    are not text-derivable from any dictionary — the BLEU ceiling this cannot lift.")

    if args.emit_placebo and args.source in ("signbank", "merged", "merged_translations"):
        placebo_entries = build_placebo(entries)
        placebo_meta = {**meta, "PLACEBO": "CONTROL ONLY — word->gloss mapping is DERANGED "
                        "(every word carries a DIFFERENT word's real candidates, same list "
                        "sizes). Never report this as a dictionary result; it exists to test "
                        "whether a prompt-glossary BLEU gain is lexical or merely prompt-length "
                        "verbosity."}
        placebo_out = {"entries": placebo_entries, "vocab": vocab, "meta": placebo_meta}
        placebo_path = out_path.with_name(out_path.stem + "_placebo.json")
        placebo_path.write_text(json.dumps(placebo_out, indent=1), encoding="utf-8")
        print(f"\nPlacebo control -> {placebo_path} (same shape, deranged mapping, seed=13)")


if __name__ == "__main__":
    main()
