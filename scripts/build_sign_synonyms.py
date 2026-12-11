"""Build the English -> playable-sign synonym file for the GenSL avatar's motion library.

For each common English word that the library has NO sign for (directly, by another form of the
word, or by a sense-marked entry), look up its WordNet synonyms in its most common senses and keep
the ones the library CAN play: automobile -> CAR, physician -> DOCTOR.

    pip install nltk wordfreq
    python -c "import nltk; nltk.download('wordnet')"
    python scripts/build_sign_synonyms.py --index <avatar>/pipeline/motion-assets/library/index.json \
        --out data/sign_library/synonyms.json

Licences: WordNet 3.0 (Princeton WordNet licence, permissive, commercial use allowed with notice);
wordfreq data (CC BY-SA 4.0) is used only to pick which words to cover, none of it is copied out.
The output depends on the current motion library, so rebuild it after the library changes. It is
written under data/ (gitignored) because it is a derived, regenerable file.

Only the first `--senses` senses of a word are used, and a synonym is kept only when that shared
sense is the synonym's own most common sense, so a rare or slang sense cannot pull in a wrong sign
(without that rule: guy -> CAT, question -> HEAD, son -> BOY). Synonyms are still approximations: the generator logs every swap, and SignIR
re-checks the meaning afterwards.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aslgloss.baseline.sign_library import FUNCTION_WORDS, SignLibrary


def wordnet_synonyms(word: str, senses: int, hypernyms: bool) -> list[str]:
    """Synonyms that share a sense with `word` AND for which that sense is their own most common
    one. The second condition stops slang and rare senses: "guy" shares a synset with "cat", but
    the common sense of "cat" is the animal, so CAT is not offered for "guy"."""
    from nltk.corpus import wordnet as wn
    out: list[str] = []
    for syn in wn.synsets(word)[:senses]:
        candidates = [lem.name() for lem in syn.lemmas()]
        if hypernyms and syn.pos() == "n":
            candidates += [lem.name() for h in syn.hypernyms()[:1] for lem in h.lemmas()]
        for name in candidates:
            if name.lower() == word:
                continue
            own = wn.synsets(name)
            if own and (own[0] == syn or own[0] in syn.hypernyms()):
                out.append(name.replace("_", " ").lower())
    return list(dict.fromkeys(out))


def build(library: SignLibrary, words: list[str], senses: int, hypernyms: bool, cap: int) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for w in words:
        if w in FUNCTION_WORDS or not w.isalpha() or library.lookup(w)[0]:
            continue
        found: list[str] = []
        for s in wordnet_synonyms(w, senses, hypernyms):
            glosses, how = library.lookup(s)
            if glosses and how == "direct":
                found.append(glosses[0])
        found = list(dict.fromkeys(found))[:cap]
        if found:
            out[w] = found
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", required=True, help="motion library index.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-words", type=int, default=30000, help="how many common English words to cover")
    ap.add_argument("--senses", type=int, default=2, help="WordNet senses per word to trust")
    ap.add_argument("--hypernyms", action="store_true", help="also allow one level up for nouns (poodle -> DOG)")
    ap.add_argument("--cap", type=int, default=3)
    a = ap.parse_args(argv)
    from wordfreq import top_n_list
    library = SignLibrary.from_motion_index(a.index)
    words = top_n_list("en", a.top_words)
    synonyms = build(library, words, a.senses, a.hypernyms, a.cap)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": {
        "built": datetime.now(UTC).date().isoformat(), "index": str(a.index), "library_glosses": len(library.glosses),
        "top_words": a.top_words, "senses": a.senses, "hypernyms": a.hypernyms,
        "source": "WordNet 3.0 via nltk; word list from wordfreq"}, "synonyms": synonyms},
        indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(synonyms)} words mapped to a playable sign -> {out}")


if __name__ == "__main__":
    main()
