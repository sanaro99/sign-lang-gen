"""Citation-form snap: force generated gloss tokens onto the dictionary's exact citation form.

Diagnosed lever (docs/decision_log.md, 2026-07-31 oracle-ceiling entry): the achievable BLEU-4
ceiling on ASLLRP is 0.435, not ~0.05, and 62-66% of the reference tokens current runs miss are
ordinary LEXICAL signs, not exotic notation -- recall on those nearly doubles once ASLLRP's
citation-form decoration is stripped from both sides for scoring. But that stripping only helps
the secondary "reachable-token" metric; raw BLEU-4 (the metric that's actually comparable across
runs) still requires the exact surface form. The existing `glossary` mechanism (gloss.py) only
SOFT-HINTS candidate glosses in the prompt -- the model is free to ignore the hint or emit a bare
lexical form ("WHY") instead of the dictionary's decorated citation form ("(25)WHY"). This module
is the HARD version: a post-hoc rewrite that snaps each generated token to its dictionary citation
form whenever the two share a lexical core, so the model's word CHOICE is preserved but its
surface FORM is forced to match what the dictionary says ASLLRP actually uses.

Not true constrained decoding -- neither the Ollama nor the OpenAI/Azure chat-completions
endpoints this project talks to expose token-level grammar constraints. A post-hoc snap is the
practical approximation: it can only rewrite a token the model already chose the right lexical
core for; it cannot invent a sign the model never produced, and it cannot fix a wrong WORD choice,
only a wrong surface FORM of the right word. That is a real limitation, not a design accident.

It is also a real risk, not just a limitation: `signbank_core` collapses homonyms and
part-of-speech variants to the same core (e.g. two distinct citation forms that happen to share a
root), so a snap can occasionally rewrite a token to the WRONG sign that merely looks related.
This is exactly why this module ships behind an opt-in config flag and is validated with a paired
bootstrap comparison (see docs/decision_log.md's own convention) before being reported or relied
upon -- it is not assumed to help.
"""
from __future__ import annotations

from collections import Counter

from ..data.signbank import signbank_core


def build_citation_form_index(entries: dict[str, list[str]]) -> dict[str, str]:
    """`entries` (a `gloss_dictionary.json`'s word -> ranked candidate-glosses field) -> a
    lexical-core -> single preferred citation-form gloss token.

    A core can be reachable from more than one word's candidate list (e.g. "why" and "reason"
    both ranking "(25)WHY" first). Each word's candidates are weighted by inverse rank (a word's
    top choice counts more than its 5th), and votes for the same surface form accumulate across
    words -- the most cross-word-attested citation form wins for that core, on the theory that
    agreement across independent words is less noisy than any single word's ranking.
    """
    votes: dict[str, Counter] = {}
    for candidates in entries.values():
        for rank, tok in enumerate(candidates):
            core = signbank_core(tok)
            if core is None:
                continue
            votes.setdefault(core, Counter())[tok] += 1.0 / (rank + 1)
    return {core: counter.most_common(1)[0][0] for core, counter in votes.items()}


def snap_hypothesis(hypothesis: str, citation_index: dict[str, str]) -> tuple[str, int]:
    """Rewrite each token of a generated gloss to its dictionary citation form when the token's
    lexical core is in `citation_index` and the surface form doesn't already match.

    Tokens with no lexical core (IX-, POSS-, numeric loci, punctuation, fs- fingerspelling) pass
    through unchanged -- `signbank_core` returns None for exactly these categories, by design:
    there is no English-derivable citation form to snap them to. The constraint is corpus-wide
    (any lexical sign the dictionary knows), not limited to the sentence's per-word glossary hint
    -- the model sometimes reaches for a correct-but-differently-decorated synonym the hint never
    listed for this sentence.

    Returns (rewritten_gloss, n_tokens_changed) so callers can record the snap rate -- a run's own
    summary should never lose visibility into how much of its output was generated vs.
    mechanically rewritten (this project's "a result without a manifest is not a result" rule).
    """
    out = []
    changed = 0
    for tok in hypothesis.split():
        core = signbank_core(tok)
        preferred = citation_index.get(core) if core else None
        if preferred and preferred != tok:
            out.append(preferred)
            changed += 1
        else:
            out.append(tok)
    return " ".join(out), changed
