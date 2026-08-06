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

WHERE THE INDEX IS BUILT FROM MATTERS, MEASURED, NOT ASSUMED. The first version of this module
built the index from the DICTIONARY's word->candidate entries (Sign Bank citation forms, voted
across synonym words by rank). Tested on real ASLLRP (n=220, doc split): BLEU-4 delta -0.0125,
chrF significantly WORSE (p=0.022) -- it actively hurt. Root cause: a `signbank_core` bug where
every whole-word fingerspelled token ("fs-HANGUPS", "fs-RIT", ...) collapsed onto one shared core,
so real fingerspelled output was overwritten with an unrelated fingerspelled word. Fixed that bug
and reran: still not a win (BLEU -0.0116, p=0.070). `docs/run_report_phase2.md` section 7
independently validates a DIFFERENT construction -- built from the TRAINING POOL's actual
reference-gloss frequency, not the dictionary's catalog -- getting +0.0132 to +0.0152 BLEU-4,
p<0.0001, on the same corpus. `build_citation_form_index` below implements that validated
approach. The dictionary-entries version is not kept as an alternative: it has a measured negative
result and no evidence in its favor, so carrying it forward as a config option would just be a
second way to get this wrong.
"""
from __future__ import annotations

from collections import Counter

from ..data.loaders import Example
from ..data.signbank import signbank_core


def build_citation_form_index(examples: list[Example]) -> dict[str, str]:
    """Training pool -> lexical-core -> most frequent citation-form gloss token sharing that core.

    Counts directly from real reference glosses (`example_pool.jsonl`), so the preferred form for
    a core is whichever decoration ASLLRP signers actually use most often for it, not whichever
    ranks first in a Sign Bank catalog entry. This is the construction `docs/run_report_phase2.md`
    section 7 validated (+0.0132 to +0.0152 BLEU-4, p<0.0001) -- see the module docstring for why
    the dictionary-entries alternative was tried first and dropped.
    """
    freq: dict[str, Counter] = {}
    for ex in examples:
        for tok in ex.gloss.split():
            core = signbank_core(tok)
            if core is None:
                continue
            freq.setdefault(core, Counter())[tok] += 1
    return {core: counter.most_common(1)[0][0] for core, counter in freq.items()}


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
