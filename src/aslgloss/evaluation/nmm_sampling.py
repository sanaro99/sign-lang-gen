"""Label-stratified sampling for the NMM annotation set.

WHY THIS EXISTS. The existing gold (`data/processed/nmm_gold.jsonl`, 369 Europarl sentences) was
drawn as a plain prefix of the test split, and the label distribution it happened to land on is
yes_no_question 3 positives, wh_question 5, conditional 4, negation 44. Three of the four labels
rest on under six positives, so per-label precision/recall on them moves in ~20-point steps and
cannot adjudicate anything -- not a prompt change, not a regex-vs-LLM comparison. ASLLRP English
is far denser (roughly conditional 18%, negation 14%, wh 9%, yes/no 9%), so the fix is to sample
*for label balance* rather than take whatever the first N sentences contain.

THE TRAP THIS MODULE IS BUILT AROUND. Oversampling by a regex cue biases the gold toward positives
a regex can see. Score a regex baseline on such a set and it looks near-perfect; measure an LLM's
recall on it and the cases the cue never surfaces are invisible, because they were never eligible
for annotation. That would manufacture exactly the conclusion this project keeps trying to test
honestly.

So the sample is stratified WITH A GENUINE RANDOM STRATUM, and every row carries the stratum it
came from:

    cue:<label>  -- drawn because an over-inclusive cue for <label> matched. Enriches positives so
                    per-label PRECISION is estimable at all.
    random       -- drawn uniformly from everything the cues did NOT match. This is the stratum
                    that makes RECALL estimable without cue bias: a positive found here is one no
                    cue would have surfaced.

Report per-label results by stratum, or reweight to the population using the stratum sizes
returned by `stratify_sample`. A headline number computed over the pooled sample, ignoring
strata, is a biased estimate -- `stratum_counts` is returned so that reweighting is possible and
so nobody can mistake this for a uniform random sample.

THE CUES ARE NOT LABELS. They are deliberately over-inclusive (they fire on the rubric's own
NEGATIVE examples: temporal "when", "if"-as-"whether", "without", affixal negation). A cue match
means "worth a human's attention", nothing more. Only `docs/nmm_annotation_rubric.md`, applied by
a person, decides a label.
"""
from __future__ import annotations

import random
import re

from ..config import NMM_LABELS

# Over-inclusive candidate cues -- see the module docstring: sampling aid, never a label. Each is
# built to have high RECALL against its rubric definition and deliberately poor precision, since a
# cue that misses positives silently removes them from the annotation pool, whereas a cue that
# over-fires only costs a human a moment's reading.
CUES: dict[str, re.Pattern] = {
    # Subject-auxiliary inversion, tag questions, and question-marked declaratives. The bare "?"
    # alternative catches question-marked declaratives ("You're coming?") that have no inversion,
    # and drags in every wh-question too -- intentional over-fire.
    "yes_no_question": re.compile(
        r"\?|\b(?:is|are|was|were|do|does|did|have|has|had|can|could|will|would|shall|should|"
        r"may|might|must|am)\b\s+\w+", re.I),
    "wh_question": re.compile(
        r"\b(?:who|whom|whose|what|when|where|why|which|how)\b", re.I),
    # Includes the rubric's explicit 0-cases (temporal "when", "if"="whether") on purpose.
    "conditional": re.compile(
        r"\b(?:if|unless|provided|suppose|supposing|when|whenever|as\s+long\s+as|"
        r"in\s+case|had\s+i|were\s+i|should\s+you)\b", re.I),
    # Includes the rubric's explicit 0-cases (without, affixal un-/im-, "against") on purpose.
    # The apostrophe is a CHARACTER CLASS, not a literal "'": the ASLLRP transcripts use a
    # BACKTICK for it ("didn`t", "can`t", "doesn`t") in 27 pool and 9 test sentences. A bare `n't`
    # missed six test sentences outright -- found because two of them surfaced as negation
    # positives in the random stratum, which is exactly the failure that stratum exists to catch.
    "negation": re.compile(
        r"\b(?:not|never|no|none|nothing|nobody|neither|nor|without|against|refuse[ds]?|"
        r"den(?:y|ies|ied)|lacks?|fail(?:s|ed)?\s+to)\b|n[`'’´]t\b|"
        r"\b(?:un|im|in|dis)[a-z]{4,}\b", re.I),
}

RANDOM_STRATUM = "random"


def cue_labels(text: str) -> list[str]:
    """Which labels' candidate cues fire on this sentence. Not a prediction -- see module docs."""
    return [label for label in NMM_LABELS if CUES[label].search(text)]


def stratify_sample(
    texts: list[str],
    n: int,
    per_label: int = 60,
    seed: int = 7,
    random_fraction: float = 0.25,
) -> tuple[list[dict], dict[str, int]]:
    """Sample `n` sentences enriched for label balance, keeping an unbiased random stratum.

    `per_label` is the target number of CANDIDATES per label (cue matches), not confirmed
    positives -- the cues over-fire by design, so the realised positive count lands lower and is
    only known after annotation. Aim high enough that a shortfall still leaves a usable set.

    `random_fraction` of the budget is reserved for sentences no cue matched. Do not set this to
    0: it is the only stratum on which per-label recall is estimable without cue bias, and without
    it a regex baseline scored on this gold is guaranteed to look better than it is.

    Returns `(rows, stratum_counts)`. Each row is `{"source", "stratum", "cues"}`; `stratum_counts`
    maps stratum -> how many sentences in the FULL corpus belonged to it, which is what a
    reweighted population estimate needs (the sample sizes alone are not sufficient).

    Sampling is seeded and order-independent: the same corpus and seed give the same sheet, so a
    re-run cannot quietly reshuffle which sentences a half-finished annotation pass covered.
    """
    if not 0.0 < random_fraction < 1.0:
        raise ValueError(f"random_fraction must be strictly between 0 and 1, got {random_fraction}")

    rng = random.Random(seed)
    uniq = sorted({" ".join(t.split()) for t in texts if t and t.strip()})

    matched: dict[str, list[str]] = {label: [] for label in NMM_LABELS}
    unmatched: list[str] = []
    for t in uniq:
        hits = cue_labels(t)
        if hits:
            for label in hits:
                matched[label].append(t)
        else:
            unmatched.append(t)

    stratum_counts = {f"cue:{label}": len(matched[label]) for label in NMM_LABELS}
    stratum_counts[RANDOM_STRATUM] = len(unmatched)

    n_random = min(len(unmatched), int(round(n * random_fraction)))
    chosen: dict[str, str] = {}   # sentence -> stratum it was drawn for (first draw wins)

    # Rarest label first: a sentence matching several cues is spent on whichever label can least
    # afford to lose it, so a scarce label isn't starved by a common one claiming its candidates.
    for label in sorted(NMM_LABELS, key=lambda x: len(matched[x])):
        pool = [t for t in matched[label] if t not in chosen]
        rng.shuffle(pool)
        budget = n - n_random - len(chosen)
        if budget <= 0:
            break
        for t in pool[: min(per_label, budget)]:
            chosen[t] = f"cue:{label}"

    pool = list(unmatched)
    rng.shuffle(pool)
    for t in pool[:n_random]:
        chosen[t] = RANDOM_STRATUM

    # Any budget left (a label ran out of candidates) goes to more random-stratum draws, then to
    # leftover cue matches -- growing the UNBIASED stratum first rather than deepening enrichment.
    if len(chosen) < n:
        leftovers = [t for t in pool[n_random:] if t not in chosen]
        leftovers += [t for label in NMM_LABELS for t in matched[label] if t not in chosen]
        for t in leftovers[: n - len(chosen)]:
            chosen.setdefault(t, RANDOM_STRATUM if t in unmatched else "cue:overflow")

    rows = [
        {"source": t, "stratum": stratum, "cues": "|".join(cue_labels(t))}
        for t, stratum in chosen.items()
    ]
    rows.sort(key=lambda r: r["source"])
    return rows, stratum_counts
