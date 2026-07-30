# Week 7: ISL Feasibility Extension — scope and honesty constraints

## The binding constraint

**No large, public, Deaf-produced ISL gloss corpus exists.** ISLTranslate (~31k) and iSign
(~118k) — the two corpora we would actually use — provide only ISL video ↔ English sentence
pairs, with no gloss layer. Small expert-built ISL gloss sets do exist, but they are not
standard benchmarks, and we do not have references from them to score against.

*(Stated precisely on purpose: the blanket claim "no ISL gloss annotation exists anywhere" is
an overstatement, and overstating a data gap is the same kind of error as overstating a
result. The consequence below is unchanged either way.)*

Consequences we cannot design around:

1. **We cannot compute BLEU for ISL.** We have no references. Any number we report would be fabricated.
2. Therefore the ISL test is about **architectural transfer**, not translation quality.
3. The signing in both corpora is largely by **interpreters on educational content**, not natural Deaf-community signing. Narrow domain.

## What we can honestly claim

A structured account of **what transfers and what does not**:

| Layer | Transfers? | Evidence needed |
|---|---|---|
| Retrieval infrastructure (embed/index/top-k) | Likely yes — language-agnostic | Build an ISL example pool; show retrieval returns plausible neighbors |
| Paragraph context buffer | Likely yes — the mechanism is prompt-side | Show it assembles correctly on ISL passages |
| Prompt scaffold | Partially — grammar rules must be **rewritten**, not translated | ISL is SOV; wh-questions use a general question sign (G-WH) + furrowed-brow non-manual and may be initial OR final — **not** simply "wh goes final" (corrected 2026-07-20 per Aboh/Pfau/Zeshan; see `docs/isl_research_brief.md` §2, §5). `prompts/isl_gloss.md` states these as PROVISIONAL |
| NMM detection (mechanism) | Likely yes — the four labels are properties of the **English input**, not of the gloss, so the classifier and the annotation rubric port over unchanged | Run the existing classifier on ISL-paired English sentences |
| NMM label set (the four categories) | **Unknown** — do not assume | ASL and ISL both mark polar questions and negation non-manually, but the inventory and its realisation differ. Whether *these four* are the right categories for ISL is an ISL-linguistics question requiring ISL-fluent review — not something we can settle from the English side |
| Gloss conventions | **No** — none established for ISL | This is the honest finding |
| Evaluation | **No** — no references available to us | This is the honest finding |

## How we evaluate without references

- **Human spot-checks.** Small n, clearly labeled. Ideally with ISL-fluent reviewers; if we
  cannot arrange that in the timeframe, **say so** rather than substituting our own judgment.
- The **iSign Text2Pose task** is the closest existing generation-direction ISL benchmark and
  is our best fallback target if gloss proves unworkable.

## The trap to avoid

Parthasarathy & Joshi (ICER 2024) found India's accessibility ecosystem is thinner: fewer
trained developers, weaker institutional support, harder to involve people with disabilities.
That makes a transferable pipeline **valuable** — and it also means we must not assume ISL has
ASL's datasets, annotators, or Deaf-community review infrastructure.

Producing confident-looking ISL gloss with no ISL Deaf review would be a textbook instance of
the pattern Desai et al. (2024) criticize: hearing, non-signing researchers solving the wrong
problem with unrepresentative data. **Label everything exploratory. Report the gap as a finding,
not a failure.**
