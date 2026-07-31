# From Prototype to Study: What Changed, and What It Bought Us

Date: 2026-07-31
Companion to [`progress_report_professor.md`](progress_report_professor.md)

> **Want to look at it rather than read about it?** `docs/showcase.html` is a single self-contained
> web page — open it in any browser, no install and no internet needed. It has the same content as
> this document plus a browser for all 369 test sentences, where each system's gloss is shown with
> every word coloured against the correct answer. Rebuild it with `make showcase`.

---

## 1. Why this document exists

Before this independent study began, a member of this team built a working prototype, **GenASL**,
that turned English into ASL gloss in order to drive a 3D signing avatar over YouTube video. It was
built between late February and late May 2026, and it was shown to the Professor at that time.
It was written **without any knowledge of the Zhang et al. (CHI 2025) paper** this study is now
reproducing, and without knowledge of the sign-language-translation research literature more
broadly. It was, in the honest sense of the word, a guess: a competent engineer's guess at how this
problem should be solved.

This study has now built a second system for the same core task — English in, ASL gloss out. The
obvious question is the one worth answering directly:

> **Is the new system actually better than the thing you already had, and if so, how do you know?**

This document answers that. It compares the two on method, and then on measured behaviour, running
the prototype's own technique on this study's held-out test sentences using the same AI model.

**The short answer:** the largest gain is not a score. It is that the new system can *be* scored at
all. The prototype produced sign sequences that nobody could check, against no reference, with no
record of how they were produced. Section 3 is the substance of what a semester of reading the
literature actually changed.

---

## 2. The two methods, side by side

Both systems ask a large language model to turn an English sentence into a sequence of uppercase
gloss tokens. That is where the similarity ends.

| | **Prototype — GenASL (Feb–May 2026)** | **This study (Jun–Jul 2026)** |
|---|---|---|
| **Where the method came from** | Designed from first principles, no literature | Re-implemented from a published CHI 2025 method, plus 20 studies reviewed |
| **What the AI is shown** | 6 fixed, hand-written examples, the same 6 every time | 8 fixed examples (paper-faithful baseline), *or* the 8 most relevant examples retrieved per sentence from a pool of 20,000 English–gloss pairs |
| **Sentence context** | One audio chunk at a time, isolated | Optionally a window of neighbouring sentences and our own prior glosses |
| **Vocabulary control** | None — the AI may invent any token | Optionally constrained to a real ASL sign vocabulary; out-of-vocabulary tokens are counted and reported |
| **Grammar signals (face/eyebrows)** | 7 continuous intensity dials (brow raise, head shake, ...) inferred from *speech emotion and pitch* | 4 explicit grammatical categories predicted from the sentence itself; **conditionals modelled** |
| **Reference to compare against** | **None** | ASLG-PC12 (large, rule-generated) and ASLLRP (real, Deaf-produced, access-restricted) |
| **Held-out test set** | **None** | Yes — scored only on sentences never used as examples |
| **Quality score** | **None was ever computed** | BLEU-4, chrF, ROUGE-L, exact match, plus confidence intervals and significance tests |
| **Grammar-signal scoring** | **None** | Against 369 sentences labelled by hand, independently, by two people, with inter-annotator agreement checked |
| **Record of how a result was produced** | Segment and asset counts only | Full manifest per run: code version, exact prompt (content-hashed), model, seed, tokens, cost, timestamp |
| **Failure behaviour** | Silently falls back to the English sentence in capital letters | Errors are tagged by category; every run's failures are counted in the manifest |

### What the prototype got right

This is not a story about a bad prototype. Three of its instincts were correct, and the literature
later confirmed them:

- **It refused to hallucinate signs.** Every hand movement traced back to a real recording of a
  Deaf signer; the AI only chose and sequenced them. That is exactly the objection the Deaf
  community has raised against purely generative signing avatars, arrived at independently.
- **It treated facial grammar as a first-class channel**, not decoration. The paper this study
  reproduces makes the same argument.
- **It treated gloss as an internal representation** the end user never sees. This anticipates the
  critique (Yin et al. 2021; Desai et al. 2024) that gloss is a lossy, non-standard intermediate —
  a critique this study now cites and answers directly.

### What the prototype could not do

It could not tell you whether any of it worked. There was no reference translation to compare
against, so there was no score; without a score there was no way to know whether a change helped or
hurt; and without a record of how each run was produced, two runs could not be compared to each
other either. The prototype's saved outputs (`logs/render_plan_*.json`) contain the video segments
and the clips chosen — **but no gloss sequences at all**. The gloss, the thing this study measures,
was never even written down.

Its one evaluation script says so in its own documentation: a *"human-in-the-loop gate, not an
automated pass/fail."* Someone had to watch the avatar and decide whether it looked right.

---

## 3. The thing that actually changed: results became checkable

Everything in the right-hand column above serves one purpose — making a claim about quality
falsifiable. Concretely, this study added:

1. **A held-out test set.** Sentences the system has never seen as examples. Without this, a system
   that memorises its examples looks brilliant.
2. **A reference to score against**, including a legally restricted corpus of translations actually
   produced by Deaf signers, obtained through a formal access request.
3. **Confidence intervals and significance tests on every comparison.** An early result in this
   study — "retrieval dominates" measured on 50 sentences — did not survive being tested properly.
   That is the machinery working.
4. **Human-labelled ground truth for the grammar signals.** Two people labelled 369 sentences
   independently; agreement was measured before the labels were used.
5. **A manifest for every single run.** A result without a recorded prompt hash is not treated as a
   result in this project.
6. **Deliberate negative controls.** One condition in this study exists purely to be worse — it
   feeds the model deliberately unhelpful hints, to confirm that the scoring notices. It does.

The prototype had none of these six. That gap, not any single number, is what the semester bought.

---

## 4. Running the prototype's method on this study's test set

To put a number on the difference rather than only describing it, the prototype's technique was
run, verbatim, on this study's held-out sentences:

- Its **exact system prompt and its six examples** were copied into this repository unchanged
  ([`prompts/poc_genasl_gloss.md`](../prompts/poc_genasl_gloss.md),
  [`prompts/poc_genasl_shots.json`](../prompts/poc_genasl_shots.json)) and content-hashed, so this
  comparison is reproducible and pinned to the prototype as it was.
- Its **output parsing was ported unchanged**, including its fallback behaviour when the AI returns
  something unparseable.
- **The same AI model** was used for both systems, so any difference is a difference of method, not
  of model.
- Its grammar signals were converted to yes/no using **the prototype's own documented thresholds**,
  quoted from its own prompt — not thresholds chosen by us after seeing the correct answers.

### Two limitations, stated up front

**The prototype cannot be run entirely faithfully on text.** It was an audio-driven system: its
prompt requires the speaker's emotion, speaking rate, and whether they paused, all produced by an
upstream speech-analysis stage. A text benchmark has none of that, so those fields were pinned to
neutral placeholders. This is itself a finding — the prototype's method could not be evaluated on a
standard text benchmark without being modified — and it means its emotion-driven facial output is
being tested with the emotion signal switched off.

**No translation-closeness score (BLEU) is reported for the prototype, and this is deliberate.**
The large public dataset's "correct answers" are generated by a computer rule from English
word-by-word, so *"take the English and put it in capital letters"* scores well on it. The
prototype's fallback does exactly that, while its intended behaviour — restructuring into
topic-comment order, capping at 12 signs, dropping punctuation — moves it *away* from those
references. It would therefore score **best when it failed and worst when it worked as designed**.
Publishing that number would be worse than publishing none. The grammar signals below are scored
instead, because there both systems predict the same four true/false values against the same
human-labelled answers.

<!-- BEGIN GENERATED -->
*The measured comparison and the side-by-side output examples are inserted here by
`scripts/build_poc_comparison.py` once the prototype run has been executed. See section 6 for the
commands.*
<!-- END GENERATED -->

---

## 5. Keeping ourselves honest

- The prototype was built for a different job — driving an avatar over live video, in real time,
  from speech. This study's system does one narrower thing: text in, gloss out. A comparison on the
  narrow task is fair to the method but not a verdict on the prototype as a product.
- Running the prototype with its emotion and prosody inputs pinned to neutral is not the condition
  it was designed for, and its facial-grammar numbers should be read with that in mind.
- ASLG-PC12's glosses are generated by a computer rule; no Deaf signer produced them. Nothing in
  this document, on either side of the comparison, should be read as a measurement of real ASL
  quality.
- The prototype's grammar signals were converted to true/false at a threshold. Those thresholds are
  the prototype's own, taken from its prompt before any scoring was run.
- **The two systems produce those signals by different means, and this favours ours.** In this
  study they come from a dedicated classifier — a separate AI call whose only job is those four
  true/false answers. In the prototype they fall out of the single translation call as facial
  intensity dials, which we then threshold. A purpose-built detector against an incidental
  by-product. The comparison is still fair in the sense that each is what the system actually
  produces, but the asymmetry should be read alongside the numbers, not discovered afterwards.
- **Rows where the prototype's output failed to parse count as "no signal detected" on all four**,
  because its fallback zeroes every facial dial. Every genuine signal on those sentences is
  therefore scored as a miss. That is faithful to what the prototype does in production, and those
  rows are counted, not excluded — but it means part of its recall shortfall is parse failure
  rather than misjudgement.

---

## 6. Reproducing this comparison

```bash
# 1. Smoke-test on one sentence and confirm the shape of the output
python scripts/run_poc_baseline.py --n 369 --model gpt-5-mini --dry-run

# 2. Run the prototype's method on the held-out test set (369 sentences, 1 LLM call each,
#    plus a second only on the sentences whose JSON fails to parse)
python scripts/run_poc_baseline.py --n 369 --model gpt-5-mini

# 3. Regenerate section 4 of this document from both runs
python scripts/build_poc_comparison.py \
    --poc-run results/poc_genasl_gpt-5-mini_<timestamp> \
    --study-run results/baseline_az_20260730T032029Z \
    --study-best-run results/rag_only_az_20260730T032031Z
```

**Step 1 does not price anything.** `gpt-5-mini` has no entry in this repo's pricing table, so
every call records $0.00 and the spend cap can never trigger — the run is deliberately uncapped and
unmetered (same as every other `*_az` condition in `results/`). The real ceiling is the Azure
deployment's own token quota, not a dollar figure printed here. Step 1 is a shape check on one
sentence, nothing more.

After step 2, check the printed summary and the run's `manifest.json` for:

- **`fallback_count` / `fallback_rate`** — how often the prototype's output failed to parse. Every
  such row is the English input in capital letters, not a real plan. If this is high, say so
  loudly; it is the number most likely to flatter the prototype if hidden.
- **`n`** — should be 369. A smaller number means the run stopped early (`budget_stopped`).
- **`config.model`** — must match the study run it is compared against.
- **`poc_system_prompt_hash` / `poc_shots_hash`** — pin the comparison to the prototype's exact
  wording.

---

## 7. Where this leaves us

The prototype was a good engineering guess that could not be checked. The study system is a
literature-grounded reproduction that can be, and has been, checked — and checking it has already
overturned two of this team's own early claims. That is the difference between building something
that looks like it works and knowing whether it does.

The honest caveat is that being measurable has not yet made us *better* on the measurement that
matters most: on the real Deaf-produced corpus, this study's best score is 0.075 against the
paper's reported 0.276, and understanding that gap is the current work
([`progress_report_professor.md`](progress_report_professor.md) §4). The prototype has no number to
put in that sentence at all. That is the point.
