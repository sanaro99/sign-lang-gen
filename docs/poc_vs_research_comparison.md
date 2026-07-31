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
<!-- Generated by scripts/build_poc_comparison.py — do not hand-edit this block.
     Prototype run: poc_genasl_gpt-5-mini_20260731T194303Z
     Study run:     baseline_az_20260730T032029Z
     Model (both):  gpt-5-mini
     Prototype prompt hashes: system a81c9c7a072d,
                              examples 9061be84802d -->

### 4.1 The four grammar signals, scored the same way for both

| Grammar signal | Prototype (Feb 2026) P / R / F1 | This study (baseline) P / R / F1 |
|---|---|---|
| Yes/no question | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| Wh- question (who/what/where...) | 0.62 / 1.00 / 0.77 | 0.56 / 1.00 / 0.71 |
| Conditional ("if... then") *(not modelled)* | 0.00 / 0.00 / 0.00 | 0.50 / 1.00 / 0.67 |
| Negation | 0.83 / 0.98 / 0.90 | 0.87 / 0.93 / 0.90 |
| **Average across all four** | **0.61 / 0.74 / 0.67** | **0.73 / 0.98 / 0.82** |
| *Average of the three it can do* | *F1 0.89* | *F1 0.87* |

Scored on 369 (prototype) and 369 (this study) sentences that appear in the hand-labelled gold set. P = of the signals it flagged, how many were real. R = of the real signals, how many it caught. F1 combines the two.

**The prototype's output parsed cleanly on all 369 sentences.** Its fallback — which emits the English input in capital letters — never fired, so nothing in the table above is contaminated by it. Everything below is the prototype working as designed, which is the fairest possible test of it.

### 4.2 Actual output, side by side

**1. Plain declarative sentence**

> **English in:** let me offer just one example in this regard .
>
> **Prototype (Feb 2026):** `EXAMPLE LET ME OFFER ONE JUST`
>
> **This study (baseline):** `LET X-ME OFFER DESC-JUST ONE EXAMPLE IN THIS REGARD .`
>
> **This study (+ retrieval):** `LET X-I OFFER DESC-JUST ONE EXAMPLE IN THIS REGARD .`
>
> **Corpus reference:** `LET X-I OFFER DESC-JUST ONE EXAMPLE IN THIS REGARD .`

**2. Plain declarative sentence**

> **English in:** many active ingredients are prohibited in europe .
>
> **Prototype (Feb 2026):** `ACTIVE_INGREDIENTS EUROPE PROHIBIT MANY`
>
> **This study (baseline):** `MANY ACTIVE INGREDIENT BE PROHIBIT IN EUROPE .`
>
> **This study (+ retrieval):** `MANY ACTIVE INGREDIENT BE PROHIBIT IN EUROPE .`
>
> **Corpus reference:** `DESC-MANY DESC-ACTIVE INGREDIENT BE PROHIBIT IN EUROPE .`

**3. Yes/no question**

> **English in:** will any of this be taken into consideration in your impact assessments ?
>
> **Prototype (Feb 2026):** `IMPACT_ASSESSMENT YOU CONSIDER THIS ANY`
>
> **This study (baseline):** `WILL X-ANY THIS BE TAKE INTO CONSIDERATION IN X-YOUR IMPACT ASSESSMENT ?`
>
> **This study (+ retrieval):** `WILL ANY OF THIS BE TAKE INTO CONSIDERATION IN X-YOUR IMPACT ASSESSMENT ?`
>
> **Corpus reference:** `WILL ANY THIS BE TAKE INTO CONSIDERATION IN X-YOU IMPACT ASSESSMENT ?`

**4. Yes/no question**

> **English in:** is it your responsibility to prevent this ?
>
> **Prototype (Feb 2026):** `THIS YOU RESPONSIBLE PREVENT`
>
> **This study (baseline):** `X-IS X-IT X-YOUR RESPONSIBILITY TO PREVENT THIS ?`
>
> **This study (+ retrieval):** `IS X-IT X-YOUR RESPONSIBILITY TO PREVENT THIS ?`
>
> **Corpus reference:** `BE X-IT X-YOU RESPONSIBILITY TO PREVENT THIS ?`

**5. Wh- question (who/what/where...)**

> **English in:** where , I ask , is the consistency ?
>
> **Prototype (Feb 2026):** `CONSISTENCY WHERE I ASK`
>
> **This study (baseline):** `WHERE , X-I ASK , BE THE CONSISTENCY ?`
>
> **This study (+ retrieval):** `WHERE , X-I ASK , BE THE CONSISTENCY ?`
>
> **Corpus reference:** `WHERE , X-I ASK , BE CONSISTENCY ?`

**6. Wh- question (who/what/where...)**

> **English in:** how is europe going to provide for these people ?
>
> **Prototype (Feb 2026):** `EUROPE THESE_PEOPLE HOW PROVIDE`
>
> **This study (baseline):** `HOW BE EUROPE GO DESC-PROVIDE FOR DESC-THESE X-PEOPLE ?`
>
> **This study (+ retrieval):** `HOW BE EUROPE GO TO PROVIDE FOR THESE PERSON ?`
>
> **Corpus reference:** `HOW BE EUROPE GO TO PROVIDE FOR SE PEOPLE ?`

**7. Conditional ("if... then")**

> **English in:** if that happened , it would be necessary to propose certain forms of compensation to farmers .
>
> **Prototype (Feb 2026):** `FARMER IF THAT HAPPEN NEED PROPOSE COMPENSATION FORM CERTAIN`
>
> **This study (baseline):** `IF THAT HAPPEN DESC- , X-IT WOULD BE NECESSARY TO PROPOSE CERTAIN FORM DESC-COMPENSATION TO FARMER .`
>
> **This study (+ retrieval):** `IF THAT HAPPEN , X-IT WOULD BE DESC-NECESSARY TO PROPOSE CERTAIN FORM OF COMPENSATION TO FARMER .`
>
> **Corpus reference:** `IF THAT HAPPEN , X-IT WOULD BE DESC-NECESSARY TO PROPOSE DESC-CERTAIN FORM COMPENSATION TO FARMER .`

**8. Conditional ("if... then")**

> **English in:** these will be even higher if the agreement is both bilateral and made at wto level .
>
> **Prototype (Feb 2026):** `COST IF AGREEMENT BILATERAL WTO AND BOTH THEN HIGH MORE EVEN`
>
> **This study (baseline):** `THESE WILL BE EVEN HIGH IF AGREEMENT BE BOTH BILATERAL AND MADE AT WTO LEVEL .`
>
> **This study (+ retrieval):** `DESC-THESE WILL BE DESC-EVEN HIGHER IF AGREEMENT BE BOTH DESC-BILATERAL AND MAKE AT WTO LEVEL .`
>
> **Corpus reference:** `SE WILL BE DESC-EVEN DESC-HIGHER IF AGREEMENT BE BOTH DESC-BILATERAL AND MAKE AT WTO LEVEL .`

**9. Negation**

> **English in:** in future we should not have to rely on the press for our information .
>
> **Prototype (Feb 2026):** `FUTURE WE NOT RELY PRESS INFORM`
>
> **This study (baseline):** `IN FUTURE X-WE SHOULD NOT HAVE TO RELY ON PRESS FOR X-MY INFORMATION .`
>
> **This study (+ retrieval):** `IN FUTURE X-WE SHOULD DESC-NOT HAVE TO RELY ON PRESS FOR X-POSS INFORMATION .`
>
> **Corpus reference:** `IN FUTURE X-WE SHOULD DESC-NOT HAVE TO RELY ON PRESS FOR X-WE INFORMATION .`

**10. Negation**

> **English in:** you are not telling the truth !
>
> **Prototype (Feb 2026):** `TRUTH YOU TELL NOT`
>
> **This study (baseline):** `X-YOU BE NOT TELL THE TRUTH !`
>
> **This study (+ retrieval):** `X-YOU BE DESC-NOT TELL X-THE TRUTH !`
>
> **Corpus reference:** `X-YOU BE DESC-NOT TELL TRUTH !`

**11. Long multi-clause sentence**

> **English in:** pl negotiations with the mercosur countries were suspended in 200however , we should also be protecting the interests of our farmers and the agriculture and food sector .
>
> **Prototype (Feb 2026):** `NEGOTIATIONS MERCOSUR SUSPEND 200 HOWEVER PROTECT FARMERS AGRICULTURE FOOD SECTOR`
>
> **This study (baseline):** `PL NEGOTIATION WITH PL-MERCOSUR COUNTRY BE DESC-SUSPEND IN 200HOWEVER , X-SHOULD DESC-ALSO BE PROTECTING DESC-INTEREST X-OUR FARMER AND DESC-AGRICULTURE AND DESC-FOOD SECTOR .`
>
> **This study (+ retrieval):** `PL NEGOTIATION WITH DESC-MERCOSUR COUNTRY BE SUSPEND IN 200HOWEVER , X-Y SHOULD DESC-ALSO BE PROTECTING THE INTEREST X-OUR FARMER AND DESC-AGRICULTURE AND FOOD SECTOR .`
>
> **Corpus reference:** `PL NEGOTIATION WITH MERCOSUR COUNTRY BE SUSPEND IN DESC-200HOWEVER , X-WE SHOULD DESC-ALSO BE PROTECT INTEREST X-WE FARMER AND AGRICULTURE AND FOOD SECTOR .`

**12. Long multi-clause sentence**

> **English in:** several members criticised the fact that we are working on the basis of a mandate going back to 199this applies to all areas to be covered by the agreement , including agriculture.
>
> **Prototype (Feb 2026):** `MEMBER CRITICIZE WE WORK BASE MANDATE BACK_1990S APPLY ALL AREA INCLUDE AGRICULTURE`
>
> **This study (baseline):** `SEVERAL MEMBER CRITICISE FACT THAT X-WE BE WORK ON BASIS MANDATE GO BACK TO 199 THIS APPLY TO ALL AREA TO BE COVER BY AGREEMENT , INCLUDING AGRICULTURE .`
>
> **This study (+ retrieval):** `DESC-SEVERAL MEMBER CRITICISE X-THE FACT THAT X-WE BE WORK ON BASIS OF MANDATE GO BACK TO 199 THIS APPLY TO ALL AREA TO BE COVER BY AGREEMENT , INCLUDING AGRICULTURE .`
>
> **Corpus reference:** `DESC-SEVERAL MEMBER CRITICISE FACT THAT X-WE BE WORK ON BASIS MANDATE GO DESC-BACK TO 199THI APPLY TO ALL AREA TO BE COVER BY AGREEMENT , INCLUDE AGRICULTURE .`

<!-- END GENERATED -->

### 4.3 What the comparison actually showed — including the parts that do not flatter us

Three findings, and two of them cut against the new system. They are reported because they are
true, not because they are convenient.

**The prototype's grammar-signal detection is competitive with ours.** On the three signals it can
detect at all, it scores marginally *better* than our baseline (F1 0.89 vs 0.87). Its four-signal
average is worse only because it cannot detect conditionals at all and takes a structural zero
there. So the honest reading is not "our detector is better." It is "our detector covers one more
case." A single missing feature, not a difference in quality.

**The prototype restructures and compresses; ours tracks English closely. Neither is obviously
"better ASL", and we are not equipped to say which is.** The prototype averages 6.1 tokens per
sentence against the reference's 11.5; ours averages 11.7 and follows English word order almost
verbatim. The prototype fronts topics and drops function words, which is the direction real ASL
goes. But its compression *scales with input length* — 63% of the reference's length on short
sentences, 50% on medium, 41% on long — and that is too steep to be function words alone, which
are a roughly fixed share of any English sentence. Its 12-token cap is not the cause: only 1.4% of
its outputs reach it. It is choosing to compress.

Inspection of individual outputs shows this costs propositional content, not just grammar. For
"as an agricultural policymaker, I first learned that these negotiations had begun when I opened
the newspapers", it emits `NEGOTIATIONS NEWSPAPER ME AGRICULTURE POLICYMAKER FIRST LEARN BEGIN` —
the "when I opened the newspapers" relation is gone, and `NEWSPAPER` survives as a bare topic with
no link to the learning event. That is omission, not restructuring.

This is consistent with what the prototype was built for. It was a live interpreting system driving
an avatar over streaming video, and its prompt frames the model as an *interpreter*. Human
interpreters working live do compress and omit to keep pace. That is a defensible design for that
job and a poor one for sentence-level translation, which is the task being measured here.

**What this does license, and it is the important part:** ASLG-PC12's references are rule-generated
from POS-tagged English, so they sit close to English word order and length. Any system that
restructures away from English is penalised by BLEU on this benchmark *regardless of whether the
restructuring was good or bad* — the metric cannot tell the two apart. Our own conditions score
well here partly because they stay near English. That is a limitation of the benchmark, it
qualifies every ASLG-PC12 number in this project including the retrieval result, and it belongs in
the final report's threats to validity. It is also the clearest illustration of why no BLEU figure
for the prototype appears in this document.

What would settle the question of which output is actually better ASL is review by a fluent signer.
We have not done that, and no number here substitutes for it.

**Its output parsed cleanly on all 369 sentences.** The failure mode we instrumented for and
warned about never occurred. The contamination guard came back empty, so this comparison shows the
prototype at its best rather than at its most convenient for us.

What survives all of this is the claim in section 3, unchanged: the prototype could not be
measured, and now it has been. What the measurement showed is that its method was better than a
summary dismissal would suggest.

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
