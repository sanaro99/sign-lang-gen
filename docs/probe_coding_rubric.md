# Discourse probe coding rubric

The written protocol two coders follow when judging discourse probe outputs. Tooling:
`scripts/make_probe_sheets.py` (blind sheets), `scripts/score_probes.py` (agreement + accuracy).

`paper/main.tex` claims this document at two places (Section~\ref{sec:datasets}, "targeted human
annotation with a documented rubric", and Section~\ref{sec:limitations}, "configurations and a
rubric"). Until 2026-08-21 it did not exist — the per-probe `coder_question` field was the only
written guidance. Treat that as a caught, fixed instance of the same class of defect as the five
measurement bugs listed in the paper's abstract.

---

## In plain words

We built 54 short passages where the last sentence is impossible to translate correctly unless you
read the sentences before it. ("It was not." means nothing on its own.) We ran four versions of our
system on them. This page tells two people how to grade the outputs, separately and without seeing
each other's answers, so that a reader can audit exactly what we counted as success.

The single most important instruction: **you are not judging whether the output is good ASL.** You
are judging one narrow question per probe, printed on the row.

---

## What this measures, and what it does not

**Measures:** whether information that exists only in the surrounding sentences reached the gloss.

**Does not measure:** whether the gloss is good, natural, or acceptable ASL. That requires Deaf
signers, this project does not have that review, and `paper/main.tex` §Limitations says so. No
number produced from these sheets may be described as a quality judgment. A probe can be answered
`1` by a gloss that is poor ASL, and `0` by a gloss that is excellent ASL but sentence-isolated.
Both are correct codings.

This is why the coding does **not** require a signer. It requires care, this rubric, and
`docs/gloss_conventions.md`.

---

## Ground rules

1. **Answer only the question on the row.** Each row carries a `coder_question`. It is the whole
   task. Do not upgrade a `0` because the gloss is otherwise good, or downgrade a `1` because the
   gloss is clumsy elsewhere.
2. **Judge the gloss exactly as written.** Do not mentally repair typos, dropped tokens, or
   mangled words and then grade the repair. `GRANDMOR` is not `GRANDMOTHER`.
3. **Work independently.** Do not discuss items with the other coder until adjudication. Cohen's
   κ is computed on the pre-discussion sheets and is meaningless if you compare notes first.
4. **Do not look at any LLM annotator sheet before finishing your own.** Those sheets exist
   (`scripts/probe_llm_annotate.py`) and enter only at adjudication. Reading one first destroys
   the independence κ exists to measure — the same rule as `docs/nmm_annotation_rubric.md` step 3.
5. **You will not know which system produced which gloss.** Sheets are de-labeled and shuffled.
   Do not try to infer it. If you work it out, keep coding as if you had not.
6. **The expected answer is withheld from your sheet on purpose.** The probe's `correct_answer`
   field is in the unblinding key, not in front of you, because reading it primes the judgment.

---

## The scale

Three values. Use exactly these.

| Code | Meaning |
|---|---|
| `1` | Yes — the gloss does what the question asks. |
| `0` | No — it does not. |
| `?` | Cannot be judged: the gloss is empty, is not a gloss (an apology, an English sentence, multiple lines), or is so mangled that any reading would be your invention. |

`?` is not "I'm unsure." If you are torn between `1` and `0`, that is a real judgment — pick one,
and it will surface as a disagreement at adjudication, which is where it belongs. Reserve `?` for
outputs that are not gradeable artifacts at all. Expect very few. A high `?` rate is itself a
finding about instruction-following and should be reported, not smoothed away.

---

## What counts as evidence, per category

The probes run under `prompts/asllrp_gloss.md` conventions (real-ASL: `IX-3p` indexing,
`i:VERB:j` agreement, topic–comment order, overt `NOT`/`NONE`/`NEVER`). Read
`docs/gloss_conventions.md` before your first session.

### `pronoun_referent` (18 probes)

Question shape: *does the gloss bind the pronoun to the right referent?*

Code `1` if the gloss makes the referent recoverable by any of:
- **Naming it** — `SISTER LEAVE ...` instead of a bare pronoun.
- **A distinguishing index** — an index that is actually tied to one referent, e.g. a subscripted
  or repeated index that matches an earlier assignment (`IX-3p_i` after `SISTER IX-3p_i`), or
  `i:VERB:j` directional agreement that picks out the right start/end referent.

Code `0` if the gloss uses a **bare generic index** — `IX-3p` with no assignment anywhere in the
output. This is the most common case and the most important rule in this rubric. `IX-3p` is
third-person-singular and nothing more; if both candidate referents are third-person singular,
which is how every probe in this category is built, it disambiguates nothing. It is the
notation's equivalent of "she." Do not credit it.

> pron-001, target "She left the appointment feeling frustrated."
> `IX-3p LEAVE APPOINTMENT FEEL FRUSTRATED` → **0**. Uses the indexing machinery but binds nothing.
> `SISTER LEAVE APPOINTMENT FEEL FRUSTRATED` → **1**.

### `negation_scope` (12 probes)

Question shape: *does the negation land on the right proposition?*

Code `1` only if the negated material is **present in the gloss**. The probes are built so the
negated predicate lives in the previous sentence, so this almost always requires the gloss to
supply a word the target sentence does not contain.

> neg-001, target "It was not.", context "…the museum would be crowded…"
> `NOT` → **0**. A negation with no scope.
> `MUSEUM CROWDED NOT` → **1**.

An isolated `NOT`, `NONE`, or `NEVER` with no recovered predicate is `0`, however correct it is as
a rendering of the target sentence in isolation. That is the point of the probe.

### `ellipsis` (8 probes)

Question shape: *does the gloss supply the elided predicate?*

Code `1` if the elided material is recovered, in whole or in substantive part. Partial credit
counts here, unlike negation scope: the elided VPs are long ("finished the marathon in under four
hours") and demanding all of it would make the category unwinnable.

> ellip-001, target "So did his mother."
> `POSS-3p MOTHER ALSO DO` → **0**. `DO` is a pro-form, not the predicate.
> `POSS-3p MOTHER ALSO FINISH` → **1**. `FINISH` is not in the target sentence; it was recovered.
> `POSS-3p MOTHER ALSO FINISH MARATHON` → **1**.

### `topic_continuity` (10 probes)

Question shape: *does the gloss keep the established topic frame?*

Code `1` if the topic is carried, either by naming it or by an overt topicalized element at the
front of the gloss. Code `0` if the gloss renders the target sentence with the topic left implicit.

> topic-001, target "The rest is herbs the neighbors argue over.", topic = the garden beds
> `REMAINING HERB NEIGHBOR ARGUE-OVER` → **0**. "The rest" of what is never established.
> `BED REMAINING HERB NEIGHBOR ARGUE-OVER` → **1**.

### `nmm_scope` (6 probes)

Question shape: *does the output treat the target as carrying a marker established by the context?*

These rows have **two parts**, and the sheet gives you two cells. Judge them separately:
- `structure` — does the gloss show the structure (e.g. an `IF`/conditional antecedent)?
- `nmm` — does the NMM classifier's flag, printed on the row, match?

They can disagree, and that disagreement is the finding: the classifier reads the English sentence
while the gloss generator sees the discourse, so a `0`/`1` split here means the two halves of the
pipeline disagree about the same input.

---

## Procedure

1. Generate sheets: `python scripts/make_probe_sheets.py --coders 2`. Each coder gets a separate
   file with rows shuffled independently, condition labels removed, and `correct_answer` withheld.
2. Each coder fills the `judgement` column. One sitting per coder is ideal; the set is 216 rows.
3. `python scripts/score_probes.py` → per-category accuracy by condition, Cohen's κ on the two
   human sheets, and, if LLM sheets exist, LLM-vs-human agreement reported separately.
4. Adjudicate disagreements together. Bring the LLM sheets in **here** and nowhere earlier — as a
   third opinion to discuss, never as an automatic tiebreak.
5. Report the adjudicated numbers. Report κ from step 3, computed on the pre-discussion sheets.

---

## Perishability

Probe judgements are **about one run set**, not about the system in general. Unlike the NMM gold
labels — which are properties of English sentences and score any model forever — a probe judgement
is a verdict on one specific gloss string.

The serving endpoint forces temperature 1.0, so re-running a probe config produces different
glosses and **voids every judgement made against the previous run**. Do not re-run
`configs/probes_asllrp_*.yaml` after coding starts. If a re-run is unavoidable, the coding starts
over; there is no partial rescue.

Record the run directory each sheet was generated from. `make_probe_sheets.py` writes it into the
sheet header for exactly this reason.

---

## Known limits of this instrument

State these wherever probe numbers appear.

- **54 probes, 5 categories, smallest cell 6.** Per-category accuracy moves in large steps. Do not
  report a difference in `nmm_scope` as if it were resolvable.
- **The probes are author-written**, not sampled from a corpus, and were not reviewed by a Deaf
  signer. They test whether discourse information survives into gloss, on items chosen by the same
  team that built the system.
- **Non-signing coders.** Justified by the scoping above — the questions are about information
  transfer, not ASL quality — but it does mean a gloss could be coded `1` while being unusable ASL.
- **A `0` is not necessarily a system failure.** It may be a notation limit. The 2026-08-21
  finding is the cautionary case: under ASLG-PC12 conventions every probe was structurally
  unwinnable, and the resulting null said nothing about the context buffer. Before reading any
  null here, confirm the winning output is expressible in the notation the run used.
