# ASL Gloss Generation: Progress Report

Date: 2026-07-30

---

## 1. What this project is

We are reproducing part of a 2025 Apple research paper that teaches a computer to translate written
English into ASL gloss, a written, word-by-word shorthand for what a signer would sign. Alongside
the gloss itself, the paper's system also detects four grammar signals: whether a sentence is a
yes/no question, a "wh-" question ("who," "what," "where," etc.), whether it contains a conditional
("if... then"), and whether it contains negation. A signer shows these with facial expression, not
with their hands: raised eyebrows mark a yes/no question, furrowed eyebrows mark a "wh-" question.
Because hand-signs alone don't carry this information, a separate detector reads the English
sentence itself and predicts which of the four signals should be present. We compare its
predictions against sentences that two people on this study labeled by hand.

No code was ever released for the original paper. Everything here is built from scratch, from the
paper's written description. On top of reproducing their method, we are testing two ideas of our
own: showing the AI the most *relevant* translation examples for each sentence instead of a fixed
generic set, and giving it the surrounding sentences so it can translate with more than just the
sentence in isolation.

We test on two different datasets, and this distinction matters for reading the results below:

- **ASLG-PC12** is a large public dataset. A rule-based computer program generates its "gloss"; no
  real signer produced it. It is useful for testing whether our two ideas work at all. A high score
  on it says little about real sign language quality.
- **ASLLRP** is the paper's own real dataset: actual translations produced by Deaf signers. This is
  the only dataset where a score can honestly be compared to the paper's own reported result.

**One score to measure translation closeness runs through this whole report: BLEU-4.** It compares
the AI's output word-by-word against a correct human reference and produces a number between 0 and
1, where higher means closer to correct. The paper's headline result on their own real dataset is
BLEU-4 = 0.276.

![Diagram of the pipeline: an English sentence goes in; retrieval and discourse context are optional add-ons; the AI translator produces ASL gloss and the four grammar signals as output](assets/progress_report/pipeline_diagram.svg)

---

## 2. What has been done so far

**Literature review.** The project began June 22 with a literature review, working through a set of
readings suggested by the Professor. Technical implementation started roughly two weeks
later, around the middle of the second week.

**Building the pipeline and evaluation tools.** We built the full system: the translation engine,
the two contributions, and the scoring tools, and got it running end-to-end. This included fixing a
scoring bug that was silently inflating early numbers, and building a proper held-out test set so
results are measured only on sentences the system had never seen.

**Recovering the paper's exact method.** No code was released, so we mined the paper's own source
files, including figures and appendix tables, to recover its exact instructions and preprocessing
steps. We checked our recovered version directly against the numbers the paper reports, treating
the primary source as the standard of truth.

**Getting access to the real data.** ASLLRP is restricted and required a formal access request,
which was granted partway through the project. We then built a working pipeline that loads it, runs
all our test setups against it, and produces a real score, still short of the paper's, described in
the section below titled "The result that actually compares to the paper."

**Human-graded evaluation of the grammar-signal detector.** The four grammar signals need human
judgment to score correctly, since they depend on the meaning of a sentence. The two of us working
on this study each labeled 369 sentences by hand, independently, matching the scale the original
paper itself used. Our agreement was checked statistically before the labels were finalized.

**Testing our two ideas at full scale, and a deep audit of the real-data result.** We ran our four
test setups (plain baseline, plus retrieval, plus context, plus both) at full scale with real
grammar-signal scoring, covered in "Where our two ideas actually help" below. Separately, we ran a
thorough audit of the real-dataset result to understand why it still falls short of the paper's
number, covered in "The result that actually compares to the paper."

**Drafting the final report.** We have already begun writing the final report in research-paper
style, using this progress summary and the full project log as source material. This work is
underway alongside everything below.

**Comparing three techniques side by side.** One of us built a working English-to-gloss prototype
earlier this year, before this study began and without reading the research; it was shown to the
Professor in March. We have now put three methods next to each other — that March prototype, the
CHI 2025 paper's method, and ours — so it is clear what we took from the paper, what we changed,
and where the prototype already had the right instinct. The write-up is in
[`technique_comparison.md`](technique_comparison.md), and there is a browsable web page at
`docs/showcase.html` that opens in any browser with no install.

The most interesting thing it turned up: all three had to decide whether to reorder the gloss into
ASL grammar or keep English word order. The prototype said reorder, on linguistic grounds. The
paper tested that formally and its best setup turns it off. Our own prompt says, in writing, to
keep English order. The reason the two measured systems back away from ASL grammar is the
reference data, not the linguistics — the correct answers are computer-generated from English, so
anything that reorders is marked wrong, and no score can tell a good reordering from a bad one.
The prototype, having no benchmark, was the only one free to follow the linguistics; that is also
exactly why nobody could tell whether it was any good.

---

## 3. Where our two ideas actually help

This section uses **ASLG-PC12** (369 held-out sentences), which gives a clean, controlled test of
our two ideas. Its score sits on a different scale than the paper's 0.276, because it is a
different, easier, computer-generated dataset (see "Keeping ourselves honest" below).

| Test setup | BLEU-4 score | Compared to plain baseline |
|---|---|---|
| Plain baseline (paper's method) | 0.55 | n/a |
| **+ Retrieval (our idea 1)** | **0.68** | **Clearly better**, a large, statistically solid improvement |
| + Discourse context (our idea 2) | 0.55 | No real difference, flat |
| + Both together | 0.66 | Better than baseline, but *not as good as retrieval alone* |

![Bar chart comparing BLEU-4 scores across the four test setups](assets/progress_report/chart_ideas.svg)

**Retrieval is a real, solid win.** Showing the AI the most relevant examples instead of a generic
set clearly and reliably improves translation quality.

**Discourse context by itself shows no measurable benefit, and adding it on top of retrieval
actually performs slightly worse than retrieval alone.** This is a genuine open question, addressed
in "What we plan to do next" below. The evaluation set built specifically for testing context still
needs a second reviewer's sign-off before we treat this result as final.

On the grammar-signal detector, we closely match the paper's ability to catch real cases (98%
caught versus their 97%). We flag more things that aren't actually there than the paper does (73%
of our flags are correct, versus their 91%). The detector leans toward flagging too much: it
catches real cases well but raises more false alarms than the paper's version does.

---

## 4. The result that actually compares to the paper

**First, the part that matters regardless of the score below: the system runs successfully,
end-to-end, on ASLLRP.** It loads the data correctly, runs every test setup against it, and
produces a full record of exactly how each result was generated, including the model used, the
exact instructions given, and a timestamp, for every single run. This was not a given: ASLLRP is
legally restricted, and we only gained access partway through the project.

The score itself: our best result on ASLLRP is **BLEU-4 = 0.075**, against the paper's reported
**0.276**. Every variant we tried, including different instructions, different example-retrieval
settings, and two different AI models, landed in the same narrow, disappointing range of roughly
0.04 to 0.08. This is the number that actually means "reproduction," and it remains far off.

![Bar chart comparing our best real-dataset score (0.075) against the paper's reported score (0.276)](assets/progress_report/chart_gap.svg)

We spent real effort this cycle understanding *why*. We approached this through careful
self-auditing of our own pipeline:

- **Part of the gap is unavoidable and well understood.** About a fifth of the correct answers in
  this dataset contain detail, such as exact hand position and timing, that comes only from video
  of the actual signer. A system working from English text alone cannot possibly produce this: it
  was never given to it in the first place. We measured this precisely: it accounts for a small
  piece of the gap.
- **We audited our own pipeline and found four real, fixable problems**: a data-cleaning step that
  had silently never been applied, a scoring bug that failed to credit some correct answers, an
  error in how we prepared examples for retrieval, and a technical misconfiguration that made a
  capable AI model look like it couldn't do the task at all. We found all four by checking our own
  work when results looked off. Fixing them moved the score from roughly 0.043 to 0.075 over the
  course of this cycle, a real but modest gain.
- **We re-tested the paper's own specific best-documented technique**, exactly as they describe it.
  After fixing the problems above, it performed about the same as our simpler approach: the
  differences fell within the range we would expect from measurement noise alone. This points to
  the remaining shortfall coming from something more fundamental than prompt or retrieval choices.
- **We tested a second, different AI model as a check on whether a more capable model would close
  the gap.** It did not score better. The two models had to run under different technical settings,
  so this comparison was not perfectly controlled; we treat it as a useful hint worth further
  investigation.

**Bottom line:** this cycle's investigation ruled out several easy explanations, and it tells us
where to stop spending further effort. The one documented idea from the paper we have not yet tried
is giving the AI a much larger set of examples to choose from, closer to the paper's own scale.
That would need roughly ten times the computing capacity per sentence compared to what we have used
so far: a real cost worth weighing before attempting it.

---

## 5. Keeping ourselves honest

- A computer rule generates ASLG-PC12's "gloss"; no real signer produced it. A high score there
  confirms our *ideas* work on this task. It says nothing about real ASL translation quality.
- The paper's 0.276 was measured on their own ASLLRP data, using their own, partly undisclosed,
  setup and AI model. Our reproduction approximates their method as closely as the available
  information allows.
- For ASLLRP, we also report two alternative scoring methods alongside the standard one, because
  the standard score is dominated by the unproducible video-only detail described above, which can
  hide real differences between our test setups.

---

## 6. What we plan to do next

1. **Understand why context hurts when combined with retrieval.** We don't yet have an explanation,
   and answering this will need a look at actual example outputs, not just the summary score.
2. **Get a second reviewer's sign-off** on the evaluation set built specifically for testing the
   context idea, before treating that result as final.
3. **Carry out a human review of actual translation errors**, not just the summary score. This is
   the step that turns a single number into a real understanding of quality, and of which kinds of
   sentences the system struggles with.
4. **Investigate the grammar-signal detector's over-flagging** (73% versus the paper's 91% accuracy
   on its flags). This looks fixable and has not yet been attempted.
5. **Decide whether the large-scale retrieval test described above is worth the added computing
   cost**, given how little the smaller-scale version has moved the score so far.
6. **Indian Sign Language, as a stretch goal.** We are exploring whether our approach could extend
   to ISL, a distinct, unrelated sign language. Right now this is a comparative investigation into
   what ISL is and how its grammar and structure differ from ASL, drawing on existing research,
   which we are writing up separately for the Professor. We have found real, relevant
   academic research on ISL to draw on. Longer term, the goal is to run the same kind of
   translation system on ISL directly. The datasets we have found so far don't support that: no
   large, public dataset of ISL gloss produced by Deaf signers exists, which is exactly what our
   ASL work depends on.
