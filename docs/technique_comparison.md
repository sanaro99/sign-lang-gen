# Three ways to turn English into ASL gloss

Date: 2026-07-31
Companion to [`progress_report_professor.md`](progress_report_professor.md)

> **Prefer to click through it?** `docs/showcase.html` is a single web page — open it in any
> browser, nothing to install. Same content, plus real output you can read side by side.

---

## 1. What you are looking at

Three attempts at the same job: take an English sentence, produce ASL gloss — the written,
word-by-word shorthand for what a signer would sign.

| | Built by | When | Notes |
|---|---|---|---|
| **The prototype** | one of us | Feb–Mar 2026 | Built before this study, without reading the research. Shown to the Professor in March. |
| **The paper** | Zhang et al., CHI 2025 | published 2025 | The method this study reproduces. No code was ever released. |
| **This study** | us | Jun–Jul 2026 | Rebuilt from the paper, plus two ideas of our own. |

The prototype column is its **end-of-March state** (`asl-gen`, commit `10d58ba`, 2026-03-11) —
the version that was actually demonstrated. Its later rewrite in May, which added an interpreter
persona and facial-marker prediction, is deliberately not compared here.

The paper column is a **description, not a run.** Their code does not exist publicly, so we can
read their method and reproduce it, but we cannot execute theirs. Wherever real output is shown
for "the paper's method", it is *our reproduction* of it, labelled as such.

---

## 2. Side by side

| | **Prototype (March)** | **The paper (CHI 2025)** | **This study** |
|---|---|---|---|
| How the method was chosen | From first principles, no literature | Published, peer-reviewed | Rebuilt from the paper, then extended |
| Examples shown to the AI | **3**, fixed | **~1,474–1,494**, fixed — the whole training split | **8** fixed, *or* the 8 closest matches picked per sentence |
| How the examples are delivered | Inline in the prompt | Batched across repeated assistant messages ("multi-prompting"), because they do not fit in one prompt | Inline, or retrieved per sentence — which removes the need for the batching workaround |
| Word list | ~2,000 signs listed in the prompt, "prefer words from this list" | A 3,915-entry dictionary attached, output *restricted* to it | Unknown words flagged and counted after the fact; optional per-sentence hints |
| ASL grammar rules | **Yes** — the prompt is built around them | Available, but **off** in their best setup | **Explicitly off** on one corpus, **on** for the other |
| Face and eyebrow signals | **None** | 4 categories, separate step | 4 categories, separate step |
| Output | One line of uppercase words | One line of gloss | One line of gloss |
| Model | gemini-2.0-flash or gpt-4o-mini | gpt-4o (May 2024 snapshot) | gpt-5-mini, plus Llama and gpt-oss as checks |
| Reference to compare against | **None** | ASLLRP (real Deaf-signed) | ASLG-PC12 and ASLLRP |
| Quality score | **Never measured** | BLEU-4 0.276; markers 0.91 / 0.97 | Measured, with error bars and significance tests |
| Record of each run | Clip counts only | Published results | Full manifest: code version, prompt hash, model, seed, date |

---

## 3. The interesting part: where the three agree and disagree

### 3.1 All three limit the vocabulary — for three different reasons

This looks like agreement and mostly is not.

- **The prototype** lists ~2,000 signs and asks the model to prefer them. That list is simply
  **the signs it had video clips for.** It is a production limit — what the avatar could actually
  render — that happens to look like a linguistic choice.
- **The paper** attaches a 3,915-entry word-to-gloss dictionary and instructs the model to restrict
  itself to it. That is a genuine lexicon, and their results show it is part of their *best*
  configuration.
- **This study** mostly measures rather than restricts: unknown words are counted and reported
  after generation, with dictionary hints as an option.

So the prototype arrived at roughly the right instinct for the wrong reason, and it landed close to
what the paper found actually helps.

### 3.2 The grammar question — and this is the one worth your attention

Every one of the three had to answer: **should the gloss be reordered into ASL grammar, or stay in
English order?** They answered differently, and the pattern is the finding.

**The prototype said yes, reorder.** Its prompt is built around explicit rules: topic-comment
order, drop articles and copulas, time words first, question words at the end, NOT after the verb,
adjectives after the noun. It committed to ASL structure on linguistic grounds.

**The paper tested exactly this and turned it off.** Their appendix contains a comparable set of
grammar guidelines — topic-comment, time signs first, wh-signs at the end, negation following the
word it negates, no copula. Five of the prototype's six rules have a direct counterpart there. The
paper ran it as a formal on/off comparison and their best configuration has the rules **off**:
0.276 with rules off against 0.265 with them on.

**This study says don't reorder — in writing.** Our main prompt instructs: *"Keep the SOURCE
ENGLISH WORD ORDER. Do not reorder into ASL topic-comment order."* On our other corpus, whose
references are real Deaf-signed ASL, the prompt says the opposite and asks for topic-comment order.

Now the part that matters. **The reason the two measured systems back away from ASL grammar is the
reference data, not the linguistics.** ASLG-PC12's "correct answers" are generated by a computer
rule from English word by word, so they sit in English order. A system that reorders is marked
wrong for it — and the score cannot tell a *good* reordering from a *bad* one, only that it differs
from English. Our own prompt admits this in its header: matching those conventions "makes the model
imitate a synthetic, English-order pseudo-gloss, NOT real ASL."

So: the prototype, having no benchmark, was the only one of the three free to follow the
linguistics. That freedom is the same reason nobody could tell whether it was any good. **The two
things are the same fact seen from opposite sides**, and it is the honest summary of what this
comparison shows.

This does not make the prototype right and the others wrong. The paper's finding is real and
measured. It means the question "should gloss follow ASL grammar?" is **not settled by any number
any of the three produced**, and a signer's judgement — which none of us has yet obtained — is what
would settle it.

### 3.3 How many examples, and what that costs

Three, versus roughly fifteen hundred, versus eight-chosen-per-sentence. The paper's set is so
large it does not fit in one prompt, which is why they batch it across repeated messages. Our
retrieval approach exists to remove that workaround: pick the few most relevant examples instead of
carrying all of them. That is our first contribution, and it measurably helps — it is the change
that lifts our score from 0.55 to 0.68 on the controlled corpus.

**An honesty note we are careful about:** the paper's own appendix already tried retrieval, and
found a small retrieved set beat feeding everything. So this is a **reproduction and extension of
their idea, not our invention.** Our version differs in the details, and we test it on a second
corpus and against a context condition they did not run — but the credit for the idea is theirs.

---

## 4. What is genuinely ours

1. **Retrieval of examples per sentence** — reproducing and extending the paper's appendix idea,
   tested at a scale and against comparisons they did not run. It works: 0.55 → 0.68.
2. **A paragraph context buffer** — showing the model the sentences around the one it is
   translating, plus its own earlier output. This one **did not work**: no measurable benefit
   alone, and slightly worse when combined with retrieval. We report it because it is a result.
3. **The evaluation and record-keeping** that lets either claim be checked at all — held-out test
   sentences, error bars, significance tests, hand-labelled marker data, and a manifest for every
   run.

---

## 5. What each one cannot do

- **The prototype** could not tell you whether it worked. No reference, no score, no held-out test,
  no record of how a run was produced. It also predicted no facial grammar at all in March, and its
  saved outputs never recorded the gloss itself.
- **The paper** cannot be run by us. No code was released; we can reproduce the method from the
  description but not verify their exact pipeline. Their number is on their own data with their own
  undisclosed split and a model snapshot that is no longer deployable.
- **This study** is still far short on real signed data: 0.075 against the paper's 0.276 on ASLLRP.
  And on the corpus where we score well, we score well partly by imitating English.

---

## 6. Keeping ourselves honest

- **ASLG-PC12's gloss is machine-generated from English.** No Deaf signer produced it. Every score
  on it measures agreement with a rule, not sign language quality.
- **No score is reported for the prototype anywhere in this document.** Its whole design reorders
  away from English, and the references reward staying close to English, so any number would say
  more about the benchmark than about the prototype.
- **The prototype is run on a different model than it originally used**, so the method is compared
  on equal footing with ours. Its own runs used gemini-2.0-flash or gpt-4o-mini.
- **The output shown is illustrative, not a sample.** A small set of sentences was chosen to make
  the technique differences visible. Nothing is scored on them and they must not be quoted as
  representative statistics.
- **None of this has been reviewed by a Deaf or ASL-fluent reader.** That review, not any metric
  here, is what would establish which output is actually better.

---

## 7. Reproducing this

```bash
# Run the March prototype's method on an illustrative set of test sentences
python scripts/run_poc_march.py --n 24

# Rebuild the web page from whatever runs exist
python scripts/build_showcase.py --poc-run results/poc_march_gpt-5-mini_<timestamp>
```

Nothing here is scored, so `--n` is a readability choice rather than a statistical one. Check the
run's `manifest.json` for `poc_prompt_hash`, `poc_vocab_hash`, and `poc_source_commit` — those pin
the comparison to the prototype exactly as it stood in March.
