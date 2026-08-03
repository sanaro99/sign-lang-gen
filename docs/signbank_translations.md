# Where the Sign Bank keeps its English translations

Date: 2026-08-02
Closes the gap that left our word→gloss dictionary at 3,139 pairs against the paper's 3,915.

---

## The problem

Zhang et al. (CHI 2025), Appendix B.1 Step 3, built their text-to-gloss dictionary from the
ASLLRP Sign Bank, which they describe as containing *"isolated signs along with their
corresponding English-based glosses and translations."* Their worked example maps
`ask, inquire, query, question` onto the single gloss `ASK`.

Our Sign Bank CSV exports (`data/signbank/asllvd_signs_2024_06_27.csv`,
`rit_signs_2024_06_27.csv`) have 15 and 20 columns respectively, and **none of them is a
translation**. They are sign-*occurrence* exports — video ID, gloss label, occurrence label,
frame offsets, handshapes, video filename, sign type, class label. One row per clip.

So a dictionary built from those CSVs alone can only recover an English word when the word
*is* the gloss label. `ask → ASK` and `question → QUESTION` work; `inquire` and `query` are
invisible. That is the whole of the 776-pair shortfall.

## Where the field actually lives

Not in any CSV column, and not in a fuller export. It is a **separate page per sign variant**:

```
https://dai.cs.rutgers.edu/dai/s/translation?id=<id_SignBankVariant>
```

reached in the UI by the button labelled **"Related English words"** (it relabels itself to
"English Translation" for compound entries). The page renders one row:

```html
<input type=hidden name="label"  value="ASK">
<textarea disabled id="translation" ...>ask, inquire, query, question</textarea>
```

That `<textarea>` is the field. For variant 474 it returns exactly the paper's published
example, which is what confirms this is the source they used. (That one entry is quoted here
because it is the *paper's own* published example, not as a sample of the harvested data —
none of the harvested data appears in any tracked file.)

The same field is searchable in reverse. The listing page's form carries an **"English Words"**
text input (`name="translation"`, with an Exact Match checkbox and And/Or radios alongside a
separate "Gloss Text" input). Posting `translation=inquire` to
`https://dai.cs.rutgers.edu/dai/s/signbank` returns the `ASK` family — `(2h)alt.ASK_2:i`,
`1p-ASK:j`, and so on.

**No login is required for either.** `dai/s/signbankdownload` *is* a login gateway, but the
translation pages and the sign listing are open.

## Getting the variant IDs

The listing page embeds every variant's ID in its own `onclick` handlers:

```
SelectMainEntryChanged('MEAN', '*MEAN (THINK+MEAN) (11)', <6 image paths>, '40435', '4140', 'T')
                        main    variant label + count                       occ.id   variant id
```

The default view is *"All (Exclude Classifier, Gesture, Fingerspelled)"*, so the listing has to
be fetched once per `sign_tag` value (0, 1, 9, 5, 3, 7, 6, 10) and the IDs unioned — otherwise
fingerspelled, loan, classifier and gesture signs are silently missing.

## How to run it

```bash
python scripts/harvest_signbank_translations.py --collect --variants variants.json
python scripts/harvest_signbank_translations.py --variants variants.json --out translations.jsonl
python scripts/build_signbank_translations.py --harvest translations.jsonl
```

The harvest is sequential with a fixed delay and appends as it goes, so an interrupted run
resumes rather than restarting.

## What it yielded

6,581 variants fetched, no failures. **14,488 `english_word → gloss_label` pairs**, 5,893
distinct English words over 5,698 distinct gloss labels. 97.6% of the labels in the CSV export
we already had got a row, which is the check that the enumeration was complete.

809 variants carry no English words. That is expected rather than a parse failure — 264
classifiers, 108 compound *parts* (`GOOD* (GOOD+MORNING)`), 95 fingerspelled, 76 name signs, 12
index/pronoun forms, none of which has a standalone English equivalent. The remaining 254 are
ordinary lexical variants that simply have no translation record in ASLLRP's own annotation;
that is a real 3.9% gap in the source, not something this harvest can fix.

**Effect on dictionary coverage**, holding the inventory fixed at the whole Sign Bank so the
translation field is the only variable:

| Word→gloss keys built from | Coverage of ASLLRP test-input word tokens |
|---|---|
| Gloss labels alone (`signbank_core`) | 55.2% (2,053 keys) |
| Labels + Related English Words | **86.0%** (4,890 keys) |

Read that carefully before quoting it. Of the 889 newly covered test tokens, **52% are function
words** — `am`, `an`, `are`, `as` — and ASL drops copulas and articles, so a gloss for them is
coverage that may never help BLEU-4 and could hurt if injected as a prompt hint. The defensible
half of the claim is the other 428 tokens: real content words (`already`, `attend`, `battle`,
`boring`) that the label-only dictionary genuinely could not reach.

This also does **not** reconcile to the paper's 3,915 pairs, and should not be made to. They
filtered to words occurring in their corpus and applied their own Step-2 unification; 14,488 is
the unfiltered inventory. Narrow it the same way before comparing counts.

## Terms of use — what they do and do not allow

[`signbank-terms.pdf`](http://www.bu.edu/asllrp/signbank-terms.pdf), seven clauses. The ones
that bind us:

- **Clause 2, no redistribution.** The harvested table stays under gitignored `data/`. It is
  never committed, uploaded, or published. This is the same constraint already in force for the
  corpus itself.
- **Clause 1, no commercial use** — not applicable to coursework, but it also forbids patents
  and copyrights on derived material.
- **Clause 4, attribution** in *"any derived form or format"* — the Neidle & Metaxas citation is
  embedded in the generated `.meta.json`.
- **Clause 5, no superseded versions** — output filenames carry a retrieval date stamp, matching
  the convention the CSV exports already use.

The Terms say nothing about automated access. Because they are silent rather than permissive,
the harvester fetches sequentially with a delay instead of in parallel; politeness is the only
safeguard available where the rules are quiet.

## Honesty note

This recovers the *lookup direction* the paper used, not a validated lexicon. The related-English
-words field is ASLLRP's own annotation and inherits whatever choices they made about which
synonyms belong to a sign. It has not been reviewed by a Deaf or ASL-fluent reader, and a
dictionary that maps `query → ASK` is still only asserting that a sign exists for that concept —
not that substituting it produces good ASL.
