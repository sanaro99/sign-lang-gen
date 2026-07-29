# ISL research brief — evidence base for the Week-7 feasibility extension

Prepared 2026-07-20 to give the ISL extension a real literature foundation. The existing ISL
material in this repo (`docs/isl_extension.md`, `prompts/isl_gloss.md`) was a scope-and-honesty
sketch resting on **two** papers (ISLTranslate, iSign) plus a handful of unverified mentions.
This brief verifies those, adds the missing linguistics and generation literature, grades each
source for credibility, and turns it into an incorporation plan. It does **not** change the
project's honesty stance — it strengthens it with citations.

> **Reading convention.** Each entry carries a credibility grade:
> **[A]** peer-reviewed at a recognized venue / authoritative linguistics; **[B]** peer-reviewed
> but low-tier or narrow; **[C]** preprint / non-indexed / likely-predatory — usable as a
> method sketch, never as evidence. Grades are ours, argued in-line.

---

## 1. Where ISL sits in this project (current state)

- **Scope (unchanged):** ISL is the **exploratory** Week-7 outcome (ROADMAP M4) — a test of
  *architectural transfer* of the ASL pipeline (retrieval + context buffer + prompt scaffold) to
  a second sign language, **not** a scored translation result. The scope boundary is correct and
  this brief keeps it.
- **What is actually built for ISL: nothing in code.** No ISL loader in `data/loaders.py`, no ISL
  path in `download_data.py`, no `configs/isl_*.yaml`. `config.py` only lists `isl` as a possible
  dataset string; `docs/architecture.md` admits the ISL config is "mentioned but not yet wired in."
  The only ISL artifacts are prose: `docs/isl_extension.md` and `prompts/isl_gloss.md` (v0.1,
  PROVISIONAL).
- **What the original lit review covered:** exactly two ISL sources — ISLTranslate (ACL 2023) and
  iSign (ACL 2024) — both **video↔English, no gloss layer**. Everything else ("IJSAT 2025",
  "Springer 2022 rule-based converter", "CISLR") was named in `docs/landscape_generative_slg.md`
  under "verify before citing" and had **not** been verified. This brief verifies them.
- **Blockers (still real):**
  1. **No large, public, Deaf-produced ISL gloss corpus exists.** Confirmed again below — the
     flagship corpora deliberately omit gloss; the gloss sets that exist are small and
     rule/expert-built. So a benchmarked ISL gloss score remains impossible.
  2. **No ISL-fluent / Deaf reviewer arranged.** Without this, ISL output can be *assembled* but
     not *validated* — and validating it ourselves is exactly the failure mode Desai et al. (2024)
     warn against.
  3. **English-as-source confound.** The ISL corpora pair signing with *English*, not Hindi/other
     Indian languages, tangling sign translation with L2-English issues (iSign's own caveat).

**Verdict: the ISL material was insufficient — thin and partly unverified.** The rest of this
document is the fix.

---

## 2. The credible linguistic foundation (this was the biggest gap)

The old material asserted ISL grammar rules (SOV, wh-final) with **no linguistic citation** —
they were folk-grammar. ISL has a serious descriptive literature, almost all traceable to
**Ulrike Zeshan** and collaborators. Grounding our grammar rules here is what separates a
responsible exploratory probe from the "hearing researchers guessing at a language" pattern.

- **[A] Zeshan, U. (2000). _Sign Language in Indo-Pakistan: A Description of a Signed Language._
  John Benjamins.** The authoritative grammatical description of Indo-Pakistani Sign Language
  (IPSL, of which ISL is the Indian variety). Basis for every rule we should state.
- **[A] Zeshan, U. (2003). "Indo-Pakistani Sign Language Grammar: A Typological Outline."
  _Sign Language Studies_ 3(2).** Compact, citable source for word order, non-manuals, and the
  absence of inflection/articles/copula.
- **[A] Aboh, Pfau & Zeshan (2005). "When a Wh-Word Is Not a Wh-Word: The Case of Indian Sign
  Language."** + **"Exploring wh-questions in ISL"** (FEAST/RaCo). The precise, and for us
  *correcting*, account of ISL interrogatives (see §5). Key facts: ISL has a **single general
  question sign glossed `G-WH`** that combines with a content sign (e.g. `FACE G-WH` = "who?");
  wh-signs can appear sentence-**initially or finally** (not only finally); and the actual
  grammatical marker of a wh-question is a **non-manual** — furrowed brows, head forward/up.
- **[A] Zeshan (2004), "Interrogative and Negative Constructions in Sign Languages" / Cambridge
  typology chapters.** Cross-linguistic grounding for treating questions and negation as
  non-manual-marked — directly relevant to our four NMM labels.

**Why this matters for us:** the ASL side of this project models exactly four non-manual markers
(y/n-question, wh-question, conditional, negation). Zeshan's work shows ISL marks questions and
negation **non-manually** too — so the NMM half of the architecture is *linguistically* the most
transferable part, while the *manual* gloss conventions are the least. That is a citable finding,
not a guess.

---

## 3. English→ISL gloss generation — the direct analogues

These are the works closest to our Stage 1 (text → gloss) for ISL. None is a strong benchmark;
together they establish that our approach is a reasonable, precedented one.

- **[B] Sugandhi, Parteek Kumar & Sanmeet Kaur (2020). "Sign Language Generation System Based on
  Indian Sign Language Grammar." _ACM TALLIP_ 19(4):1–26. DOI 10.1145/3384202.** The most
  credible ISL generation paper: peer-reviewed, rule-based English→ISL that encodes ISL grammar
  (reordering to SOV, deletion of articles/copula/inflection, lemmatization to root signs). Our
  best citable precedent for *rule-based ISL gloss production* and for the specific transformations
  our prompt should perform. **Use as the reference grammar-rule set.**
- **[B] "English to Indian Sign Language Gloss Conversion Using a Rule-Based Approach." Springer
  LNNS (2022), chapter 10.1007/978-981-19-3951-8_55.** The "Springer 2022 rule-based converter"
  the landscape doc mentioned — now verified. Peer-reviewed rule-based English→ISL **gloss**
  pipeline. Corroborates the rule set above.
- **[B] "Marathi to Indian Sign Language Machine Translation." _ACM TALLIP_ (2024), DOI
  10.1145/3664609.** Peer-reviewed, and notable because the source is an **Indian** language, not
  English — a pointer toward escaping the English-source confound (blocker #3).
- **[C] Geetha Ramani R & Shanmukhaa M S (2025). "Text-to-ISL Gloss Translation: Bridging Language
  Accessibility Through NLP." _IJSAT_ 16(2).** The single closest analogue to our exact task, and
  the most useful **method** source — but **low credibility** (IJSAT, E-ISSN 2229-7677, is not
  Scopus/DBLP-indexed; treat as a technical sketch, not evidence). What it gives us, and why it
  matters:
  - **A replicable dataset recipe.** They built a **10,368-pair** English–ISL gloss corpus by
    taking English sentences from the **Tatoeba project** (open, CC-BY) and translating each to
    ISL gloss via documented ISL grammar rules (SOV reorder, root-word simplification), then
    **validating with ISL educators/linguists**. This is *precisely* the ASLG-PC12 pattern
    (rule-generated gloss over open text) applied to ISL — and it is buildable by us.
  - **Their grammar rules match Zeshan** on the safe points (SOV/verb-final, present tense, drop
    inflection/articles/copula, shorter sentences) — good triangulation.
  - **They use BLEU + ROUGE-L** on a 2,074-sentence test split, confirming that once you *have* a
    rule/expert gloss reference, the same metric stack we already built applies unchanged.
  - **Caveat to carry:** BLEU against a **rule-generated** ISL reference has the exact same meaning
    problem as ASLG-PC12 (high BLEU ≠ real ISL). Our standing synthetic-gloss caveat transfers 1:1.

- **[C] Kumar, Visagan, Mahajan & Natarajan (2024). "Enhanced Sign Language Translation between ASL
  and ISL Using LLMs." arXiv 2411.12685 (later IEEE).** An LLM (Gemini-1.5) used as a semantic
  bridge in an ASL→ISL pipeline. **No gloss, no datasets named, no Deaf involvement, no metrics in
  the abstract** — weak. Useful only as evidence that "LLM-in-the-loop for ISL" is being attempted;
  do not lean on it.

---

## 4. ISL datasets — verified inventory (and the lexicon we were missing)

| Dataset | Content | Gloss? | Size | Credibility / use |
|---|---|---|---|---|
| **ISLTranslate** (ACL Findings 2023) | continuous ISL video ↔ English | **No** | ~31k | [A] Our primary source; interpreter-signed, educational domain |
| **iSign** (ACL Findings 2024) | ISL video ↔ English + task suite (incl. **Text2Pose**) | **No** | ~118k | [A] Largest; Text2Pose is the closest generation-direction target |
| **CISLR** (EMNLP 2022) | isolated word→video **dictionary** | n/a (lexicon) | ~7k words | [A] Isolated signs, not parallel sentences; a lexicon, not a corpus |
| **INCLUDE** (ACM MM 2020) | isolated-sign recognition | No | 4k+ clips | [A] Recognition, not translation |
| **ISL-CSLTR** (Kaggle) | 100 sentences, 7 signers, annotated | sentence-level, not gloss | 700 videos | [B] Small; annotation ≠ ISL gloss notation |
| **ISLVT** (Mendeley Data) | ISL sentence video + text | partial/claimed gloss | — | [C] Unvetted provenance; verify before any use |
| **ISLRTC Dictionary** (Govt. of India) | official sign **lexicon**, video+description | lexical entries | **10,000+ signs** | [A-institutional] **The ISL analogue to the ASLLRP Sign Bank** |

**The most important addition here is the ISLRTC dictionary.** ISLRTC (Indian Sign Language
Research & Training Centre, under the Ministry of Social Justice & Empowerment) publishes a
10,000+ sign standardized dictionary. This is, structurally, the **ISL counterpart to the
3,915-entry ASLLRP Sign Bank word→gloss dictionary the paper used** — an expert/institutional
lexicon we can use to *constrain the output vocabulary* of ISL gloss, exactly as the ASL baseline
does. It is a lexicon (not sentence-parallel data), so it does not solve the no-gloss-corpus
blocker, but it is the credible vocabulary anchor the ISL prompt currently lacks. **Check ISLRTC
terms of use before ingesting; do not assume redistribution rights** (same discipline as ASLLRP).

**Bottom line on data (unchanged but now airtight):** no large, public, **Deaf-produced** ISL
gloss corpus exists. What exists is (a) video↔English parallel data with no gloss, (b) isolated-sign
lexicons, and (c) small rule/expert-built gloss sets. A benchmarked ISL gloss result remains out of
reach; a **constructed, expert-validated** probe set (à la IJSAT) is the only honest scored option,
and it inherits the synthetic-gloss caveat.

---

## 5. A correction our current ISL materials require

`prompts/isl_gloss.md` (v0.1) states, flatly, *"Question words in ISL typically occur
sentence-finally."* The linguistics literature (§2: Aboh/Pfau/Zeshan; "Exploring wh-questions in
ISL") shows this is an **overstatement**:

- ISL wh-signs occur **sentence-initially *or* finally** — sentence-final is common but not the
  only grammatical position.
- ISL has a dedicated **general question sign `G-WH`** (combining with a content sign, e.g.
  `FACE G-WH` = "who"), rather than a full paradigm of distinct wh-words like English.
- The **actual grammatical marker** of a wh-question is **non-manual** (furrowed brows, head
  forward), not word position.

**Action:** revise `prompts/isl_gloss.md` and the grammar row in `docs/isl_extension.md` to state
these three points *with citations*, and keep the PROVISIONAL flag. This both fixes a factual error
and demonstrates the exact discipline the project claims (grammar grounded in Deaf-community
linguistics, not guessed). Flagged in `docs/decision_log.md`; left for team ratification rather than
silently changed, since it is a linguistic claim.

---

## 6. How to incorporate this — concrete, evidence-grounded options

Ordered by value / honesty; all stay within the "exploratory, architectural-transfer" scope.

1. **Ground the ISL grammar rules in citations (cheap, high-integrity).** Rewrite the ISL prompt's
   rule list from Zeshan (2000/2003) + Sugandhi et al. (2020), fix the wh-question error (§5), and
   cite ISLRTC as the lexicon. Turns folk-grammar into sourced grammar. **No data needed.**
2. **Wire the ISL path as pure architectural transfer (the actual M4 deliverable).** Add an
   `isl` loader + `configs/isl_*.yaml` that runs English sentences (e.g. a small Tatoeba slice)
   through the *existing* retrieval + context + prompt machinery, seeded by a small
   **expert-validated** ISL word→gloss dictionary (ISLRTC-derived, or the Sugandhi rule set).
   Deliverable = a written account of *what assembled unchanged* (retrieval, context buffer, NMM
   scaffold) vs *what had to be re-specified* (gloss conventions) vs *what stayed unknowable*
   (quality). This is a **finding**, reported without a quality score.
3. **Optional constructed probe (only if an ISL-fluent reviewer is secured).** Replicate the IJSAT
   recipe at small scale — a few dozen Tatoeba sentences → rule-based ISL gloss → **ISL-expert
   correction** — as a *illustrative* set for human spot-checks, explicitly labeled synthetic and
   unscored-for-quality. Without a reviewer, **do not** build this; assembling ISL gloss we cannot
   validate is the Desai et al. failure mode.
4. **Do NOT report ISL BLEU as a result.** Even if the IJSAT-style reference exists, its BLEU
   measures agreement with *rule-generated* gloss (same trap as ASLG-PC12). If shown at all, show
   it only to demonstrate the pipeline runs, wrapped in the synthetic-gloss caveat.

---

## 7. Credibility caveats to carry into the report

- **Grade-C sources (IJSAT, arXiv-only ISL-LLM work) are method sketches, not evidence.** Cite them
  for *what was attempted*, never for *what was proven*. Prefer Zeshan (linguistics) and ACM TALLIP
  (engineering) for load-bearing claims.
- **"No Deaf-produced ISL gloss corpus" is now triple-confirmed** (ISLTranslate, iSign, and the
  survey literature all state it). Keep saying it.
- **The ISLRTC dictionary is institutional, not necessarily open** — treat like ASLLRP: verify
  terms, never commit the data.
- **English-source confound is real** — note it whenever ISL "translation" quality is discussed;
  the Marathi→ISL TALLIP 2024 work is the pointer toward addressing it later.

---

## Sources (verify links live before final citation)

1. Zeshan, U. (2000). *Sign Language in Indo-Pakistan.* John Benjamins.
2. Zeshan, U. (2003). "Indo-Pakistani Sign Language Grammar: A Typological Outline." *Sign Language Studies* 3(2).
3. Aboh, Pfau & Zeshan (2005). "When a Wh-Word Is Not a Wh-Word: The Case of ISL." — raco.cat/index.php/FEAST (Exploring wh-questions in ISL).
4. Sugandhi, Kumar & Kaur (2020). "Sign Language Generation System Based on ISL Grammar." *ACM TALLIP* 19(4). DOI 10.1145/3384202.
5. "English to ISL Gloss Conversion Using a Rule-Based Approach." Springer LNNS (2022). DOI 10.1007/978-981-19-3951-8_55.
6. "Marathi to Indian Sign Language Machine Translation." *ACM TALLIP* (2024). DOI 10.1145/3664609.
7. Geetha Ramani R & Shanmukhaa M S (2025). "Text-to-ISL Gloss Translation." *IJSAT* 16(2). ijsat.org/papers/2025/2/5092.pdf. **[C]**
8. Kumar et al. (2024). "Enhanced SLT between ASL and ISL Using LLMs." arXiv 2411.12685. **[C]**
9. Joshi et al. (2023). ISLTranslate. ACL Findings. aclanthology.org/2023.findings-acl.665
10. Joshi et al. (2024). iSign. ACL Findings. aclanthology.org/2024.findings-acl.643
11. CISLR (2022). EMNLP. aclanthology.org/2022.emnlp-main.707
12. INCLUDE (2020). ACM Multimedia.
13. ISLRTC Dictionary — Indian Sign Language Research & Training Centre, Govt. of India (islrtc.nic.in).
14. Desai et al. (2024). Deaf-led call. aclanthology.org/2024.signlang-1.6 — the review this extension must answer.
