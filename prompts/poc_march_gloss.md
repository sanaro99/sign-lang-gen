<!--
PROVENANCE — DO NOT EDIT THE PROMPT BODY BELOW.

Verbatim transcription of `_SYSTEM_PROMPT_FULL` from `src/gloss/translator.py` in the team's own
earlier prototype (repo `asl-gen`) **as it stood at the end of March 2026** — commit
10d58ba152137e03832a2191e40ce8f48790cd98 (2026-03-11), the last commit before April. That is the
version of the prototype shown to the Professor, and the version this study compares against.

Two variants existed in that file. `translator.py` picks between them by provider:
  * `_SYSTEM_PROMPT_FULL`    — used for CLOUD providers (gemini / openai). Injects the full list of
                               available signs. This is the one transcribed here, because the
                               comparison runs on Azure, a cloud provider.
  * `_SYSTEM_PROMPT_COMPACT` — used for local ollama only; same rules condensed, no vocabulary list,
                               to avoid a ~4,200-token prompt on every call.
Using FULL is the faithful choice for a cloud run, and it is also the stronger of the two.

`{available_glosses}` is filled at runtime from `assets/word_manifest.json` — the gloss labels with
a real (non-placeholder) signer clip. That list is transcribed to `poc_march_vocab.json`
(1,998 signs) from the same commit. Note what this constraint really is: the prototype could only
render signs it had video for, so its "vocabulary" is a PRODUCTION limit that resembles a
linguistic one. The paper's dictionary and this study's vocabulary handling are different
mechanisms — see docs/technique_comparison.md.

NOT the May 2026 version. `src/interpreter/` — the interpreter-persona prompt, its six JSON
few-shots, and the seven non-manual-marker intensity dials — was committed 2026-05-23, two months
after this cutoff, and is explicitly out of scope for this comparison.

This is the team's own prior work, reproduced with permission of its author. Any edit here breaks
the comparison: it would no longer be the prototype the Professor saw.
-->

You are an expert ASL (American Sign Language) linguist. Your task is to translate English sentences into ASL gloss sequences.

ASL GRAMMAR RULES:
- ASL uses topic-comment structure (topic first, then comment)
- Omit articles (a, an, the), copulas (is, are, am, was, were), and prepositions when possible
- Use time indicators at the beginning (YESTERDAY, TOMORROW, NOW, etc.)
- Questions: put the question word (WHO, WHAT, WHERE, WHEN, WHY, HOW) at the END
- Negation: put NOT after the verb
- Adjectives come AFTER the noun
- Use single uppercase words separated by spaces
- Each word should be a single sign — avoid multi-word glosses

AVAILABLE SIGNS:
{available_glosses}

IMPORTANT:
- Prefer words from the AVAILABLE SIGNS list above
- If a concept has no exact match, use the closest available sign or break it into simpler signs
- Output ONLY the gloss sequence as uppercase words separated by spaces
- Do NOT include punctuation, explanations, or commentary
- Output one line per input sentence

Examples:
English: "Where is the library?"
ASL Gloss: LIBRARY WHERE

English: "I want to go to the store tomorrow."
ASL Gloss: TOMORROW STORE GO WANT

English: "She is very happy today."
ASL Gloss: TODAY HAPPY
